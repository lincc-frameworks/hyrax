import functools
import logging
import pickle
import warnings
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import cloudpickle
import ignite.distributed as idist
import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter(action="ignore", category=DeprecationWarning)
    import mlflow

from collections.abc import Iterator, Sequence

import torch
import torch.multiprocessing as mp
from ignite.engine import Engine, EventEnum, Events
from ignite.handlers import Checkpoint, DiskSaver, global_step_from_engine
from ignite.handlers.tqdm_logger import ProgressBar
from torch.nn import Module
from torch.nn.parallel import DataParallel, DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler, Subset, WeightedRandomSampler

from hyrax.context import get_context, update_context
from hyrax.datasets.data_provider import DataProvider, generate_data_request_from_config
from hyrax.models.model_registry import fetch_model_class
from hyrax.tensorboardx_logger import get_tensorboard_logger
from hyrax.trace import get_trace

logger = logging.getLogger(__name__)

_LEGACY_SPLIT_KEYS = ("train_size", "validate_size", "test_size")

# How DataLoader workers start when [data_loader] multiprocessing_context is not set, e.g. in a
# config saved by an older version of Hyrax.
DEFAULT_WORKER_START_METHOD = "forkserver"

# Modules imported once by the forkserver process, so that each worker it starts already has
# them. Hyrax itself is left out on purpose: it imports lance and lancedb, which are not
# fork-safe, and the forkserver process forks every worker. Each worker imports Hyrax itself,
# about 2.5 s; preloading "hyrax.pytorch_ignite" would cut that to milliseconds, at the cost of
# forking every worker from a process with lance loaded.
_FORKSERVER_PRELOAD = ["torch", "numpy", "pandas", "astropy.table", "ignite.distributed"]


# We define a custom __getattr__ method on DistributedDataParallel so that
# functions like train_batch can access required attributes without
# explicitly copying them from the original module to the DDP instance.
# DDP simply uses the torch.nn.Module.__getattr__ method, so we define a new
# one that returns an attribute from DistributedDataParallel.module should
# the existing __getattr__ fail.
_old__getattr__ = Module.__getattr__


# There is an identical version of this function used in
# test_train.py::test_training_info_returned_on_model.
# If this method is ever updated, make sure to update the version
# there too.
def _new__getattr__(self, name: str):
    try:
        return _old__getattr__(self, name)
    except AttributeError:
        if hasattr(self.module, name):
            return getattr(self.module, name)
    raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


DistributedDataParallel.__getattr__ = _new__getattr__


# Helper method to wrap a model in DistributedDataParallel if needed.
# Uses idist.auto_model to do the wrapping, then ignore the result if it is a DataParallel instance.
# For more info, see https://docs.pytorch.org/ignite/generated/ignite.distributed.auto.auto_model.html.
# Arguments are identical to idist.auto_model.
def _auto_model(model: torch.nn.Module, sync_bn: bool = False, **kwargs: Any) -> torch.nn.Module:
    wrapped_model = idist.auto_model(model, sync_bn=sync_bn, **kwargs)
    if type(wrapped_model) is DataParallel:
        logger.info(
            'Ignore previous message "Apply torch DataParallel on model". Hyrax does not use DataParallel'
        )
        return model
    return wrapped_model


class SubsetSequentialSampler(Sampler[int]):
    r"""Samples elements sequentially from a given list of indices, without replacement.

    Args:
        indices : sequence
            a sequence of indices
    """

    indices: Sequence[int]

    def __init__(self, indices: Sequence[int], generator=None) -> None:
        self.indices = indices
        self.generator = generator

    def __iter__(self) -> Iterator[int]:
        for i in self.indices:
            yield i

    def __len__(self) -> int:
        return len(self.indices)


def setup_dataset(
    config: dict,
    *,
    splits: tuple[str, ...] | None = None,
    shuffle: bool = True,
) -> dict[str, DataProvider]:
    """Create DataProvider instances for each requested data group.

    Parameters
    ----------
    config : dict
        The runtime configuration.
    splits : tuple[str, ...] | None, optional
        When provided, only create DataProvider instances for the listed groups.
        When ``None`` every group in the data_request is loaded.
    shuffle : bool, optional
        Unused; kept for backward-compatibility with call sites that still pass
        it.  Split shuffling is now handled by ``splitting_utils.create_splits``.

    Returns
    -------
    dict[str, DataProvider]
        Mapping of data group names to DataProvider instances.
    """

    found = [k for k in _LEGACY_SPLIT_KEYS if k in config.get("data_set", {})]
    if found:
        raise RuntimeError(
            f"Legacy split configuration keys found in [data_set]: {found}\n\n"
            "The train_size/validate_size/test_size configuration style has been removed.\n"
            "Please migrate your split configuration to [split].\n\n"
            "Example:\n"
            "  [data_request.train.data]\n"
            "  dataset_class = 'YourDataset'\n"
            "  data_location = '/path/to/data'\n"
            "  primary_id_field = 'id'\n\n"
            "  [data_request.validate.data]\n"
            "  dataset_class = 'YourDataset'\n"
            "  data_location = '/path/to/data'\n"
            "  primary_id_field = 'id'\n\n"
            "  [split]\n"
            "  train = 0.8\n"
            "  validate = 0.2\n\n"
            "For more information, see: https://hyrax.readthedocs.io/en/stable/dataset_splits.html"
        )

    data_request = generate_data_request_from_config(config)
    keys = splits if splits is not None else tuple(data_request.keys())
    return {k: _build_data_provider(config, data_request[k]) for k in keys if k in data_request}


def _build_data_provider(config: dict, request: dict):
    """Build the right provider for a data-request group.

    Streaming (``IterableDataset``) datasets are wrapped in a
    :class:`~hyrax.datasets.streaming_data_provider.StreamingDataProvider`; all other
    (map-style) datasets use :class:`~hyrax.datasets.data_provider.DataProvider`.
    """
    from hyrax.datasets.dataset_registry import fetch_dataset_class
    from hyrax.datasets.streaming_data_provider import StreamingDataProvider

    is_streaming = any(
        isinstance(definition, dict)
        and definition.get("dataset_class")
        and issubclass(fetch_dataset_class(definition["dataset_class"]), IterableDataset)
        for definition in request.values()
    )

    if is_streaming:
        return StreamingDataProvider(config, request)
    return DataProvider(config, request)


def setup_model(config: dict) -> torch.nn.Module:
    """Create a model object based on the configuration.

    Parameters
    ----------
    config : dict
        The runtime configuration

    Returns
    -------
    torch.nn.Module
        An instance of the model class specified in the configuration
    """
    model_cls = fetch_model_class(config)
    return model_cls(config=config)  # type: ignore[attr-defined]


@dataclass
class HyraxBatchContainer:
    """
    HyraxBatchContainer is a hyrax internal container that holds IDs next to a batch of input data to a model.

    When we are operating with prepare_inputs parallelized in the dataloader, the dataloader's output is
    entirely model dependent so we cannot ensure that IDs are present (which we need for inference and
    test verbs).

    This container allows us to pair a set of IDs with the output of prepare_inputs as the last step in the
    dataloader (See _PrepareInputsCollate below). This object becomes our "batch" for the
    purpose of pytorch Ignite's main loop.

    Later on when our process function is called (see create_process_func and _inner_loop) we unwrap this
    container so that the <verb>_batch functions on the model only see the output of the Models own
    prepare_inputs. When we save results from testing (see create_save_batch and _save_batch) we rely on the
    batch to be again this object in order to extract and save ids separate from model output.

    Field names are designed to be obviously hyrax_internel in case this object is ever inspected
    outside of hyrax.
    """

    _hyrax_ids: Any
    _hyrax_batch: Any


class _PrepareInputsCollate:
    """A DataLoader ``collate_fn`` that runs the model's ``prepare_inputs`` after collating.

    Used when ``config["model"]["parallel_prepare_inputs"]`` is on, so that ``prepare_inputs``
    runs in the DataLoader workers. Its output is a :class:`HyraxBatchContainer`, which keeps
    the batch's object ids next to the prepared batch.

    This is a class rather than a closure because workers started with ``forkserver`` or
    ``spawn`` receive it pickled. ``prepare_inputs`` is pickled by value with cloudpickle: one
    loaded from a saved ``prepare_inputs.py``, or defined in a notebook, cannot be imported by
    a worker.
    """

    def __init__(self, collate: Callable, prepare_inputs: Callable):
        self.collate = collate
        self.prepare_inputs = prepare_inputs

    def __call__(self, *args, **kwargs) -> HyraxBatchContainer:
        collated_batch = self.collate(*args, **kwargs)
        batch = self.prepare_inputs(collated_batch)
        return HyraxBatchContainer(_hyrax_ids=collated_batch["object_id"], _hyrax_batch=batch)

    def __getstate__(self) -> dict:
        return {"collate": self.collate, "prepare_inputs": cloudpickle.dumps(self.prepare_inputs)}

    def __setstate__(self, state: dict) -> None:
        self.collate = state["collate"]
        self.prepare_inputs = pickle.loads(state["prepare_inputs"])  # noqa: S301 - from __getstate__


def dist_data_loader(
    dataset: Dataset,
    config: dict,
    shuffle: bool = False,
    model: Module = None,
    persistent_workers: bool = False,
) -> DataLoader:
    """Create Pytorch Ignite distributed data loaders.

    It is recommended that each verb needing dataloaders only call this function once.

    Parameters
    ----------
    dataset : hyrax.datasets.dataset_registry.HyraxDataset
        A Hyrax dataset instance.  When *dataset* is a :class:`hyrax.datasets.data_provider.DataProvider`
        with ``split_indices`` set (by :func:`~hyrax.splitting_utils.create_splits`),
        the loader is restricted to those indices via a :class:`~torch.utils.data.Subset`.
        When ``split_weights`` is also set, a
        :class:`~torch.utils.data.WeightedRandomSampler` is used so that
        under-represented classes are over-sampled to achieve the configured
        class distribution.
    config : dict
        Hyrax runtime configuration
    shuffle : bool, optional
        If ``True`` and no weights are present, a
        :class:`~torch.utils.data.SubsetRandomSampler` is used for uniform
        shuffling.  If ``False`` and no weights, a sequential sampler preserves
        deterministic order.  Ignored when ``split_weights`` is set (weighted
        sampling always draws with replacement).  Defaults to ``False`` so
        non-training verbs preserve deterministic order.
    model : Module, optional
        If provided, will be used to extract prepare_inputs to parallelize in the
        created dataloader. This functionality is enabled by setting
        config["model"]["parallel_prepare_inputs"] = True. Otherwise this parameter
        is ignored.
    persistent_workers : bool, optional
        If ``True``, worker processes are not shut down after each epoch.  This
        can improve performance when the dataset is large and expensive to
        initialize, but may cause issues with some datasets that do not support
        persistent workers.  Defaults to ``False`` to avoid issues with
        datasets that do not support persistent workers.

    Returns
    -------
    DataLoader
        The distributed dataloader.
    """

    # If we're parallelizing prepare_inputs, we need to insert it into the
    # Dataset as a coda on the collate function. A similar stanza disables
    # calling prepare_inputs in _inner_loop when this config is set.
    wrap_collate = config["model"]["parallel_prepare_inputs"] and model is not None
    if wrap_collate:
        wrapped_collate = _PrepareInputsCollate(
            dataset.collate, extract_model_method(model, "prepare_inputs")
        )

    # Iterable (streaming) datasets have no length and cannot be indexed, so the
    # map-style machinery below (len/Subset/samplers) does not apply. Such a dataset
    # owns its own batching and yields ``list[dict]`` items; disable automatic batching
    # (``batch_size=None``) so the dataset's ``collate`` is applied to each yielded item.
    # A single in-process consumer is assumed, so default to ``num_workers=0``.
    if isinstance(dataset, IterableDataset):
        stream_kwargs = dict(config["data_loader"])
        stream_kwargs.pop("shuffle", None)
        # Streams always run without workers, and DataLoader rejects a start method then.
        stream_kwargs.pop("multiprocessing_context", None)
        stream_kwargs["batch_size"] = None
        stream_kwargs["collate_fn"] = wrapped_collate if wrap_collate else dataset.collate
        # TODO: Revisit this to determine if we can support num_workers > 0.
        if stream_kwargs.get("num_workers", 0) != 0:
            logger.warning(
                "num_workers > 0 is not supported for streaming datasets. "
                "Setting num_workers=0 to avoid issues with Kafka consumers."
            )
        stream_kwargs["num_workers"] = 0
        return idist.auto_dataloader(dataset, **stream_kwargs)

    # Extract the config dictionary that will be provided as kwargs to the DataLoader.
    # Hyrax controls ordering through explicit samplers; warn and ignore legacy
    # ``data_loader.shuffle`` if an old/unversioned config still contains it.
    data_loader_kwargs = dict(config["data_loader"])
    if "shuffle" in data_loader_kwargs:
        msg = (
            "config['data_loader']['shuffle'] is ignored and is not passed to PyTorch DataLoader. "
            "Hyrax controls dataloader ordering with explicit samplers; use config['train']['shuffle'] "
            "to control training sample shuffling to support reproducibility."
        )
        logger.warning(msg)
        data_loader_kwargs.pop("shuffle")

    # TODO: Actually DataProvider.collate. Callsites and parameter signature above have not been updated.
    data_loader_kwargs["collate_fn"] = wrapped_collate if wrap_collate else dataset.collate

    torch_rng = torch.Generator()

    seed = config["data_set"]["seed"] if config["data_set"]["seed"] else None
    if seed is not None:
        torch_rng.manual_seed(seed)

    indexes = list(range(len(dataset)))
    weights = None
    if isinstance(dataset, DataProvider) and dataset.split_indices is not None:
        indexes = dataset.split_indices
        weights = dataset.split_weights

    sub_dataset = Subset(dataset, indexes)
    n = len(indexes)

    # If no weights come from the split, then substitute with the correct number of 1's
    if weights is None:
        weights = np.ones(n, dtype=np.float32)

    # If we are in trace mode, the sampler should stop after the batch size
    # since the batch size has been set to the number of rows the user wanted to trace
    if get_trace():
        trace_limit = data_loader_kwargs.get("batch_size", 1)
        if shuffle:
            # Limit via WeightedRandomSampler
            n = trace_limit
        else:
            # Limit via Subset
            sub_dataset = Subset(sub_dataset, list(range(trace_limit)))

    sampler = (
        WeightedRandomSampler(weights=weights, num_samples=n, generator=torch_rng, replacement=True)
        if shuffle
        else None
    )

    # [data_loader] multiprocessing_context names how worker processes start: "forkserver"
    # (the default), "spawn" or "fork". It is turned into a context object here rather than
    # passed through, because DataLoader raises a ValueError when it is given without workers.
    start_method = data_loader_kwargs.pop("multiprocessing_context", None) or DEFAULT_WORKER_START_METHOD
    if data_loader_kwargs.get("num_workers", 0) > 0:
        data_loader_kwargs["multiprocessing_context"] = _worker_context(start_method)
        # Each worker holds its own copy of the DataProvider's cache. Non-persistent workers
        # are restarted every epoch, which throws those caches away.
        data_loader_kwargs["persistent_workers"] = persistent_workers
        # Runs inside each worker before it loads any data. See _HyraxWorkerInit.
        data_loader_kwargs["worker_init_fn"] = _HyraxWorkerInit(config, start_method)

    data_loader = idist.auto_dataloader(sub_dataset, sampler=sampler, **data_loader_kwargs)
    if data_loader_kwargs.get("num_workers", 0) > 0 and isinstance(data_loader, DataLoader):
        _track_worker_iterators(data_loader)
    return data_loader


# TODO: Clean up the input variables here.
def _inner_loop(func, prepare_inputs, device, config, engine, batch):
    """This wraps a model-specific function (func) to move data to the appropriate device."""
    # Pass the collated batch through the model's prepare_inputs function
    # if needed. A batch of type HyraxBatchContainer indicates
    # config["model"]["parallelize_prepare_inputs"] is enabled
    # so prepare_inputs was already run by the collate function
    # (see _PrepareInputsCollate)
    batch = batch._hyrax_batch if isinstance(batch, HyraxBatchContainer) else prepare_inputs(batch)

    # Convert the data to numpy and place it on the device explicitly.
    # This allows us to control when the tensor makes it on to the device without setting
    # torch.default_device. Thus user code will default to making 'cpu' tensors unless the user
    # explicitly specifies a different device.
    #
    # The hope is that even in the presence of user code in datasets that might manipulate tensors
    # with torch primitives, functionally all of the tensors get clocked out to the GPU by this
    # line of code.
    #
    # We use torch.from_numpy() over torch.tensor() to avoid the copy of data that occurs in the latter.

    if isinstance(batch, tuple):
        batch = tuple(torch.from_numpy(i).to(device) if i is not None else None for i in batch)
    elif isinstance(batch, dict):
        batch = {k: torch.from_numpy(i).to(device) if i is not None else None for k, i in batch.items()}
    elif batch is not None:
        batch = torch.from_numpy(batch).to(device)

    return func(batch)


def create_process_func(funcname, device, model, config):
    """Build the per-batch processing function used by the Ignite engine loop.

    Returns a partial of ``_inner_loop`` with ``func``, ``prepare_inputs``,
    ``device``, and ``config`` already bound.  The remaining signature is
    ``(engine, batch)`` — pass ``None`` for *engine* when calling outside an
    Ignite engine (e.g. from :class:`~hyrax.verbs.infer_stream.InferStreamSession`).
    """
    inner_step = extract_model_method(model, funcname)
    prepare_inputs = extract_model_method(model, "prepare_inputs")
    inner_loop = functools.partial(_inner_loop, inner_step, prepare_inputs, device, config)
    return inner_loop


# Keep the old private name as an alias so any external callers are unaffected.
# TODO: I think we can simply rename this function. It's only used here.
_create_process_func = create_process_func


def create_engine(funcname: str, device: torch.device, model: torch.nn.Module, config: dict) -> Engine:
    """Unified creation of the pytorch engine object for either an evaluator or trainer.

    This function will automatically unwrap a distributed model to find the necessary function, and construct
    the necessary functions to transfer data to the device on every batch, so model code can be the same no
    matter where the model is being run.

    Parameters
    ----------
    funcname : str
        The function name on the model that we will call in the core of the engine loop, and be called once
        per batch
    device : torch.device
        The device the engine will run the model on
    model : torch.nn.Module
        The Model the engine will be using
    config : dict
        The runtime config in use
    """
    return Engine(create_process_func(funcname, device, model, config))


def extract_model_method(model, method_name):
    """Extract a method from a model, which may be wrapped in DistributedDataParallel.
    For instance, method_name could be `train_batch` or `infer_batch`.

    Parameters
    ----------
    model : nn.Module
        The model to extract the method from
    method_name : str
        Name of the method to extract

    Returns
    -------
    Callable
        The method extracted from the model
    """

    wrapped = type(model) is DistributedDataParallel

    if not hasattr(model.module if wrapped else model, method_name):
        raise RuntimeError(f"Model does not have required method: {method_name}")

    return getattr(model if hasattr(model, method_name) else model.module, method_name)


def create_evaluator(
    model: torch.nn.Module, save_function: Callable[[torch.Tensor, torch.Tensor], Any], config: dict
) -> Engine:
    """Creates an evaluator engine
    Primary purpose of this function is to attach the appropriate handlers to an evaluator engine

    Parameters
    ----------
    model : torch.nn.Module
        The model to evaluate

    save_function : Callable[[torch.Tensor], Any]
        A function which will receive Engine.state.output at the end of each iteration. The intent
        is for the results of evaluation to be saved.

    config : dict
        The runtime config in use

    Returns
    -------
    pytorch-ignite.Engine
        Engine object which when run will evaluate the model.
    """
    device = idist.device()
    model.eval()
    wrapped_model = _auto_model(model)
    evaluator = create_engine("infer_batch", device, wrapped_model, config)

    @evaluator.on(Events.STARTED)
    def log_eval_start(evaluator):
        logger.debug(f"Evaluating model on device: {device}")
        logger.debug(f"Total epochs: {evaluator.state.max_epochs}")

    @evaluator.on(Events.ITERATION_COMPLETED)
    def log_iteration_complete(evaluator):
        save_function(evaluator.state.batch, evaluator.state.output)

    @evaluator.on(Events.COMPLETED)
    def log_total_time(evaluator):
        logger.info(f"Total evaluation time: {evaluator.state.times['COMPLETED']:.2f}[s]")

    pbar = ProgressBar(persist=False, bar_format="")
    pbar.attach(evaluator)

    # Inference never needs gradients. Without this every batch builds an autograd graph.
    original_run = evaluator.run

    def run_with_no_grad(data, *args, **kwargs):
        with torch.no_grad():
            return original_run(data, *args, **kwargs)

    evaluator.run = run_with_no_grad

    evaluator.hyrax_label = "evaluator"
    return evaluator


#! There will likely be a significant amount of code duplication between the
#! `create_trainer` and `create_validator` functions. We should find a way to
#! refactor this code to reduce duplication.
def create_validator(
    model: torch.nn.Module,
    config: dict,
    validation_data_loader: DataLoader,
    trainer: Engine,
) -> Engine:
    """This function creates a Pytorch Ignite engine object that will be used to
    validate the model.

    Parameters
    ----------
    model : torch.nn.Module
        The model to train
    config : dict
        Hyrax runtime configuration
    validation_data_loader : DataLoader
        The data loader for the validation data
    trainer : pytorch-ignite.Engine
        The engine object that will be used to train the model. We will use specific
        hooks in the trainer to determine when to run the validation engine.

    Returns
    -------
    pytorch-ignite.Engine
        Engine object that will be used to train the model.
    """

    device = idist.device()
    wrapped_model = _auto_model(model)

    wrapped = type(wrapped_model) is DistributedDataParallel

    if wrapped:
        # bind the validate_batch function to the DDP model
        wrapped_model.validate_batch = model.validate_batch.__get__(wrapped_model)

    validator = create_engine("validate_batch", device, wrapped_model, config)
    tensorboardx_logger = get_tensorboard_logger()

    # Average each metric over the whole validation set, weighted by batch sample count.
    _attach_epoch_metric_averaging(validator)

    @validator.on(Events.STARTED)
    def set_model_to_eval_mode():
        wrapped_model.eval()

    # Wrap iteration to disable gradients during validation
    original_run = validator.run

    def run_with_no_grad(data, *args, **kwargs):
        with torch.no_grad():
            return original_run(data, *args, **kwargs)

    validator.run = run_with_no_grad

    @validator.on(Events.COMPLETED)
    def set_model_to_train_mode():
        wrapped_model.train()

    @validator.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def log_training_loss():
        logger.debug(f"Validation run time: {validator.state.times['EPOCH_COMPLETED']:.2f}[s]")
        logger.debug(f"Validation metrics: {validator.state.output}")
        model.final_validation_metrics = validator.state.output

    @validator.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def run_validate_post_epoch_hooks(validator):
        hook = getattr(model, "validate_post_epoch", None)
        if not callable(hook):
            return
        if idist.get_world_size() > 1:
            raise NotImplementedError("validate_post_epoch is not supported for distributed training yet.")
        hook()

    @trainer.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def run_validation():
        with torch.no_grad():
            validator.run(validation_data_loader)

    def log_validation_loss(validator, trainer):
        step = trainer.state.get_event_attrib_value(Events.EPOCH_COMPLETED)
        for m in validator.state.output:
            tensorboardx_logger.add_scalar(f"training/validation/avg_{m}", validator.state.output[m], step)
            mlflow.log_metrics({f"validation/avg_{m}": validator.state.output[m]}, step=step)

    validator.add_event_handler(HyraxEvents.HYRAX_EPOCH_COMPLETED, log_validation_loss, trainer)

    @trainer.on(Events.EXCEPTION_RAISED)
    def handle_exception(trainer, exception):
        logger.warning(f"Exception occurred during training: {exception}")

        # calling trainer.terminate here will attempt to spin down the training
        # engine so that it is able to save its state properly.
        trainer.terminate()

    validator.hyrax_label = "validator"
    return validator


def create_tester(model: torch.nn.Module, config: dict) -> Engine:
    """This function creates a Pytorch Ignite engine object that will be used to
    test the model and compute metrics without updating model weights.

    Parameters
    ----------
    model : torch.nn.Module
        The model to test
    config : dict
        Hyrax runtime configuration

    Returns
    -------
    pytorch-ignite.Engine
        Engine object that will be used to test the model and compute metrics.
    """

    device = idist.device()
    wrapped_model = _auto_model(model)
    tensorboardx_logger = get_tensorboard_logger()

    tester = create_engine("test_batch", device, wrapped_model, config)

    # Average each metric over the whole test set, weighted by batch sample count.
    _attach_epoch_metric_averaging(tester)

    @tester.on(Events.STARTED)
    def set_model_to_eval_mode():
        wrapped_model.eval()

    @tester.on(Events.STARTED)
    def log_test_start(engine):
        logger.info(f"Starting model evaluation on test data (device: {device})")

    # Wrap iteration to disable gradients during testing
    original_run = tester.run

    def run_with_no_grad(data, *args, **kwargs):
        with torch.no_grad():
            return original_run(data, *args, **kwargs)

    tester.run = run_with_no_grad

    @tester.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def run_test_post_epoch_hooks(tester):
        hook = getattr(model, "test_post_epoch", None)
        if not callable(hook):
            return
        if idist.get_world_size() > 1:
            raise NotImplementedError("test_post_epoch is not supported for distributed use yet.")
        hook()

    @tester.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def log_test_metrics(tester):
        from colorama import Fore, Style

        # send metrics to pretty printing, tensorboard, and mlflow
        metrics = tester.state.output
        logger.info(f"{Style.BRIGHT}{Fore.GREEN}Test Results:{Style.RESET_ALL}")
        for m in metrics:
            logger.info(f"  {m}: {metrics[m]:.4f}")
            tensorboardx_logger.add_scalar(f"training/test/avg_{m}", metrics[m], 1)
            mlflow.log_metrics({f"test/avg_{m}": metrics[m]}, step=1)

        # debug log the run times
        logger.debug(f"Test run time: {tester.state.times['EPOCH_COMPLETED']:.2f}[s]")
        logger.debug(f"Test metrics: {tester.state.output}")

    tester.hyrax_label = "tester"
    return tester


def attach_best_checkpoint(
    engine: Engine,
    model: torch.nn.Module,
    trainer: Engine,
    results_directory: Path,
) -> None:
    """Attach a best-checkpoint handler to ``engine``, scored on ``engine.state.output["loss"]``.

    Call this function *after* both ``create_trainer`` and (optionally) ``create_validator``
    have been called so that handler registration order is correct.  When a validator is
    available, pass it as ``engine`` so that checkpointing is driven by validation loss.
    When no validator is available, pass the trainer as ``engine`` so that checkpointing
    falls back to training loss — preserving the previous behaviour.

    The saved checkpoint format is identical to the one produced by ``create_trainer``, so
    existing resume logic is fully backward-compatible.

    Parameters
    ----------
    engine : pytorch-ignite.Engine
        The engine whose ``output["loss"]`` is used as the checkpoint score.  Pass the
        validator when one exists; otherwise pass the trainer. If the engine has a
        ``hyrax_label`` attribute, it will be included in the checkpoint filename.
    model : torch.nn.Module
        The model being trained.  Must expose ``model.optimizer`` and optionally
        ``model.scheduler``.
    trainer : pytorch-ignite.Engine
        The training engine.  Used to derive the global step counter and to attach the
        end-of-training log handler.
    results_directory : Path
        Directory where checkpoint files are written.
    """
    wrapped_model = _auto_model(model)

    to_save = {
        "model": wrapped_model,
        "optimizer": model.optimizer,
        "trainer": trainer,
    }

    if model.scheduler:
        to_save["scheduler"] = model.scheduler

    def neg_loss_score(eng):
        return -eng.state.output["loss"]

    score_name = f"{engine.hyrax_label}_loss" if hasattr(engine, "hyrax_label") else "loss"

    best_checkpoint = Checkpoint(
        to_save,
        DiskSaver(results_directory, require_empty=False),
        n_saved=1,
        global_step_transform=global_step_from_engine(trainer, Events.EPOCH_COMPLETED),
        score_name=score_name,
        score_function=neg_loss_score,
        greater_or_equal=True,
    )

    engine.add_event_handler(HyraxEvents.HYRAX_EPOCH_COMPLETED, best_checkpoint)

    def log_best_checkpoint_location(_, chkpt):
        logger.debug(f"Best metric checkpoint saved as: {chkpt.last_checkpoint}")

    trainer.add_event_handler(Events.COMPLETED, log_best_checkpoint_location, best_checkpoint)


def create_trainer(model: torch.nn.Module, config: dict, results_directory: Path) -> Engine:
    """This function is originally copied from here:
    https://github.com/pytorch-ignite/examples/blob/main/tutorials/intermediate/cifar10-distributed.py#L164

    It was substantially trimmed down to make it easier to understand.

    Parameters
    ----------
    model : torch.nn.Module
        The model to train
    config : dict
        Hyrax runtime configuration
    results_directory : Path
        The directory where training results will be saved

    Returns
    -------
    pytorch-ignite.Engine
        Engine object that will be used to train the model.
    """

    # remove in future when adding support for multi-node configurations
    if idist.get_nnodes() > 1:
        raise RuntimeError("Multi-node configurations not supported")

    device = idist.device()
    model.train()
    wrapped_model = _auto_model(model)

    wrapped = type(wrapped_model) is DistributedDataParallel

    if wrapped:
        # bind the train_batch function to the DDP model
        wrapped_model.train_batch = model.train_batch.__get__(wrapped_model)

    trainer = create_engine("train_batch", device, wrapped_model, config)
    tensorboardx_logger = get_tensorboard_logger()

    to_save = {
        "model": wrapped_model,
        "optimizer": model.optimizer,
        "trainer": trainer,
    }

    if model.scheduler:
        to_save["scheduler"] = model.scheduler

    latest_checkpoint = Checkpoint(
        to_save,
        DiskSaver(results_directory, require_empty=False),
        n_saved=1,
        global_step_transform=global_step_from_engine(trainer, Events.EPOCH_COMPLETED),
        filename_pattern="{name}_epoch_{global_step}.{ext}",
    )

    if config["train"]["resume"]:
        # Load checkpoint with weights_only=False because pytorch-ignite checkpoints
        # contain optimizer and trainer state objects, not just model weights.
        # This is different from loading just model weights, which would use weights_only=True.
        prev_checkpoint = torch.load(config["train"]["resume"], map_location=device, weights_only=False)
        Checkpoint.load_objects(to_load=to_save, checkpoint=prev_checkpoint)

    @trainer.on(Events.STARTED)
    def log_training_start(trainer):
        logger.debug(f"Training model on device: {device}")

    @trainer.on(Events.EPOCH_STARTED)
    def log_epoch_start(trainer):
        logger.debug(f"Starting epoch {trainer.state.epoch}")

    # Average each metric over the whole training set, weighted by batch sample count.
    _attach_epoch_metric_averaging(trainer)

    @trainer.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def log_epoch_average_metrics(trainer):
        epoch_number = trainer.state.epoch
        for m, v in trainer.state.output.items():
            tensorboardx_logger.add_scalar(f"training/training/epoch/avg_{m}", v, global_step=epoch_number)
            mlflow.log_metrics({f"training/epoch/avg_{m}": v}, step=epoch_number)

    @trainer.on(Events.ITERATION_COMPLETED(every=10))
    def log_training_loss_tensorboard(trainer):
        step = trainer.state.get_event_attrib_value(Events.ITERATION_COMPLETED)
        for m in trainer.state.output:
            tensorboardx_logger.add_scalar(f"training/training/{m}", trainer.state.output[m], step)
            mlflow.log_metrics({f"training/{m}": trainer.state.output[m]}, step=step)

    @trainer.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def run_training_post_epoch_hooks(trainer):
        hook = getattr(model, "train_post_epoch", None)
        if not callable(hook):
            return
        if idist.get_world_size() > 1:
            raise NotImplementedError("train_post_epoch is not supported for distributed training yet.")
        hook()

    @trainer.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def log_training_loss(trainer):
        logger.debug(f"Epoch {trainer.state.epoch} run time: {trainer.state.times['EPOCH_COMPLETED']:.2f}[s]")
        logger.debug(f"Epoch {trainer.state.epoch} metrics: {trainer.state.output}")

    @trainer.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def log_epoch_metrics(trainer):
        if hasattr(model, "log_epoch_metrics"):
            epoch_number = trainer.state.epoch
            epoch_metrics = model.log_epoch_metrics()
            for m in epoch_metrics:
                tensorboardx_logger.add_scalar(
                    f"training/training/epoch/{m}", epoch_metrics[m], global_step=epoch_number
                )
                mlflow.log_metrics({f"training/epoch/{m}": epoch_metrics[m]}, step=epoch_number)

    @trainer.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def scheduler_step(trainer):
        if model.scheduler:
            if not hasattr(model, "_learning_rates_history"):
                model._learning_rates_history = []
            epoch_lr = model.scheduler.get_last_lr()
            epoch_number = trainer.state.epoch - 1
            model._learning_rates_history.append(epoch_lr)
            tensorboardx_logger.add_scalar("training/training/epoch/lr", epoch_lr, global_step=epoch_number)
            model.scheduler.step()

    trainer.add_event_handler(HyraxEvents.HYRAX_EPOCH_COMPLETED, latest_checkpoint)

    @trainer.on(Events.COMPLETED)
    def log_total_time(trainer):
        logger.info(f"Total training time: {trainer.state.times['COMPLETED']:.2f}[s]")

    def log_last_checkpoint_location(_, latest_checkpoint):
        logger.debug(f"Latest checkpoint saved as: {latest_checkpoint.last_checkpoint}")

    trainer.add_event_handler(Events.COMPLETED, log_last_checkpoint_location, latest_checkpoint)

    @trainer.on(Events.COMPLETED)
    def attach_final_metrics_to_model(trainer):
        # Attach the final training metrics to the model object for easy access
        model.final_training_metrics = trainer.state.output

    pbar = ProgressBar(persist=False, bar_format="")
    pbar.attach(trainer)

    trainer.hyrax_label = "trainer"
    return trainer


def results_to_numpy(
    batch_results: torch.Tensor | dict[str, torch.Tensor],
) -> np.ndarray | dict[str, np.ndarray]:
    """Detach model results from the computation graph and convert them to numpy on the CPU.

    Parameters
    ----------
    batch_results : torch.Tensor | dict[str, torch.Tensor]
        The output of a model method such as ``infer_batch``: a single tensor, or a dict
        of tensors.

    Returns
    -------
    np.ndarray | dict[str, np.ndarray]
        A numpy array for a single tensor, or a dict with the same keys whose values are
        numpy arrays.

    Raises
    ------
    RuntimeError
        If ``batch_results`` is neither a tensor nor a dict.
    """
    if isinstance(batch_results, dict):
        return {k: v.detach().to("cpu").numpy() for k, v in batch_results.items()}
    if isinstance(batch_results, torch.Tensor):
        return batch_results.detach().to("cpu").numpy()

    btype = type(batch_results)
    msg = f"Expected batch_results to be a torch.Tensor or dict of torch.Tensors, but got {btype}"
    logger.error(msg)
    raise RuntimeError(msg)


def create_save_batch_callback(results_dir):
    """Create a callback function for saving batch results during inference or testing.

    This factory function creates a closure that captures the output directory,
    then returns a callback that can be used by pytorch_ignite engines to save
    model outputs batch by batch.

    Parameters
    ----------
    results_dir : Path
        Directory where results should be saved

    Returns
    -------
    callable
        A callback function with signature (batch, batch_results) that saves results
    """
    from hyrax.datasets.result_factories import create_results_writer

    data_writer = create_results_writer(results_dir)

    def _save_batch(batch: Union[dict, HyraxBatchContainer], batch_results):
        """Receive and write batch results to results_dir immediately."""
        nonlocal data_writer

        # Ensure the batch results are on CPU and detached from the computation graph
        batch_results = results_to_numpy(batch_results)

        # Verify that batch contains object_id
        if isinstance(batch, dict):
            if "object_id" not in batch:
                msg = "The data batch is missing the key: 'object_id'. "
                msg += "Cannot save the model output."
                logger.error(msg)
                raise RuntimeError(msg)

            batch_object_ids = batch["object_id"]
        elif isinstance(batch, HyraxBatchContainer):
            batch_object_ids = batch._hyrax_ids

        # Ensure that everything to be written is in numpy format, and write it out
        data_writer.write_batch(np.array(batch_object_ids), batch_results)

    # Attach the data_writer to the callback so it can be accessed later
    _save_batch.data_writer = data_writer  # type: ignore[attr-defined]

    return _save_batch


class HyraxEvents(EventEnum):
    """
    Workaround event for a pytorch ignite bug. See fixup_engine for details
    """

    HYRAX_EPOCH_COMPLETED = "HyraxEpochCompleted"


def fixup_engine(engine: Engine):
    """
    Workaround for this pytorch ignite bug (https://github.com/pytorch/ignite/issues/3372) where
    engine.state.output is not available at EPOCH_COMPLETED or later times (COMPLETED, etc)

    We create a new event HYRAX_EPOCH_COMPLETED which triggers at ITERATION_COMPLETED, but only on the final
    iteration. This is just before the erronious state reset.

    This hack relies on pytorch ignite internal state, but can be removed as soon as our fix is mainlined
    (https://github.com/pytorch/ignite/pull/3373) in version 0.6.0 estimated August 2025
    """
    from more_itertools import peekable

    engine.register_events(*HyraxEvents)

    @engine.on(Events.ITERATION_COMPLETED)
    def maintain_event_handler(engine):
        # Ensure we have a peekable iterator in the engine.
        if not hasattr(engine._dataloader_iter, "peek"):
            # Replace with a pass-through peekable iterator
            engine._dataloader_iter = peekable(engine._dataloader_iter)

        # On the last iteration the peekable iterator evaluates as true
        if not engine._dataloader_iter:
            engine.fire_event(HyraxEvents.HYRAX_EPOCH_COMPLETED)


def _batch_sample_count(batch) -> int:
    """Return the number of samples in a collated batch, used to weight per-batch mean metrics.

    Collated Hyrax batches carry an ``object_id`` list with one entry per sample. Batches of
    any other shape fall back to a count of 1, i.e. equal weighting per batch.
    """
    if isinstance(batch, dict) and "object_id" in batch:
        return len(batch["object_id"])
    return 1


def _attach_epoch_metric_averaging(engine: Engine) -> None:
    """Replace ``engine.state.output`` with sample-weighted epoch averages at HYRAX_EPOCH_COMPLETED.

    Every metric returned by ``train_batch``/``validate_batch``/``test_batch`` is treated as a
    per-sample mean over its batch, so each batch's value is weighted by its sample count and the
    total is divided by the number of samples seen in the epoch. Models may return tensors; they
    are accumulated on device and converted to float once per epoch to avoid a sync every batch.

    This also calls :func:`fixup_engine`, so the averaging handler is registered as the first
    HYRAX_EPOCH_COMPLETED handler and runs before checkpointing and logging read the output.
    Call it before attaching any other HYRAX_EPOCH_COMPLETED handlers.

    Parameters
    ----------
    engine : pytorch-ignite.Engine
        The engine whose per-batch metric dicts should be averaged over each epoch.
    """
    metric_sums: dict = {}
    sample_count = 0

    @engine.on(Events.EPOCH_STARTED)
    def reset_metric_sums():
        nonlocal sample_count
        metric_sums.clear()
        sample_count = 0

    @engine.on(Events.ITERATION_COMPLETED)
    def accumulate_metrics(engine):
        nonlocal sample_count
        n = _batch_sample_count(engine.state.batch)
        for name, value in engine.state.output.items():
            value = value.detach() if isinstance(value, torch.Tensor) else value
            metric_sums[name] = metric_sums.get(name, 0) + value * n
        sample_count += n

    fixup_engine(engine)

    @engine.on(HyraxEvents.HYRAX_EPOCH_COMPLETED)
    def average_metrics(engine):
        engine.state.output = {name: float(total / sample_count) for name, total in metric_sums.items()}


class EarlyStopping(Exception):  # noqa: N818
    """Raised when validation metrics stop improving to prevent overfitting."""

    def __init__(self, message: str = "Early stopping triggered."):
        super().__init__(message)

    def __str__(self):
        return f"EarlyStopping: {self.args[0]}"


def shutdown_workers(data_loaders):
    """Shut down the worker processes of a DataLoader.

    This is useful for cleaning up resources when using persistent workers, especially in
    distributed training scenarios where each process may have its own DataLoader.

    Parameters
    ----------
    data_loaders : list of DataLoader
        The DataLoader whose workers should be shut down.
    """
    for data_loader in data_loaders:
        iterator = getattr(data_loader, "_iterator", None)
        if iterator is not None:
            iterator._shutdown_workers()
            data_loader._iterator = None


# Multi-process DataLoader iterators created by dist_data_loader that are alive in this process.
# Forked workers inherit a copy of this set, which tells _hyrax_worker_init exactly which
# iterators to disarm without scanning every object the worker inherited.
_live_worker_iterators: weakref.WeakSet = weakref.WeakSet()


def _track_worker_iterators(data_loader: DataLoader) -> DataLoader:
    """Record every iterator ``data_loader`` creates in ``_live_worker_iterators``.

    ``DataLoader.__iter__`` creates iterators through ``self._get_iterator()`` for both
    persistent and non-persistent workers, so wrapping it on the instance sees all of them.
    """
    create_iterator = data_loader._get_iterator

    def get_iterator():
        iterator = create_iterator()
        _live_worker_iterators.add(iterator)
        return iterator

    data_loader._get_iterator = get_iterator
    return data_loader


def _hyrax_worker_init(worker_id):
    """Disarm the DataLoader iterators this worker inherited from its parent by fork.

    If an inherited copy were shut down in this process (e.g. when garbage collected),
    torch would signal the *parent's* workers to exit. Marking the copies as already
    shut down makes their ``__del__`` a no-op.
    """
    for iterator in list(_live_worker_iterators):
        iterator._shutdown = True


def _worker_context(start_method: str):
    """Return the multiprocessing context that DataLoader workers start with.

    For ``forkserver``, the heavy third-party modules in ``_FORKSERVER_PRELOAD`` are imported
    once by the server process instead of by every worker. The preload only takes effect if
    it is set before the server first starts.
    """
    context = mp.get_context(start_method)
    if start_method == "forkserver":
        context.set_forkserver_preload(_FORKSERVER_PRELOAD)
    return context


class _HyraxWorkerInit:
    """The ``worker_init_fn`` of every multi-process DataLoader Hyrax creates.

    Runs in each worker before it loads any data. A worker started with ``forkserver`` or
    ``spawn`` is a fresh process, so this gives it what a forked worker would have inherited:
    the Hyrax run context (model code such as ``prepare_inputs`` may read it through
    ``get_context()``), and Hyrax's log handlers. Run-context entries that cannot be pickled
    are left out, with a warning.

    In every worker it then calls :func:`_hyrax_worker_init`, which only has work to do in a
    forked one.
    """

    def __init__(self, config: dict, start_method: str):
        self.config = config
        self.pickled_context = None
        if start_method != "fork":
            self.pickled_context = cloudpickle.dumps(_picklable_entries(get_context()))

    def __call__(self, worker_id: int) -> None:
        if self.pickled_context is not None:
            from hyrax.hyrax import configure_log_handlers

            update_context(**pickle.loads(self.pickled_context))  # noqa: S301 - from __init__
            configure_log_handlers(self.config)
        _hyrax_worker_init(worker_id)


def _picklable_entries(context: dict) -> dict:
    """Return the entries of the run context that can be sent to a worker process."""
    picklable = {}
    for key, value in context.items():
        try:
            cloudpickle.dumps(value)
        except Exception as err:
            logger.warning(
                f"Run context entry {key!r} cannot be pickled, so DataLoader workers will not see it: {err}"
            )
            continue
        picklable[key] = value
    return picklable
