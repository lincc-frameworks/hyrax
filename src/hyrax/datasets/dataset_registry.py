# ruff: noqa: D102, B027
import logging
import pickle
import threading
from collections.abc import Callable
from types import MethodType
from typing import Any

import cloudpickle
import numpy as np
import numpy.typing as npt

from hyrax.plugin_utils import get_or_load_class, update_registry

logger = logging.getLogger(__name__)
DATASET_REGISTRY: dict[str, type["HyraxDataset"]] = {}

# The key under which HyraxDataset.__getstate__ stores the methods bound to an instance.
_BOUND_METHODS_KEY = "_hyrax_bound_methods"

# Set while _load_by_value() runs; see HyraxDataset.__init_subclass__.
_loading_by_value = threading.local()


def _load_by_value(payload: bytes):
    """Unpickle a payload that cloudpickle may have written with classes by value.

    cloudpickle rebuilds such a class as an empty skeleton and fills in its attributes
    afterwards, so ``__init_subclass__`` sees a dataset class with no ``__len__`` yet.
    ``__init_subclass__`` neither checks nor registers a class while this runs.
    """
    _loading_by_value.depth = getattr(_loading_by_value, "depth", 0) + 1
    try:
        return pickle.loads(payload)  # noqa: S301 - written by HyraxDataset when pickling
    finally:
        _loading_by_value.depth -= 1


def _rebuild_dataset(pickled_class: bytes) -> "HyraxDataset":
    """Create an empty instance of a pickled dataset class. See HyraxDataset.__reduce_ex__."""
    cls = _load_by_value(pickled_class)
    return cls.__new__(cls)


class HyraxDataset:
    """
    How to make a hyrax dataset:

    .. code-block:: python

        from hyrax.datasets import HyraxDataset

        class MyDataset(HyraxDataset):
            def __init__(self, config: dict):
                super().__init__(config)

            def __len__(self):
                # Your len function goes here
                pass

    Optional interfaces:

    ``metadata`` -> Subclasses may pass an astropy table of metadata to ``__init__`` in the
    superclass. This table of metadata will be available through the ``metadata_fields`` and
    ``metadata`` functions.  If desired, a subclass may override these functions directly
    rather than using the astropy Table interface.

    Further documentation is in the :doc:`/pre_executed/external_dataset_class` example notebook.

    Pickling: datasets are pickled whenever DataLoader workers start with ``forkserver`` or
    ``spawn`` (see ``[data_loader] multiprocessing_context``). Methods created at run time, such
    as ``get_<column>`` getters built from a table's columns, must be attached with
    :meth:`_attach_method` so they survive. A dataset holding something that cannot be
    pickled - a lock, an open connection - should extend ``__getstate__`` to drop it and
    ``__setstate__`` to recreate it, calling ``super()`` in both.

    """

    def __init__(self, config: dict, metadata_table=None, object_id_column_name=None):
        """
        .. py:method:: __init__

        Overall initialization for all Datasets which saves the config

        Subclasses of HyraxDataset ought call this at the end of their __init__ like:

        .. code-block:: python

            from hyrax.datasets import HyraxDataset

            class MyDataset(HyraxDataset):
                def __init__(config):
                    <your code>
                    super().__init__(config)

        If per tensor metadata is available, it is recommended that dataset authors create an
        astropy Table of that data, in the same order as their data and pass that `metadata_table`
        as shown below:

        .. code-block:: python

            from hyrax.datasets import HyraxDataset
            from astropy.table import Table

            class MyDataset(HyraxDataset):
                def __init__(config):
                    <your code>
                    metadata_table = Table(<Your catalog data goes here>)
                    super().__init__(config, metadata_table)

        Parameters
        ----------
        config : dict, Optional
            The runtime configuration for hyrax
        metadata_table : Optional[Table], optional
            An Astropy Table with
            1. the metadata columns desired for visualization AND
            2. in the order your data will be enumerated.
        object_id_column_name : Optional[str], optional
            The name of the column containing object IDs. If None, uses the default
            from config or creates one from the ids() method.
        """

        self._config = config
        self._metadata_table = metadata_table

        # Pull up all metadata fields as HyraxQL getters.
        if self._metadata_table is not None:

            def _make_getter(column):
                def getter(self, idx, _col=column):
                    return self._metadata_table[_col][idx]

                return getter

            for col in self._metadata_table.colnames:
                self._attach_method(f"get_{col}", _make_getter(col))

    def _attach_method(self, name: str, func: Callable) -> None:
        """Bind ``func`` to this instance as ``name``, unless the class already has ``name``.

        Use this for methods created at run time, such as ``get_<column>`` getters built
        from the columns of a table. ``func`` takes ``self`` as its first argument, like any
        method.

        ``func`` is renamed to ``name`` because pickle finds a bound method again by its
        ``__name__``: a DataProvider caching ``dataset.get_ra`` can only be unpickled if
        ``get_ra.__name__ == "get_ra"``.

        Parameters
        ----------
        name : str
            The attribute name, e.g. ``"get_ra"``.
        func : Callable
            The function to bind.
        """
        if hasattr(self, name):
            return
        func.__name__ = name
        self.__dict__[name] = MethodType(func, self)

    def __getstate__(self) -> dict:
        """Return the instance state, with methods bound to this instance pickled by value.

        Methods attached at run time are usually closures, which plain pickle cannot handle,
        so they are serialized together with cloudpickle and rebound by ``__setstate__``.
        Subclasses holding unpicklable resources extend this to drop them.
        """
        state = self.__dict__.copy()
        methods = {
            name: value.__func__
            for name, value in state.items()
            if isinstance(value, MethodType) and value.__self__ is self
        }
        for name in methods:
            del state[name]
        if methods:
            state[_BOUND_METHODS_KEY] = cloudpickle.dumps(methods)
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore the state written by ``__getstate__`` and rebind its methods to this instance."""
        state = dict(state)
        pickled_methods = state.pop(_BOUND_METHODS_KEY, None)
        self.__dict__.update(state)
        if pickled_methods is not None:
            methods = _load_by_value(pickled_methods)
            for name, func in methods.items():
                self.__dict__[name] = MethodType(func, self)

    def __reduce_ex__(self, protocol):
        """Pickle the class with cloudpickle, so a fresh process can rebuild it.

        An importable class is still pickled by reference. A class defined in a notebook cell
        or inside a function cannot be imported by a ``forkserver`` or ``spawn`` worker, so
        cloudpickle sends it by value instead.
        """
        if type(self).__reduce__ is not object.__reduce__:
            # Leave a subclass's own __reduce__ in charge.
            return self.__reduce__()
        return (_rebuild_dataset, (cloudpickle.dumps(type(self)),), self.__getstate__())

    @property
    def config(self):
        return self._config

    def __init_subclass__(cls):
        from abc import ABC

        if ABC in cls.__bases__:
            return

        # A class being rebuilt from a pickle was checked and registered where it was defined.
        # Here it is only the empty skeleton cloudpickle starts from: it has no __len__ yet, and
        # in the process that defined it, registering it would replace the real class.
        if getattr(_loading_by_value, "depth", 0):
            return

        # We only require a user to implement a __len__ method.
        if not hasattr(cls, "__len__"):
            msg = f"Hyrax data set {cls.__name__} is missing required length function. "
            msg += "__len__ must be defined."
            raise RuntimeError(msg)

        # Ensure the class is in the registry so the config system can find it
        update_registry(DATASET_REGISTRY, cls.__name__, cls)

    def metadata_fields(self) -> list[str]:
        """Returns a list of metadata fields supported by this object

        Returns
        -------
        list[str]
            The column names of the metadata table passed. Empty string if no metadata was provided at
            during construction of the HyraxDataset (or derived class).
        """
        return [] if self._metadata_table is None else list(self._metadata_table.colnames)

    def augment_cache_key(self, idx: int, rng_seed: np.int64) -> np.int64 | None:
        """Return a cache key for augmented data, or None to skip caching.

        Base (non-augmented) data is always cached by index. This method is
        only called when augmentation is active, to decide whether the
        augmented result should also be cached. The default returns ``None``
        (augmented data is regenerated each access), which is the standard
        expectation in ML training.

        Override this when augmented results are deterministic and expensive
        to recompute.

        Parameters
        ----------
        idx : int
            The dataset-local index.
        rng_seed : np.int64
            The rng_seed passed to ``augment_<field>`` methods.

        Returns
        -------
        np.int64 | None
            Cache key, or ``None`` to skip caching augmented data.
        """
        return None

    def on_epoch_start(self, verb: str):
        """Called at the beginning of each epoch (or once for single-pass verbs).

        Override in subclasses to respond to epoch-level lifecycle events.

        Parameters
        ----------
        verb : str
            Name of the verb that is running, e.g. ``"train"``, ``"infer"``,
            ``"test"``, or ``"engine"``.
        """
        pass

    def metadata(self, idxs: npt.ArrayLike, fields: list[str]) -> npt.ArrayLike:
        """Returns a table representing the metadata given an array of indexes and a list of fields.

        Parameters
        ----------
        idxs : npt.ArrayLike
            The indexes of the relevant tensor objects
        fields : list[str]
            The names of the fields you would like returned. All values must be among those returned by
            metadata_fields()

        Returns
        -------
        npt.ArrayLike
            A numpy record array of your metadata, with only the columns specified.
            Roughly equivalent to: `metadata_table[idxs][fields].as_array()` where metadata_table is the
            astropy table that the HyraxDataset (or derived class) was constructed with.

        Raises
        ------
        RuntimeError
            When none of the provided fields are
        """
        metadata_fields = self.metadata_fields()
        for field in fields:
            if field not in metadata_fields:
                msg = f"Field {field} is not available for {self.__class__.__name__}."
                logger.error(msg)

        columns = [field for field in fields if field in metadata_fields]

        if len(columns) == 0:
            msg = (
                f"None of the metadata fields passed [{fields}] are available for {self.__class__.__name__}."
            )
            raise RuntimeError(msg)

        result = self._metadata_table[idxs][columns].as_array()

        # Convert masked arrays to regular arrays with NaN for masked values
        import numpy as np
        import numpy.ma as ma

        if ma.isMaskedArray(result):
            result = ma.filled(result, np.nan)

        return result


def fetch_dataset_class(class_name: str) -> type[HyraxDataset]:
    """Fetch the dataset class from the registry.

    Parameters
    ----------
    class_name : str
        The name of the dataset class to fetch. Either the class name of a built
      in dataset, or the fully qualified name of a user-defined dataset.
      e.g. "my_module.my_submodule.MyDatasetClass" or "HyraxRandomDataset".

    Returns
    -------
    type[HyraxDataset]
        The dataset class.

    Raises
    ------
    ValueError
        If a built in dataset was requested, but not found in the registry.
    ValueError
        If no dataset was specified in the runtime configuration.
    """

    if not class_name:
        raise RuntimeError("dataset_class must be specified in 'data_request'.")

    dataset_cls = get_or_load_class(class_name, DATASET_REGISTRY)

    return dataset_cls


class HyraxImageDataset:
    """
    This is a mixin for Image datasets primarily concerned with providing utility functions to
    allow derived classes to set and apply transformations based on configs.

    The various set_*_transform functions stack individual transformations on a single stack

    The stack can be applied with apply_transform.
    """

    def set_function_transform(self):
        from torchvision.transforms.v2 import Lambda

        function_name = self.config["data_set"]["transform"]
        if function_name:
            transform_func = self._get_np_function(function_name)
            self._update_transform(Lambda(lambd=transform_func))

    def set_crop_transform(self, cutout_shape=None):
        from torchvision.transforms.v2 import CenterCrop

        if cutout_shape is None:
            cutout_shape = self.config["data_set"]["crop_to"] if self.config["data_set"]["crop_to"] else None

        if (not isinstance(cutout_shape, list) and not isinstance(cutout_shape, tuple)) or len(
            cutout_shape
        ) != 2:
            msg = "Must provide a cutout shape in config['data_set']['crop_to']."
            msg += " Shape should be a list of integer pixel sizes e.g. [100,100]"
            raise RuntimeError(msg)

        self._update_transform(CenterCrop(size=cutout_shape))

    def apply_transform(self, data_torch):
        if self.__dict__.get("transform", False) is False:
            self.transform = None

        data_transformed = self.transform(data_torch) if self.transform is not None else data_torch

        return data_transformed.numpy()

    def _update_transform(self, new_transform):
        from torchvision.transforms.v2 import Compose

        if self.__dict__.get("transform", False) is False:
            self.transform = None

        self.transform = new_transform if self.transform is None else Compose([new_transform, self.transform])

    def _get_np_function(self, transform_str: str) -> Callable[..., Any]:
        """
        _get_np_function. Returns the numpy mathematical function that the
        supplied string maps to; or raises an error if the supplied string
        cannot be mapped to a function.

        Parameters
        ----------
        transform_str: str
            The string to me mapped to a numpy function
        """
        import numpy as np

        try:
            func: Callable[..., Any] = getattr(np, transform_str)
            if callable(func):
                return func
        except AttributeError as err:
            msg = f"{transform_str} is not a valid numpy function.\n"
            msg += "The string passed to the transform variable needs to be a numpy function"
            raise RuntimeError(msg) from err
