"""Tests that Hyrax datasets survive pickling, and work in DataLoader workers started with forkserver.

A ``forkserver`` or ``spawn`` worker receives its dataset pickled and starts as a fresh process.
So every dataset has to round-trip through plain ``pickle`` (the round-trip tests below), and a
worker has to be given what a forked process would have inherited: dataset classes defined
outside a module, the run context, and Hyrax's log handlers (the forkserver tests at the end).
"""

import logging
import os
import pickle
import threading
from types import MethodType

import lancedb
import lsdb
import nested_pandas as npd
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from astropy.table import Table
from mocks import lsst_config, mock_lsst_environment, sample_catalog, sample_catalog_saved  # noqa: F401

import hyrax
from hyrax.context import get_context, run_context
from hyrax.datasets.data_provider import DataProvider
from hyrax.datasets.dataset_registry import DATASET_REGISTRY, HyraxDataset
from hyrax.datasets.hats_dataset import HyraxHATSDataset
from hyrax.datasets.hyrax_csv_dataset import HyraxCSVDataset
from hyrax.datasets.kafka_stream_dataset import KafkaStreamDataset
from hyrax.datasets.lancedb_dataset import LanceDBDataset
from hyrax.datasets.lsdb_stream_dataset import LSDBStreamDataset
from hyrax.datasets.nested_pandas_dataset import NestedPandasDataset
from hyrax.datasets.result_dataset import ResultDataset, ResultDatasetWriter
from hyrax.datasets.streaming_data_provider import StreamingDataProvider
from hyrax.plugin_utils import load_prepare_inputs
from hyrax.pytorch_ignite import HyraxBatchContainer, _HyraxWorkerInit, dist_data_loader

CSV_PATH = os.path.join(os.path.dirname(__file__), "test_data", "csv_test", "sample_data.csv")


class _MetadataDataset(HyraxDataset):
    """An importable dataset whose getters all come from its metadata table."""

    def __init__(self, config, data_location=None):
        super().__init__(config, Table({"object_id": ["a", "b", "c"], "mag": [19.0, 20.0, 21.0]}))

    def __len__(self):
        return 3


def _round_trip(dataset):
    return pickle.loads(pickle.dumps(dataset))


def _assert_survives_pickle(dataset, sample):
    """Round-trip ``dataset`` through plain pickle and check that the copy behaves the same.

    ``sample`` is what the getters take: an index for a map-style dataset, a row dict for a
    stream. Returns the copy.
    """
    copy = _round_trip(dataset)

    assert type(copy) is type(dataset)
    assert dir(copy) == dir(dataset)

    # Every method attached at run time is bound to the copy, under its own name.
    attached = [name for name, value in vars(dataset).items() if isinstance(value, MethodType)]
    for name in attached:
        method = getattr(copy, name)
        assert method.__self__ is copy
        assert method.__name__ == name

    getters = [name for name in dir(dataset) if name.startswith("get_")]
    assert getters
    for name in getters:
        np.testing.assert_equal(getattr(copy, name)(sample), getattr(dataset, name)(sample))
    return copy


#
# HyraxDataset base class
#


def test_metadata_getters_survive_pickle():
    """The base class's metadata getters are attached at run time, and survive pickling."""
    dataset = _MetadataDataset({})
    copy = _assert_survives_pickle(dataset, 1)
    assert copy.get_mag(1) == 20.0


def test_class_defined_in_a_function_survives_pickle():
    """A class that cannot be imported, such as one defined in a notebook cell, is pickled by value."""

    class LocalDataset(HyraxDataset):
        def __init__(self, config, data_location=None):
            self.offset = 100
            super().__init__(config)
            self._attach_method("get_shifted", lambda self, idx: idx + self.offset)

        def __len__(self):
            return 4

        def get_double(self, idx):
            return idx * 2

    copy = _assert_survives_pickle(LocalDataset({}), 3)
    assert copy.get_shifted(3) == 103
    assert copy.get_double(3) == 6

    # Unpickling rebuilds the class from an empty skeleton; that must not replace the
    # registered class, which the config system looks datasets up in.
    assert DATASET_REGISTRY["LocalDataset"] is LocalDataset


def test_attach_method_does_not_replace_a_class_method():
    """A getter defined on the class wins over one attached at run time, as before."""

    class OverridingDataset(HyraxDataset):
        def __len__(self):
            return 1

        def get_value(self, idx):
            return "class"

    dataset = OverridingDataset({})
    dataset._attach_method("get_value", lambda self, idx: "attached")
    assert dataset.get_value(0) == "class"
    assert "get_value" not in vars(dataset)


def test_provider_cached_getters_survive_pickle():
    """A DataProvider caches bound getters, which pickle finds again by name.

    This is the path a forkserver DataLoader takes; it only works because _attach_method
    names each getter after its attribute.
    """
    config = hyrax.Hyrax().config
    config["data_request"] = {
        "train": {"data": {"dataset_class": "_MetadataDataset", "primary_id_field": "object_id"}}
    }
    provider = DataProvider(config, config["data_request"]["train"])
    assert pickle.loads(pickle.dumps(provider.dataset_getters))["data"]["mag"](2) == 21.0


#
# Datasets that create their getters from the data
#


def test_csv_dataset_survives_pickle():
    """HyraxCSVDataset."""
    _assert_survives_pickle(HyraxCSVDataset({}, CSV_PATH), 1)


def test_nested_pandas_dataset_survives_pickle(tmp_path):
    """NestedPandasDataset, including getters whose names contain a dot."""
    path = tmp_path / "lightcurves.parquet"
    base = npd.NestedFrame({"object_id": ["o1", "o2"]})
    nested = [pd.DataFrame({"time": [1.0, 2.0]}), pd.DataFrame({"time": [3.0]})]
    base.join_nested(nested, name="lightcurve").to_parquet(path)

    dataset = NestedPandasDataset({"data_set": {"NestedPandasDataset": {"read_kwargs": {}}}}, path)
    copy = _assert_survives_pickle(dataset, 0)
    assert getattr(copy, "get_lightcurve.time")(0).tolist() == [1.0, 2.0]


def test_hats_dataset_survives_pickle(tmp_path):
    """HyraxHATSDataset."""
    frame = pd.DataFrame({"object_id": [1, 2], "coord_ra": [150.1, 150.2], "coord_dec": [2.1, 2.2]})
    path = tmp_path / "hats"
    lsdb.from_dataframe(frame, ra_column="coord_ra", dec_column="coord_dec").write_catalog(path)

    _assert_survives_pickle(HyraxHATSDataset(hyrax.Hyrax().config, str(path)), 1)


def test_lancedb_dataset_reconnects_after_pickle(tmp_path):
    """LanceDBDataset drops its connection when pickled and reopens it."""
    path = tmp_path / "db"
    lancedb.connect(str(path)).create_table("t", pa.table({"object_id": ["a", "b"], "flux": [1.5, 2.5]}))
    config = {
        "data_set": {"LanceDBDataset": {"table_name": False, "connect_kwargs": {}, "open_table_kwargs": {}}}
    }
    dataset = LanceDBDataset(config, path)

    copy = _assert_survives_pickle(dataset, 1)
    assert copy.table is not dataset.table
    assert len(copy) == 2


def test_result_dataset_reconnects_after_pickle(tmp_path):
    """ResultDataset drops its connection when pickled and reopens it."""
    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(np.array(["a", "b"]), [np.array([1.0, 2.0], dtype=np.float32)] * 2)
    writer.commit()
    dataset = ResultDataset(hyrax.Hyrax().config, tmp_path)

    copy = _assert_survives_pickle(dataset, 1)
    assert copy.table is not dataset.table
    np.testing.assert_array_equal(copy[1]["data"], [1.0, 2.0])


#
# Datasets with live resources
#


@pytest.fixture
def _clean_lsdb_registry():
    yield
    LSDBStreamDataset.clear_catalogs()


def _lsdb_catalog(nested: bool):
    """A 12-row catalog over 5 partitions, optionally with a ragged nested column."""
    n = 12
    base = npd.NestedFrame(
        {
            "object_id": [f"id{i:02d}" for i in range(n)],
            "coord_ra": np.linspace(0.0, 350.0, n),
            "coord_dec": np.linspace(-80.0, 80.0, n),
        }
    )
    if nested:
        rows = [pd.DataFrame({"flux": np.arange(i % 3 + 1, dtype=float)}) for i in range(n)]
        base = base.join_nested(rows, name="lightcurve")
    return lsdb.from_dataframe(base, ra_column="coord_ra", dec_column="coord_dec")


def _lsdb_config(location):
    config = hyrax.Hyrax().config
    config["data_loader"]["batch_size"] = 5
    settings = config["data_set"]["LSDBStreamDataset"]
    settings.update(stream_type="catalog", shuffle=False, partitions_per_chunk=1, use_dask_client=False)
    config["data_request"] = {
        "train_stream": {
            "data": {
                "dataset_class": "LSDBStreamDataset",
                "data_location": location,
                "primary_id_field": "object_id",
            }
        }
    }
    return config


def _ids(batches):
    return [row["object_id"] for batch in batches for row in batch]


@pytest.mark.usefixtures("_clean_lsdb_registry")
@pytest.mark.parametrize("kind", ["plain", "nested", "query"])
def test_lsdb_stream_dataset_survives_pickle(kind):
    """The catalog travels with the pickle, including a lambda left by .query()."""
    catalog = _lsdb_catalog(nested=kind == "nested")
    if kind == "query":
        catalog = catalog.query("coord_ra > 60")
    location = LSDBStreamDataset.register_catalog("tiny", catalog)
    dataset = LSDBStreamDataset(_lsdb_config(location), data_location=location)
    sample = catalog.compute().iloc[:1].to_dict(orient="records")[0]

    copy = _assert_survives_pickle(dataset, sample)

    # The copy does not need the catalog registered in the process that unpickles it.
    LSDBStreamDataset.clear_catalogs()
    assert len(_ids(_round_trip(dataset))) == len(catalog.compute())
    if kind == "nested":
        collated = copy.collate_lightcurve_flux([{"lightcurve_flux": [1.0]}, {"lightcurve_flux": [1.0, 2.0]}])
        assert collated["lightcurve_flux_mask"].tolist() == [[True, False], [True, True]]


@pytest.mark.usefixtures("_clean_lsdb_registry")
def test_lsdb_copy_restarts_while_original_resumes():
    """A stream pickled mid-pass: the copy starts over, the original carries on, neither repeats rows."""
    location = LSDBStreamDataset.register_catalog("tiny", _lsdb_catalog(nested=False))
    full_pass = _ids(LSDBStreamDataset(_lsdb_config(location), data_location=location))

    dataset = LSDBStreamDataset(_lsdb_config(location), data_location=location)
    stream = iter(dataset)
    next(stream)
    stream.close()

    copy = _round_trip(dataset)
    assert copy._stop is not dataset._stop
    assert _ids(copy) == full_pass
    assert _ids(dataset) == full_pass[5:]


@pytest.mark.usefixtures("_clean_lsdb_registry")
def test_streaming_provider_survives_pickle():
    """StreamingDataProvider's cached getters are rebound to the unpickled stream."""
    location = LSDBStreamDataset.register_catalog("tiny", _lsdb_catalog(nested=False))
    config = _lsdb_config(location)
    provider = StreamingDataProvider(config, config["data_request"]["train_stream"])

    copy = _round_trip(provider)
    assert copy.dataset_getters["data"]["coord_ra"].__self__ is copy._stream
    assert len(_ids(copy)) == 12


def test_kafka_stream_dataset_survives_pickle():
    """KafkaStreamDataset drops its stop flag and consumer, and keeps its configuration."""
    config = hyrax.Hyrax().config
    config["data_set"]["KafkaStreamDataset"]["topics"] = ["alerts"]
    dataset = KafkaStreamDataset(config)
    dataset.stop()

    copy = _round_trip(dataset)
    assert copy.topics == ["alerts"]
    assert copy.consumer_config == dataset.consumer_config
    assert copy._consumer is None
    assert not copy._stop.is_set()


def test_lsst_dataset_survives_pickle(mock_lsst_environment, lsst_config, tmp_path):  # noqa: F811
    """LSSTDataset keeps its configured bands, and recreates its butler lock."""
    with mock_lsst_environment():
        from hyrax.datasets.lsst_dataset import LSSTDataset

        dataset = LSSTDataset(lsst_config, data_location=str(tmp_path))
        copy = _round_trip(dataset)

    assert copy.BANDS == ["g", "r", "i"]
    # The filters are set on the instance, so they do not leak into later datasets.
    assert LSSTDataset.BANDS == ["u", "g", "r", "i", "z", "y"]
    assert copy._threaded_butler == {}
    assert copy._threaded_butler_update_lock is not dataset._threaded_butler_update_lock


def test_downloaded_lsst_dataset_survives_pickle(mock_lsst_environment, lsst_config, tmp_path):  # noqa: F811
    """DownloadedLSSTDataset recreates its two locks."""
    with mock_lsst_environment():
        from hyrax.datasets.downloaded_lsst_dataset import DownloadedLSSTDataset

        dataset = DownloadedLSSTDataset(lsst_config, data_location=str(tmp_path))
        copy = _round_trip(dataset)

    assert isinstance(copy._manifest_lock, type(threading.Lock()))
    assert copy._manifest_lock is not dataset._manifest_lock
    assert copy._band_failure_lock is not dataset._band_failure_lock
    assert copy.BANDS == dataset.BANDS
    assert len(copy) == len(dataset)


#
# DataLoader workers started with forkserver
#


def _forkserver_config(num_workers=2):
    config = hyrax.Hyrax().config
    config["data_loader"]["num_workers"] = num_workers
    config["data_loader"]["batch_size"] = 4
    config["data_loader"]["multiprocessing_context"] = "forkserver"
    return config


def _sorted_fields(batches):
    """Concatenate a loader's batches into one array per field, ordered by object id."""
    ids = np.concatenate([batch["object_id"] for batch in batches])
    order = np.argsort(ids)
    fields = {name: np.concatenate([b["data"][name] for b in batches])[order] for name in batches[0]["data"]}
    return ids[order], fields


def test_forkserver_workers_get_working_datasets():
    """A dataset class defined in a function, with getters attached at run time, loads in
    forkserver workers, and each worker has the run context and Hyrax's log handlers."""

    class ForkserverProbeDataset(HyraxDataset):
        def __init__(self, config, data_location=None):
            super().__init__(config, Table({"object_id": [f"{i:02d}" for i in range(10)]}))
            self._attach_method("get_square", lambda self, idx: np.int64(idx * idx))

        def __len__(self):
            return 10

        def get_pid(self, idx):
            return np.int64(os.getpid())

        def get_hyrax_handlers(self, idx):
            return np.int64(len(logging.getLogger("hyrax").handlers))

        def get_saw_context(self, idx):
            return np.int64(get_context().get("verb") == "infer")

    fields = ["square", "pid", "hyrax_handlers", "saw_context"]
    request = {
        "data": {"dataset_class": "ForkserverProbeDataset", "primary_id_field": "object_id", "fields": fields}
    }

    results = {}
    for num_workers in (0, 2):
        config = _forkserver_config(num_workers)
        with run_context("infer", config=config):
            provider = DataProvider(config, request)
            results[num_workers] = _sorted_fields(list(dist_data_loader(provider, config)))

    in_process_ids, in_process = results[0]
    worker_ids, in_workers = results[2]
    np.testing.assert_array_equal(worker_ids, in_process_ids)
    np.testing.assert_array_equal(in_workers["square"], in_process["square"])
    assert os.getpid() not in set(in_workers["pid"].tolist())
    assert (in_workers["hyrax_handlers"] >= 1).all()
    assert (in_workers["saw_context"] == 1).all()


def test_parallel_prepare_inputs_runs_in_forkserver_workers(tmp_path):
    """prepare_inputs loaded from a saved prepare_inputs.py cannot be imported by a worker; it is
    sent by value. It can also read the run context."""
    (tmp_path / "prepare_inputs.py").write_text(
        "def prepare_inputs(data_dict):\n"
        "    from hyrax import get_context\n"
        "    return {'n': len(data_dict['object_id']), 'verb': get_context()['verb']}\n"
    )

    class Model:
        prepare_inputs = staticmethod(load_prepare_inputs(tmp_path))

    config = _forkserver_config()
    config["model"]["parallel_prepare_inputs"] = True
    config["data_set"]["HyraxRandomDataset"]["size"] = 10
    config["data_request"] = {
        "infer": {
            "data": {
                "dataset_class": "HyraxRandomDataset",
                "data_location": str(tmp_path),
                "primary_id_field": "object_id",
                "fields": ["image"],
            }
        }
    }
    with run_context("infer", config=config):
        provider = DataProvider(config, config["data_request"]["infer"])
        batches = list(dist_data_loader(provider, config, model=Model()))

    assert all(isinstance(batch, HyraxBatchContainer) for batch in batches)
    assert sum(batch._hyrax_batch["n"] for batch in batches) == 10
    assert {batch._hyrax_batch["verb"] for batch in batches} == {"infer"}


def test_start_method_setting():
    """multiprocessing_context picks the start method; forkserver when it is missing, and it is
    dropped when there are no workers, since DataLoader rejects it then."""
    config = _forkserver_config()
    config["data_request"] = {
        "train": {"data": {"dataset_class": "_MetadataDataset", "primary_id_field": "object_id"}}
    }
    provider = DataProvider(config, config["data_request"]["train"])

    config["data_loader"]["multiprocessing_context"] = "spawn"
    assert dist_data_loader(provider, config).multiprocessing_context.get_start_method() == "spawn"

    del config["data_loader"]["multiprocessing_context"]
    loader = dist_data_loader(provider, config)
    assert loader.multiprocessing_context.get_start_method() == "forkserver"
    assert isinstance(loader.worker_init_fn, _HyraxWorkerInit)

    config["data_loader"]["num_workers"] = 0
    config["data_loader"]["multiprocessing_context"] = "forkserver"
    assert dist_data_loader(provider, config).multiprocessing_context is None


def test_unpicklable_run_context_entries_are_left_out(caplog):
    """A run-context entry that cannot be pickled is dropped from what workers receive, with a warning."""
    config = _forkserver_config()
    with run_context("infer", config=config, lock=threading.Lock()):
        with caplog.at_level(logging.WARNING, logger="hyrax"):
            worker_init = _HyraxWorkerInit(config, "forkserver")

    context = pickle.loads(worker_init.pickled_context)
    assert context["verb"] == "infer"
    assert "lock" not in context
    assert "'lock' cannot be pickled" in caplog.text
