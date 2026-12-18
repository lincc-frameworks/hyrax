# Make Hyrax datasets picklable, and default DataLoader workers to forkserver

## Context

Goal: run PyTorch DataLoader workers with `forkserver` instead of `fork`, and make that the default. Under forkserver, the DataLoader pickles everything it hands a worker: the dataset (`Subset(DataProvider)`), `collate_fn` and `worker_init_fn`. Each worker also starts as a fresh process, so it inherits none of the parent's memory.

Today this fails. A forkserver DataLoader over `HyraxRandomDataset` crashes with `'HyraxRandomDataset' object has no attribute 'getter'`, and the parent only reports "DataLoader worker exited unexpectedly".

Everything a worker receives, and what breaks today (each item reproduced in the `hyrax` env):

| What | Problem under forkserver |
|---|---|
| Generated `get_*`/`collate_*` bound methods (10 places in 8 files) | Pickle restores them with `getattr(obj, "getter")`, which fails |
| Dataset classes defined in a notebook cell or a function (`external_dataset_class`, `trace_feature` and other docs notebooks) | A worker can't import them |
| Live handles: Events, locks, consumers, DB connections, butlers | Can't be pickled |
| `LSSTDataset.BANDS`, set on the class from config | A fresh worker sees the default six bands |
| `wrapped_collate` when `model.parallel_prepare_inputs` is on | A nested function, so it can't be pickled. `prepare_inputs` loaded from `prepare_inputs.py` or defined in a notebook can't be imported either. |
| Run context (`get_context()`) | Empty in a fresh worker. `HyraxTs2Vec.prepare_inputs` reads `get_context()["config"]`. |
| Hyrax log handlers | Not set up in a fresh worker, so INFO messages are lost |
| Worker startup | About 4 s per worker to import torch and Hyrax from scratch |

Already fine (verified): the shared epoch counter (`data_provider.py:598`) stays shared with forkserver workers, and `DataCache` holds only plain dicts.

## Approach

### 0. Setup

- Work in a new git worktree on a new branch from `main` (`ec2843dd`). Don't touch the main checkout, which has unrelated uncommitted notebook changes.
- Copy this plan to `specs/picklable_datasets_forkserver_plan.md` in the worktree, following the existing `specs/*_plan.md` files.

### 1. Base class: `src/hyrax/datasets/dataset_registry.py`

Add to `HyraxDataset`:

- `_attach_method(name, func)`: binds `func` to the instance unless the class already defines `name`, and sets `func.__name__ = name`. The name lets a provider's cached bound methods unpickle.
- `__getstate__`: copies `__dict__`, moves every method bound to this instance into one `cloudpickle.dumps(...)` blob, and returns the rest.
- `__setstate__`: restores the state and rebinds the methods.
- `__reduce_ex__`: returns `(_rebuild_dataset, (cloudpickle.dumps(type(self)),), self.__getstate__())`. An importable class is pickled by reference; a class from a notebook cell or a function is pickled by value. `_rebuild_dataset` is a module-level helper that loads the class and calls `cls.__new__(cls)`.
- `__init_subclass__` skips its `__len__` check and registration while Hyrax loads one of these payloads (found during implementation). cloudpickle rebuilds a by-value class as an empty skeleton and fills it in afterwards, so the check would reject it, and registering the skeleton would replace the real class in `DATASET_REGISTRY`.

Getters stay real bound methods. `trace.py` reads the index from `args[1]`, and `test_streaming_data_provider.py:111` checks `getter.__self__`.

### 2. Use `_attach_method` wherever methods are generated

Replace each `hasattr` + `setattr(MethodType(...))` block with `self._attach_method(f"get_{col}", _make_getter(col))`, and drop unused `MethodType` imports. The 10 places are in the base class, `lsdb_stream` (3), `hats`, `hyrax_csv`, `lancedb`, `mmu`, `nested_pandas` and `result`.

### 3. Drop and rebuild live handles

Each class below extends `__getstate__` / `__setstate__` through `super()`, sharing the rebuild code with `__init__` through a small helper.

- **`lsdb_stream_dataset.py`**: drop `_stop`, `_iterator`, `_exhausted`, `_buffered`, `_owned_client`, and store `_catalog` as `cloudpickle.dumps(...)` (`.query()` leaves a lambda in it).
- **`kafka_stream_dataset.py`**: drop `_stop` and `_consumer`.
- **`lancedb_dataset.py`, `result_dataset.py`**: drop `db`, `table`, `lance_dataset`, and reopen them from the saved location and kwargs.
- **`lsst_dataset.py`**: drop `_threaded_butler` and its lock. Also set `self.BANDS` instead of `LSSTDataset.BANDS` (line 59) and read `self.BANDS` at lines 351 and 354.
- **`downloaded_lsst_dataset.py`**: recreate `_manifest_lock` and `_band_failure_lock`.

### 4. Loader: `src/hyrax/pytorch_ignite.py`, `dist_data_loader`

- **New setting** in `hyrax_default_config.toml` under `[data_loader]`: `multiprocessing_context = "forkserver"`, with a comment that `"fork"` restores the old behavior. Pop it from the DataLoader kwargs and pass `mp.get_context(value)` only when `num_workers > 0`. Also pop it in the streaming branch, because DataLoader rejects it without workers. Fall back to `"forkserver"` when the key is missing: `to_onnx` builds its loader from a config saved by an earlier training run, which won't have it. Every Hyrax DataLoader is built here, and ignite's `auto_dataloader` passes the setting through unchanged.
- **Preload heavy third-party modules for forkserver** (`torch`, `numpy`, `pandas`, `astropy.table`, `ignite.distributed`), so only the server process pays for importing them. Decided during implementation: Hyrax itself is not preloaded, because importing it loads lance and lancedb, which are not fork-safe, and the server forks every worker. Measured with 2 workers:

  | Preload | Later epochs | lance fork warnings |
  |---|---|---|
  | Hyrax | 0.03 s | every worker start, as with `fork` today |
  | third-party only | about 2.8 s | none |

  The cost only recurs where workers restart every epoch (shuffled training). Switching is one constant, `_FORKSERVER_PRELOAD`.
- **Replace `wrapped_collate`** with a module-level class `_PrepareInputsCollate(collate, prepare_inputs)` whose `__getstate__` cloudpickles `prepare_inputs`.
- **Replace `_hyrax_worker_init`** with a module-level callable `_HyraxWorkerInit(config, context)`. In the worker it installs a snapshot of the run context, sets up Hyrax logging, and then disarms inherited iterators as before (that step only matters under fork). Context values that can't be pickled are dropped from the snapshot with a warning.
- **Logging**: move the body of `Hyrax._initialize_log_handlers` (`src/hyrax/hyrax.py`) into a module-level function that the method and the worker init both call.

### 5. Tracing: `src/hyrax/trace.py`

In `TraceContext.__enter__`, set `config["data_loader"]["num_workers"] = 0` next to the existing `batch_size`/`use_cache` overrides. Traced getters can't be pickled, and trace records made in a worker never reach the parent.

### 6. Dependency and docs

- `pyproject.toml`: add `cloudpickle` (already installed through mlflow and dask).
- `HYRAX_GUIDE.md` and `.claude/skills/hyrax-dataset-class/SKILL.md:103`: say to use `_attach_method`, to drop live handles in `__getstate__`, and that scripts need an `if __name__ == "__main__":` guard.

## Behavior changes with forkserver as the default

- **Memory and startup**: each worker gets its own pickled copy of the DataProvider and every dataset, so in-memory tables (HATS, CSV, NestedPandas, Random) are copied per worker instead of shared through fork. Shuffled training uses non-persistent workers, which repeat this copy every epoch.
- **Scripts need a main guard**: workers import the main script, so a script that calls `h.train()` at top level without `if __name__ == "__main__":` would run again in each worker. The CLI and notebooks are fine.
- **Errors move to worker start**: a user dataset holding something unpicklable now fails when workers start, with a clear pickling error in the parent. Examples are an open file, or a getter stored as a plain lambda rather than through `_attach_method`. Setting `multiprocessing_context = "fork"` is the workaround.
- **Streams**: an unpickled stream starts from the beginning, and pickles can contain Kafka and LanceDB credentials (noted in both docstrings). Streams still run with `num_workers = 0`, so the DataLoader itself never pickles LSDB or Kafka datasets.

## Not covered

- `pickle.dumps(DataProvider)` outside process startup, which the shared epoch counter rules out.
- Traced runs that also use distributed training started outside a notebook.

## Verification

New `tests/hyrax/test_dataset_pickling.py`, using the existing fixtures (`mocks` for LSST, `lancedb_fixture`, `nested_catalog`, `tests/hyrax/test_data/csv_test`):

1. Plain `pickle` round trip of every affected dataset: same getter values, getters bound to the copy, same `dir()`. LSST keeps `BANDS`. LSDB copies restart while the original resumes.
2. A real forkserver DataLoader with `num_workers=2` over a `DataProvider` with:
   - HyraxRandomDataset, CSV, NestedPandas and LanceDB datasets
   - a dataset class defined inside the test function (stands in for a notebook cell)
   - `parallel_prepare_inputs` with a `prepare_inputs` loaded from a `prepare_inputs.py` file, and one that reads `get_context()`
3. A traced run with `num_workers=2` in the config completes and records the data stages.
4. Existing `test_multiprocessing.py` epoch and persistent-worker tests pass with the new default. Update the two tests that assert `worker_init_fn is _hyrax_worker_init`.

Then, in the `hyrax` conda env:

- `python -m pytest -m "not slow"`, then the slow tests too, since `test_train`, `test_infer` and `test_test` run loaders with 2 workers
- `ruff check src/ tests/ && ruff format src/ tests/`
- `SKIP=sphinx-build pre-commit run --all-files`

Manual check: run `docs/pre_executed/external_dataset_class.ipynb` in Jupyter with `num_workers = 2`. Multi-GPU and the real LSST butler need a GPU host and the RSP.
