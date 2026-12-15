import numpy as np
import pytest

from hyrax import Hyrax
from hyrax.context import run_context
from hyrax.datasets.result_dataset import ResultDatasetWriter
from hyrax.vector_dbs.lancedb_impl import LanceDB

# Size of the tables used for index tests. Vector indexes need enough rows to train.
NUM_RANDOM = 500


def _write_results(results_dir, ids, data, batch_size=None):
    """Write inference-style results to ``results_dir/lance_db`` so a LanceDB
    instance can connect to them. LanceDB does not support ``insert``, so this
    is the only way vectors get into the database.

    ``data`` is a dict mapping column names to lists of vectors.
    """
    writer = ResultDatasetWriter(results_dir)
    batch_size = batch_size or len(ids)
    for start in range(0, len(ids), batch_size):
        stop = start + batch_size
        batch = {key: vals[start:stop] for key, vals in data.items()}
        writer.write_batch(np.array(ids[start:stop]), batch)
    writer.commit()


def _make_lancedb(results_dir):
    """Create a LanceDB instance pointed at ``results_dir``."""
    h = Hyrax()
    with run_context("test", results_dir=results_dir):
        return LanceDB(h.config)


def _vector_indices(lancedb_instance):
    """Map column name -> index for every vector (non-scalar) index on the table."""
    return {
        index.columns[0]: index
        for index in lancedb_instance.table.list_indices()
        if index.columns[0] != "object_id"
    }


def _random_vectors(rng, size):
    return [rng.random(size, dtype=np.float32) for _ in range(NUM_RANDOM)]


# The vector column holding the data. "data" is what single-output models produce and is
# the default for every method; "embedding" is a table with no "data" column at all, which
# forces every call to honor its ``column`` argument.
@pytest.fixture(params=["data", "embedding"])
def vector_column(request):
    """Name of the vector column in the single-vector-column tables."""
    return request.param


@pytest.fixture()
def lancedb_instance(tmp_path, vector_column):
    """Create a connected LanceDB instance backed by two simple vectors stored in
    ``vector_column``."""
    ids = ["id1", "id2"]
    vectors = [np.array([1, 2, 3], dtype=np.float32), np.array([4, 5, 6], dtype=np.float32)]
    _write_results(tmp_path, ids, {vector_column: vectors})

    lancedb_instance = _make_lancedb(tmp_path)
    lancedb_instance.connect()
    return lancedb_instance


@pytest.fixture()
def large_lancedb_instance(tmp_path, vector_column):
    """Create a connected LanceDB instance with enough random vectors (written in
    several batches) to train a vector index, plus two known vectors, all stored
    in ``vector_column``."""
    rng = np.random.default_rng(42)
    vector_size = 8

    ids = [str(i) for i in range(NUM_RANDOM)] + ["id1", "id2"]
    vectors = _random_vectors(rng, vector_size)
    # Keep the known vectors inside the random distribution: extreme outliers can land in
    # IVF partitions that an approximate search never probes.
    vectors += [np.full(vector_size, 0.25, dtype=np.float32), np.full(vector_size, 0.75, dtype=np.float32)]
    _write_results(tmp_path, ids, {vector_column: vectors}, batch_size=50)

    lancedb_instance = _make_lancedb(tmp_path)
    lancedb_instance.connect()
    return lancedb_instance


@pytest.fixture()
def multi_column_lancedb_instance(tmp_path):
    """Create a connected LanceDB instance with two vector columns of different sizes
    and no "data" column, as a multi-output model would produce.

    The known vectors have opposite geometry in the two columns: in "image_embedding"
    id1 is near 0.25 and id2 near 0.75, in "text_embedding" it's the other way round.
    So a search returns a different answer depending on which column it uses.
    """
    rng = np.random.default_rng(7)

    ids = [str(i) for i in range(NUM_RANDOM)] + ["id1", "id2"]
    image = _random_vectors(rng, 8) + [np.full(8, 0.25, np.float32), np.full(8, 0.75, np.float32)]
    text = _random_vectors(rng, 4) + [np.full(4, 0.75, np.float32), np.full(4, 0.25, np.float32)]
    _write_results(tmp_path, ids, {"image_embedding": image, "text_embedding": text}, batch_size=100)

    lancedb_instance = _make_lancedb(tmp_path)
    lancedb_instance.connect()
    return lancedb_instance


# ---------------------------------------------------------------------------
# connect / insert
# ---------------------------------------------------------------------------


def test_connect(lancedb_instance, tmp_path):
    """Test that we can connect to an existing lance database"""
    assert lancedb_instance.db is not None
    assert lancedb_instance.table is not None
    assert lancedb_instance.lance_directory == tmp_path / "lance_db"
    assert lancedb_instance.table.count_rows() == 2


def test_connect_is_idempotent(lancedb_instance):
    """Calling connect a second time should reuse the already-open table"""
    table = lancedb_instance.table
    lancedb_instance.connect()
    assert lancedb_instance.table is table


def test_connect_missing_table_raises(tmp_path):
    """Connecting where no results have been written should fail"""
    lancedb_instance = _make_lancedb(tmp_path)
    with pytest.raises(ValueError):
        lancedb_instance.connect()


def test_insert_is_a_noop(lancedb_instance, vector_column):
    """insert is intentionally not supported; it should leave the table unchanged"""
    lancedb_instance.insert(["id3"], [np.array([7, 8, 9], dtype=np.float32)])
    assert lancedb_instance.table.count_rows() == 2
    assert lancedb_instance.get_by_id(["id3"], column=vector_column) == {}


# ---------------------------------------------------------------------------
# create
# ---------------------------------------------------------------------------


def test_create(large_lancedb_instance, vector_column):
    """Test creation of a vector index on the vector column"""
    large_lancedb_instance.create(column=vector_column)

    assert list(_vector_indices(large_lancedb_instance)) == [vector_column]


def test_create_default_column(tmp_path):
    """create with no column argument indexes the "data" column"""
    rng = np.random.default_rng(0)
    ids = [str(i) for i in range(NUM_RANDOM)]
    _write_results(tmp_path, ids, {"data": _random_vectors(rng, 4)})

    lancedb_instance = _make_lancedb(tmp_path)
    lancedb_instance.create()
    assert list(_vector_indices(lancedb_instance)) == ["data"]


def test_create_twice_raises(large_lancedb_instance, vector_column):
    """Creating an index on a column that already has one should raise"""
    large_lancedb_instance.create(column=vector_column)
    with pytest.raises(RuntimeError, match="Index already exists"):
        large_lancedb_instance.create(column=vector_column)


def test_create_on_scalar_column_raises(lancedb_instance):
    """Creating a vector index on a non-vector column should raise"""
    with pytest.raises(RuntimeError, match="scalar column"):
        lancedb_instance.create(column="object_id")


def test_create_connects(tmp_path, vector_column):
    """create should connect on its own if connect was not called first"""
    rng = np.random.default_rng(0)
    ids = [str(i) for i in range(NUM_RANDOM)]
    _write_results(tmp_path, ids, {vector_column: _random_vectors(rng, 4)})

    lancedb_instance = _make_lancedb(tmp_path)
    lancedb_instance.create(column=vector_column)
    assert lancedb_instance.table is not None
    assert vector_column in _vector_indices(lancedb_instance)


# ---------------------------------------------------------------------------
# search_by_id
# ---------------------------------------------------------------------------


def test_search_by_id(lancedb_instance, vector_column):
    """Test search_by_id retrieves nearest neighbor ids"""

    # Search by single id should return id1 and id2 in that order
    result = lancedb_instance.search_by_id("id1", k=2, column=vector_column)
    assert len(result) == 2
    assert list(result["object_id"]) == ["id1", "id2"]
    assert np.all(result["query_index"] == 0)

    # Search should return all ids when k is larger than the number of ids
    result = lancedb_instance.search_by_id("id1", k=5, column=vector_column)
    assert len(result) == 2
    assert list(result["object_id"]) == ["id1", "id2"]

    # Search should return 1 id when k is 1
    result = lancedb_instance.search_by_id("id1", k=1, column=vector_column)
    assert len(result) == 1
    assert list(result["object_id"]) == ["id1"]
    assert result["_distance"].iloc[0] == pytest.approx(0.0)

    # Search by another id should return id2 and id1 in that order
    result = lancedb_instance.search_by_id("id2", k=2, column=vector_column)
    assert list(result["object_id"]) == ["id2", "id1"]


def test_search_by_id_multiple_ids(lancedb_instance, vector_column):
    """query_index should map each result row back to the position of its query id"""
    result = lancedb_instance.search_by_id(["id2", "id1"], k=2, column=vector_column)

    assert len(result) == 4
    first = result[result["query_index"] == 0].sort_values("_distance")
    second = result[result["query_index"] == 1].sort_values("_distance")
    assert list(first["object_id"]) == ["id2", "id1"]
    assert list(second["object_id"]) == ["id1", "id2"]


def test_search_by_id_missing_raises(lancedb_instance, vector_column):
    """Searching by an id that isn't in the table should raise a KeyError naming it"""
    with pytest.raises(KeyError, match="not_an_id"):
        lancedb_instance.search_by_id(["id1", "not_an_id"], k=2, column=vector_column)


def test_search_by_id_with_index(large_lancedb_instance, vector_column):
    """Test search_by_id retrieves the nearest neighbor after an index is built"""
    large_lancedb_instance.create(column=vector_column)

    result = large_lancedb_instance.search_by_id("id1", k=1, column=vector_column)
    assert len(result) == 1
    assert list(result["object_id"]) == ["id1"]


# ---------------------------------------------------------------------------
# search_by_vector
# ---------------------------------------------------------------------------


def test_search_by_vector(lancedb_instance, vector_column):
    """Test search_by_vector retrieves nearest neighbor ids"""

    # Search by single vector should return id1 and id2 in that order
    result = lancedb_instance.search_by_vector([np.array([1, 2, 3])], k=2, column=vector_column)
    assert len(result) == 2
    assert list(result["object_id"]) == ["id1", "id2"]

    # Search should return all ids when k is larger than the number of ids
    result = lancedb_instance.search_by_vector([np.array([1, 2, 3])], k=5, column=vector_column)
    assert len(result) == 2
    assert list(result["object_id"]) == ["id1", "id2"]

    # Search should return 1 id when k is 1
    result = lancedb_instance.search_by_vector([np.array([1, 2, 3])], k=1, column=vector_column)
    assert len(result) == 1
    assert list(result["object_id"]) == ["id1"]

    # Search by multiple vectors should be grouped by query_index in query order
    result = lancedb_instance.search_by_vector(
        [np.array([4, 5, 6]), np.array([1, 2, 3])], k=2, column=vector_column
    )
    assert len(result) == 4
    first = result[result["query_index"] == 0].sort_values("_distance")
    second = result[result["query_index"] == 1].sort_values("_distance")
    assert list(first["object_id"]) == ["id2", "id1"]
    assert list(second["object_id"]) == ["id1", "id2"]


def test_search_by_vector_not_list(lancedb_instance, vector_column):
    """Test search_by_vector works when a single vector is provided rather than
    a list of vectors, and that query_index is still present."""

    # Search by a single np.array vector
    result = lancedb_instance.search_by_vector(np.array([4, 5, 6]), k=2, column=vector_column)
    assert list(result["object_id"]) == ["id2", "id1"]
    assert "query_index" in result.columns
    assert np.all(result["query_index"] == 0)

    # Search by a plain python list
    result = lancedb_instance.search_by_vector([4, 5, 6], k=2, column=vector_column)
    assert list(result["object_id"]) == ["id2", "id1"]


def test_search_by_vector_result_columns(lancedb_instance, vector_column):
    """Results should contain the query bookkeeping columns plus the table's columns"""
    result = lancedb_instance.search_by_vector(np.array([1, 2, 3]), k=1, column=vector_column)
    for column in ["query_index", "object_id", vector_column, "_distance"]:
        assert column in result.columns


def test_search_by_vector_with_index(large_lancedb_instance, vector_column):
    """Test search_by_vector retrieves the nearest neighbor after an index is built"""
    large_lancedb_instance.create(column=vector_column)

    result = large_lancedb_instance.search_by_vector([np.full(8, 0.75)], k=1, column=vector_column)
    assert len(result) == 1
    assert list(result["object_id"]) == ["id2"]


# ---------------------------------------------------------------------------
# get_by_id
# ---------------------------------------------------------------------------


def test_get_by_id(lancedb_instance, vector_column):
    """Test get_by_id retrieves embeddings"""

    result = lancedb_instance.get_by_id("id1", column=vector_column)
    assert len(result) == 1
    assert np.all(result["id1"] == [1, 2, 3])

    result = lancedb_instance.get_by_id(["id1", "id2"], column=vector_column)
    assert len(result) == 2
    assert np.all(result["id1"] == [1, 2, 3])
    assert np.all(result["id2"] == [4, 5, 6])


def test_get_by_id_empty_and_missing(lancedb_instance, vector_column):
    """An empty request returns an empty dict; unknown ids are simply absent"""
    assert lancedb_instance.get_by_id([], column=vector_column) == {}

    result = lancedb_instance.get_by_id(["id1", "not_an_id"], column=vector_column)
    assert list(result.keys()) == ["id1"]


def test_get_by_id_escapes_quotes(tmp_path):
    """ids containing single quotes should not break the SQL-style filter"""
    ids = ["o'brien", "id2"]
    vectors = [np.array([1, 2, 3], dtype=np.float32), np.array([4, 5, 6], dtype=np.float32)]
    _write_results(tmp_path, ids, {"data": vectors})
    lancedb_instance = _make_lancedb(tmp_path)

    result = lancedb_instance.get_by_id(["o'brien"])
    assert np.all(result["o'brien"] == [1, 2, 3])


def test_get_by_id_many_batches(large_lancedb_instance, vector_column):
    """Test get_by_id retrieves embeddings written across many batches"""
    result = large_lancedb_instance.get_by_id(["id1", "id2", "0", "499"], column=vector_column)
    assert len(result) == 4
    assert np.all(result["id1"] == 0.25)
    assert np.all(result["id2"] == 0.75)
    assert result["0"].shape == (8,)


# ---------------------------------------------------------------------------
# Missing columns
# ---------------------------------------------------------------------------

_METHOD_CALLS = {
    "create": lambda db, **kw: db.create(**kw),
    "search_by_id": lambda db, **kw: db.search_by_id("id1", k=1, **kw),
    "search_by_vector": lambda db, **kw: db.search_by_vector(np.array([1, 2, 3]), k=1, **kw),
    "get_by_id": lambda db, **kw: db.get_by_id(["id1"], **kw),
}


@pytest.mark.parametrize("method", list(_METHOD_CALLS))
def test_missing_column_raises(lancedb_instance, method):
    """Every method should raise the same clear error for a column that isn't in the table"""
    with pytest.raises(RuntimeError, match='Column "not_a_column" does not exist'):
        _METHOD_CALLS[method](lancedb_instance, column="not_a_column")


@pytest.mark.parametrize("method", list(_METHOD_CALLS))
def test_default_column_missing_raises(multi_column_lancedb_instance, method):
    """With no "data" column in the table, relying on the default column should raise
    rather than silently searching some other column"""
    with pytest.raises(RuntimeError, match='Column "data" does not exist'):
        _METHOD_CALLS[method](multi_column_lancedb_instance)


# ---------------------------------------------------------------------------
# Multiple vector columns
# ---------------------------------------------------------------------------


def test_create_multiple_indexes(multi_column_lancedb_instance):
    """Each vector column of the same table can have its own index"""
    multi_column_lancedb_instance.create(column="image_embedding")
    multi_column_lancedb_instance.create(column="text_embedding")

    assert set(_vector_indices(multi_column_lancedb_instance)) == {"image_embedding", "text_embedding"}


def test_create_twice_only_blocks_same_column(multi_column_lancedb_instance):
    """An existing index on one column should not stop indexing a different column,
    but should still stop re-indexing the same column"""
    multi_column_lancedb_instance.create(column="image_embedding")

    with pytest.raises(RuntimeError, match="Index already exists for column image_embedding"):
        multi_column_lancedb_instance.create(column="image_embedding")

    multi_column_lancedb_instance.create(column="text_embedding")
    assert set(_vector_indices(multi_column_lancedb_instance)) == {"image_embedding", "text_embedding"}


@pytest.mark.parametrize("build_indexes", [False, True], ids=["no_index", "indexed"])
def test_search_by_vector_multiple_columns(multi_column_lancedb_instance, build_indexes):
    """Searches should use the requested column, with or without indexes on each"""
    if build_indexes:
        multi_column_lancedb_instance.create(column="image_embedding")
        multi_column_lancedb_instance.create(column="text_embedding")

    result = multi_column_lancedb_instance.search_by_vector(np.full(8, 0.25), k=1, column="image_embedding")
    assert list(result["object_id"]) == ["id1"]
    assert "image_embedding" in result.columns

    result = multi_column_lancedb_instance.search_by_vector(np.full(4, 0.25), k=1, column="text_embedding")
    assert list(result["object_id"]) == ["id2"]
    assert "text_embedding" in result.columns


@pytest.mark.parametrize("build_indexes", [False, True], ids=["no_index", "indexed"])
def test_search_by_id_multiple_columns(multi_column_lancedb_instance, build_indexes):
    """search_by_id should look up and search the query vector in the requested column"""
    if build_indexes:
        multi_column_lancedb_instance.create(column="image_embedding")
        multi_column_lancedb_instance.create(column="text_embedding")

    for column in ["image_embedding", "text_embedding"]:
        result = multi_column_lancedb_instance.search_by_id(["id1", "id2"], k=1, column=column)
        assert list(result.sort_values("query_index")["object_id"]) == ["id1", "id2"]
        assert result["_distance"].to_numpy() == pytest.approx(0.0)


def test_search_wrong_size_vector_for_column_raises(multi_column_lancedb_instance):
    """A query vector sized for one column should not be accepted for another"""
    with pytest.raises(Exception):  # noqa: B017 - error type comes from lancedb
        multi_column_lancedb_instance.search_by_vector(np.full(8, 0.25), k=1, column="text_embedding")


def test_get_by_id_multiple_columns(multi_column_lancedb_instance):
    """get_by_id should return the vectors from the requested column"""
    image = multi_column_lancedb_instance.get_by_id(["id1", "id2"], column="image_embedding")
    text = multi_column_lancedb_instance.get_by_id(["id1", "id2"], column="text_embedding")

    assert image["id1"].shape == (8,)
    assert text["id1"].shape == (4,)
    assert np.all(image["id1"] == 0.25)
    assert np.all(image["id2"] == 0.75)
    assert np.all(text["id1"] == 0.75)
    assert np.all(text["id2"] == 0.25)
