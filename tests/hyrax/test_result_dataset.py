"""Tests for Lance-based ResultDataset and ResultDatasetWriter."""

import numpy as np
import pyarrow as pa
import pytest

import hyrax
from hyrax.datasets.result_dataset import ResultDataset, ResultDatasetWriter


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    object_ids = np.array(["obj_0", "obj_1", "obj_2", "obj_3", "obj_4"])
    data = [np.array([i, i + 1], dtype=np.float32) for i in range(5)]
    return object_ids, data


@pytest.fixture
def multidim_data():
    """Create multi-dimensional sample data."""
    object_ids = np.array(["obj_0", "obj_1", "obj_2"])
    data = [np.array([[i, i + 1], [i + 2, i + 3]], dtype=np.float32) for i in range(3)]
    return object_ids, data


def test_writer_basic(tmp_path, sample_data):
    """Test basic write operation."""
    object_ids, data = sample_data

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    # Verify lance_db directory was created with the original fixed-size-list result format.
    lance_dir = tmp_path / "lance_db"
    assert lance_dir.exists()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)
    data_type = dataset.table.schema.field("data").type
    assert pa.types.is_fixed_size_list(data_type)
    assert data_type.list_size == data[0].size


def test_writer_multiple_batches(tmp_path):
    """Test writing multiple batches incrementally."""
    writer = ResultDatasetWriter(tmp_path)

    # Write first batch
    batch1_ids = np.array(["obj_0", "obj_1", "obj_2"])
    batch1_data = [np.array([i, i + 1], dtype=np.float32) for i in range(3)]
    writer.write_batch(batch1_ids, batch1_data)

    # Write second batch
    batch2_ids = np.array(["obj_3", "obj_4"])
    batch2_data = [np.array([i, i + 1], dtype=np.float32) for i in range(3, 5)]
    writer.write_batch(batch2_ids, batch2_data)

    writer.commit()

    # Verify total records
    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)
    assert len(dataset) == 5


def test_writer_multiple_batches_preserves_nan_and_inf(tmp_path):
    """Test that append writes preserve special floating-point values."""
    writer = ResultDatasetWriter(tmp_path)

    writer.write_batch(
        np.array(["obj_0", "obj_1"]),
        [
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([2.0, 3.0], dtype=np.float32),
        ],
    )
    expected_second_batch = [
        np.array([np.nan, np.inf], dtype=np.float32),
        np.array([-np.inf, -0.0], dtype=np.float32),
    ]
    writer.write_batch(np.array(["obj_2", "obj_3"]), expected_second_batch)
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    np.testing.assert_array_equal(dataset[2]["data"], expected_second_batch[0])
    np.testing.assert_array_equal(dataset[3]["data"], expected_second_batch[1])


def test_schema_remains_fixed_size_list_after_append_and_commit(tmp_path):
    """Test that append writes preserve the fixed-size-list storage schema."""
    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(
        np.array(["obj_0", "obj_1"]),
        [
            np.array([1.0, 2.0], dtype=np.float32),
            np.array([3.0, 4.0], dtype=np.float32),
        ],
    )
    writer.write_batch(
        np.array(["obj_2"]),
        [np.array([np.nan, np.inf], dtype=np.float32)],
    )
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)
    data_type = dataset.table.schema.field("data").type

    assert pa.types.is_fixed_size_list(data_type)
    assert data_type.list_size == 2


def test_tensor_metadata_survives_append_and_reopen(tmp_path, multidim_data):
    """Test that tensor metadata persists across append writes and reopen."""
    object_ids, data = multidim_data

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids[:2], data[:2])
    writer.write_batch(object_ids[2:], data[2:])
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    assert dataset.tensor_shape == {"data": [2, 2]}
    assert dataset.tensor_dtype == {"data": np.dtype(np.float32)}
    np.testing.assert_array_equal(dataset[2]["data"], data[2])


def test___get_all___preserves_special_values_and_dtype(tmp_path):
    """Test the bulk-read path preserves dtype and special float values."""
    object_ids = np.array(["obj_0", "obj_1", "obj_2"])
    data = [
        np.array([0.0, np.nan], dtype=np.float32),
        np.array([np.inf, -np.inf], dtype=np.float32),
        np.array([-0.0, 5.0], dtype=np.float32),
    ]

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)
    all_data = dataset.__get_all__()

    assert all_data.dtype == np.float32
    assert all_data.shape == (3, 2)
    np.testing.assert_array_equal(all_data, np.stack(data))


def test_appended_batches_preserve_row_order_with_special_values(tmp_path):
    """Test append writes preserve row ordering for IDs and tensors."""
    writer = ResultDatasetWriter(tmp_path)
    expected_ids = np.array(["obj_0", "obj_1", "obj_2", "obj_3"])
    expected_data = [
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([3.0, 4.0], dtype=np.float32),
        np.array([np.nan, 6.0], dtype=np.float32),
        np.array([7.0, -0.0], dtype=np.float32),
    ]

    writer.write_batch(expected_ids[:2], expected_data[:2])
    writer.write_batch(expected_ids[2:], expected_data[2:])
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    assert list(dataset.ids()) == expected_ids.tolist()
    for idx, expected in enumerate(expected_data):
        np.testing.assert_array_equal(dataset[idx]["data"], expected)


def test_writer_multidim_tensors(tmp_path, multidim_data):
    """Test writing multi-dimensional tensors."""
    object_ids, data = multidim_data

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    # Verify data can be read back
    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)
    assert len(dataset) == 3

    # Check shape is preserved
    read_data = dataset[0]
    assert read_data["data"].shape == (2, 2)


def test_writer_different_dtypes(tmp_path):
    """Test writing tensors with different dtypes."""
    dtypes = [np.float32, np.float64, np.int32, np.int64]

    for dtype in dtypes:
        dtype_name = np.dtype(dtype).name
        result_dir = tmp_path / f"test_{dtype_name}"
        result_dir.mkdir()

        writer = ResultDatasetWriter(result_dir)
        object_ids = np.array(["obj_0", "obj_1"])
        data = [np.array([1.5, 2.5], dtype=dtype), np.array([3.5, 4.5], dtype=dtype)]
        writer.write_batch(object_ids, data)
        writer.commit()

        # Verify dtype is preserved
        h = hyrax.Hyrax()
        dataset = ResultDataset(h.config, result_dir)
        read_data = dataset[0]
        assert read_data["data"].dtype == dtype


def test_reader_basic(tmp_path, sample_data):
    """Test basic read operation."""
    object_ids, data = sample_data

    # Write data
    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    # Read data
    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)
    assert len(dataset) == 5

    # Test single index access
    item = dataset[0]
    assert isinstance(item, dict) and isinstance(item["data"], np.ndarray)
    assert item["data"].shape == (2,)
    np.testing.assert_array_equal(item["data"], data[0])


def test_reader_getitem_single_index(tmp_path, sample_data):
    """Test __getitem__ with single index."""
    object_ids, data = sample_data

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    # Test each index
    for i in range(5):
        item = dataset[i]
        np.testing.assert_array_equal(item["data"], data[i])


def test_reader_getitem_array_index(tmp_path, sample_data):
    """Test __getitem__ with array of indices."""
    object_ids, data = sample_data

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    # Test array indexing
    indices = np.array([0, 2, 4])
    items = dataset[indices]
    assert np.array([item["data"] for item in items]).shape == (3, 2)
    for i, idx in enumerate(indices):
        np.testing.assert_array_equal(items[i]["data"], data[idx])


def test_reader_getitem_out_of_range(tmp_path, sample_data):
    """Test __getitem__ raises IndexError for out of range indices."""
    object_ids, data = sample_data

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    # Test out of range index raises IndexError
    with pytest.raises(IndexError):
        _ = dataset[10]

    with pytest.raises(IndexError):
        _ = dataset[-1]


def test_reader_get_object_id(tmp_path, sample_data):
    """Test get_object_id HyraxQL getter."""
    object_ids, data = sample_data

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    # Test each object ID
    for i, expected_id in enumerate(object_ids):
        actual_id = dataset.get_object_id(i)
        assert actual_id == expected_id


def test_reader_get_data(tmp_path, sample_data):
    """Test get_data HyraxQL getter."""
    object_ids, data = sample_data

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    # Test get_data returns same as __getitem__
    for i in range(len(data)):
        get_data_result = dataset.get_data(i)
        getitem_result = dataset[i]
        np.testing.assert_array_equal(get_data_result, getitem_result["data"])


def test_reader_ids(tmp_path, sample_data):
    """Test ids() generator."""
    object_ids, data = sample_data

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    # Test ids generator
    ids_list = list(dataset.ids())
    assert len(ids_list) == len(object_ids)
    for expected_id, actual_id in zip(object_ids, ids_list):
        assert expected_id == actual_id


def test_roundtrip_fidelity(tmp_path):
    """Test that data written and read back is bitwise identical."""
    # Create test data with various edge cases
    object_ids = np.array(["obj_0", "obj_1", "obj_2", "obj_3"])
    data = [
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([np.nan, np.inf], dtype=np.float32),
        np.array([-np.inf, -0.0], dtype=np.float32),
        np.array([1e-45, 1e38], dtype=np.float32),  # denormal and large values
    ]

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    # Verify bitwise equality
    for i, expected in enumerate(data):
        actual = dataset[i]
        # Use array_equal which handles NaN correctly
        np.testing.assert_array_equal(actual["data"], expected)


def test_empty_batch(tmp_path):
    """Test that empty batches are handled gracefully."""
    writer = ResultDatasetWriter(tmp_path)

    # Write empty batch (should be no-op)
    writer.write_batch(np.array([]), [])

    # Write actual data
    writer.write_batch(np.array(["obj_0"]), [np.array([1.0, 2.0], dtype=np.float32)])
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)
    assert len(dataset) == 1


def test_writer_mismatched_lengths(tmp_path):
    """Test that writer raises error for mismatched ID and data lengths."""
    writer = ResultDatasetWriter(tmp_path)

    with pytest.raises(ValueError):
        writer.write_batch(
            np.array(["obj_0", "obj_1"]),  # 2 IDs
            [np.array([1.0, 2.0], dtype=np.float32)],  # 1 data item
        )


def test_reader_nonexistent_directory(tmp_path):
    """Test that reader raises error for non-existent directory."""
    h = hyrax.Hyrax()
    nonexistent_dir = tmp_path / "does_not_exist"

    with pytest.raises(RuntimeError, match="does not exist"):
        ResultDataset(h.config, nonexistent_dir)


def test_iteration(tmp_path, sample_data):
    """Test that dataset can be iterated."""
    object_ids, data = sample_data

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(object_ids, data)
    writer.commit()

    h = hyrax.Hyrax()
    dataset = ResultDataset(h.config, tmp_path)

    # Test iteration
    count = 0
    for i, item in enumerate(dataset):
        np.testing.assert_array_equal(item["data"], data[i])
        count += 1

    assert count == len(data)


@pytest.fixture
def multi_column_dataset(tmp_path):
    """ResultDataset with a 2x2 float32 column, an int64 scalar column, and object_id."""
    n = 4
    emb = np.arange(n * 4, dtype=np.float32).reshape(n, 2, 2)
    label = np.arange(10, 10 + n, dtype=np.int64)

    writer = ResultDatasetWriter(tmp_path)
    writer.write_batch(np.array([f"obj_{i}" for i in range(n)]), {"emb": emb, "label": label})
    writer.commit()
    return ResultDataset(hyrax.Hyrax().config, tmp_path), emb, label


def test_fetch_columns_roundtrip(multi_column_dataset):
    """fetch_columns projects columns and honors index order, repeats, and empty input."""
    dataset, emb, label = multi_column_dataset
    idx = [3, 0, 3, 1]  # reordered and repeated

    out = dataset.fetch_columns(idx, ["label", "emb", "object_id"])
    assert set(out) == {"label", "emb", "object_id"}
    assert out["emb"].shape == (4, 2, 2) and out["emb"].dtype == np.float32
    assert out["label"].shape == (4,) and out["label"].dtype == np.int64
    np.testing.assert_array_equal(out["emb"], emb[idx])
    np.testing.assert_array_equal(out["label"], label[idx])
    assert out["object_id"] == [f"obj_{i}" for i in idx]

    # A scalar index drops the row axis.
    single = dataset.fetch_columns(2, ["label", "emb", "object_id"])
    assert single["emb"].shape == (2, 2)
    np.testing.assert_array_equal(single["emb"], emb[2])
    assert single["label"] == label[2]
    assert single["object_id"] == "obj_2"

    # Only the requested column is returned.
    assert set(dataset.fetch_columns([0], ["label"])) == {"label"}

    # Empty input yields empty results with the right trailing shape.
    empty = dataset.fetch_columns([], ["emb", "object_id"])
    assert empty["emb"].shape == (0, 2, 2)
    assert empty["object_id"] == []


@pytest.mark.parametrize("bad_idx", [[-1], [0, 4]])
def test_fetch_columns_out_of_range(multi_column_dataset, bad_idx):
    """fetch_columns raises IndexError for negative or too-large indices."""
    dataset, _, _ = multi_column_dataset
    with pytest.raises(IndexError):
        dataset.fetch_columns(bad_idx, ["label"])
