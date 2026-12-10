from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa

from hyrax.vector_dbs.vector_db_interface import VectorDB

_LANCE_DB_DIR = "lance_db"


class LanceDB(VectorDB):
    """Implementation of the VectorDB interface for LanceDB."""

    def __init__(self, config):
        super().__init__(config)

        self.config = config

        # leave as hard coded for now, need to determine if/how to make these
        # parameters available to users
        self.distance_metric = "l2"
        self.index_type = "IVF_HNSW_FLAT"

        self.lance_directory = None
        self.db = None
        self.table = None

    def connect(self):
        """Connect to the lance database if not already connected."""
        if self.table is None:
            self.lance_directory = Path(self.results_dir) / _LANCE_DB_DIR
            self.db = lancedb.connect(self.lance_directory)
            self.table = self.db.open_table("results")

    def _check_column_exists(self, column: str):
        """Raise a RuntimeError if ``column`` is not present in the table."""
        if column not in self.table.schema.names:
            raise RuntimeError(f'Column "{column}" does not exist in the table.')

    @staticmethod
    def _supports_vector_index(dtype: pa.DataType) -> bool:
        """
        Helper method to determine if a column supports vector indexing.
        """
        # Unwrap multivector columns: list<item: fixed_size_list<...>[D]>
        if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
            dtype = dtype.value_type

        # Unwrap fixed-shape tensor extension type if used
        if isinstance(dtype, pa.FixedShapeTensorType):
            value_type = dtype.value_type
        elif pa.types.is_fixed_size_list(dtype):
            value_type = dtype.value_type
        else:
            return False

        return (
            pa.types.is_floating(value_type)
            or pa.types.is_int8(value_type)
            or pa.types.is_uint8(value_type)
            or pa.types.is_fixed_size_binary(value_type)
        )

    def create(self, column: str = "data"):
        """Create a vector index on the specified column.

        Parameters
        ----------
        column : str, optional
            The name of the column to create the index on, by default "data"
        """
        # Connect to the LanceDB instance
        self.connect()

        # Make sure that the requested column exists
        self._check_column_exists(column)

        # Make sure that the column is not a scalar column
        if not self._supports_vector_index(self.table.schema.field(column).type):
            raise RuntimeError(f"Column {column} is a scalar column and cannot be indexed.")

        # Check to see if the index already exists for the column
        for index in self.table.list_indices():
            if column in index.columns:
                raise RuntimeError(f"Index already exists for column {column}.")

        self.table.create_index(
            metric=self.distance_metric,
            vector_column_name=column,
            index_type=self.index_type,
        )

    def insert(self, ids: list[str], vectors: list[list[float]]):
        """Intentionally not implemented. This exists only to satisfy the interface.
        Lance vector databases are very unlikely to even need vectors inserted manually.
        """
        pass

    def search_by_id(self, ids: str | list[str], k: int = 5, column: str = "data"):
        """Find the k nearest neighbors of each id. Each of the provided ids must
        be present in the "object_id" column of the dataset.

        Parameters
        ----------
        ids : str or list[str]
            The id(s) within the existing dataset to find neighbors for.
        k : int, optional
            The number of nearest neighbors to return, by default 5
        column : str, optional
            The name of the column containing the vectors, by default "data"

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the nearest neighbors for each query id. The
            DataFrame will include additional columns "query_index", and "_distance".
            "query_index" column indicates the index of the query vector in the
            input list, and "_distance" column shows the distance to the neighbor.
        """

        self.connect()

        ids = [ids] if isinstance(ids, str) else list(ids)

        found = self.get_by_id(ids, column=column)

        missing = [i for i in ids if i not in found]
        if missing:
            raise KeyError(f"Ids not found: {missing}")

        # Stack vectors in the same order as ids so query_index i corresponds to ids[i]
        queries = np.stack([found[i] for i in ids])

        # Ask for one extra hit per query, since each query normally matches itself
        return self.search_by_vector(queries, k=k, column=column)

    def search_by_vector(self, vector, k: int = 5, column: str = "data"):
        """Find the k nearest neighbors of each query vector. The query vectors
        do not need to be present in the dataset.

        Parameters
        ----------
        vector : np.ndarray
            The query vector(s) to find nearest neighbors for.
        k : int, optional
            The number of nearest neighbors to return, by default 5
        column : str, optional
            The name of the column containing the vectors, by default "data"

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the nearest neighbors for each query id. The
            DataFrame will include additional columns "query_index", and "_distance".
            "query_index" column indicates the index of the query vector in the
            input list, and "_distance" column shows the distance to the neighbor.
        """

        self.connect()
        self._check_column_exists(column)

        ret_val = self.table.search(np.atleast_2d(vector), vector_column_name=column).limit(k).to_pandas()

        # LanceDB omits query_index for a single query vector; add it so callers
        # always get the same columns
        if "query_index" not in ret_val.columns:
            ret_val.insert(0, "query_index", 0)

        return ret_val

    def get_by_id(self, ids: list[str], column: str = "data") -> dict[str, np.ndarray]:
        """Fetch the stored vectors for the given ids. Each of the provided ids
        must be present in the "object_id" column of the dataset.

        This function is primarily meant for internal use, but can be used to
        retrieve the vectors for specific ids if needed.

        Parameters
        ----------
        ids : list[str]
            The list of ids to fetch vectors for.
        column : str, optional
            The name of the column containing vectors, by default "data"

        Returns
        -------
        dict[str, np.ndarray]
            Maps id to a vector
        """

        self.connect()
        self._check_column_exists(column)

        if not ids:
            return {}

        # Since this isn't a private method, we'll ensure the input is a list.
        if not isinstance(ids, list):
            ids = [ids]

        # Escape single quotes for the SQL-style filter expression
        quoted = ", ".join("'" + str(i).replace("'", "''") + "'" for i in ids)

        table = (
            self.table.search()  # no query vector => plain scan with a filter
            .where(f"object_id IN ({quoted})", prefilter=True)
            .select(["object_id", column])
            .limit(len(ids))
            .to_arrow()
        )

        # Zero-copy flatten of the fixed-size-list column into one (n, dim) array
        col = table[column].combine_chunks()
        if pa.types.is_fixed_size_list(col.type):
            vectors = col.values.to_numpy(zero_copy_only=False).reshape(len(col), col.type.list_size)
        else:
            vectors = np.stack(col.to_pylist())

        return dict(zip(table["object_id"].to_pylist(), vectors))
