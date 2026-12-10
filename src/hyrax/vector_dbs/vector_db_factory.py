import logging
from typing import Union

from hyrax.vector_dbs.vector_db_interface import VectorDB

logger = logging.getLogger(__name__)


def vector_db_factory(config: dict) -> Union[VectorDB, None]:
    """Factory method to create a database object.

    The database directory comes from the Hyrax run context, so point the context
    at it with :func:`hyrax.context.update_context` before calling this.
    """

    # if the vector_db name is `False`, return None
    if not config["vector_db"]["name"]:
        return None

    vector_db_name = config["vector_db"]["name"]

    if vector_db_name == "chromadb":
        from hyrax.vector_dbs.chromadb_impl import ChromaDB

        logger.warning("ChromaDB will be deprecated in a future release. Please use `lance` instead.")
        return ChromaDB(config)
    elif vector_db_name == "qdrant":
        from hyrax.vector_dbs.qdrantdb_impl import QdrantDB

        logger.warning("QdrantDB will be deprecated in a future release. Please use `lance` instead.")
        return QdrantDB(config)
    elif vector_db_name == "lance":
        from hyrax.vector_dbs.lancedb_impl import LanceDB

        return LanceDB(config)
    else:
        return None
