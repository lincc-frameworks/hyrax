import logging
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Union

from hyrax.vector_dbs.lancedb_impl import LanceDB
from hyrax.verbs.verb_registry import Verb, hyrax_verb

logger = logging.getLogger(__name__)


@hyrax_verb
class QueryIndex(Verb):
    """Verb to query a vector database with inference results."""

    cli_name = "query_index"
    add_parser_kwargs = {}
    description = "Connection to vector database for querying."

    @staticmethod
    def setup_parser(parser: ArgumentParser):
        """Stub parser setup for the query_index verb."""
        logger.error("Database connection is not supported from the command line.")

    def run_cli(self, args: Namespace | None = None):
        """Stub CLI implementation"""
        logger.error("Database connection is not supported from the command line.")

    def run(self, database_dir: Union[Path, str] | None = None):
        """Create a connection to the vector database for interactive queries.

        Parameters
        ----------
        database_dir : str or Path, Optional
            The directory containing the database that will be connected to.
            If None, attempt to connect to the most recently created `...-vector-db-...`
            directory. If specified, it can point to either an empty directory
            or a directory containing an existing vector database. If the latter, the
            database will be updated with the new vectors.
        """
        from hyrax.config_utils import find_most_recent_results_dir
        from hyrax.context import update_context

        config = self.config

        # Attempt to find the directory containing the vector database. Check for
        # the database_dir argument first, then check the config file for
        # vector_db.vector_db_dir, and finally check for the most recently
        # created vector-db directory.
        vector_db_dir = None
        if database_dir is not None:
            vector_db_dir = database_dir
        elif config["vector_db"]["vector_db_dir"]:
            vector_db_dir = config["vector_db"]["vector_db_dir"]
        else:
            vector_db_dir = find_most_recent_results_dir(config, "vector-db")

        vector_db_path = Path(vector_db_dir).resolve()
        if not vector_db_path.is_dir():
            raise RuntimeError(
                f"Database directory {str(vector_db_path)} does not exist. \
                    Have you run `hyrax.save_to_database(output_dir={vector_db_path})`?"
            )

        # Point the run context at the database directory so the database can find
        # it. The database holds on to this context, so the connection we hand back
        # keeps working after this run ends and later verbs start their own.
        update_context(results_dir=vector_db_path)

        # Create an instance of the vector database class for the connection
        return LanceDB(config)
