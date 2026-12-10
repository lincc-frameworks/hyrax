import logging
from pathlib import Path
from typing import Union

from hyrax.vector_dbs.lancedb_impl import LanceDB
from hyrax.verbs.verb_registry import Verb, hyrax_verb

logger = logging.getLogger(__name__)


@hyrax_verb
class CreateIndex(Verb):
    """Verb to create a vector index for the embeddings in a Lance dataset."""

    cli_name = "create_index"
    add_parser_kwargs = {}
    description = "Create a vector index for the embeddings the Lance dataset"

    @staticmethod
    def setup_parser(parser):
        """Setup the argument parser for the create_index verb."""
        parser.add_argument(
            "-i",
            "--input-dir",
            type=str,
            required=False,
            default=None,
            help="Directory containing the inference results dataset",
        )
        parser.add_argument(
            "--column", type=str, required=False, default="data", help="Column name for the embeddings"
        )

    def run_cli(self, args=None):
        """Run the create_index verb from the command line arguments."""
        if args is None:
            import sys

            args = sys.argv[1:]

        input_dir = args.input_dir
        column = args.column

        self.run(input_dir, column)

    def run(self, input_dir: Union[Path, str] | None = None, column: str = "data"):
        """
        Create a vector index for the embeddings in the specified Lance dataset column.

        Parameters
        ----------
        input_dir : str or Path
            The directory containing the inference results dataset. Defaults to
            the most recent infer results directory.
        column : str
            The name of the column containing the embeddings. Defaults to "data".
        """
        from hyrax.config_utils import find_most_recent_results_dir
        from hyrax.context import update_context

        config = self.config

        # Attempt to find the directory containing inference results. Check for
        # the --input-dir argument first, then check the config file for
        # vector_db.infer_results_dir, and finally check for the most recent
        # results directory.
        infer_results_dir = None
        if input_dir is not None:
            infer_results_dir = input_dir
        elif config["vector_db"]["infer_results_dir"]:
            infer_results_dir = config["vector_db"]["infer_results_dir"]
        else:
            infer_results_dir = find_most_recent_results_dir(config, "infer")

        if infer_results_dir is None:
            raise RuntimeError("Must define infer_results_dir in the [vector_db] section of hyrax config.")

        inference_results_path = Path(infer_results_dir).resolve()
        if not inference_results_path.is_dir():
            raise RuntimeError(f"Input directory {inference_results_path} does not exist.")

        update_context(
            results_dir=inference_results_path,
            verb="create_index",
            config=config,
        )

        # Create and return the vector database
        LanceDB(config).create(column)
        logger.info(f"Finished creating vector index for column `{column}`.")
