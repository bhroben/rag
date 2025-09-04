"""Main entry point for the RAG application.

This module provides the main interface for running the RAG
(Retrieval-Augmented Generation) application, including command-line
interface and example usage.
"""

import argparse
import logging
import sys
from typing import Optional

from .conf import RAGConfig, default_config
from .db import VectorDatabase
from .graph import RAGWorkflow, AnswerWithSources
from .parsers import EmbeddingManager, DocumentProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


class RAGApplication:
    """Main RAG application class.

    This class orchestrates all components of the RAG system and provides
    a high-level interface for running queries and managing the system.
    """

    def __init__(self, config: Optional[RAGConfig] = None) -> None:
        """Initialize the RAG application.

        Args:
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or default_config
        self.embedding_manager = EmbeddingManager(self.config)
        self.vector_db = VectorDatabase(self.embedding_manager.get_embeddings(), self.config)
        self.workflow = RAGWorkflow(self.vector_db, self.config)
        self.document_processor = DocumentProcessor(self.config)

        logger.info("RAG application initialized successfully")

    def setup_database(self, force_reload: bool = False) -> None:
        """Setup the vector database with documents.

        Args:
            force_reload: If True, reload documents even if database exists.
        """
        try:
            # Check if database already has documents
            count = self.vector_db.get_collection_count()

            if count > 0 and not force_reload:
                logger.info(f"Database already contains {count} documents")
                return

            logger.info("Setting up database with configured documentation...")

            # Use configured website sources (defaults to pandas)
            if self.config.website_configs:
                documents = self.document_processor.process_websites(
                    self.config.website_configs
                )
            else:
                # Fallback: import pandas config if no configs are set
                from .conf import PANDAS_CONFIG
                logger.info(
                    "No website configs found, using pandas documentation as default"
                )
                documents = self.document_processor.process_websites(
                    [PANDAS_CONFIG]
                )

            if not documents:
                logger.warning("No documents were processed")
                return

            # Generate IDs and add documents
            ids = self.document_processor.generate_document_ids(len(documents))
            self.vector_db.add_documents(documents, ids)

            logger.info(f"Database setup complete with {len(documents)} documents")

        except Exception as e:
            logger.error(f"Failed to setup database: {e}")
            raise

    def query(self, question: str) -> AnswerWithSources:
        """Execute a RAG query.

        Args:
            question: The question to answer.

        Returns:
            AnswerWithSources: The generated answer with sources.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty")

        logger.info(f"Processing query: {question}")

        try:
            result = self.workflow.invoke(question)
            logger.info("Query processed successfully")
            return result
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            raise

    def interactive_mode(self) -> None:
        """Run the application in interactive mode."""
        print("RAG Application - Interactive Mode")
        print("Type 'quit' or 'exit' to stop")
        print("-" * 50)

        while True:
            try:
                question = input("\nEnter your question: ").strip()

                if question.lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break

                if not question:
                    print("Please enter a valid question.")
                    continue

                result = self.query(question)

                print(f"\nAnswer: {result.answer}")
                if result.sources:
                    print("\nSources:")
                    for i, source in enumerate(result.sources[:3], 1):
                        print(f"  {i}. {source}")

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")

    def run_example(self) -> None:
        """Run example queries to demonstrate the system."""
        example_questions = [
            "How can I access a database with pandas?",
            "What is DataFrame in pandas?",
            "How do I read a CSV file with pandas?",
            "How to handle missing data in pandas?",
        ]

        print("Running example queries...")
        print("=" * 50)

        for i, question in enumerate(example_questions, 1):
            print(f"\nExample {i}: {question}")
            print("-" * 30)

            try:
                result = self.query(question)
                print(f"Answer: {result.answer}")

                if result.sources:
                    print(f"Sources: {len(result.sources)} documents")

            except Exception as e:
                print(f"Error: {e}")


def create_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser.

    Returns:
        argparse.ArgumentParser: Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="RAG (Retrieval-Augmented Generation) Application"
    )

    parser.add_argument("--question", "-q", type=str, help="Question to ask the RAG system")

    parser.add_argument("--interactive", "-i", action="store_true", help="Run in interactive mode")

    parser.add_argument(
        "--setup-db", action="store_true", help="Setup the vector database with documents"
    )

    parser.add_argument(
        "--force-reload", action="store_true", help="Force reload of documents into database"
    )

    parser.add_argument("--example", action="store_true", help="Run example queries")

    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    return parser


def main() -> None:
    """Main entry point for the application."""
    parser = create_parser()
    args = parser.parse_args()

    # Configure logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Initialize application
        app = RAGApplication()

        # Setup database if requested
        if args.setup_db:
            app.setup_database(force_reload=args.force_reload)
            return

        # Ensure database is setup
        app.setup_database()

        # Handle different modes
        if args.interactive:
            app.interactive_mode()
        elif args.example:
            app.run_example()
        elif args.question:
            result = app.query(args.question)
            print(f"\nQuestion: {args.question}")
            print(f"Answer: {result.answer}")
            if result.sources:
                print(f"\nSources:")
                for i, source in enumerate(result.sources[:3], 1):
                    print(f"  {i}. {source}")
        else:
            # Default to interactive mode
            app.interactive_mode()

    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Application error: {e}")
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
