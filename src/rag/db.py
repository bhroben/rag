"""Vector database module for RAG application.

This module provides classes and functions for managing vector databases
using Chroma, including initialization, document indexing, and similarity
search.
"""

import logging
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .conf import RAGConfig, default_config

logger = logging.getLogger(__name__)


class VectorDatabase:
    """Vector database manager using Chroma.

    This class provides a high-level interface for managing a vector database
    using Chroma, including document indexing and similarity search
    capabilities with performance optimizations.
    """

    def __init__(self, embeddings: Embeddings, config: Optional[RAGConfig] = None) -> None:
        """Initialize the vector database.

        Args:
            embeddings: Embedding function to use for vectorization.
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or default_config
        self.embeddings = embeddings
        self._vector_store: Optional[Chroma] = None
        self._collection_cache: Optional[int] = None
        self._cache_timeout = 300  # 5 minutes cache timeout

    @contextmanager
    def _performance_monitor(self, operation: str):
        """Context manager to monitor operation performance."""
        start_time = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - start_time
            logger.debug(f"{operation} completed in {elapsed:.2f}s")

    def get_vector_store(self) -> Chroma:
        """Get or create the vector store instance.

        Returns:
            Chroma: The initialized vector store instance.
        """
        if self._vector_store is None:
            with self._performance_monitor("Vector store initialization"):
                vector_config = self.config.get_vector_store_config()
                self._vector_store = Chroma(
                    collection_name=vector_config["collection_name"],
                    embedding_function=self.embeddings,
                    persist_directory=vector_config["persist_directory"],
                )
                logger.info(
                    f"Initialized vector store with collection: {vector_config['collection_name']}"
                )
        return self._vector_store

    def add_documents(
        self, documents: List[Document], ids: Optional[List[str]] = None, batch_size: int = 100
    ) -> List[str]:
        """Add documents to the vector store with batch processing.

        Args:
            documents: List of documents to add.
            ids: Optional list of document IDs. If None, auto-generated.
            batch_size: Size of batches for processing large document sets.

        Returns:
            List[str]: List of document IDs that were added.

        Raises:
            ValueError: If documents list is empty.
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")

        vector_store = self.get_vector_store()
        all_ids = []

        try:
            with self._performance_monitor(f"Adding {len(documents)} documents"):
                # Process in batches for better performance
                for i in range(0, len(documents), batch_size):
                    batch_docs = documents[i : i + batch_size]
                    batch_ids = ids[i : i + batch_size] if ids else None

                    added_ids = vector_store.add_documents(documents=batch_docs, ids=batch_ids)
                    all_ids.extend(added_ids)

                    logger.debug(
                        f"Processed batch {i // batch_size + 1}: {len(batch_docs)} documents"
                    )

                # Invalidate cache
                self._collection_cache = None
                logger.info(f"Successfully added {len(documents)} documents")
                return all_ids

        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise

    def similarity_search(
        self, query: str, k: int = 4, filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """Perform similarity search in the vector store.

        Args:
            query: Query string to search for.
            k: Number of documents to return.
            filter: Optional metadata filter.

        Returns:
            List[Document]: List of most similar documents.

        Raises:
            ValueError: If query is empty.
        """
        if not query.strip():
            raise ValueError("Query cannot be empty")

        vector_store = self.get_vector_store()

        try:
            results = vector_store.similarity_search(query, k=k, filter=filter)
            logger.debug(f"Found {len(results)} documents for query: {query}")
            return results
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            raise

    def similarity_search_with_score(
        self, query: str, k: int = 4, filter: Optional[Dict[str, Any]] = None
    ) -> List[tuple[Document, float]]:
        """Perform similarity search with relevance scores.

        Args:
            query: Query string to search for.
            k: Number of documents to return.
            filter: Optional metadata filter.

        Returns:
            List[tuple[Document, float]]: List of (document, score) tuples.
        """
        if not query.strip():
            raise ValueError("Query cannot be empty")

        vector_store = self.get_vector_store()

        try:
            results = vector_store.similarity_search_with_score(query, k=k, filter=filter)
            logger.debug(f"Found {len(results)} documents with scores for query: {query}")
            return results
        except Exception as e:
            logger.error(f"Similarity search with score failed: {e}")
            raise

    def delete_documents(self, ids: List[str]) -> None:
        """Delete documents from the vector store.

        Args:
            ids: List of document IDs to delete.

        Raises:
            ValueError: If ids list is empty.
        """
        if not ids:
            raise ValueError("IDs list cannot be empty")

        vector_store = self.get_vector_store()

        try:
            vector_store.delete(ids=ids)
            logger.info(f"Successfully deleted {len(ids)} documents")
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            raise

    def get_collection_count(self) -> int:
        """Get the number of documents in the collection.

        Returns:
            int: Number of documents in the collection.
        """
        vector_store = self.get_vector_store()
        try:
            # Note: This depends on Chroma's implementation
            collection = vector_store._collection
            return collection.count()
        except Exception as e:
            logger.error(f"Failed to get collection count: {e}")
            return 0
