"""RAG (Retrieval-Augmented Generation) Application Package.

This package provides a complete implementation of a RAG system using
LangChain, Chroma vector database, and various document processing utilities.

Main Components:
- RAGApplication: Main application interface
- RAGWorkflow: LangGraph-based workflow orchestrator
- VectorDatabase: Chroma vector database manager
- DocumentProcessor: Web scraping and document processing
- RAGConfig: Configuration management

Example Usage:
    ```python
    from rag import RAGApplication

    # Initialize and setup the application
    app = RAGApplication()
    app.setup_database()

    # Query the system
    result = app.query("How can I read a CSV file with pandas?")
    print(result.answer)
    ```
"""

from .conf import RAGConfig, default_config
from .db import VectorDatabase
from .graph import AnswerWithSources, RAGState, RAGWorkflow
from .main import RAGApplication
from .parsers import (
    DocumentProcessor,
    DocumentSplitter,
    EmbeddingManager,
    WebScraper,
    create_document_splitter,
    create_embeddings,
)

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Public API
__all__ = [
    # Main application
    "RAGApplication",
    # Core components
    "RAGWorkflow",
    "VectorDatabase",
    "DocumentProcessor",
    # Configuration
    "RAGConfig",
    "default_config",
    # Models and types
    "AnswerWithSources",
    "RAGState",
    # Utilities
    "EmbeddingManager",
    "DocumentSplitter",
    "WebScraper",
    "create_embeddings",
    "create_document_splitter",
    # Package metadata
    "__version__",
    "__author__",
    "__email__",
]
