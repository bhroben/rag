"""Configuration module for RAG application.

This module contains configuration settings, prompts, and other constants
used throughout the RAG (Retrieval-Augmented Generation) application.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse


@dataclass
class WebsiteConfig:
    """Configuration for a specific website to scrape.

    This class defines how to scrape documentation from a specific website,
    including URL patterns, filtering rules, and metadata.
    """

    name: str
    base_url: str
    url_patterns: List[str] = field(default_factory=list)
    exclude_patterns: List[str] = field(default_factory=list)
    max_pages: Optional[int] = None
    custom_headers: Optional[Dict[str, str]] = field(default_factory=dict)
    follow_external_links: bool = False

    def __post_init__(self):
        """Validate configuration after initialization."""
        if not self.name:
            raise ValueError("Website name cannot be empty")
        if not self.base_url:
            raise ValueError("Base URL cannot be empty")

        # Validate URL format
        try:
            parsed = urlparse(self.base_url)
            if not parsed.scheme or not parsed.netloc:
                raise ValueError(f"Invalid base URL format: {self.base_url}")
        except Exception as e:
            raise ValueError(f"Invalid base URL: {e}")

        # Validate max_pages is positive
        if self.max_pages is not None and self.max_pages <= 0:
            raise ValueError("max_pages must be positive")

    def is_url_allowed(self, url: str) -> bool:
        """Check if URL is allowed based on patterns.

        Args:
            url: URL to check.

        Returns:
            bool: True if URL is allowed.
        """
        # Check exclude patterns first
        for pattern in self.exclude_patterns:
            if pattern.replace("*", "") in url:
                return False

        # If no include patterns, allow all
        if not self.url_patterns:
            return True

        # Check include patterns
        for pattern in self.url_patterns:
            if pattern.replace("*", "") in url:
                return True

        return False


@dataclass
class RAGConfig:
    """Configuration class for RAG application settings.

    This class encapsulates all configuration parameters used by the RAG
    system, including prompts, model settings, and other configurable options.
    """

    # Prompt templates
    rag_prompt_template: str = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the "
        "question. If you don't know the answer, just say that you don't "
        "know. Use three sentences maximum and keep the answer concise.\n"
        "Question: {question}\n"
        "Context: {context}\n"
        "Answer:"
    )

    # Vector store settings
    collection_name: str = "rag_collection"
    persist_directory: str = "./chroma_langchain_db"

    # Text splitting settings
    chunk_size: int = 1000
    chunk_overlap: int = 100

    # Embedding model settings
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # LLM settings
    llm_model: str = "gemini-2.5-flash"
    llm_provider: str = "google_genai"
    
    # Ollama settings (alternative to Google Gemini)
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"
    
    # OpenAI settings (alternative to Google Gemini)
    openai_model: str = "gpt-4o-mini"
    openai_api_key: Optional[str] = None

    # Document processing settings
    max_concurrent_requests: int = 10
    request_timeout: int = 30
    retry_attempts: int = 3

    # Supported file types
    supported_file_types: List[str] = field(
        default_factory=lambda: [".pdf", ".txt", ".md", ".html", ".htm"]
    )

    # Website configurations
    website_configs: List[WebsiteConfig] = field(default_factory=list)

    def get_prompt_template(self) -> str:
        """Get the RAG prompt template.

        Returns:
            str: The formatted prompt template for RAG queries.
        """
        return self.rag_prompt_template

    def get_vector_store_config(self) -> Dict[str, Any]:
        """Get vector store configuration.

        Returns:
            Dict[str, Any]: Configuration dictionary for vector store
                initialization.
        """
        return {
            "collection_name": self.collection_name,
            "persist_directory": self.persist_directory,
        }

    def get_text_splitter_config(self) -> Dict[str, int]:
        """Get text splitter configuration.

        Returns:
            Dict[str, int]: Configuration for text splitting parameters.
        """
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap
        }

    def add_website_config(self, website_config: WebsiteConfig) -> None:
        """Add a website configuration.

        Args:
            website_config: Website configuration to add.
        """
        if not isinstance(website_config, WebsiteConfig):
            raise TypeError("Expected WebsiteConfig instance")
        self.website_configs.append(website_config)

    def get_website_config(self, name: str) -> Optional[WebsiteConfig]:
        """Get website configuration by name.

        Args:
            name: Name of the website configuration.

        Returns:
            Optional[WebsiteConfig]: Website configuration if found.
        """
        for config in self.website_configs:
            if config.name == name:
                return config
        return None

    def is_supported_file_type(self, file_path: str) -> bool:
        """Check if file type is supported.

        Args:
            file_path: Path to the file.

        Returns:
            bool: True if file type is supported.
        """
        from pathlib import Path

        suffix = Path(file_path).suffix.lower()
        return suffix in self.supported_file_types

    def update_config(self, **kwargs: Any) -> None:
        """Update configuration parameters.

        Args:
            **kwargs: Keyword arguments for configuration parameters to update.
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown configuration parameter: {key}")


# Predefined website configurations
PANDAS_CONFIG = WebsiteConfig(
    name="pandas",
    base_url="https://pandas.pydata.org/docs/reference/",
    url_patterns=[
        "https://pandas.pydata.org/docs/reference/*",
        "https://pandas.pydata.org/pandas-docs/stable/reference/*",
    ],
    exclude_patterns=[
        "*#*",  # Exclude anchor links
        "*.pdf",  # Exclude PDF downloads
        "*download*",  # Exclude download pages
    ],
    max_pages=500,
)

PYTORCH_CONFIG = WebsiteConfig(
    name="pytorch",
    base_url="https://pytorch.org/docs/stable/",
    url_patterns=[
        "https://pytorch.org/docs/stable/*",
    ],
    exclude_patterns=["*#*", "*.pdf", "*_images/*", "*_static/*"],
    max_pages=800,
)

SKLEARN_CONFIG = WebsiteConfig(
    name="scikit-learn",
    base_url="https://scikit-learn.org/stable/api/",
    url_patterns=[
        "https://scikit-learn.org/stable/api/*",
    ],
    exclude_patterns=["*#*", "*.pdf", "*_images/*", "*_static/*"],
    max_pages=600,
)

NUMPY_CONFIG = WebsiteConfig(
    name="numpy",
    base_url="https://numpy.org/doc/stable/reference/",
    url_patterns=[
        "https://numpy.org/doc/stable/reference/*",
    ],
    exclude_patterns=["*#*", "*.pdf", "*_images/*", "*_static/*"],
    max_pages=400,
)

# Default configuration with pandas
default_config = RAGConfig()
default_config.add_website_config(PANDAS_CONFIG)

# Configuration with multiple ML libraries
ml_config = RAGConfig(collection_name="ml_docs")
ml_config.add_website_config(PANDAS_CONFIG)
ml_config.add_website_config(PYTORCH_CONFIG)
ml_config.add_website_config(SKLEARN_CONFIG)
ml_config.add_website_config(NUMPY_CONFIG)


# Helper functions to create configurations for different LLM providers
def create_gemini_config(collection_name: str = "rag_collection") -> RAGConfig:
    """Create a configuration for Google Gemini LLM.
    
    Args:
        collection_name: Name for the vector database collection.
        
    Returns:
        RAGConfig: Configuration set up for Gemini.
    """
    return RAGConfig(
        collection_name=collection_name,
        llm_model="gemini-2.5-flash",
        llm_provider="google_genai"
    )


def create_ollama_config(
    collection_name: str = "rag_collection",
    ollama_model: str = "llama3.2",
    ollama_base_url: str = "http://localhost:11434"
) -> RAGConfig:
    """Create a configuration for Ollama LLM.
    
    Args:
        collection_name: Name for the vector database collection.
        ollama_model: Name of the Ollama model to use.
        ollama_base_url: Base URL for Ollama server.
        
    Returns:
        RAGConfig: Configuration set up for Ollama.
    """
    return RAGConfig(
        collection_name=collection_name,
        llm_provider="ollama",
        ollama_model=ollama_model,
        ollama_base_url=ollama_base_url
    )


def create_openai_config(
    collection_name: str = "rag_collection",
    openai_model: str = "gpt-4o-mini",
    openai_api_key: Optional[str] = None
) -> RAGConfig:
    """Create a configuration for OpenAI LLM.
    
    Args:
        collection_name: Name for the vector database collection.
        openai_model: Name of the OpenAI model to use.
        openai_api_key: OpenAI API key. If None, will try environment.
        
    Returns:
        RAGConfig: Configuration set up for OpenAI.
    """
    return RAGConfig(
        collection_name=collection_name,
        llm_provider="openai",
        llm_model=openai_model,
        openai_model=openai_model,
        openai_api_key=openai_api_key
    )
