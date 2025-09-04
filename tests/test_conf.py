"""Test configuration settings."""

import pytest
from unittest.mock import patch
from pathlib import Path

from src.rag.conf import (
    RAGConfig,
    WebsiteConfig,
    PANDAS_CONFIG,
    PYTORCH_CONFIG,
    SKLEARN_CONFIG,
    NUMPY_CONFIG,
    default_config,
    ml_config
)


class TestWebsiteConfig:
    """Test WebsiteConfig class."""
    
    def test_website_config_creation(self):
        """Test creating a WebsiteConfig."""
        config = WebsiteConfig(
            name="test",
            base_url="https://example.com",
            url_patterns=["https://example.com/*"],
            exclude_patterns=["*#*"],
            max_pages=100
        )
        
        assert config.name == "test"
        assert config.base_url == "https://example.com"
        assert config.url_patterns == ["https://example.com/*"]
        assert config.exclude_patterns == ["*#*"]
        assert config.max_pages == 100
    
    def test_website_config_validation(self):
        """Test WebsiteConfig validation."""
        # Empty name should raise error
        with pytest.raises(ValueError, match="Website name cannot be empty"):
            WebsiteConfig(name="", base_url="https://example.com")
        
        # Empty base_url should raise error
        with pytest.raises(ValueError, match="Base URL cannot be empty"):
            WebsiteConfig(name="test", base_url="")
    
    def test_website_config_defaults(self):
        """Test WebsiteConfig default values."""
        config = WebsiteConfig(name="test", base_url="https://example.com")
        
        assert config.url_patterns == []
        assert config.exclude_patterns == []
        assert config.max_pages is None
        assert config.custom_headers == {}
        assert config.follow_external_links is False


class TestRAGConfig:
    """Test RAGConfig class."""
    
    def test_rag_config_creation(self):
        """Test creating a RAGConfig."""
        config = RAGConfig()
        
        assert config.collection_name == "rag_collection"
        assert config.persist_directory == "./chroma_langchain_db"
        assert config.chunk_size == 1000
        assert config.chunk_overlap == 100
        assert config.embedding_model_name == "all-MiniLM-L6-v2"
        assert config.llm_model == "gemini-2.5-flash"
        assert config.llm_provider == "google_genai"
    
    def test_get_prompt_template(self):
        """Test getting prompt template."""
        config = RAGConfig()
        template = config.get_prompt_template()
        
        assert "assistant for question-answering tasks" in template
        assert "{question}" in template
        assert "{context}" in template
    
    def test_get_vector_store_config(self):
        """Test getting vector store config."""
        config = RAGConfig()
        vs_config = config.get_vector_store_config()
        
        assert vs_config["collection_name"] == "rag_collection"
        assert vs_config["persist_directory"] == "./chroma_langchain_db"
    
    def test_get_text_splitter_config(self):
        """Test getting text splitter config."""
        config = RAGConfig()
        splitter_config = config.get_text_splitter_config()
        
        assert splitter_config["chunk_size"] == 1000
        assert splitter_config["chunk_overlap"] == 100
    
    def test_add_website_config(self):
        """Test adding website config."""
        config = RAGConfig()
        website_config = WebsiteConfig(name="test", base_url="https://example.com")
        
        config.add_website_config(website_config)
        assert len(config.website_configs) == 1
        assert config.website_configs[0] == website_config
        
        # Test invalid type
        with pytest.raises(TypeError, match="Expected WebsiteConfig instance"):
            config.add_website_config("invalid")
    
    def test_get_website_config(self):
        """Test getting website config by name."""
        config = RAGConfig()
        website_config = WebsiteConfig(name="test", base_url="https://example.com")
        config.add_website_config(website_config)
        
        # Test existing config
        found_config = config.get_website_config("test")
        assert found_config == website_config
        
        # Test non-existing config
        not_found = config.get_website_config("nonexistent")
        assert not_found is None
    
    def test_is_supported_file_type(self):
        """Test checking supported file types."""
        config = RAGConfig()
        
        assert config.is_supported_file_type("test.pdf") is True
        assert config.is_supported_file_type("test.txt") is True
        assert config.is_supported_file_type("test.md") is True
        assert config.is_supported_file_type("test.html") is True
        assert config.is_supported_file_type("test.htm") is True
        assert config.is_supported_file_type("test.docx") is False
        assert config.is_supported_file_type("test.exe") is False
    
    def test_update_config(self):
        """Test updating config parameters."""
        config = RAGConfig()
        
        config.update_config(chunk_size=500, llm_model="gpt-4")
        assert config.chunk_size == 500
        assert config.llm_model == "gpt-4"
        
        # Test invalid parameter
        with pytest.raises(ValueError, match="Unknown configuration parameter"):
            config.update_config(invalid_param="value")


class TestPredefinedConfigs:
    """Test predefined configurations."""
    
    def test_pandas_config(self):
        """Test pandas configuration."""
        assert PANDAS_CONFIG.name == "pandas"
        assert "pandas.pydata.org" in PANDAS_CONFIG.base_url
        assert len(PANDAS_CONFIG.url_patterns) > 0
        assert len(PANDAS_CONFIG.exclude_patterns) > 0
        assert PANDAS_CONFIG.max_pages == 500
    
    def test_pytorch_config(self):
        """Test PyTorch configuration."""
        assert PYTORCH_CONFIG.name == "pytorch"
        assert "pytorch.org" in PYTORCH_CONFIG.base_url
        assert len(PYTORCH_CONFIG.url_patterns) > 0
        assert PYTORCH_CONFIG.max_pages == 800
    
    def test_sklearn_config(self):
        """Test scikit-learn configuration."""
        assert SKLEARN_CONFIG.name == "scikit-learn"
        assert "scikit-learn.org" in SKLEARN_CONFIG.base_url
        assert len(SKLEARN_CONFIG.url_patterns) > 0
        assert SKLEARN_CONFIG.max_pages == 600
    
    def test_numpy_config(self):
        """Test NumPy configuration."""
        assert NUMPY_CONFIG.name == "numpy"
        assert "numpy.org" in NUMPY_CONFIG.base_url
        assert len(NUMPY_CONFIG.url_patterns) > 0
        assert NUMPY_CONFIG.max_pages == 400
    
    def test_default_config(self):
        """Test default configuration."""
        assert len(default_config.website_configs) == 1
        assert default_config.website_configs[0].name == "pandas"
    
    def test_ml_config(self):
        """Test ML configuration."""
        assert ml_config.collection_name == "ml_docs"
        assert len(ml_config.website_configs) == 4
        
        config_names = [config.name for config in ml_config.website_configs]
        assert "pandas" in config_names
        assert "pytorch" in config_names
        assert "scikit-learn" in config_names
        assert "numpy" in config_names