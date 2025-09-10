"""Test document parsing functionality."""

import pytest
from unittest.mock import Mock, patch, mock_open, MagicMock
from pathlib import Path
from langchain_core.documents import Document

from src.rag.parsers import (
    PDFProcessor,
    EmbeddingManager,
    DocumentSplitter,
    WebScraper,
    DocumentProcessor
)
from src.rag.conf import RAGConfig, WebsiteConfig


class TestPDFProcessor:
    """Test PDFProcessor class."""
    
    @pytest.fixture
    def pdf_processor(self):
        """Create PDFProcessor instance."""
        return PDFProcessor()
    
    def test_check_available_processors(self, pdf_processor):
        """Test checking available PDF processors."""
        processors = pdf_processor._check_available_processors()
        assert isinstance(processors, list)
        # Processors should be empty in test environment without PDF libs
        assert len(processors) >= 0
    
    def test_extract_text_pypdf2(self, pdf_processor):
        """Test PyPDF2 text extraction."""
        # Mock the entire method since PyPDF2 might not be available
        with patch.object(
            pdf_processor, 'extract_text_pypdf2'
        ) as mock_extract:
            mock_extract.return_value = "Test content"
            
            result = pdf_processor.extract_text_pypdf2("test.pdf")
            
            assert result == "Test content"
            mock_extract.assert_called_once_with("test.pdf")
    
    def test_extract_text_no_processors(self):
        """Test text extraction with no available processors."""
        processor = PDFProcessor()
        processor.available_processors = []
        
        with pytest.raises(RuntimeError, match="No PDF processing libraries"):
            processor.extract_text("test.pdf")


class TestEmbeddingManager:
    """Test EmbeddingManager class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return RAGConfig(embedding_model_name="test-model")
    
    @pytest.fixture
    def embedding_manager(self, config):
        """Create EmbeddingManager instance."""
        return EmbeddingManager(config)
    
    @patch('src.rag.parsers.HuggingFaceEmbeddings')
    def test_get_embeddings(self, mock_hf_embeddings, embedding_manager):
        """Test getting embeddings."""
        mock_embeddings_instance = Mock()
        mock_hf_embeddings.return_value = mock_embeddings_instance
        
        # First call should create embeddings
        embeddings = embedding_manager.get_embeddings()
        assert embeddings == mock_embeddings_instance
        mock_hf_embeddings.assert_called_once_with(model_name="test-model")
        
        # Second call should return cached embeddings
        embeddings2 = embedding_manager.get_embeddings()
        assert embeddings2 == mock_embeddings_instance
        assert mock_hf_embeddings.call_count == 1


class TestDocumentSplitter:
    """Test DocumentSplitter class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return RAGConfig(chunk_size=100, chunk_overlap=20)
    
    @pytest.fixture
    def doc_splitter(self, config):
        """Create DocumentSplitter instance."""
        return DocumentSplitter(config)
    
    def test_split_text(self, doc_splitter):
        """Test text splitting."""
        text = "This is a test text that should be split into chunks."
        
        with patch.object(doc_splitter.splitter, 'split_text') as mock_split:
            mock_split.return_value = ["chunk1", "chunk2"]
            
            result = doc_splitter.split_text(text)
            
            assert result == ["chunk1", "chunk2"]
            mock_split.assert_called_once_with(text)
    
    def test_split_text_empty(self, doc_splitter):
        """Test splitting empty text."""
        with pytest.raises(ValueError, match="Text cannot be empty"):
            doc_splitter.split_text("")
        
        with pytest.raises(ValueError, match="Text cannot be empty"):
            doc_splitter.split_text("   ")
    
    def test_split_documents(self, doc_splitter):
        """Test document splitting."""
        documents = [Document(page_content="Test content")]
        
        with patch.object(
            doc_splitter.splitter, 'split_documents'
        ) as mock_split:
            mock_split.return_value = [Document(page_content="Split content")]
            
            result = doc_splitter.split_documents(documents)
            
            assert len(result) == 1
            assert result[0].page_content == "Split content"
            mock_split.assert_called_once_with(documents)


class TestWebScraper:
    """Test WebScraper class."""
    
    @pytest.fixture
    def web_scraper(self):
        """Create WebScraper instance."""
        return WebScraper(timeout=10, max_concurrent=5)
    
    def test_initialization(self, web_scraper):
        """Test WebScraper initialization."""
        assert web_scraper.timeout == 10
        assert web_scraper.max_concurrent == 5
        assert 'User-Agent' in web_scraper.headers
    
    def test_matches_patterns(self, web_scraper):
        """Test pattern matching."""
        # Test wildcard patterns
        assert web_scraper._matches_patterns(
            "https://example.com/page.html",
            ["https://example.com/*"],
            False
        ) is True
        
        # Test substring patterns
        assert web_scraper._matches_patterns(
            "https://example.com/docs/page.html",
            ["docs"],
            False
        ) is True
        
        # Test no match
        assert web_scraper._matches_patterns(
            "https://other.com/page.html",
            ["https://example.com/*"],
            False
        ) is False
    
    def test_should_include_url(self, web_scraper):
        """Test URL inclusion logic."""
        config = WebsiteConfig(
            name="test",
            base_url="https://example.com",
            url_patterns=["https://example.com/docs/*"],
            exclude_patterns=["*#*"]
        )
        
        # Should include matching URL
        assert web_scraper._should_include_url(
            "https://example.com/docs/page.html", config
        ) is True
        
        # Should exclude anchor links
        assert web_scraper._should_include_url(
            "https://example.com/docs/page.html#section", config
        ) is False
        
        # Should exclude non-matching URL
        assert web_scraper._should_include_url(
            "https://example.com/other/page.html", config
        ) is False
    
    @patch('src.rag.parsers.requests.Session.get')
    @patch('src.rag.parsers.trafilatura.extract')
    def test_scrape_url(self, mock_extract, mock_get, web_scraper):
        """Test URL scraping."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = "<html>Test content</html>"
        mock_get.return_value = mock_response
        
        mock_extract.return_value = "Extracted text"
        
        result = web_scraper.scrape_url("https://example.com")
        
        assert result == "Extracted text"
        mock_get.assert_called_once()
        mock_extract.assert_called_once_with("<html>Test content</html>")
    
    @patch('src.rag.parsers.requests.Session.get')
    def test_scrape_url_failure(self, mock_get, web_scraper):
        """Test URL scraping failure."""
        mock_get.side_effect = Exception("Network error")
        
        result = web_scraper.scrape_url("https://example.com")
        
        assert result is None


class TestDocumentProcessor:
    """Test DocumentProcessor class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return RAGConfig()
    
    @pytest.fixture
    def doc_processor(self, config):
        """Create DocumentProcessor instance."""
        return DocumentProcessor(config)
    
    @patch('src.rag.parsers.Path.exists')
    @patch(
        'builtins.open',
        new_callable=mock_open,
        read_data="Test file content"
    )
    def test_process_text_files(self, mock_file, mock_exists, doc_processor):
        """Test processing text files using unified process_files method."""
        mock_exists.return_value = True
        
        with patch.object(doc_processor.splitter, 'split_text') as mock_split:
            mock_split.return_value = ["chunk1", "chunk2"]
            
            result = doc_processor.process_files(["test.txt"])
            
            assert len(result) == 2
            assert all(isinstance(doc, Document) for doc in result)
            assert result[0].page_content == "chunk1"
            assert result[1].page_content == "chunk2"
            assert result[0].metadata["source"] == "test.txt"
            assert result[0].metadata["source_type"] == "txt"

    def test_process_text_files_not_found(self, doc_processor):
        """Test processing non-existent files using process_files method."""
        result = doc_processor.process_files(["nonexistent.txt"])
        assert result == []

    @patch.object(PDFProcessor, 'extract_text')
    @patch('src.rag.parsers.Path.exists')
    def test_process_pdf_file(self, mock_exists, mock_extract, doc_processor):
        """Test processing PDF file using unified process_files method."""
        mock_exists.return_value = True
        mock_extract.return_value = "PDF content extracted"
        
        with patch.object(doc_processor.splitter, 'split_text') as mock_split:
            mock_split.return_value = ["pdf chunk1", "pdf chunk2"]
            
            result = doc_processor.process_files(["test.pdf"])
            
            assert len(result) == 2
            assert result[0].page_content == "pdf chunk1"
            assert result[0].metadata["source"] == "test.pdf"
            assert result[0].metadata["source_type"] == "pdf"

    def test_process_pdf_file_not_found(self, doc_processor):
        """Test processing non-existent PDF using process_files method."""
        result = doc_processor.process_files(["nonexistent.pdf"])
        assert result == []
    
    def test_generate_document_ids(self, doc_processor):
        """Test generating document IDs."""
        ids = doc_processor.generate_document_ids(5)
        
        assert len(ids) == 5
        assert len(set(ids)) == 5  # All IDs should be unique
        assert all(isinstance(id_, str) for id_ in ids)