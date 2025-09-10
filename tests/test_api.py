"""Test REST API endpoints."""

import pytest
from unittest.mock import Mock, patch
from fastapi.testclient import TestClient
from fastapi import status

from src.rag.api import app
from src.rag.graph import AnswerWithSources, Source
from src.rag.main import RAGApplication


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def mock_rag_app():
    """Create mock RAG application."""
    mock_app = Mock(spec=RAGApplication)
    mock_app.workflow = Mock()
    mock_app.workflow.config = Mock()
    mock_app.workflow.config.llm_provider = "gemini"
    mock_app.workflow.config.llm_model = "gemini-2.5-flash"
    mock_app.vector_db = Mock()
    mock_app.document_processor = Mock()
    return mock_app


class TestHealthEndpoint:
    """Test health check endpoint."""
    
    @patch('src.rag.api.rag_app')
    def test_health_check_with_rag_app(self, mock_global_rag, client):
        """Test health endpoint when RAG app is initialized."""
        mock_global_rag.workflow.config.llm_provider = "gemini"
        
        response = client.get("/health")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "healthy"
        assert data["rag_initialized"] is True
        assert data["provider"] == "gemini"

    @patch('src.rag.api.rag_app', None)
    def test_health_check_without_rag_app(self, client):
        """Test health endpoint when RAG app is not initialized."""
        response = client.get("/health")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "unhealthy"
        assert data["rag_initialized"] is False
        assert data["provider"] is None


class TestRootEndpoint:
    """Test root API endpoint."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint returns API information."""
        response = client.get("/")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "service" in data
        assert "docs" in data
        assert "health" in data


class TestQueryEndpoint:
    """Test query endpoint."""
    
    @patch('src.rag.api._get_current_model_name')
    @patch('src.rag.api.switch_provider')
    @patch('src.rag.api.rag_app')
    def test_query_success(
        self, mock_global_rag, mock_switch, mock_get_model, client
    ):
        """Test successful query."""
        # Setup mock response
        mock_sources = [
            Source(
                title="Test Source",
                origin="https://example.com",
                snippet="Test snippet"
            )
        ]
        mock_answer = AnswerWithSources(
            answer="Test answer",
            sources=mock_sources
        )
        mock_global_rag.query.return_value = mock_answer
        mock_global_rag.workflow.config.llm_provider = "gemini"
        mock_get_model.return_value = "gemini-2.5-flash"
        mock_switch.return_value = None
        
        response = client.post(
            "/query",
            json={
                "question": "What is testing?",
                "provider": "gemini",
                "max_sources": 3
            }
        )
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["answer"] == "Test answer"
        assert len(data["sources"]) == 1
        assert data["sources"][0]["title"] == "Test Source"
        assert data["provider"] == "gemini"
    
    @patch('src.rag.api.rag_app', None)
    def test_query_no_rag_app(self, client):
        """Test query when RAG app is not initialized."""
        response = client.post(
            "/query",
            json={"question": "Test question"}
        )
        
        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    
    def test_query_missing_question(self, client):
        """Test query with missing question field."""
        response = client.post("/query", json={})
        
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    @patch('src.rag.api._get_current_model_name')
    @patch('src.rag.api.switch_provider')
    @patch('src.rag.api.rag_app')
    def test_query_with_error(
        self, mock_global_rag, mock_switch, mock_get_model, client
    ):
        """Test query that raises an exception."""
        mock_global_rag.workflow.config.llm_provider = "gemini"
        mock_global_rag.query.side_effect = Exception("Query failed")
        mock_get_model.return_value = "gemini-2.5-flash"
        mock_switch.return_value = None
        
        response = client.post(
            "/query",
            json={"question": "Test question"}
        )
        
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR


class TestConfigUpdateEndpoint:
    """Test configuration update endpoint."""
    
    @patch('src.rag.api.RAGApplication')
    @patch('src.rag.api.rag_app')
    @patch('src.rag.api.create_gemini_config')
    def test_config_update_gemini(
        self, mock_create_config, mock_global_rag, mock_rag_class, client
    ):
        """Test updating configuration to Gemini."""
        mock_config = Mock()
        mock_config.llm_provider = "gemini"
        mock_config.llm_model = "gemini-1.5-pro"
        mock_create_config.return_value = mock_config
        
        # Mock the RAGApplication class constructor
        mock_rag_instance = Mock()
        mock_rag_instance.workflow.config.llm_provider = "gemini"
        mock_rag_class.return_value = mock_rag_instance
        
        response = client.post(
            "/config/update",
            json={
                "provider": "gemini",
                "model": "gemini-1.5-pro"
            }
        )
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "success"
        assert data["provider"] == "gemini"
    
    @patch('src.rag.api.RAGApplication')
    @patch('src.rag.api.rag_app')
    @patch('src.rag.api.create_ollama_config')
    def test_config_update_ollama(
        self, mock_create_config, mock_global_rag, mock_rag_class, client
    ):
        """Test updating configuration to Ollama."""
        mock_config = Mock()
        mock_config.llm_provider = "ollama"
        mock_config.ollama_model = "llama3.2"
        mock_create_config.return_value = mock_config
        
        # Mock the RAGApplication class constructor
        mock_rag_instance = Mock()
        mock_rag_instance.workflow.config.llm_provider = "ollama"
        mock_rag_class.return_value = mock_rag_instance
        
        response = client.post(
            "/config/update",
            json={
                "provider": "ollama",
                "model": "llama3.2"
            }
        )
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "success"
        assert data["provider"] == "ollama"
    
    def test_config_update_invalid_provider(self, client):
        """Test updating with invalid provider."""
        response = client.post(
            "/config/update",
            json={
                "provider": "invalid_provider",
                "model": "some_model"
            }
        )
        
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    @patch('src.rag.api.RAGApplication')
    @patch('src.rag.api.create_gemini_config')
    @patch('src.rag.api.rag_app', None)
    def test_config_update_no_rag_app(self, mock_create_config, mock_rag_class, client):
        """Test config update when RAG app is not initialized."""
        mock_config = Mock()
        mock_config.llm_provider = "gemini"
        mock_create_config.return_value = mock_config
        
        # Mock the RAGApplication class constructor
        mock_rag_instance = Mock()
        mock_rag_instance.workflow.config.llm_provider = "gemini"
        mock_rag_class.return_value = mock_rag_instance
        
        response = client.post(
            "/config/update",
            json={
                "provider": "gemini",
                "model": "gemini-2.5-flash"
            }
        )
        
        # Config update should work even when rag_app was None initially
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "success"


class TestDocumentProcessingEndpoint:
    """Test document processing endpoint."""
    
    @patch('src.rag.api.rag_app')
    def test_process_documents_success(self, mock_global_rag, client):
        """Test successful document processing."""
        mock_global_rag.document_processor.process_sources.return_value = [
            Mock(), Mock()  # Mock documents
        ]
        
        response = client.post(
            "/documents/process",
            json={
                "pdf_files": ["test.pdf"],
                "text_files": ["test.txt"],
                "websites": ["pytorch"]
            }
        )
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "processing"
        assert "message" in data
    
    @patch('src.rag.api.rag_app', None)
    def test_process_documents_no_rag_app(self, client):
        """Test document processing when RAG app is not initialized."""
        response = client.post(
            "/documents/process",
            json={"pdf_files": ["test.pdf"]}
        )
        
        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


class TestWebsiteProcessingEndpoint:
    """Test website processing endpoint."""
    
    @patch('src.rag.api.rag_app')
    def test_process_website_success(self, mock_global_rag, client):
        """Test successful website processing."""
        response = client.post(
            "/website/process",
            json={
                "url": "https://example.com",
                "max_pages": 10,
                "include_patterns": ["*.html"],
                "exclude_patterns": ["*archive*"]
            }
        )
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "processing"
        assert data["url"] == "https://example.com"
        assert "message" in data
    
    def test_process_website_invalid_url(self, client):
        """Test website processing with invalid URL."""
        response = client.post(
            "/website/process",
            json={"url": "not-a-url"}
        )
        
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    @patch('src.rag.api.rag_app', None)
    def test_process_website_no_rag_app(self, client):
        """Test website processing when RAG app is not initialized."""
        response = client.post(
            "/website/process",
            json={"url": "https://example.com"}
        )
        
        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


class TestProvidersEndpoint:
    """Test providers endpoint."""
    
    @patch('src.rag.api.rag_app')
    def test_get_providers(self, mock_global_rag, client):
        """Test getting available providers."""
        mock_global_rag.workflow.config.llm_provider = "gemini"
        
        response = client.get("/providers")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "providers" in data
        assert "current" in data
        
        # Check that main providers are included
        providers = data["providers"]
        assert "gemini" in providers
        assert "openai" in providers
        assert "ollama" in providers


class TestDatabaseStatusEndpoint:
    """Test database status endpoint."""
    
    @patch('src.rag.api.rag_app')
    def test_database_status_success(self, mock_global_rag, client):
        """Test getting database status."""
        mock_global_rag.vector_db.get_collection_count.return_value = 1500
        chroma_client = mock_global_rag.vector_db.chroma_client
        mock_collections = chroma_client.list_collections
        mock_collections.return_value = [Mock(name="test_collection")]
        
        response = client.get("/database/status")
        
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["document_count"] == 1500
        assert "status" in data
        assert "embedding_model" in data
    
    @patch('src.rag.api.rag_app', None)
    def test_database_status_no_rag_app(self, client):
        """Test database status when RAG app is not initialized."""
        response = client.get("/database/status")
        
        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE


class TestBackgroundTasks:
    """Test background task functionality."""
    
    @patch('src.rag.api.rag_app')
    def test_background_document_processing(self, mock_global_rag, client):
        """Test that document processing is handled in background."""
        response = client.post(
            "/documents/process",
            json={"pdf_files": ["test.pdf"]}
        )
        
        # Should return immediately with processing status
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "processing"
    
    @patch('src.rag.api.rag_app')
    def test_background_website_processing(self, mock_global_rag, client):
        """Test that website processing is handled in background."""
        response = client.post(
            "/website/process",
            json={"url": "https://example.com"}
        )
        
        # Should return immediately with processing status
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "processing"


class TestAPIValidation:
    """Test API request validation."""
    
    def test_query_request_validation(self, client):
        """Test query request validation."""
        # Missing required question field
        response = client.post("/query", json={})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        
        # Invalid provider
        response = client.post(
            "/query",
            json={
                "question": "test",
                "provider": "invalid"
            }
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    @patch('src.rag.api.rag_app')
    def test_website_request_validation(self, mock_global_rag, client):
        """Test website processing request validation."""
        # Mock the RAG app to avoid 503 errors
        mock_global_rag.return_value = Mock()
        
        # Missing URL
        response = client.post("/website/process", json={})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        
        # Invalid URL format (must start with http:// or https://)
        response = client.post(
            "/website/process",
            json={"url": "not-a-url"}
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        
        # Valid URL format should pass validation
        response = client.post(
            "/website/process",
            json={"url": "https://example.com"}
        )
        assert response.status_code == status.HTTP_200_OK
    
    def test_config_update_validation(self, client):
        """Test config update request validation."""
        # Missing provider
        response = client.post("/config/update", json={})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        
        # Invalid provider
        response = client.post(
            "/config/update",
            json={
                "provider": "invalid_provider",
                "model": "some_model"
            }
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY