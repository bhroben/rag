"""Test database functionality."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.documents import Document

from src.rag.db import VectorDatabase
from src.rag.conf import RAGConfig


class TestVectorDatabase:
    """Test VectorDatabase class."""
    
    @pytest.fixture
    def mock_embeddings(self):
        """Create mock embeddings."""
        return Mock()
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return RAGConfig(
            collection_name="test_collection",
            persist_directory="./test_db"
        )
    
    @pytest.fixture
    def vector_db(self, mock_embeddings, config):
        """Create VectorDatabase instance."""
        return VectorDatabase(mock_embeddings, config)
    
    def test_initialization(self, mock_embeddings, config):
        """Test VectorDatabase initialization."""
        db = VectorDatabase(mock_embeddings, config)
        
        assert db.config == config
        assert db.embeddings == mock_embeddings
        assert db._vector_store is None
    
    @patch('src.rag.db.Chroma')
    def test_get_vector_store(self, mock_chroma, vector_db):
        """Test getting vector store."""
        mock_chroma_instance = Mock()
        mock_chroma.return_value = mock_chroma_instance
        
        # First call should create the store
        store = vector_db.get_vector_store()
        assert store == mock_chroma_instance
        mock_chroma.assert_called_once_with(
            collection_name="test_collection",
            embedding_function=vector_db.embeddings,
            persist_directory="./test_db"
        )
        
        # Second call should return cached store
        store2 = vector_db.get_vector_store()
        assert store2 == mock_chroma_instance
        assert mock_chroma.call_count == 1  # Should not be called again
    
    def test_add_documents(self, vector_db):
        """Test adding documents."""
        documents = [
            Document(page_content="Test content 1"),
            Document(page_content="Test content 2")
        ]
        ids = ["id1", "id2"]
        
        mock_store = Mock()
        mock_store.add_documents.return_value = ids
        vector_db._vector_store = mock_store
        
        result = vector_db.add_documents(documents, ids)
        
        assert result == ids
        mock_store.add_documents.assert_called_once_with(
            documents=documents, ids=ids
        )
    
    def test_add_documents_empty_list(self, vector_db):
        """Test adding empty documents list."""
        with pytest.raises(ValueError, match="Documents list cannot be empty"):
            vector_db.add_documents([])
    
    def test_similarity_search(self, vector_db):
        """Test similarity search."""
        query = "test query"
        mock_docs = [Document(page_content="result")]
        
        mock_store = Mock()
        mock_store.similarity_search.return_value = mock_docs
        vector_db._vector_store = mock_store
        
        result = vector_db.similarity_search(query, k=4)
        
        assert result == mock_docs
        mock_store.similarity_search.assert_called_once_with(
            query, k=4, filter=None
        )
    
    def test_similarity_search_empty_query(self, vector_db):
        """Test similarity search with empty query."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            vector_db.similarity_search("")
        
        with pytest.raises(ValueError, match="Query cannot be empty"):
            vector_db.similarity_search("   ")
    
    def test_similarity_search_with_score(self, vector_db):
        """Test similarity search with scores."""
        query = "test query"
        mock_results = [(Document(page_content="result"), 0.8)]
        
        mock_store = Mock()
        mock_store.similarity_search_with_score.return_value = mock_results
        vector_db._vector_store = mock_store
        
        result = vector_db.similarity_search_with_score(query, k=4)
        
        assert result == mock_results
        mock_store.similarity_search_with_score.assert_called_once_with(
            query, k=4, filter=None
        )
    
    def test_delete_documents(self, vector_db):
        """Test deleting documents."""
        ids = ["id1", "id2"]
        
        mock_store = Mock()
        vector_db._vector_store = mock_store
        
        vector_db.delete_documents(ids)
        
        mock_store.delete.assert_called_once_with(ids=ids)
    
    def test_delete_documents_empty_list(self, vector_db):
        """Test deleting with empty IDs list."""
        with pytest.raises(ValueError, match="IDs list cannot be empty"):
            vector_db.delete_documents([])
    
    def test_get_collection_count(self, vector_db):
        """Test getting collection count."""
        mock_collection = Mock()
        mock_collection.count.return_value = 42
        
        mock_store = Mock()
        mock_store._collection = mock_collection
        vector_db._vector_store = mock_store
        
        count = vector_db.get_collection_count()
        
        assert count == 42
        mock_collection.count.assert_called_once()
    
    def test_get_collection_count_error(self, vector_db):
        """Test getting collection count with error."""
        mock_store = Mock()
        mock_store._collection.count.side_effect = Exception("Database error")
        vector_db._vector_store = mock_store
        
        count = vector_db.get_collection_count()
        
        assert count == 0  # Should return 0 on error