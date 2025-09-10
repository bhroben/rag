"""Test RAG workflow and graph functionality."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.documents import Document

from src.rag.graph import RAGWorkflow, AnswerWithSources, RAGState, Source
from src.rag.db import VectorDatabase
from src.rag.conf import RAGConfig


class TestAnswerWithSources:
    """Test AnswerWithSources model."""
    
    def test_answer_with_sources_creation(self):
        """Test creating AnswerWithSources."""
        source1 = Source(
            title="Source 1",
            origin="source1",
            snippet="snippet1"
        )
        source2 = Source(
            title="Source 2",
            origin="source2",
            snippet="snippet2"
        )
        
        answer = AnswerWithSources(
            answer="Test answer",
            sources=[source1, source2]
        )
        
        assert answer.answer == "Test answer"
        assert len(answer.sources) == 2
        assert answer.sources[0].title == "Source 1"
        assert answer.sources[0].origin == "source1"
        assert answer.sources[1].title == "Source 2"
        assert answer.sources[1].origin == "source2"
    
    def test_answer_with_sources_validation(self):
        """Test AnswerWithSources validation."""
        # Should work with empty sources
        answer = AnswerWithSources(answer="Test", sources=[])
        assert answer.sources == []


class TestRAGWorkflow:
    """Test RAGWorkflow class."""
    
    @pytest.fixture
    def mock_vector_db(self):
        """Create mock vector database."""
        return Mock(spec=VectorDatabase)
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return RAGConfig()
    
    @pytest.fixture
    def rag_workflow(self, mock_vector_db, config):
        """Create RAGWorkflow instance."""
        return RAGWorkflow(mock_vector_db, config)
    
    @patch.dict('os.environ', {'GOOGLE_API_KEY': 'test-key'})
    def test_initialization(self, mock_vector_db, config):
        """Test RAGWorkflow initialization."""
        workflow = RAGWorkflow(mock_vector_db, config)
        
        assert workflow.config == config
        assert workflow.vector_db == mock_vector_db
        assert workflow._llm is None
        assert workflow._prompt_template is None
        assert workflow._graph is None
    
    @patch('src.rag.graph.os.getenv')
    @patch('src.rag.graph.os.environ.get')
    def test_setup_google_api_key(self, mock_env_get, mock_getenv, rag_workflow):
        """Test Google API key setup."""
        mock_env_get.return_value = None
        mock_getenv.return_value = "test-api-key"
        
        rag_workflow._setup_google_api_key()
        
        mock_getenv.assert_called_once_with("GOOGLE_API_KEY")
    
    @patch('src.rag.graph.init_chat_model')
    def test_get_llm(self, mock_init_chat, rag_workflow):
        """Test getting LLM."""
        mock_llm = Mock()
        mock_init_chat.return_value = mock_llm
        
        # First call should create LLM
        llm = rag_workflow.get_llm()
        assert llm == mock_llm
        mock_init_chat.assert_called_once_with(
            "gemini-2.5-flash", model_provider="google_genai"
        )
        
        # Second call should return cached LLM
        llm2 = rag_workflow.get_llm()
        assert llm2 == mock_llm
        assert mock_init_chat.call_count == 1
    
    @patch('src.rag.graph.ChatPromptTemplate.from_messages')
    def test_get_prompt_template(self, mock_from_messages, rag_workflow):
        """Test getting prompt template."""
        mock_template = Mock()
        mock_from_messages.return_value = mock_template
        
        template = rag_workflow.get_prompt_template()
        
        assert template == mock_template
        mock_from_messages.assert_called_once()
    
    def test_retrieve(self, rag_workflow):
        """Test document retrieval."""
        mock_docs = [
            Document(page_content="Doc 1"),
            Document(page_content="Doc 2")
        ]
        rag_workflow.vector_db.similarity_search.return_value = mock_docs
        
        state = {"question": "test question"}
        result = rag_workflow.retrieve(state)
        
        assert result == {"context": mock_docs}
        rag_workflow.vector_db.similarity_search.assert_called_once_with(
            "test question"
        )
    
    def test_retrieve_empty_question(self, rag_workflow):
        """Test retrieval with empty question."""
        state = {"question": ""}
        result = rag_workflow.retrieve(state)
        
        assert result == {"context": []}
    
    @patch.object(RAGWorkflow, 'get_prompt_template')
    @patch.object(RAGWorkflow, 'get_llm')
    def test_generate(self, mock_get_llm, mock_get_template, rag_workflow):
        """Test answer generation."""
        # Mock context documents
        context_docs = [
            Document(
                page_content="Content 1",
                metadata={"url": "http://example.com/1"}
            ),
            Document(
                page_content="Content 2",
                metadata={"url": "http://example.com/2"}
            )
        ]
        
        # Mock prompt template
        mock_template = Mock()
        mock_template.invoke.return_value = "formatted prompt"
        mock_get_template.return_value = mock_template
        
        # Mock LLM
        mock_llm = Mock()
        mock_structured_llm = Mock()
        mock_source = Source(
            title="Example Source",
            origin="http://example.com/1",
            snippet="Content 1"
        )
        mock_structured_llm.invoke.return_value = AnswerWithSources(
            answer="Generated answer",
            sources=[mock_source]
        )
        mock_llm.with_structured_output.return_value = mock_structured_llm
        mock_get_llm.return_value = mock_llm
        
        state = {
            "question": "test question",
            "context": context_docs
        }
        
        result = rag_workflow.generate(state)
        
        assert "answer" in result
        assert result["answer"].answer == "Generated answer"
        assert len(result["answer"].sources) == 1
        assert result["answer"].sources[0].origin == "http://example.com/1"
    
    def test_generate_no_context(self, rag_workflow):
        """Test generation with no context."""
        state = {"question": "test question", "context": []}
        
        result = rag_workflow.generate(state)
        
        assert "answer" in result
        assert "don't have enough information" in result["answer"].answer
        assert result["answer"].sources == []
    
    @patch.object(RAGWorkflow, 'build_graph')
    def test_invoke(self, mock_build_graph, rag_workflow):
        """Test workflow invocation."""
        mock_graph = Mock()
        mock_source = Source(
            title="Test Source",
            origin="source1",
            snippet="test snippet"
        )
        mock_graph.invoke.return_value = {
            "answer": AnswerWithSources(
                answer="Test answer",
                sources=[mock_source]
            )
        }
        mock_build_graph.return_value = mock_graph
        
        result = rag_workflow.invoke("test question")
        
        assert isinstance(result, AnswerWithSources)
        assert result.answer == "Test answer"
        assert len(result.sources) == 1
        assert result.sources[0].origin == "source1"
        
        mock_graph.invoke.assert_called_once_with(
            {"question": "test question"}
        )
    
    def test_invoke_empty_question(self, rag_workflow):
        """Test invocation with empty question."""
        with pytest.raises(ValueError, match="Question cannot be empty"):
            rag_workflow.invoke("")
        
        with pytest.raises(ValueError, match="Question cannot be empty"):
            rag_workflow.invoke("   ")
    
    @patch('src.rag.graph.StateGraph')
    def test_build_graph(self, mock_state_graph, rag_workflow):
        """Test graph building."""
        mock_builder = Mock()
        mock_compiled_graph = Mock()
        mock_builder.compile.return_value = mock_compiled_graph
        mock_state_graph.return_value = mock_builder
        
        graph = rag_workflow.build_graph()
        
        assert graph == mock_compiled_graph
        mock_state_graph.assert_called_once_with(RAGState)
        mock_builder.add_sequence.assert_called_once()
        mock_builder.add_edge.assert_called_once()
        mock_builder.compile.assert_called_once()


class TestRAGState:
    """Test RAGState TypedDict."""
    
    def test_rag_state_structure(self):
        """Test RAGState structure."""
        # This is mainly for documentation - TypedDict doesn't enforce at
        # runtime
        state: RAGState = {
            "question": "test question",
            "context": [Document(page_content="test")],
            "answer": AnswerWithSources(answer="test", sources=[])
        }
        
        assert state["question"] == "test question"
        assert len(state["context"]) == 1
        assert state["answer"].answer == "test"