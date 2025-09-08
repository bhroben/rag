"""RAG workflow graph module.

This module provides the main RAG (Retrieval-Augmented Generation) workflow
implementation using LangGraph, including state management, retrieval,
and generation steps.
"""

import logging
import os
from typing import List, Optional

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_ollama.llms import OllamaLLM
from langgraph.graph import StateGraph, START
from pydantic import BaseModel, Field
from typing_extensions import Annotated, TypedDict

from .conf import RAGConfig, default_config
from .db import VectorDatabase

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)


class Source(BaseModel):
    """Metadata for a single source used in the answer."""
    title: Optional[str] = Field(None, description="Title or name of the source")
    origin: Optional[str] = Field(None, description="URL or identifier of the source")
    snippet: Optional[str] = Field(None, description="Short excerpt from the source supporting the answer")


class AnswerWithSources(BaseModel):
    """Response model for RAG answers with source attribution.

    This model structures the output from the RAG system to include
    both the generated answer and the sources used.
    """

    answer: str = Field(description="The generated answer to the question")
    # sources: Annotated[
    #     List[str],
    #     Field(
    #         description="List of sources used to answer the question, e.g., URLs, files, documents"
    #     ),
    # ]
    sources: List[Source] = Field(..., description="List of detailed sources used to generate the answer")


class RAGState(TypedDict):
    """State definition for the RAG workflow.

    This TypedDict defines the state that flows through the RAG pipeline,
    containing the question, retrieved context, and generated answer.
    """

    question: str
    context: List[Document]
    answer: AnswerWithSources


class RAGWorkflow:
    """RAG workflow orchestrator using LangGraph.

    This class implements the complete RAG workflow including document
    retrieval and answer generation with proper state management.
    """

    def __init__(self, vector_db: VectorDatabase, config: Optional[RAGConfig] = None) -> None:
        """Initialize the RAG workflow.

        Args:
            vector_db: Vector database instance for document retrieval.
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or default_config
        self.vector_db = vector_db
        self._llm = None
        self._prompt_template = None
        self._graph = None

        # Setup API keys based on the configured provider
        self._setup_api_keys()

    def _setup_api_keys(self) -> None:
        """Setup API keys based on the configured LLM provider."""
        provider = self.config.llm_provider.lower()
        
        if provider == "google_genai":
            self._setup_google_api_key()
        elif provider == "openai":
            self._setup_openai_api_key()
        elif provider == "ollama":
            # Ollama doesn't require API keys (runs locally)
            logger.info("Using Ollama - no API key required")
        else:
            logger.warning(f"Unknown provider '{provider}' - no API key setup")

    def _setup_google_api_key(self) -> None:
        """Setup Google API key from environment variables."""
        if not os.environ.get("GOOGLE_API_KEY"):
            api_key = os.getenv("GOOGLE_API_KEY")
            if api_key:
                os.environ["GOOGLE_API_KEY"] = api_key
                logger.info("Google API key loaded from environment")
            else:
                logger.warning("GOOGLE_API_KEY not found in environment")

    def _setup_openai_api_key(self) -> None:
        """Setup OpenAI API key from config or environment variables."""
        # First try config-provided key
        if self.config.openai_api_key:
            os.environ["OPENAI_API_KEY"] = self.config.openai_api_key
            logger.info("OpenAI API key loaded from configuration")
            return
            
        # Then try environment variables
        if not os.environ.get("OPENAI_API_KEY"):
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                os.environ["OPENAI_API_KEY"] = api_key
                logger.info("OpenAI API key loaded from environment")
            else:
                logger.warning("OPENAI_API_KEY not found")

    def get_llm(self):
        """Get or create the language model instance.

        Returns:
            The initialized language model.
        """
        if self._llm is None:
            try:
                if self.config.llm_provider == "ollama":
                    # Initialize Ollama LLM
                    self._llm = OllamaLLM(
                        model=self.config.ollama_model,
                        base_url=self.config.ollama_base_url
                    )
                    logger.info(
                        f"Initialized Ollama LLM: {self.config.ollama_model}"
                    )
                elif self.config.llm_provider == "openai":
                    # Initialize OpenAI LLM
                    self._llm = init_chat_model(
                        self.config.openai_model,
                        model_provider="openai"
                    )
                    logger.info(
                        f"Initialized OpenAI LLM: {self.config.openai_model}"
                    )
                else:
                    # Initialize Google Gemini or other providers
                    self._llm = init_chat_model(
                        self.config.llm_model,
                        model_provider=self.config.llm_provider
                    )
                    logger.info(
                        f"Initialized LLM: {self.config.llm_model} "
                        f"({self.config.llm_provider})"
                    )
            except Exception as e:
                logger.error(f"Failed to initialize LLM: {e}")
                raise
        return self._llm

    def get_prompt_template(self) -> ChatPromptTemplate:
        """Get or create the prompt template.

        Returns:
            ChatPromptTemplate: The initialized prompt template.
        """
        if self._prompt_template is None:
            template = self.config.get_prompt_template()
            self._prompt_template = ChatPromptTemplate.from_messages(
                [("system", template), ("user", "{question}")]
            )
            logger.debug("Initialized prompt template")
        return self._prompt_template

    def retrieve(self, state: RAGState) -> dict:
        """Retrieve relevant documents for the given question.

        Args:
            state: Current workflow state containing the question.

        Returns:
            dict: Updated state with retrieved context documents.
        """
        try:
            question = state["question"]
            if not question.strip():
                raise ValueError("Question cannot be empty")

            retrieved_docs = self.vector_db.similarity_search(question)
            logger.info(
                f"Retrieved {len(retrieved_docs)} documents for question: {question[:50]}..."
            )

            return {"context": retrieved_docs}

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return {"context": []}

    def generate(self, state: RAGState) -> dict:
        """Generate answer based on retrieved context.

        Args:
            state: Current workflow state with question and context.

        Returns:
            dict: Updated state with generated answer.
        """
        try:
            question = state["question"]
            context_docs = state.get("context", [])

            if not context_docs:
                logger.warning("No context documents available for generation")
                return {
                    "answer": AnswerWithSources(
                        answer="I don't have enough information to answer this question.",
                        sources=[],
                    )
                }

            # Combine context documents
            docs_content = "\n\n".join(doc.page_content for doc in context_docs)

            # Create Source objects from retrieved documents
            source_objects = []
            seen_sources = set()
            
            for doc in context_docs:
                url = doc.metadata.get("url", "Unknown")
                if url not in seen_sources:
                    seen_sources.add(url)
                    
                    # Extract title from metadata or URL
                    title = (doc.metadata.get("title") or
                             doc.metadata.get("file_name"))
                    if not title and url != "Unknown":
                        # Extract title from URL
                        title = url.split("/")[-1] if "/" in url else url
                    
                    # Create snippet from document content
                    snippet = (doc.page_content[:500] + "..."
                               if len(doc.page_content) > 500
                               else doc.page_content)
                    
                    source_objects.append(Source(
                        title=title,
                        origin=url,
                        snippet=snippet
                    ))

            # Generate prompt and get response
            prompt_template = self.get_prompt_template()
            messages = prompt_template.invoke({
                "question": question,
                "context": docs_content
            })

            llm = self.get_llm()
            
            # Handle different LLM types
            if self.config.llm_provider == "ollama":
                # For Ollama, we get plain text response
                # and create our own AnswerWithSources
                if hasattr(messages, "to_string"):
                    prompt_text = messages.to_string()
                else:
                    # Fallback for different message formats
                    prompt_text = str(messages)
                
                answer_text = llm.invoke(prompt_text)
                # Convert to string safely
                if isinstance(answer_text, str):
                    final_answer = answer_text
                elif hasattr(answer_text, 'content'):
                    final_answer = str(answer_text.content)
                else:
                    final_answer = str(answer_text)
                    
                response = AnswerWithSources(
                    answer=final_answer,
                    sources=source_objects[:5]  # Use our extracted sources
                )
            else:
                # For Google Gemini, OpenAI and other chat models
                # that support structured output
                structured_llm = llm.with_structured_output(AnswerWithSources)
                response = structured_llm.invoke(messages)
                
                # Ensure sources are included as Source objects
                if hasattr(response, "sources") and not response.sources:
                    response.sources = source_objects[:5]
                elif hasattr(response, "sources") and response.sources:
                    # Keep LLM's sources but add metadata if missing
                    for i, source in enumerate(response.sources[:5]):
                        if i < len(source_objects):
                            if not source.origin:
                                source.origin = source_objects[i].origin
                            if not source.snippet:
                                source.snippet = source_objects[i].snippet

            logger.info(f"Generated answer with {len(source_objects)} sources")
            return {"answer": response}

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return {
                "answer": AnswerWithSources(
                    answer="I encountered an error while generating.",
                    sources=[]
                )
            }

    def build_graph(self):
        """Build and compile the RAG workflow graph.

        Returns:
            CompiledStateGraph: The compiled workflow graph.
        """
        if self._graph is None:
            try:
                graph_builder = StateGraph(RAGState)
                graph_builder.add_sequence([self.retrieve, self.generate])
                graph_builder.add_edge(START, "retrieve")
                self._graph = graph_builder.compile()
                logger.info("RAG workflow graph compiled successfully")
            except Exception as e:
                logger.error(f"Failed to build graph: {e}")
                raise
        return self._graph

    def invoke(self, question: str) -> AnswerWithSources:
        """Execute the complete RAG workflow.

        Args:
            question: The question to answer.

        Returns:
            AnswerWithSources: The generated answer with sources.

        Raises:
            ValueError: If question is empty.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty")

        try:
            graph = self.build_graph()
            result = graph.invoke({"question": question})

            answer = result.get("answer")
            if not isinstance(answer, AnswerWithSources):
                # Fallback if answer is not properly structured
                answer = AnswerWithSources(
                    answer=str(answer) if answer else "No answer generated",
                    sources=[]
                )

            logger.info(f"RAG workflow completed for: {question[:30]}")
            return answer

        except Exception as e:
            logger.error(f"RAG workflow failed: {e}")
            return AnswerWithSources(
                answer="I encountered an error while processing.",
                sources=[]
            )

    def invoke_async(self, question: str) -> dict:
        """Execute the RAG workflow asynchronously.

        Args:
            question: The question to answer.

        Returns:
            dict: The complete workflow state including answer.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty")

        graph = self.build_graph()
        return graph.invoke({"question": question})


def create_rag_workflow(
    vector_db: VectorDatabase, config: Optional[RAGConfig] = None
) -> RAGWorkflow:
    """Create a RAG workflow instance.

    Args:
        vector_db: Vector database instance.
        config: Configuration object.

    Returns:
        RAGWorkflow: Initialized RAG workflow.
    """
    return RAGWorkflow(vector_db, config)
