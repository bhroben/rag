"""FastAPI application for RAG workflow.

This module provides a REST API interface for the RAG (Retrieval-Augmented
Generation) application, allowing users to interact with the system through
HTTP endpoints.
"""

import logging
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .main import RAGApplication
from .conf import (
    create_gemini_config,
    create_ollama_config,
    create_openai_config,
    PYTORCH_CONFIG,
    PANDAS_CONFIG,
)
from .graph import Source

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global RAG application instance
rag_app: Optional[RAGApplication] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    global rag_app
    logger.info("Starting RAG API server...")
    
    # Initialize with default Gemini configuration
    config = create_gemini_config(collection_name="api_rag_collection")
    rag_app = RAGApplication(config=config)
    
    logger.info("RAG API server started successfully")
    yield
    
    # Shutdown
    logger.info("Shutting down RAG API server...")


# Pydantic models for API
class QueryRequest(BaseModel):
    """Request model for RAG queries."""
    question: str = Field(..., description="The question to ask", min_length=1)
    provider: str = Field(
        default="gemini",
        description="LLM provider to use",
        pattern="^(gemini|openai|ollama)$"
    )
    model: Optional[str] = Field(
        default=None,
        description="Specific model to use (optional)"
    )


class QueryResponse(BaseModel):
    """Response model for RAG queries."""
    answer: str = Field(..., description="The generated answer")
    sources: List[Source] = Field(
        ..., description="Sources used for the answer"
    )
    provider: str = Field(..., description="LLM provider used")
    model: str = Field(..., description="Specific model used")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    rag_initialized: bool = Field(..., description="RAG application status")
    provider: Optional[str] = Field(None, description="Current LLM provider")


class ConfigUpdateRequest(BaseModel):
    """Request model for configuration updates."""
    provider: str = Field(..., pattern="^(gemini|openai|ollama)$")
    model: Optional[str] = Field(default=None)
    collection_name: Optional[str] = Field(default="api_rag_collection")
    openai_api_key: Optional[str] = Field(default=None)
    ollama_base_url: Optional[str] = Field(default="http://localhost:11434")


class ProcessDocumentsRequest(BaseModel):
    """Request model for processing documents."""
    pdf_files: Optional[List[str]] = Field(default=None)
    text_files: Optional[List[str]] = Field(default=None)
    websites: Optional[List[str]] = Field(default=None)
    force_reload: bool = Field(default=False)


class ProcessWebsiteRequest(BaseModel):
    """Request model for processing a single website."""
    url: str = Field(
        ...,
        description="Website URL to process",
        pattern=r"^https?://"
    )
    max_pages: Optional[int] = Field(
        default=100,
        description="Maximum pages to scrape"
    )
    include_patterns: Optional[List[str]] = Field(
        default=None,
        description="URL patterns to include (e.g., ['*/docs/*'])"
    )
    exclude_patterns: Optional[List[str]] = Field(
        default=None,
        description="URL patterns to exclude (e.g., ['*#*', '*.pdf'])"
    )
    force_reload: bool = Field(
        default=False,
        description="Force reload even if already processed"
    )


# Create FastAPI app
app = FastAPI(
    title="RAG API",
    description="REST API for Retrieval-Augmented Generation workflow",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with basic information."""
    return {
        "service": "RAG API",
        "version": "1.0.0",
        "description": "REST API for Retrieval-Augmented Generation",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    global rag_app
    
    return HealthResponse(
        status="healthy" if rag_app else "unhealthy",
        rag_initialized=rag_app is not None,
        provider=(rag_app.workflow.config.llm_provider
                  if rag_app else None)
    )


@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """Query the RAG system with a question."""
    global rag_app
    
    if not rag_app:
        raise HTTPException(
            status_code=503,
            detail="RAG application not initialized"
        )
    
    try:
        # Switch provider if requested
        if request.provider != rag_app.workflow.config.llm_provider:
            await switch_provider(request.provider, request.model)
        
        # Process the query
        logger.info(f"Processing query: {request.question[:50]}...")
        result = rag_app.query(request.question)
        
        return QueryResponse(
            answer=result.answer,
            sources=result.sources,
            provider=rag_app.workflow.config.llm_provider,
            model=_get_current_model_name()
        )
        
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {str(e)}"
        )


@app.post("/config/update")
async def update_config(request: ConfigUpdateRequest):
    """Update the RAG configuration."""
    global rag_app
    
    try:
        # Create new configuration based on provider
        if request.provider == "gemini":
            config = create_gemini_config(
                collection_name=request.collection_name
            )
        elif request.provider == "openai":
            config = create_openai_config(
                collection_name=request.collection_name,
                openai_model=request.model or "gpt-4o-mini",
                openai_api_key=request.openai_api_key
            )
        elif request.provider == "ollama":
            config = create_ollama_config(
                collection_name=request.collection_name,
                ollama_model=request.model or "llama3.2",
                ollama_base_url=request.ollama_base_url
            )
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported provider: {request.provider}"
            )
        
        # Reinitialize RAG application
        rag_app = RAGApplication(config=config)
        
        logger.info(f"Configuration updated to {request.provider}")
        return {
            "status": "success",
            "provider": request.provider,
            "model": request.model or _get_current_model_name(),
            "collection_name": request.collection_name
        }
        
    except Exception as e:
        logger.error(f"Configuration update failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Configuration update failed: {str(e)}"
        )


@app.post("/documents/process")
async def process_documents(
    request: ProcessDocumentsRequest,
    background_tasks: BackgroundTasks
):
    """Process documents and add them to the vector database."""
    global rag_app
    
    if not rag_app:
        raise HTTPException(
            status_code=503,
            detail="RAG application not initialized"
        )
    
    if not any([request.pdf_files, request.text_files, request.websites]):
        raise HTTPException(
            status_code=400,
            detail="At least one document source must be provided"
        )
    
    try:
        # Process documents in background
        background_tasks.add_task(
            _process_documents_background,
            request.pdf_files or [],
            request.text_files or [],
            request.websites or [],
            request.force_reload
        )
        
        return {
            "status": "processing",
            "message": "Document processing started in background",
            "pdf_files": len(request.pdf_files or []),
            "text_files": len(request.text_files or []),
            "websites": len(request.websites or [])
        }
        
    except Exception as e:
        logger.error(f"Document processing failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(e)}"
        )


@app.post("/website/process")
async def process_website(
    request: ProcessWebsiteRequest,
    background_tasks: BackgroundTasks
):
    """Process a website and add its content to the vector database."""
    global rag_app
    
    if not rag_app:
        raise HTTPException(
            status_code=503,
            detail="RAG application not initialized"
        )
    
    try:
        # Validate URL format
        if not request.url.startswith(('http://', 'https://')):
            raise HTTPException(
                status_code=400,
                detail="URL must start with http:// or https://"
            )
        
        # Process website in background
        background_tasks.add_task(
            _process_website_background,
            request.url,
            request.max_pages,
            request.include_patterns or [],
            request.exclude_patterns or [],
            request.force_reload
        )
        
        return {
            "status": "processing",
            "message": f"Website processing started: {request.url}",
            "url": request.url,
            "max_pages": request.max_pages,
            "include_patterns": request.include_patterns,
            "exclude_patterns": request.exclude_patterns
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Website processing failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Website processing failed: {str(e)}"
        )


@app.get("/providers")
async def list_providers():
    """List available LLM providers and their configurations."""
    return {
        "providers": {
            "gemini": {
                "name": "Google Gemini",
                "models": ["gemini-2.5-flash", "gemini-pro"],
                "requirements": "GOOGLE_API_KEY environment variable",
                "features": ["structured_output", "fast_responses"]
            },
            "openai": {
                "name": "OpenAI",
                "models": ["gpt-4o-mini", "gpt-4", "gpt-3.5-turbo"],
                "requirements": "OPENAI_API_KEY environment variable",
                "features": ["structured_output", "high_quality"]
            },
            "ollama": {
                "name": "Ollama (Local)",
                "models": ["llama3.2", "mixtral", "codellama"],
                "requirements": "Ollama server running locally",
                "features": ["privacy", "offline", "no_api_costs"]
            }
        },
        "current": {
            "provider": (
                rag_app.workflow.config.llm_provider if rag_app else None
            ),
            "model": _get_current_model_name() if rag_app else None
        }
    }


@app.get("/database/status")
async def database_status():
    """Get vector database status."""
    global rag_app
    
    if not rag_app:
        raise HTTPException(
            status_code=503,
            detail="RAG application not initialized"
        )
    
    try:
        collection_count = rag_app.vector_db.get_collection_count()
        
        return {
            "status": "connected",
            "collection_name": rag_app.config.collection_name,
            "document_count": collection_count,
            "embedding_model": rag_app.config.embedding_model_name
        }
        
    except Exception as e:
        logger.error(f"Database status check failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Database status check failed: {str(e)}"
        )


# Helper functions
async def switch_provider(provider: str, model: Optional[str] = None):
    """Switch LLM provider."""
    global rag_app
    
    if provider == "gemini":
        config = create_gemini_config()
    elif provider == "openai":
        config = create_openai_config(openai_model=model or "gpt-4o-mini")
    elif provider == "ollama":
        config = create_ollama_config(ollama_model=model or "llama3.2")
    else:
        raise ValueError(f"Unsupported provider: {provider}")
    
    # Preserve collection name
    if rag_app:
        config.collection_name = rag_app.config.collection_name
    
    rag_app = RAGApplication(config=config)
    logger.info(f"Switched to provider: {provider}")


def _get_current_model_name() -> str:
    """Get current model name based on provider."""
    global rag_app
    
    if not rag_app:
        return "unknown"
    
    config = rag_app.workflow.config
    if config.llm_provider == "ollama":
        return config.ollama_model
    elif config.llm_provider == "openai":
        return config.openai_model
    else:
        return config.llm_model


async def _process_website_background(
    url: str,
    max_pages: int,
    include_patterns: List[str],
    exclude_patterns: List[str],
    force_reload: bool
):
    """Process a single website in background."""
    global rag_app
    
    try:
        logger.info(f"Starting website processing: {url}")
        
        # Import website config and parsers here to avoid circular imports
        from .conf import WebsiteConfig
        
        # Create a dynamic website configuration
        website_config = WebsiteConfig(
            name=f"dynamic_{url.replace('://', '_').replace('/', '_')}",
            base_url=url,
            url_patterns=include_patterns if include_patterns else [f"{url}*"],
            exclude_patterns=exclude_patterns + ["*#*", "*.pdf", "*.zip"],
            max_pages=max_pages
        )
        
        # Process the website
        documents = rag_app.document_processor.process_websites(
            [website_config]
        )
        
        # Add to vector database
        if documents:
            ids = rag_app.document_processor.generate_document_ids(
                len(documents)
            )
            rag_app.vector_db.add_documents(documents, ids, len(documents))
            
        logger.info(
            f"Website processing completed: {url} - {len(documents)} documents"
        )
        
    except Exception as e:
        logger.error(f"Website processing failed for {url}: {e}")


async def _process_documents_background(
    pdf_files: List[str],
    text_files: List[str],
    websites: List[str],
    force_reload: bool
):
    """Process documents in background."""
    global rag_app
    
    try:
        logger.info("Starting background document processing...")
        
        # Process different document types
        documents = []
        
        if pdf_files or text_files:
            file_docs = rag_app.document_processor.process_files(
                pdf_files + text_files
            )
            documents.extend(file_docs)
        
        if websites:
            # Convert website URLs to configs (simplified)
            website_configs = []
            for url in websites:
                if "pytorch" in url:
                    website_configs.append(PYTORCH_CONFIG)
                elif "pandas" in url:
                    website_configs.append(PANDAS_CONFIG)
            
            if website_configs:
                web_docs = rag_app.document_processor.process_websites(
                    website_configs
                )
                documents.extend(web_docs)
        
        # Add to vector database
        if documents:
            ids = rag_app.document_processor.generate_document_ids(
                len(documents)
            )
            rag_app.vector_db.add_documents(documents, ids, len(documents))
            
        logger.info(
            f"Background processing completed: {len(documents)} documents"
        )
        
    except Exception as e:
        logger.error(f"Background document processing failed: {e}")


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )