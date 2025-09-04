"""Document parsing and web scraping module for RAG application.

This module provides classes for parsing documents, scraping web content,
and creating embeddings for the RAG system with performance optimizations.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urljoin
from uuid import uuid4

import requests
import trafilatura
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from .conf import RAGConfig, WebsiteConfig, default_config

logger = logging.getLogger(__name__)


class PerformanceOptimizedMixin:
    """Mixin class providing performance optimization utilities."""

    @staticmethod
    def batch_process(items: List, batch_size: int = 100):
        """Generator for processing items in batches."""
        for i in range(0, len(items), batch_size):
            yield items[i : i + batch_size]

    @staticmethod
    def log_performance(operation: str):
        """Decorator to log operation performance."""

        def decorator(func):
            def wrapper(*args, **kwargs):
                start_time = time.time()
                try:
                    result = func(*args, **kwargs)
                    elapsed = time.time() - start_time
                    logger.debug(f"{operation} completed in {elapsed:.2f}s")
                    return result
                except Exception as e:
                    elapsed = time.time() - start_time
                    logger.error(f"{operation} failed after {elapsed:.2f}s: {e}")
                    raise

            return wrapper

        return decorator


class PDFProcessor:
    """PDF document processor.

    This class handles PDF document parsing and text extraction
    using multiple PDF processing libraries.
    """

    def __init__(self) -> None:
        """Initialize PDF processor with available libraries."""
        self.available_processors = self._check_available_processors()
        if not self.available_processors:
            logger.warning(
                "No PDF processing libraries available. "
                "Install PyPDF2, pdfplumber, or pymupdf for PDF support."
            )

    def _check_available_processors(self) -> List[str]:
        """Check which PDF processing libraries are available."""
        processors = []

        try:
            import PyPDF2

            processors.append("pypdf2")
        except ImportError:
            pass

        try:
            import pdfplumber

            processors.append("pdfplumber")
        except ImportError:
            pass

        try:
            import fitz  # PyMuPDF

            processors.append("pymupdf")
        except ImportError:
            pass

        logger.info(f"Available PDF processors: {processors}")
        return processors

    def extract_text_pypdf2(self, pdf_path: str) -> str:
        """Extract text using PyPDF2.

        Args:
            pdf_path: Path to PDF file.

        Returns:
            str: Extracted text content.
        """
        try:
            import PyPDF2

            text = ""
            with open(pdf_path, "rb") as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"

            return text.strip()

        except Exception as e:
            logger.error(f"PyPDF2 extraction failed for {pdf_path}: {e}")
            return ""

    def extract_text_pdfplumber(self, pdf_path: str) -> str:
        """Extract text using pdfplumber.

        Args:
            pdf_path: Path to PDF file.

        Returns:
            str: Extracted text content.
        """
        try:
            import pdfplumber

            text = ""
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"

            return text.strip()

        except Exception as e:
            logger.error(f"pdfplumber extraction failed for {pdf_path}: {e}")
            return ""

    def extract_text_pymupdf(self, pdf_path: str) -> str:
        """Extract text using PyMuPDF.

        Args:
            pdf_path: Path to PDF file.

        Returns:
            str: Extracted text content.
        """
        try:
            import fitz

            text = ""
            pdf_document = fitz.open(pdf_path)
            for page_num in range(pdf_document.page_count):
                page = pdf_document[page_num]
                text += page.get_text() + "\n"
            pdf_document.close()

            return text.strip()

        except Exception as e:
            logger.error(f"PyMuPDF extraction failed for {pdf_path}: {e}")
            return ""

    def extract_text(self, pdf_path: str, preferred_processor: Optional[str] = None) -> str:
        """Extract text from PDF using available processors.

        Args:
            pdf_path: Path to PDF file.
            preferred_processor: Preferred processor to use.

        Returns:
            str: Extracted text content.
        """
        if not self.available_processors:
            raise RuntimeError("No PDF processing libraries available")

        # Determine processor to use
        if preferred_processor and preferred_processor in self.available_processors:
            processors_to_try = [preferred_processor]
        else:
            # Try in order of preference: pdfplumber, pymupdf, pypdf2
            processors_to_try = [
                p for p in ["pdfplumber", "pymupdf", "pypdf2"] if p in self.available_processors
            ]

        for processor in processors_to_try:
            try:
                if processor == "pypdf2":
                    text = self.extract_text_pypdf2(pdf_path)
                elif processor == "pdfplumber":
                    text = self.extract_text_pdfplumber(pdf_path)
                elif processor == "pymupdf":
                    text = self.extract_text_pymupdf(pdf_path)

                if text.strip():
                    logger.info(f"Successfully extracted text using {processor}")
                    return text

            except Exception as e:
                logger.warning(f"Failed with {processor}: {e}")
                continue

        logger.error(f"All PDF processors failed for {pdf_path}")
        return ""


class EmbeddingManager:
    """Manager for handling text embeddings.

    This class provides a centralized way to manage embedding models
    and configurations.
    """

    def __init__(self, config: Optional[RAGConfig] = None) -> None:
        """Initialize the embedding manager.

        Args:
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or default_config
        self._embeddings: Optional[Embeddings] = None

    def get_embeddings(self) -> Embeddings:
        """Get or create the embeddings instance.

        Returns:
            Embeddings: The initialized embeddings instance.
        """
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(model_name=self.config.embedding_model_name)
            logger.info(f"Initialized embeddings with model: {self.config.embedding_model_name}")
        return self._embeddings


class DocumentSplitter:
    """Text splitter for documents.

    This class handles text splitting operations for preparing documents
    for vector storage.
    """

    def __init__(self, config: Optional[RAGConfig] = None) -> None:
        """Initialize the document splitter.

        Args:
            config: Configuration object. If None, uses default configuration.
        """
        self.config = config or default_config
        splitter_config = self.config.get_text_splitter_config()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=splitter_config["chunk_size"],
            chunk_overlap=splitter_config["chunk_overlap"],
        )

    def split_text(self, text: str) -> List[str]:
        """Split text into chunks.

        Args:
            text: Text to split.

        Returns:
            List[str]: List of text chunks.

        Raises:
            ValueError: If text is empty.
        """
        if not text.strip():
            raise ValueError("Text cannot be empty")

        try:
            chunks = self.splitter.split_text(text)
            logger.debug(f"Split text into {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Failed to split text: {e}")
            raise

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into smaller chunks.

        Args:
            documents: List of documents to split.

        Returns:
            List[Document]: List of split documents.
        """
        if not documents:
            raise ValueError("Documents list cannot be empty")

        try:
            split_docs = self.splitter.split_documents(documents)
            logger.debug(f"Split {len(documents)} documents into {len(split_docs)} chunks")
            return split_docs
        except Exception as e:
            logger.error(f"Failed to split documents: {e}")
            raise


class WebScraper:
    """Web scraper for extracting content from web pages.

    This class provides methods for scraping web content and extracting
    clean text for document processing with support for multiple website
    configurations.
    """

    def __init__(
        self, timeout: int = 30, headers: Optional[Dict[str, str]] = None, max_concurrent: int = 10
    ) -> None:
        """Initialize the web scraper.

        Args:
            timeout: Request timeout in seconds.
            headers: Optional HTTP headers for requests.
            max_concurrent: Maximum concurrent requests.
        """
        self.timeout = timeout
        self.max_concurrent = max_concurrent
        self.headers = headers or {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/91.0.4472.124 Safari/537.36"
            )
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def _matches_patterns(self, url: str, patterns: List[str], is_exclude: bool = False) -> bool:
        """Check if URL matches any of the given patterns.

        Args:
            url: URL to check.
            patterns: List of patterns to match against.
            is_exclude: If True, treat as exclude patterns.

        Returns:
            bool: True if URL matches any pattern.
        """
        if not patterns:
            return not is_exclude  # Include all if no patterns, exclude none

        for pattern in patterns:
            # Simple wildcard matching
            if "*" in pattern:
                import fnmatch

                if fnmatch.fnmatch(url, pattern):
                    return True
            elif pattern in url:
                return True

        return False

    def _should_include_url(self, url: str, website_config: "WebsiteConfig") -> bool:
        """Check if URL should be included based on website config.

        Args:
            url: URL to check.
            website_config: Website configuration.

        Returns:
            bool: True if URL should be included.
        """
        # Check exclude patterns first
        if self._matches_patterns(url, website_config.exclude_patterns, True):
            return False

        # Check include patterns
        if website_config.url_patterns:
            return self._matches_patterns(url, website_config.url_patterns, False)

        # If no patterns specified, include all URLs from the base domain
        return website_config.base_url in url

    def scrape_url(self, url: str) -> Optional[str]:
        """Scrape content from a single URL.

        Args:
            url: URL to scrape.

        Returns:
            Optional[str]: Extracted text content, None if failed.
        """
        try:
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()

            # Extract clean text using trafilatura
            text = trafilatura.extract(response.text)
            if text:
                logger.debug(f"Successfully scraped content from {url}")
                return text
            else:
                logger.warning(f"No content extracted from {url}")
                return None

        except requests.RequestException as e:
            logger.error(f"Failed to scrape {url}: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error scraping {url}: {e}")
            return None

    def get_page_links(
        self, base_url: str, website_config: Optional["WebsiteConfig"] = None
    ) -> Set[str]:
        """Extract all links from a web page.

        Args:
            base_url: Base URL to extract links from.
            website_config: Optional website configuration for filtering.

        Returns:
            Set[str]: Set of unique URLs found on the page.
        """
        try:
            response = self.session.get(base_url, timeout=self.timeout)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")
            urls = set()

            for a in soup.find_all("a", href=True):
                href = a["href"]

                # Skip anchors
                if href.startswith("#"):
                    continue

                # Handle absolute URLs
                if href.startswith("http"):
                    absolute_url = href
                else:
                    # Convert relative URLs to absolute
                    absolute_url = urljoin(base_url, href)

                # Apply website config filtering if provided
                if website_config:
                    if self._should_include_url(absolute_url, website_config):
                        urls.add(absolute_url)
                else:
                    # Default behavior: include URLs from same domain
                    if base_url in absolute_url:
                        urls.add(absolute_url)

            logger.info(f"Found {len(urls)} links on {base_url}")
            return urls

        except requests.RequestException as e:
            logger.error(f"Failed to get links from {base_url}: {e}")
            return set()
        except Exception as e:
            logger.error(f"Unexpected error getting links from {base_url}: {e}")
            return set()

    def scrape_multiple_urls(self, urls: List[str], max_retries: int = 3) -> List[Dict[str, Any]]:
        """Scrape content from multiple URLs with concurrent processing.

        Args:
            urls: List of URLs to scrape.
            max_retries: Maximum number of retries per URL.

        Returns:
            List[Dict[str, Any]]: List of dictionaries containing
                URL and content.
        """
        results = []

        def scrape_with_retry(url: str) -> Optional[Dict[str, Any]]:
            for attempt in range(max_retries):
                content = self.scrape_url(url)
                if content:
                    return {"url": url, "content": content}
                elif attempt < max_retries - 1:
                    logger.warning(f"Retry {attempt + 1}/{max_retries} for {url}")
            return None

        # Use concurrent processing for better performance
        with ThreadPoolExecutor(max_workers=self.max_concurrent) as executor:
            future_to_url = {executor.submit(scrape_with_retry, url): url for url in urls}

            for future in as_completed(future_to_url):
                result = future.result()
                if result:
                    results.append(result)

        logger.info(f"Successfully scraped {len(results)} out of {len(urls)} URLs")
        return results

    def scrape_website(self, website_config: "WebsiteConfig") -> List[Dict[str, Any]]:
        """Scrape entire website based on configuration.

        Args:
            website_config: Website configuration.

        Returns:
            List[Dict[str, Any]]: Scraped content from website.
        """
        logger.info(f"Starting to scrape website: {website_config.name}")

        # Get all links from base URL
        all_urls = self.get_page_links(website_config.base_url, website_config)

        # Apply max_pages limit if specified
        if website_config.max_pages:
            all_urls = list(all_urls)[: website_config.max_pages]

        logger.info(f"Found {len(all_urls)} URLs to scrape for {website_config.name}")

        # Scrape all URLs
        return self.scrape_multiple_urls(list(all_urls))


class DocumentProcessor:
    """High-level document processor combining scraping, splitting, indexing.

    This class orchestrates the entire document processing pipeline from
    web scraping to vector store indexing with a generalized approach.
    """

    def __init__(
        self, config: Optional[RAGConfig] = None, scraper: Optional[WebScraper] = None
    ) -> None:
        """Initialize the document processor.

        Args:
            config: Configuration object. If None, uses default configuration.
            scraper: Web scraper instance. If None, creates a default one.
        """
        self.config = config or default_config
        self.scraper = scraper or WebScraper()
        self.splitter = DocumentSplitter(config)
        self.embedding_manager = EmbeddingManager(config)
        self.pdf_processor = PDFProcessor()

    def _process_single_pdf(self, pdf_path: str) -> List[Document]:
        """Process a single PDF file.
        
        Args:
            pdf_path: Path to PDF file.
            
        Returns:
            List[Document]: Processed documents.
        """
        logger.debug(f"Processing PDF file: {pdf_path}")
        
        if not Path(pdf_path).exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        # Extract text from PDF
        text = self.pdf_processor.extract_text(pdf_path)
        
        if not text.strip():
            logger.warning(f"No text extracted from {pdf_path}")
            return []
        
        # Split into chunks and create documents
        chunks = self.splitter.split_text(text)
        return [
            Document(
                page_content=chunk,
                metadata={
                    "source": pdf_path,
                    "source_type": "pdf",
                    "chunk_index": i,
                    "file_name": Path(pdf_path).name
                }
            )
            for i, chunk in enumerate(chunks)
        ]

    def _process_single_text_file(self, file_path: str) -> List[Document]:
        """Process a single text file.
        
        Args:
            file_path: Path to text file.
            
        Returns:
            List[Document]: Processed documents.
        """
        logger.debug(f"Processing text file: {file_path}")
        
        path_obj = Path(file_path)
        
        if not path_obj.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if not self.config.is_supported_file_type(file_path):
            raise ValueError(f"Unsupported file type: {file_path}")
        
        # Read file content
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        if not content.strip():
            logger.warning(f"Empty file: {file_path}")
            return []
        
        # Split into chunks and create documents
        chunks = self.splitter.split_text(content)
        return [
            Document(
                page_content=chunk,
                metadata={
                    "source": file_path,
                    "source_type": path_obj.suffix.lower()[1:],
                    "chunk_index": i,
                    "file_name": path_obj.name
                }
            )
            for i, chunk in enumerate(chunks)
        ]

    def _process_single_website(self, website_config: WebsiteConfig) -> List[Document]:
        """Process a single website.
        
        Args:
            website_config: Website configuration.
            
        Returns:
            List[Document]: Processed documents.
        """
        logger.debug(f"Processing website: {website_config.name}")
        
        # Scrape website content
        scraped_docs = self.scraper.scrape_website(website_config)
        
        # Create documents with metadata
        documents = []
        for doc in scraped_docs:
            chunks = self.splitter.split_text(doc["content"])
            for i, chunk in enumerate(chunks):
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "url": doc["url"],
                            "source": website_config.name,
                            "source_type": "website",
                            "chunk_index": i
                        }
                    )
                )
        
        return documents

    def process_files(
        self, 
        file_paths: List[str], 
        file_type: Optional[str] = None
    ) -> List[Document]:
        """Process multiple files of any supported type.

        Args:
            file_paths: List of file paths to process.
            file_type: Optional file type filter ('pdf', 'text'). 
                      If None, auto-detects from file extension.

        Returns:
            List[Document]: All processed documents.
        """
        if not file_paths:
            return []

        all_documents = []
        
        for file_path in file_paths:
            try:
                # Auto-detect file type if not specified
                path_obj = Path(file_path)
                detected_type = file_type
                
                if not detected_type:
                    if path_obj.suffix.lower() == '.pdf':
                        detected_type = 'pdf'
                    elif path_obj.suffix.lower() in ['.txt', '.md', '.html', '.htm']:
                        detected_type = 'text'
                    else:
                        logger.warning(f"Cannot auto-detect type for {file_path}")
                        continue
                
                # Process based on type
                if detected_type == 'pdf':
                    documents = self._process_single_pdf(file_path)
                elif detected_type == 'text':
                    documents = self._process_single_text_file(file_path)
                else:
                    logger.warning(f"Unsupported file type: {detected_type}")
                    continue
                
                all_documents.extend(documents)
                logger.info(f"Processed {len(documents)} chunks from {file_path}")
                
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
        
        logger.info(f"Total processed documents: {len(all_documents)}")
        return all_documents

    def process_websites(self, website_configs: List[WebsiteConfig]) -> List[Document]:
        """Process multiple websites.
        
        Args:
            website_configs: List of website configurations.
            
        Returns:
            List[Document]: All processed documents.
        """
        if not website_configs:
            return []

        all_documents = []
        
        for website_config in website_configs:
            try:
                documents = self._process_single_website(website_config)
                all_documents.extend(documents)
                logger.info(f"Processed {len(documents)} chunks from {website_config.name}")
            except Exception as e:
                logger.error(f"Failed to process website {website_config.name}: {e}")
        
        logger.info(f"Total processed documents: {len(all_documents)}")
        return all_documents

    def process_sources(
        self,
        pdf_files: Optional[List[str]] = None,
        text_files: Optional[List[str]] = None,
        website_configs: Optional[List[WebsiteConfig]] = None
    ) -> List[Document]:
        """Process documents from multiple source types.
        
        Args:
            pdf_files: List of PDF file paths.
            text_files: List of text file paths.
            website_configs: List of website configurations.
            
        Returns:
            List[Document]: All processed documents.
        """
        all_documents = []
        
        # Process PDFs
        if pdf_files:
            logger.info(f"Processing {len(pdf_files)} PDF files")
            pdf_docs = self.process_files(pdf_files, file_type='pdf')
            all_documents.extend(pdf_docs)
        
        # Process text files
        if text_files:
            logger.info(f"Processing {len(text_files)} text files")
            text_docs = self.process_files(text_files, file_type='text')
            all_documents.extend(text_docs)
        
        # Process websites
        if website_configs:
            logger.info(f"Processing {len(website_configs)} websites")
            web_docs = self.process_websites(website_configs)
            all_documents.extend(web_docs)
        
        logger.info(f"Total processed documents: {len(all_documents)}")
        return all_documents

    def create_document_chunks(
        self, content_list: List[Dict[str, Any]]
    ) -> List[Document]:
        """Create document chunks from content list.

        Args:
            content_list: List of dictionaries with 'content' and 'url' keys.

        Returns:
            List[Document]: List of document chunks.
        """
        documents = []

        for item in content_list:
            content = item.get("content", "")
            url = item.get("url", "")

            if not content.strip():
                continue

            chunks = self.splitter.split_text(content)
            for i, chunk in enumerate(chunks):
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "url": url,
                            "source_type": "web_content",
                            "chunk_index": i
                        }
                    )
                )

        return documents

    def generate_document_ids(self, count: int) -> List[str]:
        """Generate unique document IDs.

        Args:
            count: Number of IDs to generate.

        Returns:
            List[str]: List of unique document IDs.
        """
        return [str(uuid4()) for _ in range(count)]

    # Backward compatibility method - delegates to new generalized method
    def process_mixed_sources(
        self,
        pdf_files: Optional[List[str]] = None,
        text_files: Optional[List[str]] = None,
        website_configs: Optional[List[WebsiteConfig]] = None
    ) -> List[Document]:
        """Process mixed sources - DEPRECATED: Use process_sources instead."""
        logger.warning(
            "process_mixed_sources is deprecated. Use process_sources instead."
        )
        return self.process_sources(pdf_files, text_files, website_configs)


# Convenience functions for backward compatibility
def create_embeddings(config: Optional[RAGConfig] = None) -> Embeddings:
    """Create embeddings instance.

    Args:
        config: Configuration object.

    Returns:
        Embeddings: Initialized embeddings instance.
    """
    manager = EmbeddingManager(config)
    return manager.get_embeddings()


def create_document_splitter(
    config: Optional[RAGConfig] = None
) -> RecursiveCharacterTextSplitter:
    """Create document splitter instance.

    Args:
        config: Configuration object.

    Returns:
        RecursiveCharacterTextSplitter: Initialized splitter instance.
    """
    splitter = DocumentSplitter(config)
    return splitter.splitter
