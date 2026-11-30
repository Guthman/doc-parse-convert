"""
Base classes for document extraction.
"""

from abc import ABC, abstractmethod
from typing import List, Any, Optional, TYPE_CHECKING, ForwardRef

from doc_parse_convert.config import ProcessingConfig, ExtractionStrategy, logger
from doc_parse_convert.models.document import Chapter
from doc_parse_convert.models.content import ChapterContent

# Forward reference for type hinting
if TYPE_CHECKING:
    from doc_parse_convert.ai.client import AIClient
    DocumentProcessorType = 'DocumentProcessor'
else:
    DocumentProcessorType = ForwardRef('DocumentProcessor')


class DocumentProcessor(ABC):
    """Base class for document processors."""

    def __init__(self, config: ProcessingConfig, ai_client: Optional["AIClient"] = None):
        """Initialize the document processor.

        Args:
            config: Configuration for document processing
            ai_client: Optional pre-configured AI client. When omitted, one is created
                on first use if an AI extraction strategy is configured.
        """
        self.config = config
        self.doc = None  # Document object to be initialized by subclasses
        self._ai_client = ai_client
        self._ai_client_init_attempted = ai_client is not None

    @property
    def ai_client(self) -> Optional["AIClient"]:
        """AI client, created lazily when an AI extraction strategy is configured."""
        if self._ai_client is None and not self._ai_client_init_attempted and self._uses_ai():
            self._initialize_ai_client()
        return self._ai_client

    @ai_client.setter
    def ai_client(self, value: Optional["AIClient"]) -> None:
        self._ai_client = value
        self._ai_client_init_attempted = True

    def _uses_ai(self) -> bool:
        return ExtractionStrategy.AI in (
            self.config.toc_extraction_strategy,
            self.config.content_extraction_strategy,
        )

    def _initialize_ai_client(self) -> None:
        """Initialize the AI client.

        Raises:
            ImportError: If the optional [ai] dependencies are not installed
        """
        self._ai_client_init_attempted = True
        from doc_parse_convert.ai.client import AIClient

        try:
            self._ai_client = AIClient(self.config)
            logger.info("Successfully initialized AI client")
        except Exception as e:
            logger.error(f"Failed to initialize AI client: {str(e)}")
            self._ai_client = None

    @abstractmethod
    def load(self, file_path: str) -> None:
        """Load the document from the given path."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the document and free resources."""
        pass

    @abstractmethod
    def get_table_of_contents(self) -> List[Chapter]:
        """Extract the table of contents."""
        pass

    @abstractmethod
    def split_by_chapters(self, output_dir: str) -> None:
        """Split the document into separate files by chapters."""
        pass

    @abstractmethod
    def extract_chapter_text(self, chapter: Chapter) -> ChapterContent:
        """Extract text from a specific chapter."""
        pass


class ContentExtractor(ABC):
    """Base class for content extractors."""

    def __init__(self, config: ProcessingConfig):
        self.config = config

    @abstractmethod
    def extract_text(self, content: Any) -> str:
        """Extract text from the given content."""
        pass

    @abstractmethod
    def extract_structure(self, content: Any) -> List[Chapter]:
        """Extract structural information from the content."""
        pass
