"""
Configuration for document processing.
"""

import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional

# Configure logging
import os
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Create console handler with a higher log level
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(console_formatter)
logger.addHandler(console_handler)

# Determine log directory
log_dir = os.environ.get('DOC_PARSE_CONVERT_LOG_DIR')
if not log_dir:
    log_dir = os.path.join(tempfile.gettempdir(), 'doc_parse_convert_logs')

os.makedirs(log_dir, exist_ok=True)

# Create file handler with configurable log level
log_file_path = os.path.join(log_dir, 'content_extraction.log')
file_handler = logging.FileHandler(log_file_path)

# Get log level from environment, default to INFO for security
log_level = os.environ.get('DOC_PARSE_LOG_LEVEL', 'INFO').upper()
file_log_level = getattr(logging, log_level, logging.INFO)
file_handler.setLevel(file_log_level)

file_formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
)
file_handler.setFormatter(file_formatter)
logger.addHandler(file_handler)

# Log configuration
logger.info(f"Logging to file: {log_file_path}")
logger.info(f"File log level: {logging.getLevelName(file_log_level)}")
if file_log_level > logging.DEBUG:
    logger.info("Set DOC_PARSE_LOG_LEVEL=DEBUG environment variable to enable debug logging")
logger.warning("SECURITY: Debug logging may expose sensitive credentials - use only for development")

# Allowed pandoc executables (whitelist)
ALLOWED_PANDOC_EXECUTABLES = [
    "pandoc",                                      # Unix-like systems (in PATH)
    "/usr/bin/pandoc",                             # Linux
    "/usr/local/bin/pandoc",                       # macOS
    "C:\\Program Files\\Pandoc\\pandoc.exe",       # Windows
    "C:\\Program Files (x86)\\Pandoc\\pandoc.exe"  # Windows 32-bit
]


class ExtractionStrategy(Enum):
    """Strategies for extracting content from documents."""
    NATIVE = "native"
    AI = "ai"
    OCR = "ocr"


@dataclass
class ProcessingConfig:
    """Configuration for document processing."""
    # Gemini configuration (requires the [ai] extra).
    # Use Vertex AI (project_id + credentials) or the Gemini Developer API (gemini_api_key).
    project_id: Optional[str] = None
    vertex_ai_location: Optional[str] = None
    gemini_model_name: Optional[str] = None
    service_account_file: Optional[str] = None
    use_application_default_credentials: bool = False
    gemini_api_key: Optional[str] = field(default=None, repr=False)  # Gemini Developer API key; takes precedence over Vertex AI settings

    # GCS & Jina configuration for HTML to Markdown conversion
    jina_api_token: Optional[str] = field(default=None, repr=False)
    gcs_bucket_name: Optional[str] = None
    service_account_json: Optional[str] = field(default=None, repr=False)  # Raw JSON string of service account credentials
    gcs_default_prefix: Optional[str] = None  # Default path prefix for uploads

    # Extraction strategy configuration
    toc_extraction_strategy: ExtractionStrategy = ExtractionStrategy.NATIVE  # Strategy for table of contents extraction
    content_extraction_strategy: ExtractionStrategy = ExtractionStrategy.NATIVE  # Strategy for chapter content extraction

    # Processing configuration
    max_pages_for_preview: int = 200  # Default is to only look at first 200 pages
    image_quality: int = 300  # DPI for image conversion

    # Image processing configuration
    image_batch_size: int = 10  # Process images in batches of this size

    # Pandoc configuration
    pandoc_executable: str = "pandoc"  # Must be in ALLOWED_PANDOC_EXECUTABLES

    # Subprocess configuration
    subprocess_timeout: int = 300  # 5 minutes default

    # AI retry configuration
    retry_attempts: int = 10
    retry_min_wait: int = 1  # seconds
    retry_max_wait: int = 60  # seconds

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Auto-populate service_account_json from service_account_file if not provided
        if self.service_account_file and not self.service_account_json:
            try:
                sa_path = Path(self.service_account_file)
                if sa_path.exists():
                    self.service_account_json = sa_path.read_text(encoding='utf-8')
                    logger.debug("Loaded service_account_json from service_account_file")
                else:
                    logger.warning(f"Service account file not found: {self.service_account_file}")
            except Exception as e:
                logger.warning(f"Failed to read service account file: {e}")

        # Validate pandoc executable
        if self.pandoc_executable not in ALLOWED_PANDOC_EXECUTABLES:
            raise ValueError(
                f"Pandoc executable '{self.pandoc_executable}' is not allowed. "
                f"Must be one of: {ALLOWED_PANDOC_EXECUTABLES}"
            )
