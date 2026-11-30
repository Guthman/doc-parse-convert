"""
Shared fixtures for the test suite.
"""

import os
import pytest
from pathlib import Path

# Import directly from the modules instead of content_extraction
from doc_parse_convert.config import ProcessingConfig, ExtractionStrategy
from doc_parse_convert.utils.factory import ProcessorFactory


@pytest.fixture(scope="session")
def test_files_dir():
    """Return the path to the test files directory."""
    # Get the path to the test_files directory
    return Path(__file__).parent.parent / "test_files"


@pytest.fixture(scope="session")
def pdf_sample_path(test_files_dir):
    """Return the path to the PDF sample file."""
    pdf_path = test_files_dir / "LLMAll_en-US_FINAL.pdf"
    if not pdf_path.exists():
        pytest.skip(f"PDF sample file not found at {pdf_path}")
    return str(pdf_path)


@pytest.fixture(scope="session")
def epub_sample_path(test_files_dir):
    """Return the path to the EPUB sample file."""
    epub_path = test_files_dir / "Quick Start Guide - John Schember.epub"
    if not epub_path.exists():
        pytest.skip(f"EPUB sample file not found at {epub_path}")
    return str(epub_path)


@pytest.fixture(scope="session")
def jina_api_key():
    """Get Jina API key from environment variables.

    Skips tests if API key is not available.
    """
    api_key = os.environ.get("JINA_API_KEY")
    if not api_key:
        pytest.skip("JINA_API_KEY environment variable not set")
    return api_key


@pytest.fixture
def processing_config():
    """Processing configuration with AI strategies for unit tests (no credentials, no retry delays)."""
    return ProcessingConfig(
        gemini_model_name="gemini-test-model",
        toc_extraction_strategy=ExtractionStrategy.AI,
        content_extraction_strategy=ExtractionStrategy.AI,
        retry_attempts=3,
        retry_min_wait=0,
        retry_max_wait=0,
        image_quality=50,  # Low DPI keeps page rendering fast; the fake client ignores the images
    )


@pytest.fixture
def fake_genai_client():
    """Fake google-genai client answering with recorded fixtures (see tests/gemini_fakes.py)."""
    pytest.importorskip("google.genai", reason="requires the [ai] extra")
    from gemini_fakes import FakeGenaiClient, route_by_schema
    return FakeGenaiClient(route_by_schema)


@pytest.fixture
def ai_client(processing_config, fake_genai_client):
    """AI client backed by the fake genai client."""
    from doc_parse_convert.ai.client import AIClient
    return AIClient(processing_config, client=fake_genai_client)


@pytest.fixture
def pdf_processor(processing_config, pdf_sample_path, ai_client):
    """PDF processor using AI strategies, backed by the fake genai client."""
    processor = ProcessorFactory.create_processor(pdf_sample_path, processing_config, ai_client=ai_client)
    # Use a try-finally block to ensure the processor is closed
    try:
        yield processor
    finally:
        processor.close()


@pytest.fixture
def live_processing_config():
    """Processing configuration for real API calls; skips when no credentials are available."""
    pytest.importorskip("google.genai", reason="requires the [ai] extra")
    from gemini_fakes import live_config
    config = live_config()
    if config is None:
        pytest.skip("Set GEMINI_API_KEY or GOOGLE_APPLICATION_CREDENTIALS to run integration tests")
    return config


@pytest.fixture(scope="function")
def temp_output_dir(tmp_path):
    """Create a temporary directory for test outputs."""
    return tmp_path
