import sys
from unittest.mock import patch

import pytest

from doc_parse_convert.config import ProcessingConfig, ExtractionStrategy
from doc_parse_convert.extraction.pdf import PDFProcessor


def test_no_ai_client_for_native_strategies():
    """Native-only processing never creates an AI client."""
    processor = PDFProcessor(ProcessingConfig(project_id="test-project"))
    assert processor.ai_client is None


def test_injected_ai_client_is_used(processing_config):
    """An injected AI client is used as-is."""
    sentinel = object()
    processor = PDFProcessor(processing_config, ai_client=sentinel)
    assert processor.ai_client is sentinel


def test_ai_client_created_lazily_once(processing_config):
    """The AI client is created on first access and reused afterwards."""
    pytest.importorskip("google.genai", reason="requires the [ai] extra")
    with patch("doc_parse_convert.ai.client.AIClient") as mock_ai_client:
        processor = PDFProcessor(processing_config)
        mock_ai_client.assert_not_called()

        assert processor.ai_client is mock_ai_client.return_value
        assert processor.ai_client is mock_ai_client.return_value
        mock_ai_client.assert_called_once_with(processing_config)


def test_ai_client_creation_failure_is_logged_not_raised(processing_config):
    """Credential problems leave ai_client unset; AI calls then fail with a clear error."""
    pytest.importorskip("google.genai", reason="requires the [ai] extra")
    with patch("doc_parse_convert.ai.client.AIClient", side_effect=RuntimeError("no credentials")) as mock_ai_client:
        processor = PDFProcessor(processing_config)
        assert processor.ai_client is None
        assert processor.ai_client is None
        mock_ai_client.assert_called_once()


def test_missing_ai_extra_raises_helpful_import_error(monkeypatch):
    """Using an AI strategy without the [ai] extra explains how to install it."""
    # Simulate google-genai not being installed
    monkeypatch.setitem(sys.modules, "google.genai", None)
    monkeypatch.delitem(sys.modules, "doc_parse_convert.ai.client", raising=False)

    config = ProcessingConfig(toc_extraction_strategy=ExtractionStrategy.AI)
    processor = PDFProcessor(config)
    with pytest.raises(ImportError, match=r"doc_parse_convert\[ai\]"):
        processor.ai_client
