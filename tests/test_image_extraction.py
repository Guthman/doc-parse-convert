"""
Tests for the image content extraction module.

These tests verify the simplified flat schema designed to minimize API errors
by focusing on quantitative data extraction (tables and chart data points).
"""

import base64
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from doc_parse_convert.image_extraction import (
    ImageContentExtractor,
    ExtractedImageData,
    DataPoint,
)
from doc_parse_convert.image_extraction.schemas import get_image_extraction_schema
from doc_parse_convert.image_extraction.extractor import SUPPORTED_IMAGE_TYPES
from doc_parse_convert.config import ProcessingConfig
from doc_parse_convert.ai.client import AIClient


# --- Fixtures ---

@pytest.fixture
def test_files_dir():
    """Return the path to the test files directory."""
    return Path(__file__).parent.parent / "test_files"


@pytest.fixture
def table_image_path(test_files_dir):
    """Return the path to the table test image."""
    image_path = test_files_dir / "table_test.png"
    if not image_path.exists():
        pytest.skip(f"Table test image not found at {image_path}")
    return image_path


@pytest.fixture
def mock_ai_client():
    """Create a mock AI client for unit tests."""
    mock_client = Mock(spec=AIClient)
    mock_client.config = Mock()
    return mock_client


@pytest.fixture
def mock_config():
    """Create a mock processing config."""
    return Mock(spec=ProcessingConfig)


@pytest.fixture
def extractor(mock_ai_client, mock_config):
    """Create an ImageContentExtractor with mocked dependencies."""
    return ImageContentExtractor(mock_ai_client, mock_config)


# --- Unit Tests ---

class TestSchemas:
    """Tests for Pydantic schemas."""

    def test_data_point(self):
        """Test DataPoint schema."""
        dp = DataPoint(label="Category A", value=42.5)
        assert dp.label == "Category A"
        assert dp.value == 42.5

    def test_extracted_image_data_with_table(self):
        """Test ExtractedImageData with markdown table."""
        data = ExtractedImageData(
            markdown_table="| A | B |\n|---|---|\n| 1 | 2 |"
        )
        assert data.markdown_table == "| A | B |\n|---|---|\n| 1 | 2 |"
        assert data.chart_data is None

    def test_extracted_image_data_with_chart(self):
        """Test ExtractedImageData with chart data."""
        data = ExtractedImageData(
            chart_data=[
                DataPoint(label="2020", value=100),
                DataPoint(label="2021", value=150),
            ]
        )
        assert data.markdown_table is None
        assert len(data.chart_data) == 2
        assert data.chart_data[0].label == "2020"
        assert data.chart_data[0].value == 100

    def test_extracted_image_data_with_both(self):
        """Test ExtractedImageData with both table and chart data."""
        data = ExtractedImageData(
            markdown_table="| X | Y |\n|---|---|\n| 1 | 2 |",
            chart_data=[DataPoint(label="A", value=10)]
        )
        assert data.markdown_table is not None
        assert data.chart_data is not None

    def test_extracted_image_data_empty(self):
        """Test ExtractedImageData with no data (e.g., photograph)."""
        data = ExtractedImageData()
        assert data.markdown_table is None
        assert data.chart_data is None

    def test_get_image_extraction_schema(self):
        """Test that the simplified Gemini schema is valid."""
        schema = get_image_extraction_schema()
        assert schema["type"] == "OBJECT"
        assert "markdown_table" in schema["properties"]
        assert "chart_data" in schema["properties"]
        # No required fields - both are optional
        assert "required" not in schema


class TestImageContentExtractor:
    """Tests for the ImageContentExtractor class."""

    def test_supported_image_types(self):
        """Test that common image formats are supported."""
        assert ".png" in SUPPORTED_IMAGE_TYPES
        assert ".jpg" in SUPPORTED_IMAGE_TYPES
        assert ".jpeg" in SUPPORTED_IMAGE_TYPES
        assert SUPPORTED_IMAGE_TYPES[".png"] == "image/png"
        assert SUPPORTED_IMAGE_TYPES[".jpg"] == "image/jpeg"

    def test_load_from_file(self, extractor, table_image_path):
        """Test loading image from file path."""
        image_bytes, mime_type = extractor._load_from_file(table_image_path)

        assert len(image_bytes) > 0
        assert mime_type == "image/png"
        # Check PNG magic bytes
        assert image_bytes[:8] == b'\x89PNG\r\n\x1a\n'

    def test_load_from_file_not_found(self, extractor):
        """Test error when file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            extractor._load_from_file(Path("/nonexistent/image.png"))

    def test_load_from_file_unsupported_extension(self, extractor, tmp_path):
        """Test error for unsupported file extension."""
        fake_file = tmp_path / "image.xyz"
        fake_file.write_bytes(b"fake data")

        with pytest.raises(ValueError, match="Unsupported image extension"):
            extractor._load_from_file(fake_file)

    def test_normalize_bytes_input(self, extractor):
        """Test normalizing bytes input."""
        test_bytes = b"fake image data"

        # Should require mime_type
        with pytest.raises(ValueError, match="mime_type is required"):
            extractor._normalize_image_input(test_bytes)

        # Should work with mime_type
        result_bytes, result_mime = extractor._normalize_image_input(
            test_bytes, mime_type="image/png"
        )
        assert result_bytes == test_bytes
        assert result_mime == "image/png"

    def test_normalize_base64_input(self, extractor):
        """Test normalizing base64 input."""
        original_bytes = b"fake image data"
        base64_str = base64.b64encode(original_bytes).decode()

        # Should require mime_type
        with pytest.raises(ValueError, match="mime_type is required"):
            extractor._normalize_image_input(base64_str)

        # Should work with mime_type
        result_bytes, result_mime = extractor._normalize_image_input(
            base64_str, mime_type="image/jpeg"
        )
        assert result_bytes == original_bytes
        assert result_mime == "image/jpeg"

    def test_normalize_path_input(self, extractor, table_image_path):
        """Test normalizing Path object input."""
        result_bytes, result_mime = extractor._normalize_image_input(table_image_path)

        assert len(result_bytes) > 0
        assert result_mime == "image/png"

    def test_normalize_string_path_input(self, extractor, table_image_path):
        """Test normalizing string file path input."""
        result_bytes, result_mime = extractor._normalize_image_input(str(table_image_path))

        assert len(result_bytes) > 0
        assert result_mime == "image/png"

    def test_parse_response_table(self, extractor):
        """Test parsing a table response."""
        response_data = {
            "markdown_table": "| A | B |\n|---|---|\n| 1 | 2 |"
        }

        result = extractor._parse_response(response_data)

        assert result.markdown_table == "| A | B |\n|---|---|\n| 1 | 2 |"
        assert result.chart_data is None

    def test_parse_response_chart(self, extractor):
        """Test parsing a chart response."""
        response_data = {
            "chart_data": [
                {"label": "Category A", "value": 10},
                {"label": "Category B", "value": 20}
            ]
        }

        result = extractor._parse_response(response_data)

        assert result.markdown_table is None
        assert len(result.chart_data) == 2
        assert result.chart_data[0].label == "Category A"
        assert result.chart_data[0].value == 10

    def test_parse_response_both(self, extractor):
        """Test parsing a response with both table and chart data."""
        response_data = {
            "markdown_table": "| X | Y |",
            "chart_data": [{"label": "A", "value": 5}]
        }

        result = extractor._parse_response(response_data)

        assert result.markdown_table == "| X | Y |"
        assert len(result.chart_data) == 1

    def test_parse_response_empty(self, extractor):
        """Test parsing a response without any data (e.g., photograph)."""
        response_data = {}

        result = extractor._parse_response(response_data)

        assert result.markdown_table is None
        assert result.chart_data is None


# --- Integration Tests (require API credentials) ---

@pytest.fixture
def image_extractor(processing_config):
    """Create an ImageContentExtractor with real AI client."""
    ai_client = AIClient(processing_config)
    return ImageContentExtractor(ai_client, processing_config)


class TestImageExtractionIntegration:
    """Integration tests that make real API calls.

    These tests require GOOGLE_APPLICATION_CREDENTIALS to be set.
    They will incur API costs.
    """

    def test_extract_table_from_file(self, image_extractor, table_image_path):
        """Test extracting a table from the test image file."""
        result = image_extractor.extract(table_image_path)

        # Verify table content was extracted
        assert result.markdown_table is not None
        assert len(result.markdown_table) > 0

        # Check for expected table content (case-insensitive)
        markdown = result.markdown_table.lower()
        assert "calcium" in markdown or "carbonate" in markdown or "|" in markdown

    def test_extract_table_from_bytes(self, image_extractor, table_image_path):
        """Test extracting from raw bytes."""
        with open(table_image_path, "rb") as f:
            image_bytes = f.read()

        result = image_extractor.extract(image_bytes, mime_type="image/png")

        # Should extract table data
        assert result.markdown_table is not None or result.chart_data is not None

    def test_extract_table_from_base64(self, image_extractor, table_image_path):
        """Test extracting from base64-encoded data."""
        with open(table_image_path, "rb") as f:
            image_bytes = f.read()

        base64_data = base64.b64encode(image_bytes).decode()

        result = image_extractor.extract(base64_data, mime_type="image/png")

        # Should extract table data
        assert result.markdown_table is not None or result.chart_data is not None
