# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`doc_parse_convert` is a Python library for document content extraction and conversion. It supports PDF document processing with optional AI-assisted extraction (Gemini via the `google-genai` SDK, on Vertex AI or the Gemini Developer API), EPUB conversion, and hierarchical document structure analysis.

## Running Tests

```bash
# Unit tests (default): fake Gemini client, no network, no credentials
pytest

# Integration tests: real (billed) API calls, deselected by default
pytest -m integration

# Run specific test file
pytest tests/test_image_converter.py
```

### How AI is tested

- Unit tests inject `tests/gemini_fakes.FakeGenaiClient` into `AIClient(config, client=...)` (or `PDFProcessor(config, ai_client=...)`). It returns real `google.genai.types.GenerateContentResponse` objects from recorded fixtures in `tests/fixtures/gemini/`.
- Re-record fixtures with `python tests/record_gemini_fixtures.py` after changing prompts, schemas, or the SDK.
- AI tests use `pytest.importorskip("google.genai")`, so the default suite also runs on a core-only install. `tests/test_optional_dependencies.py` verifies the core works with optional packages blocked.

### Integration test credentials

- `GEMINI_API_KEY`: Gemini Developer API (preferred when set)
- `GOOGLE_APPLICATION_CREDENTIALS`: service account key or ADC file, for Vertex AI
- `JINA_API_KEY`: Jina API key for HTML to Markdown conversion

## Development Setup

```bash
# Install in development mode with all optional features
pip install -e ".[all]"

# Core only (no Google/AI dependencies)
pip install -e .
```

### Optional extras

- `ai`: google-genai, google-auth, pydantic, tenacity. Needed for `ExtractionStrategy.AI`, `AIClient`, `image_extraction`.
- `gcs`: google-auth. Needed for GCS uploads in `conversion/storage.py`.

Core modules must not import these at module level. Import them lazily inside the AI/GCS code paths; `ai/client.py` and `storage.get_gcs_token` raise an `ImportError` naming the extra to install.

### External System Dependencies

Some features require external tools:
- **Pandoc**: EPUB to PDF conversion
- **wkhtmltopdf**: HTML to PDF conversion

## Architecture

### Core Processing Flow

1. **Document Loading**: `ProcessorFactory.create_processor()` auto-detects file type and creates appropriate processor (currently only PDF via `PDFProcessor`)
2. **Table of Contents Extraction**: Supports two strategies:
   - `ExtractionStrategy.NATIVE`: Uses PyMuPDF's built-in TOC extraction
   - `ExtractionStrategy.AI`: Uses Gemini vision model to analyze page images
3. **Content Extraction**: Extracts text/structure from chapters using same strategy options
4. **Structure Extraction**: `DocumentStructureExtractor` builds hierarchical document structure with page ranges

### Key Architectural Patterns

**Strategy Pattern for Extraction**: The `ExtractionStrategy` enum (NATIVE/AI/OCR) allows switching between extraction methods via `ProcessingConfig`. No automatic fallbacks - explicit strategy selection required.

**Processor Factory**: `ProcessorFactory` creates appropriate `DocumentProcessor` subclass based on file extension. Currently supports PDF; designed for future EPUB support.

**AI Client Abstraction**: `AIClient` wraps the `google-genai` SDK with:
- Backend selection: Gemini Developer API when `gemini_api_key` is set (pinned to API version `v1beta`, which supports JSON mode), otherwise Vertex AI (`project_id`, `vertex_ai_location`, service account file or ADC)
- `generate_json(images, prompt, response_schema)`: the entry point used by extractors; callers never build SDK types themselves
- Retry logic via `tenacity` (configurable attempts/backoff); client errors other than 408/429 are not retried
- Structured output via JSON schemas (see `doc_parse_convert/ai/schemas.py`)

**Lazy AI client**: `DocumentProcessor.ai_client` is created on first access, only when an AI strategy is configured. It can be injected via the constructor or `ProcessorFactory.create_processor(..., ai_client=...)`.

**Image Conversion Layer**: `ImageConverter` (in `doc_parse_convert/utils/image.py`) converts PDF pages to images for AI processing. Supports context manager pattern and iteration.

### Module Structure

```
doc_parse_convert/
├── config.py              # ProcessingConfig, ExtractionStrategy, logging setup
├── extraction/
│   ├── base.py           # DocumentProcessor & ContentExtractor abstract base classes
│   ├── pdf.py            # PDFProcessor implementation
│   └── structure.py      # DocumentStructureExtractor for hierarchical analysis
├── ai/
│   ├── client.py         # AIClient for Gemini (google-genai) interaction
│   ├── prompts.py        # AI prompt templates
│   └── schemas.py        # JSON schemas for structured AI output
├── models/
│   ├── document.py       # Chapter, DocumentSection data classes
│   └── content.py        # ChapterContent, PageContent, TextBox, etc.
├── conversion/
│   ├── epub.py          # EPUB conversion functions
│   ├── html.py          # HTML conversion & Jina integration
│   └── storage.py       # GCS upload for HTML→Markdown pipeline
└── utils/
    ├── factory.py       # ProcessorFactory
    └── image.py         # ImageConverter for PDF→image conversion
```

### Important Implementation Details

**Caching**: `PDFProcessor` caches TOC in `_chapters_cache` - cleared on `load()` or `close()`

**Page Numbering**: Internal page numbers are 0-based; user-facing are 1-based. `DocumentSection` supports both physical pages (0-based indexing) and logical pages (as displayed in PDF).

**AI Error Debugging**: When `AI_DEBUG_DIR` environment variable is set, the AI client saves timestamped debug directories containing:
- Problematic images that caused errors
- Complete error diagnostics
- Request parameters and response data

**Credential Handling**: Supports a Gemini API key (`gemini_api_key`), service account files (`service_account_file`) and Application Default Credentials (`use_application_default_credentials=True`). Secret fields are excluded from the `ProcessingConfig` repr.

**Retry Logic**: AI calls use `tenacity` with exponential backoff (`retry_attempts`, `retry_min_wait`, `retry_max_wait` in `ProcessingConfig`)

## Configuration

The library uses `ProcessingConfig` for all settings:

```python
config = ProcessingConfig(
    # Vertex AI settings (or gemini_api_key="..." for the Gemini Developer API)
    project_id="your-project-id",
    vertex_ai_location="us-central1",
    gemini_model_name="gemini-2.5-flash",
    use_application_default_credentials=True,

    # Extraction strategies (NATIVE or AI)
    toc_extraction_strategy=ExtractionStrategy.NATIVE,
    content_extraction_strategy=ExtractionStrategy.AI,

    # Processing parameters
    max_pages_for_preview=200,
    image_quality=300  # DPI for AI processing
)
```

Environment variables (can be set in `.env` file):
- `JINA_API_KEY`: For HTML→Markdown via Jina API
- `AI_DEBUG_DIR`: Directory for saving AI error debug artifacts
- `DOC_PARSE_CONVERT_LOG_DIR`: Override default log directory (default: system temp)

## Logging

Logging is configured in `config.py`:
- Console: INFO level
- File: DEBUG level → `<temp>/doc_parse_convert_logs/content_extraction.log` (or `$DOC_PARSE_CONVERT_LOG_DIR`)
- AI client has extensive debug logging for troubleshooting API issues

## Common Patterns

### Always close processors
```python
processor = PDFProcessor(config)
processor.load("file.pdf")
try:
    # ... use processor ...
finally:
    processor.close()
```

### Use ProcessorFactory for automatic type detection
```python
processor = ProcessorFactory.create_processor("document.pdf", config)
# Factory automatically calls load()
```

### AI vs Native extraction
- **NATIVE**: Fast, no API costs, works if PDF has embedded TOC
- **AI**: Slower, incurs Gemini API costs, requires the `ai` extra, works on any PDF with visual structure
