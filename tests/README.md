# Test Suite

This directory contains the test suite for the guthman-information-extraction-utilities package.

## Overview

The test suite is organized as follows:

- `conftest.py`: Shared fixtures and utilities
- `test_image_converter.py`: Tests for the ImageConverter class
- `test_document_processor.py`: Tests for document loading and processing
- `test_structure_extraction.py`: Tests for document structure extraction
- `test_content_extraction.py`: Tests for content extraction
- `test_content_conversion.py`: Tests for EPUB conversion functionality
- `test_end_to_end.py`: End-to-end tests for the full processing pipeline

## Running Tests

```bash
# Unit tests (default): no network access, no credentials, no API costs
pytest

# Integration tests: real (billed) Gemini API calls
pytest -m integration

# Specific test file
pytest tests/test_image_converter.py
```

AI tests are skipped automatically when the `[ai]` extra is not installed, so the
default suite also works on a core-only install (`pip install -e .`).
`test_optional_dependencies.py` checks that the core library works with all optional
dependencies blocked.

## How AI Calls Are Tested

- **Unit tests** inject a fake `google.genai` client (`gemini_fakes.py`) into `AIClient`.
  It returns real `GenerateContentResponse` objects loaded from recorded responses in
  `fixtures/gemini/`, so request building and response parsing run against the actual
  SDK types without network access.
- **Integration tests** (`@pytest.mark.integration`) make a small number of real API calls
  with loose assertions, since model output varies between runs. They are deselected by default.
- **Re-recording fixtures**: run `python tests/record_gemini_fixtures.py` (real API calls)
  after changing prompts, response schemas or the google-genai SDK version.

## Environment Variables

Integration tests and fixture recording use either backend:

- `GEMINI_API_KEY`: Gemini Developer API key (preferred when set)
- `GOOGLE_APPLICATION_CREDENTIALS`: Path to a Google Cloud service account key or
  Application Default Credentials file, for Vertex AI
- `DOC_PARSE_TEST_GEMINI_MODEL`: Model to use (default: `gemini-2.5-flash`)
- `JINA_API_KEY`: Jina API key for HTML to Markdown conversion

Tests that require credentials are skipped if they are not set.

## Test Data

The tests use sample files from the `test_files` directory:

- `LLMAll_en-US_FINAL.pdf`: Sample PDF file
- `Quick Start Guide - John Schember.epub`: Sample EPUB file

## Important Notes

1. Only integration tests (`pytest -m integration`) call the Gemini API and incur costs.

2. The test suite includes proper setup and teardown to ensure resources are properly cleaned up after tests.
