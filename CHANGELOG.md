# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-11-30

0.7.0 was never published to PyPI. Upgrading from PyPI 0.6.x, also read the 0.7.0 notes below (breaking changes to the image extraction schema).

### Security

- Require Pillow `>=13.0.0,<14.0.0` to resolve Dependabot alerts for Pillow `<13.0.0`
  (decompression-bomb check bypasses, PDF page-tree recursion/resource exhaustion, TIFF/WMF/APNG/MIC memory issues)
- Require requests `>=2.32.4` (fixes CVE-2024-47081 `.netrc` credential leak)
- Secret fields (`gemini_api_key`, `jina_api_token`, `service_account_json`) are excluded from the `ProcessingConfig` repr, so they no longer leak into logs

### Changed (BREAKING)

- AI and Google Cloud dependencies are now optional extras. The core install no longer pulls in any Google or AI packages
  - `pip install "doc_parse_convert[ai]"` for AI-assisted extraction (`ExtractionStrategy.AI`, `AIClient`, `image_extraction`)
  - `pip install "doc_parse_convert[gcs]"` for Google Cloud Storage uploads
  - `pip install "doc_parse_convert[all]"` for everything
  - Using an AI or GCS feature without its extra raises an `ImportError` naming the extra to install
- Migrated from the deprecated Vertex AI SDK (`vertexai.generative_models`, `google-cloud-aiplatform`) to `google-genai`
  - `AIClient.model` is now the model name (str) rather than a `GenerativeModel`; the SDK client is `AIClient.client`
  - `GEMINI_SAFETY_CONFIG` was removed from `doc_parse_convert.config`; safety settings are now `doc_parse_convert.ai.client.GEMINI_SAFETY_SETTINGS`
  - The no-op `HARM_CATEGORY_UNSPECIFIED` safety setting was dropped
- `DocumentProcessor.ai_client` is created lazily on first use, and only when an AI extraction strategy is configured (previously whenever `project_id` and `vertex_ai_location` were set)
- Raised minimum supported Python to `>=3.11` (Pillow 13 and PyMuPDF 2 no longer support Python 3.10, which is end-of-life)
- Removed the unused `google-api-core` and `google-auth-oauthlib` dependencies

### Added

- Gemini Developer API support: set `ProcessingConfig.gemini_api_key` to use an API key instead of a Google Cloud project
- `AIClient.generate_json(images, prompt, response_schema)` for image + prompt requests with structured JSON output
- `AIClient(config, client=...)`, `PDFProcessor(config, ai_client=...)` and `ProcessorFactory.create_processor(..., ai_client=...)` accept pre-configured clients (sharing a client, testing)

### Fixed

- AI content extraction (`extract_chapter_text` with `ExtractionStrategy.AI`) always failed with "No valid images to process"
- AI structure extraction returned flat `Chapter` objects instead of a `DocumentSection` hierarchy, so `export_structure()` failed; sections are now nested by level with page ranges
- AI table-of-contents results are ordered by page across batches (previously each batch was ordered separately)
- AI TOC and content extraction now respect `ProcessingConfig.image_quality` (previously always 300 DPI)
- Client errors that cannot succeed on retry (e.g. HTTP 400/403/404) are no longer retried

### Changed

- Packaging moved from `setup.py` to `pyproject.toml` (SPDX license metadata, project URLs); `requirements.txt` removed in favour of the `[ai]`, `[gcs]` and `[all]` extras
- Releases are published with PyPI Trusted Publishing (OIDC) and PEP 740 attestations instead of a stored API token; the release build uses a hash-locked toolchain (`requirements/release.txt`)
- Supply-chain hygiene: GitHub Actions pinned to commit SHAs (enforced by repository setting), least-privilege workflow permissions, zizmor workflow linting, Dependabot version updates for actions, pip and pre-commit hooks, a protected `master` branch with required checks, and a weekly scheduled test run
- The Gitleaks pre-commit hook now builds the pinned Gitleaks version and scans staged changes, matching the version used in CI
- Allow pymupdf 2.x (`>=1.25.0,<3.0.0`) and switch from the deprecated `fitz` import name to `pymupdf`
- Declared previously missing runtime dependency `pathvalidate`
- Updated GitHub Actions to Node 24-based versions (checkout v7, setup-python v7, upload-artifact v7, gitleaks-action v3); publish workflows now build with Python 3.12
- Added a test workflow running the unit tests on Python 3.11-3.13 with and without optional dependencies
- Tests no longer call real APIs by default: unit tests use a fake Gemini client with recorded responses, and real-API tests are opt-in via `pytest -m integration`

## [0.7.0] - 2025-12-26

### Changed (BREAKING)

- Reworked image content extraction to a simplified, flat schema
  - `ExtractedImageData` now exposes only `markdown_table` (Optional[str]) and `chart_data` (Optional[List[DataPoint]])
  - `DataPoint` has just `label` (str) and `value` (float)
  - **Removed** `ImageType`, `TableData`, `ChartData`, `CompoundData`, and the `image_type`, `description`, `content`, and `confidence` fields
  - Motivation: the previous nested/recursive schema was unreliable and triggered Vertex AI API errors (InvalidArgument/503)
  - Consequence: image classification, prose descriptions, compound sub-figure handling, and confidence scoring are no longer produced. Images that are neither a table nor a chart (photographs, diagrams, text blocks) return empty fields.
- `upload_to_gcs` now auto-detects the upload `Content-Type` from the file extension (previously hardcoded to `text/html`)
- Updated dependency version ranges
  - Pillow: `>=9.0.0,<13.0.0` (expanded upper bound)
  - tenacity: `>=8.0.0,<10.0.0` (expanded upper bound)
- Raised minimum supported Python to `>=3.10` (the codebase uses PEP 604 / PEP 585 syntax)

### Added

- Optional `metadata` parameter to `ImageContentExtractor.extract()`
  - Allows passing contextual information (chapter, page number, document title, etc.) into the extraction prompt
- GCS batch upload utilities in `doc_parse_convert.conversion.storage`
  - `upload_to_gcs_batch` for uploading many files in parallel, continuing on individual errors
  - `upload_manifest_images` for uploading images referenced by a manifest and annotating each entry with its `gcs_url`
  - `UploadResult` and `BatchUploadResult` result dataclasses
- `upload_to_gcs` gained `gcs_prefix`, `content_type`, and `access_token` keyword arguments
- New `gcs_default_prefix` configuration option for a default upload path prefix
- `ProcessingConfig` now auto-loads `service_account_json` from `service_account_file` when only the file path is provided
- New utility scripts for EPUB image extraction (in `todo/html-image-extraction/`)
  - `analyze_xhtml_structure.py` for analyzing EPUB XHTML structure
  - `extract_images_from_epub.py` for extracting images with comprehensive metadata

### Improved

- Image extraction prompt rewritten to be concise and focused on quantitative data (tables and chart data points), reducing API errors
- Example script updated to demonstrate the simplified extraction API

## [0.6.0] - 2025-11-19

### Added

- New `image_extraction` module for AI-based image content extraction
  - `ImageContentExtractor` class for analyzing images and extracting structured data
  - Support for multiple input formats: file paths, raw bytes, and base64-encoded data
  - `ImageType` enum for classifying images (TABLE, CHART_OR_GRAPH, DIAGRAM, PHOTOGRAPH, TEXT_BLOCK, COMPOUND, OTHER)
  - Structured output schemas: `TableData` (markdown), `ChartData` (with data points), `CompoundData` (nested elements)
  - Auto-detection of MIME types from file extensions
- New utility modules:
  - `validators.py` for input validation helpers
  - `io_helpers.py` for I/O utility functions
- Gitleaks setup for secret detection in commits
- Comprehensive test suite for image extraction functionality

### Changed

- Enhanced logging and validation in structure extraction
- Improved AI client error handling and retry logic
- Updated Pillow dependency requirement

## [0.5.4] - 2025-03-28

### Fixed

- Fixed TypeError in document structure extraction when comparing None and int values
- Modified native TOC extraction to return empty list instead of raising error when no TOC is found
- Improved graceful handling of PDFs without table of contents
- Enhanced robustness of the hierarchy reconstruction algorithm for document sections

## [0.5.3] - 2025-03-28

### Fixed

- Fixed circular import issues involving PDFProcessor, ImageConverter, and ProcessorFactory modules
- Restructured imports to avoid dependency cycles using dynamic imports
- Updated test files to match the new module structure
- Improved module organization by importing directly from specific modules rather than through content_extraction

## [0.5.2] - 2025-03-28

### Fixed

- Fixed InvalidArgument 400 errors from Vertex AI API by completely redesigning the response schema approach:
  - Removed nested structures (no more 'children' arrays)
  - Used ultra-short property names (single-letter identifiers) to reduce payload size
  - Eliminated required fields constraints
  - Implemented post-processing to reconstruct hierarchical structure from flat data
- Further reduced maximum number of pages processed to 20 for TOC extraction
- Improved prompt instructions with specific field name guidance
- Added additional error diagnostics mentioning structure simplification
- Implemented hierarchy reconstruction algorithm to rebuild document tree from flat data

## [0.5.1] - 2025-03-27

### Fixed

- Fixed InvalidArgument 400 errors from Vertex AI API by simplifying response schemas
- Limited maximum number of pages processed to 30 to avoid oversized requests
- Simplified property names in response schema to reduce complexity
- Improved error diagnostics for API request issues
- Reduced number of required fields in response schema
- Updated prompt instructions for better AI response compatibility

## [0.5.0] - 2025-03-27

### Added

- Enhanced error diagnostics for AI API calls with detailed error information
- Comprehensive debug system for saving problematic images when AI calls fail
- Timestamp-based debug directory structure to organize debug artifacts
- Size-based image quality adjustment for large documents
- Image size validation and warnings for potentially oversized requests
- Better error messages for specific API error types

### Improved

- More robust error handling in AI structure extraction
- Improved logging with detailed API request information
- Enhanced validation of extraction results
- Better handling of missing end_page values in document structure
- Enhanced prompt for document structure extraction
- Auto-adjusted image quality based on document page count

### Fixed

- Fixed handling of InvalidArgument API errors with detailed diagnostics
- Better error messages with root cause analysis
- Page number conversions from 1-based (API response) to 0-based (internal)

## [0.4.0] - 2025-03-27

### Added

- Enhanced AI error reporting with detailed request and response logging
- Debug option to save problematic images when AI API calls fail
- Separate test functions for individual extraction strategies (native and AI)

### Changed

- Removed automatic fallbacks when extraction strategies fail
- Modified `extract_structure` to strictly follow the specified extraction strategy
- Updated `get_table_of_contents` to use only the configured strategy
- Improved API error diagnostics and handling
- Test improvements:
  - Made end-to-end tests work without requiring AI credentials
  - Created synthetic chapters for testing PDFs without TOC
  - Added more robust extraction result validation
  - Properly skipped AI-dependent tests when credentials are unavailable

### Fixed

- Fixed error messages appearing in test logs from failed AI extraction attempts
- Improved error handling for different API response formats
- Added better validation of API responses

## [0.3.3] - 2025-03-27

### Improved

- Enhanced the TOC extraction prompt to better handle document hierarchy
- Improved ability to detect subheadings based on visual cues like font size, formatting, and indentation
- Fixed issues with heading level detection to properly identify parent-child relationships

## [0.3.2] - 2025-03-27

### Fixed

- Fixed AI TOC extraction to better handle multiple chapters on the same page
- Modified chapter end page assignment by sorting chapters by page number and level
- Updated tests to accommodate documents with non-ascending chapter page numbers
- Improved robustness when working with complex document structures
