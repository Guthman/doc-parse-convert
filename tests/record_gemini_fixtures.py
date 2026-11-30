"""
Re-record the Gemini response fixtures in tests/fixtures/gemini/ from real API calls.

This makes a few real (billed) API calls. Credentials are resolved like the
integration tests: GEMINI_API_KEY, or GOOGLE_APPLICATION_CREDENTIALS / ADC.

    python tests/record_gemini_fixtures.py

Re-record when prompts, response schemas or the google-genai SDK change.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pymupdf

from gemini_fakes import FIXTURES_DIR, live_config
from doc_parse_convert.ai.client import AIClient
from doc_parse_convert.ai.prompts import get_content_extraction_prompt
from doc_parse_convert.ai.schemas import get_content_extraction_schema
from doc_parse_convert.image_extraction import ImageContentExtractor
from doc_parse_convert.utils.image import ImageConverter

TEST_FILES_DIR = Path(__file__).parent.parent / "test_files"


class RecordingModels:
    """Wraps `genai.Client().models` and keeps the last response."""

    def __init__(self, models):
        self._models = models
        self.last_response = None

    def generate_content(self, **kwargs):
        self.last_response = self._models.generate_content(**kwargs)
        return self.last_response


class RecordingClient:
    def __init__(self, client):
        # Keep the client alive: genai closes its HTTP connection when the Client is garbage-collected
        self._client = client
        self.models = RecordingModels(client.models)


def save(recorder: RecordingClient, name: str) -> None:
    path = FIXTURES_DIR / f"{name}.json"
    # HTTP metadata is noise for the tests; `parsed` is derived client-side and does not round-trip
    json_text = recorder.models.last_response.model_dump_json(
        exclude_none=True, exclude={"sdk_http_response", "parsed"}, indent=2
    )
    path.write_text(json_text + "\n", encoding="utf-8")
    print(f"Saved {path}")


def main() -> None:
    config = live_config(image_batch_size=5)
    if config is None:
        sys.exit("No credentials: set GEMINI_API_KEY or GOOGLE_APPLICATION_CREDENTIALS")

    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    recorder = RecordingClient(AIClient._create_client(config))
    ai_client = AIClient(config, client=recorder)

    with pymupdf.open(TEST_FILES_DIR / "LLMAll_en-US_FINAL.pdf") as doc:
        # Table of contents from the first pages
        ai_client.extract_structure_from_images(
            ImageConverter.convert_to_images(doc, num_pages=5, start_page=0)
        )
        save(recorder, "toc_response")

        # Content of two pages
        ai_client.generate_json(
            ImageConverter.convert_to_images(doc, num_pages=2, start_page=4),
            get_content_extraction_prompt(),
            get_content_extraction_schema(),
        )
        save(recorder, "content_response")

    # Table image
    ImageContentExtractor(ai_client, config).extract(TEST_FILES_DIR / "table_test.png")
    save(recorder, "image_table_response")


if __name__ == "__main__":
    main()
