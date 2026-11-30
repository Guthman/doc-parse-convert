"""
Test doubles and helpers for Gemini (google-genai) interactions.

Unit tests inject a FakeGenaiClient into AIClient, so all of our request building and
response parsing runs against real google-genai types without any network access.
Canned responses live in tests/fixtures/gemini/ and were captured from real API calls
with tests/record_gemini_fixtures.py.
"""

import json
import os
from pathlib import Path
from typing import Callable, Optional, Union

from google.genai import types

from doc_parse_convert.config import ProcessingConfig, ExtractionStrategy

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "gemini"

# Model used by the integration tests and fixture recording
LIVE_MODEL_NAME = os.environ.get("DOC_PARSE_TEST_GEMINI_MODEL", "gemini-2.5-flash")


def load_response(name: str) -> types.GenerateContentResponse:
    """Load a recorded GenerateContentResponse fixture by name (without extension)."""
    path = FIXTURES_DIR / f"{name}.json"
    return types.GenerateContentResponse.model_validate_json(path.read_text(encoding="utf-8"))


def text_response(text: Union[str, list, dict]) -> types.GenerateContentResponse:
    """Build a minimal successful response; non-string payloads are JSON-encoded."""
    if not isinstance(text, str):
        text = json.dumps(text)
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part(text=text)]),
                finish_reason=types.FinishReason.STOP,
            )
        ]
    )


Responder = Callable[[list, types.GenerateContentConfig], types.GenerateContentResponse]


class FakeModels:
    """Stands in for `genai.Client().models`, recording every generate_content call."""

    def __init__(self, responses: Union[list, Responder]):
        self._responses = responses
        self.calls = []

    def generate_content(self, *, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if callable(self._responses):
            response = self._responses(contents, config)
        else:
            if not self._responses:
                raise AssertionError("FakeModels received more calls than queued responses")
            response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeGenaiClient:
    """Minimal stand-in for `google.genai.Client`.

    Args:
        responses: Either a list of responses/exceptions returned in order,
            or a callable `(contents, config) -> response` for routing by request.
    """

    def __init__(self, responses: Union[list, Responder]):
        self.models = FakeModels(responses)


def route_by_schema(contents, config) -> types.GenerateContentResponse:
    """Responder returning the recorded fixture matching the request's response schema."""
    from doc_parse_convert.ai.schemas import get_toc_response_schema, get_content_extraction_schema
    from doc_parse_convert.image_extraction.schemas import get_image_extraction_schema

    schema = config.response_schema
    if schema == get_toc_response_schema():
        return load_response("toc_response")
    if schema == get_content_extraction_schema():
        return load_response("content_response")
    if schema == get_image_extraction_schema():
        return load_response("image_table_response")
    raise AssertionError(f"No fixture for response schema: {schema}")


def unit_test_config(**overrides) -> ProcessingConfig:
    """Config for unit tests: AI strategies, fake model name, no retry delays."""
    params = dict(
        gemini_model_name="gemini-test-model",
        toc_extraction_strategy=ExtractionStrategy.AI,
        content_extraction_strategy=ExtractionStrategy.AI,
        retry_attempts=3,
        retry_min_wait=0,
        retry_max_wait=0,
    )
    params.update(overrides)
    return ProcessingConfig(**params)


def live_config(backend: Optional[str] = None, **overrides) -> Optional[ProcessingConfig]:
    """Config for real API calls, or None when no credentials are available.

    Args:
        backend: "gemini-api" (GEMINI_API_KEY), "vertex-ai" (GOOGLE_APPLICATION_CREDENTIALS
            with a service account key or ADC), or None to prefer the Gemini API when available.
    """
    params = dict(
        gemini_model_name=LIVE_MODEL_NAME,
        vertex_ai_location="us-central1",
        toc_extraction_strategy=ExtractionStrategy.AI,
        content_extraction_strategy=ExtractionStrategy.AI,
    )

    api_key = os.environ.get("GEMINI_API_KEY") if backend in (None, "gemini-api") else None
    creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") if backend in (None, "vertex-ai") else None
    if api_key:
        params["gemini_api_key"] = api_key
        params["vertex_ai_location"] = None
    elif creds_path and os.path.exists(creds_path):
        with open(creds_path, "r", encoding="utf-8") as f:
            creds_data = json.load(f)
        if creds_data.get("type") == "service_account":
            params["project_id"] = creds_data.get("project_id")
            params["service_account_file"] = creds_path
        else:
            # Not a service account key (e.g. gcloud ADC user credentials): use
            # Application Default Credentials, which carry no 'project_id' field
            import google.auth
            _, params["project_id"] = google.auth.default()
            params["use_application_default_credentials"] = True
        if not params["project_id"]:
            return None
    else:
        return None

    params.update(overrides)
    return ProcessingConfig(**params)
