"""
Unit tests for AIClient, using a fake google-genai client (no network access).
"""

from unittest.mock import patch

import pytest

pytest.importorskip("google.genai", reason="requires the [ai] extra")

from google.genai import errors, types

from doc_parse_convert.ai.client import AIClient, GEMINI_SAFETY_SETTINGS
from doc_parse_convert.ai.schemas import get_toc_response_schema
from doc_parse_convert.exceptions import AIExtractionError
from gemini_fakes import FakeGenaiClient, load_response, text_response

PNG = {"data": b"\x89PNG fake image", "_mime_type": "image/png"}


def api_error(cls, code: int, status: str):
    return cls(code, {"error": {"code": code, "message": status, "status": status}})


class TestClientCreation:

    def test_gemini_api_key_selects_developer_api(self, processing_config):
        processing_config.gemini_api_key = "test-key"
        processing_config.project_id = "test-project"
        with patch("doc_parse_convert.ai.client.genai.Client") as mock_client:
            client = AIClient(processing_config)

        assert client.client is mock_client.return_value
        kwargs = mock_client.call_args.kwargs
        assert kwargs["api_key"] == "test-key"
        assert kwargs["http_options"].api_version == "v1beta"
        assert "vertexai" not in kwargs

    def test_vertex_ai_with_application_default_credentials(self, processing_config):
        processing_config.project_id = "test-project"
        processing_config.vertex_ai_location = "europe-west4"
        processing_config.use_application_default_credentials = True
        with patch("doc_parse_convert.ai.client.genai.Client") as mock_client:
            AIClient(processing_config)

        mock_client.assert_called_once_with(
            vertexai=True, project="test-project", location="europe-west4", credentials=None
        )

    def test_vertex_ai_with_service_account_file(self, processing_config, tmp_path):
        key_file = tmp_path / "key.json"
        key_file.write_text("{}", encoding="utf-8")
        processing_config.project_id = "test-project"
        processing_config.service_account_file = str(key_file)
        with patch("doc_parse_convert.ai.client.genai.Client") as mock_client, \
                patch("google.oauth2.service_account.Credentials.from_service_account_file") as mock_creds:
            AIClient(processing_config)

        mock_creds.assert_called_once_with(
            str(key_file), scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        assert mock_client.call_args.kwargs["credentials"] is mock_creds.return_value

    def test_injected_client_skips_creation(self, processing_config):
        fake = FakeGenaiClient([])
        with patch("doc_parse_convert.ai.client.genai.Client") as mock_client:
            client = AIClient(processing_config, client=fake)

        mock_client.assert_not_called()
        assert client.client is fake


class TestGenerateJson:

    def test_builds_request_and_parses_response(self, processing_config):
        fake = FakeGenaiClient([text_response({"ok": True})])
        client = AIClient(processing_config, client=fake)
        schema = {"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}}

        result = client.generate_json([PNG, PNG], "Describe the pages", schema)

        assert result == {"ok": True}
        call = fake.models.calls[0]
        assert call["model"] == "gemini-test-model"
        assert [p.inline_data.data for p in call["contents"][:2]] == [PNG["data"], PNG["data"]]
        assert call["contents"][2].text == "Describe the pages"
        config = call["config"]
        assert config.temperature == 0.0
        assert config.candidate_count == 1
        assert config.response_mime_type == "application/json"
        assert config.response_schema == schema
        assert config.safety_settings == GEMINI_SAFETY_SETTINGS

    def test_requires_images(self, processing_config):
        client = AIClient(processing_config, client=FakeGenaiClient([]))
        with pytest.raises(ValueError, match="No valid images"):
            client.generate_json([], "prompt", {})

    def test_requires_model_name(self, processing_config):
        processing_config.gemini_model_name = None
        fake = FakeGenaiClient([])
        client = AIClient(processing_config, client=fake)
        with pytest.raises(ValueError, match="AI model not initialized"):
            client.generate_json([PNG], "prompt", {})
        assert fake.models.calls == []


class TestRetries:

    @pytest.mark.parametrize("error", [
        api_error(errors.ServerError, 503, "UNAVAILABLE"),
        api_error(errors.ClientError, 429, "RESOURCE_EXHAUSTED"),
    ], ids=["server-error", "rate-limited"])
    def test_transient_errors_are_retried(self, processing_config, error):
        fake = FakeGenaiClient([error, text_response([])])
        client = AIClient(processing_config, client=fake)

        assert client.generate_json([PNG], "prompt", {}) == []
        assert len(fake.models.calls) == 2

    def test_bad_request_is_not_retried(self, processing_config):
        fake = FakeGenaiClient([api_error(errors.ClientError, 400, "INVALID_ARGUMENT")])
        client = AIClient(processing_config, client=fake)

        with pytest.raises(errors.ClientError):
            client.generate_json([PNG], "prompt", {})
        assert len(fake.models.calls) == 1

    def test_gives_up_after_configured_attempts(self, processing_config):
        processing_config.retry_attempts = 2
        fake = FakeGenaiClient([api_error(errors.ServerError, 500, "INTERNAL")] * 2)
        client = AIClient(processing_config, client=fake)

        with pytest.raises(errors.ServerError):
            client.generate_json([PNG], "prompt", {})
        assert len(fake.models.calls) == 2

    def test_empty_response_is_retried(self, processing_config):
        empty = types.GenerateContentResponse(candidates=[])
        fake = FakeGenaiClient([empty, text_response({"a": 1})])
        client = AIClient(processing_config, client=fake)

        assert client.generate_json([PNG], "prompt", {}) == {"a": 1}
        assert len(fake.models.calls) == 2


class TestStructureExtraction:

    def test_recorded_toc_response(self, processing_config):
        fake = FakeGenaiClient([load_response("toc_response")])
        client = AIClient(processing_config, client=fake)

        chapters = client.extract_structure_from_images([PNG])

        assert fake.models.calls[0]["config"].response_schema == get_toc_response_schema()
        assert chapters[0].title == "Letter from the Project Leads"
        assert chapters[0].start_page == 0  # page 1 in the response, 0-based here
        assert {c.level for c in chapters} == {1, 2}

    def test_batches_are_merged_in_page_order(self, processing_config):
        processing_config.image_batch_size = 2
        fake = FakeGenaiClient([
            text_response([{"t": "Chapter 3", "p": 9, "l": 1}, {"t": "Chapter 1", "p": 1, "l": 1}]),
            text_response([{"t": "Chapter 2", "p": 5, "l": 1}]),
        ])
        client = AIClient(processing_config, client=fake)

        chapters = client.extract_structure_from_images([PNG, PNG, PNG])

        assert len(fake.models.calls) == 2
        assert [c.title for c in chapters] == ["Chapter 1", "Chapter 2", "Chapter 3"]
        assert [(c.start_page, c.end_page) for c in chapters] == [(0, 4), (4, 8), (8, None)]

    def test_invalid_items_are_skipped(self, processing_config):
        fake = FakeGenaiClient([text_response([
            {"t": "Good", "p": 2, "l": 1},
            "not an object",
            {"t": "Bad page", "p": "two", "l": 1},
        ])])
        client = AIClient(processing_config, client=fake)

        chapters = client.extract_structure_from_images([PNG])

        assert [c.title for c in chapters] == ["Good"]

    def test_non_list_response_raises(self, processing_config):
        fake = FakeGenaiClient([text_response({"t": "Not a list"})])
        client = AIClient(processing_config, client=fake)

        with pytest.raises(AIExtractionError):
            client.extract_structure_from_images([PNG])
