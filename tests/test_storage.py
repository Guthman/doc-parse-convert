"""
Tests for GCS storage utilities.
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open

from doc_parse_convert.conversion.storage import (
    _detect_content_type,
    UploadResult,
    BatchUploadResult,
    upload_to_gcs,
    upload_to_gcs_batch,
    upload_manifest_images,
)
from doc_parse_convert.config import ProcessingConfig


# =============================================================================
# Test Fixtures
# =============================================================================


def uploads_by_name(outcomes: dict):
    """side_effect for a mocked upload_to_gcs that answers per file name.

    Uploads run in a thread pool, so outcomes must not depend on call order.
    """
    def fake_upload(file_path, config, **kwargs):
        outcome = outcomes[Path(file_path).name]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    return fake_upload


@pytest.fixture
def mock_config():
    """Create a mock ProcessingConfig with GCS settings."""
    config = MagicMock(spec=ProcessingConfig)
    config.service_account_json = '{"fake": "test-credentials"}'  # placeholder; token fetch is mocked
    config.gcs_bucket_name = "test-bucket"
    config.gcs_default_prefix = None
    return config


@pytest.fixture
def mock_config_with_prefix():
    """Create a mock ProcessingConfig with GCS settings and default prefix."""
    config = MagicMock(spec=ProcessingConfig)
    config.service_account_json = '{"fake": "test-credentials"}'  # placeholder; token fetch is mocked
    config.gcs_bucket_name = "test-bucket"
    config.gcs_default_prefix = "default/prefix"
    return config


# =============================================================================
# _detect_content_type() tests
# =============================================================================


class TestDetectContentType:
    """Tests for the _detect_content_type() function."""

    def test_jpg_returns_image_jpeg(self):
        """Test .jpg extension returns image/jpeg."""
        assert _detect_content_type(Path("test.jpg")) == "image/jpeg"

    def test_jpeg_returns_image_jpeg(self):
        """Test .jpeg extension returns image/jpeg."""
        assert _detect_content_type(Path("test.jpeg")) == "image/jpeg"

    def test_png_returns_image_png(self):
        """Test .png extension returns image/png."""
        assert _detect_content_type(Path("test.png")) == "image/png"

    def test_gif_returns_image_gif(self):
        """Test .gif extension returns image/gif."""
        assert _detect_content_type(Path("test.gif")) == "image/gif"

    def test_webp_returns_image_webp_or_octet_stream(self):
        """Test .webp extension returns image/webp (or octet-stream on some systems).

        Note: Python's mimetypes module may not have .webp registered on all systems.
        On Windows, it often falls back to application/octet-stream.
        """
        result = _detect_content_type(Path("test.webp"))
        assert result in ("image/webp", "application/octet-stream")

    def test_html_returns_text_html(self):
        """Test .html extension returns text/html."""
        assert _detect_content_type(Path("test.html")) == "text/html"

    def test_unknown_extension_returns_octet_stream(self):
        """Test unknown extension returns application/octet-stream."""
        assert _detect_content_type(Path("test.xyz123")) == "application/octet-stream"

    def test_no_extension_returns_octet_stream(self):
        """Test file with no extension returns application/octet-stream."""
        assert _detect_content_type(Path("testfile")) == "application/octet-stream"


# =============================================================================
# UploadResult and BatchUploadResult dataclass tests
# =============================================================================


class TestUploadResult:
    """Tests for the UploadResult dataclass."""

    def test_upload_result_success_case(self):
        """Test UploadResult creation for successful upload."""
        result = UploadResult(
            file_path="/path/to/file.png",
            gcs_url="https://storage.googleapis.com/bucket/file.png",
            success=True
        )
        assert result.file_path == "/path/to/file.png"
        assert result.gcs_url == "https://storage.googleapis.com/bucket/file.png"
        assert result.success is True
        assert result.error is None

    def test_upload_result_failure_case(self):
        """Test UploadResult creation for failed upload."""
        result = UploadResult(
            file_path="/path/to/file.png",
            gcs_url=None,
            success=False,
            error="Upload failed: 403 Forbidden"
        )
        assert result.file_path == "/path/to/file.png"
        assert result.gcs_url is None
        assert result.success is False
        assert result.error == "Upload failed: 403 Forbidden"

    def test_upload_result_error_default_none(self):
        """Test that error defaults to None when not provided."""
        result = UploadResult(
            file_path="/path/to/file.png",
            gcs_url="https://example.com/file.png",
            success=True
        )
        assert result.error is None


class TestBatchUploadResult:
    """Tests for the BatchUploadResult dataclass."""

    def test_total_count_property(self):
        """Test BatchUploadResult.total_count property."""
        result = BatchUploadResult(
            success_count=3,
            failed_count=2,
            results=[]
        )
        assert result.total_count == 5

    def test_total_count_all_success(self):
        """Test total_count with all successful uploads."""
        result = BatchUploadResult(
            success_count=10,
            failed_count=0,
            results=[]
        )
        assert result.total_count == 10

    def test_total_count_all_failed(self):
        """Test total_count with all failed uploads."""
        result = BatchUploadResult(
            success_count=0,
            failed_count=5,
            results=[]
        )
        assert result.total_count == 5

    def test_batch_result_with_results_list(self):
        """Test BatchUploadResult with populated results list."""
        results = [
            UploadResult("/file1.png", "https://example.com/file1.png", True),
            UploadResult("/file2.png", None, False, "Error"),
        ]
        batch = BatchUploadResult(
            success_count=1,
            failed_count=1,
            results=results
        )
        assert batch.total_count == 2
        assert len(batch.results) == 2
        assert batch.results[0].success is True
        assert batch.results[1].success is False


# =============================================================================
# upload_to_gcs() tests
# =============================================================================


class TestUploadToGcs:
    """Tests for the upload_to_gcs() function."""

    @patch('doc_parse_convert.conversion.storage.requests.post')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    @patch('builtins.open', new_callable=mock_open, read_data=b'file content')
    def test_upload_with_gcs_prefix_builds_correct_path(
        self, mock_file, mock_get_token, mock_post, mock_config
    ):
        """Test that gcs_prefix parameter builds correct object path."""
        mock_get_token.return_value = "test-token"
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        result = upload_to_gcs(
            Path("/test/image.png"),
            mock_config,
            gcs_prefix="my/custom/prefix"
        )

        # Verify the URL contains the prefix
        assert result == "https://storage.googleapis.com/test-bucket/my/custom/prefix/image.png"

        # Verify the request was made with correct params
        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        assert call_kwargs.kwargs['params']['name'] == "my/custom/prefix/image.png"

    @patch('doc_parse_convert.conversion.storage.requests.post')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    @patch('builtins.open', new_callable=mock_open, read_data=b'file content')
    def test_auto_content_type_detection(
        self, mock_file, mock_get_token, mock_post, mock_config
    ):
        """Test auto content-type detection is used when content_type=None."""
        mock_get_token.return_value = "test-token"
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        upload_to_gcs(Path("/test/image.png"), mock_config)

        # Verify Content-Type header was set to detected type
        call_kwargs = mock_post.call_args
        assert call_kwargs.kwargs['headers']['Content-Type'] == "image/png"

    @patch('doc_parse_convert.conversion.storage.requests.post')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    @patch('builtins.open', new_callable=mock_open, read_data=b'file content')
    def test_explicit_content_type_used(
        self, mock_file, mock_get_token, mock_post, mock_config
    ):
        """Test explicit content_type parameter is used when provided."""
        mock_get_token.return_value = "test-token"
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        upload_to_gcs(
            Path("/test/image.png"),
            mock_config,
            content_type="application/custom-type"
        )

        # Verify Content-Type header uses explicit value
        call_kwargs = mock_post.call_args
        assert call_kwargs.kwargs['headers']['Content-Type'] == "application/custom-type"

    @patch('doc_parse_convert.conversion.storage.requests.post')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    @patch('builtins.open', new_callable=mock_open, read_data=b'file content')
    def test_backward_compatibility_no_new_params(
        self, mock_file, mock_get_token, mock_post, mock_config
    ):
        """Test backward compatibility: call without new params works."""
        mock_get_token.return_value = "test-token"
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        # Call with just the required parameters (old-style)
        result = upload_to_gcs(Path("/test/image.jpg"), mock_config)

        # Should work and return a valid URL (no prefix)
        assert result == "https://storage.googleapis.com/test-bucket/image.jpg"
        mock_post.assert_called_once()

    @patch('doc_parse_convert.conversion.storage.requests.post')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    @patch('builtins.open', new_callable=mock_open, read_data=b'file content')
    def test_uses_config_default_prefix_when_no_gcs_prefix(
        self, mock_file, mock_get_token, mock_post, mock_config_with_prefix
    ):
        """Test that config.gcs_default_prefix is used when gcs_prefix is not provided."""
        mock_get_token.return_value = "test-token"
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        result = upload_to_gcs(Path("/test/image.png"), mock_config_with_prefix)

        # Should use the default prefix from config
        assert result == "https://storage.googleapis.com/test-bucket/default/prefix/image.png"

    @patch('doc_parse_convert.conversion.storage.requests.post')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    @patch('builtins.open', new_callable=mock_open, read_data=b'file content')
    def test_gcs_prefix_overrides_config_default(
        self, mock_file, mock_get_token, mock_post, mock_config_with_prefix
    ):
        """Test that explicit gcs_prefix overrides config.gcs_default_prefix."""
        mock_get_token.return_value = "test-token"
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        result = upload_to_gcs(
            Path("/test/image.png"),
            mock_config_with_prefix,
            gcs_prefix="override/prefix"
        )

        # Should use the explicit prefix, not the config default
        assert result == "https://storage.googleapis.com/test-bucket/override/prefix/image.png"

    def test_raises_error_when_no_service_account(self, mock_config):
        """Test that ValueError is raised when service_account_json is missing."""
        mock_config.service_account_json = None

        with pytest.raises(ValueError, match="Service account JSON is required"):
            upload_to_gcs(Path("/test/image.png"), mock_config)

    def test_raises_error_when_no_bucket_name(self, mock_config):
        """Test that ValueError is raised when gcs_bucket_name is missing."""
        mock_config.gcs_bucket_name = None

        with pytest.raises(ValueError, match="GCS bucket name is required"):
            upload_to_gcs(Path("/test/image.png"), mock_config)


# =============================================================================
# upload_to_gcs_batch() tests
# =============================================================================


class TestUploadToGcsBatch:
    """Tests for the upload_to_gcs_batch() function."""

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    def test_batch_all_files_succeeding(self, mock_get_token, mock_upload, mock_config):
        """Test batch with all files succeeding."""
        mock_get_token.return_value = "test-token"
        mock_upload.side_effect = [
            "https://storage.googleapis.com/bucket/file1.png",
            "https://storage.googleapis.com/bucket/file2.png",
            "https://storage.googleapis.com/bucket/file3.png",
        ]

        file_paths = [Path("/test/file1.png"), Path("/test/file2.png"), Path("/test/file3.png")]
        result = upload_to_gcs_batch(file_paths, mock_config)

        assert result.success_count == 3
        assert result.failed_count == 0
        assert result.total_count == 3
        assert len(result.results) == 3
        assert all(r.success for r in result.results)
        # Token should be fetched only once
        mock_get_token.assert_called_once()

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    def test_batch_mixed_success_failure(self, mock_get_token, mock_upload, mock_config):
        """Test batch with mixed success/failure continues and collects all results."""
        mock_get_token.return_value = "test-token"
        mock_upload.side_effect = uploads_by_name({
            "file1.png": "https://storage.googleapis.com/bucket/file1.png",
            "file2.png": Exception("Upload failed for file2"),
            "file3.png": "https://storage.googleapis.com/bucket/file3.png",
            "file4.png": Exception("Upload failed for file4"),
        })

        file_paths = [
            Path("/test/file1.png"),
            Path("/test/file2.png"),
            Path("/test/file3.png"),
            Path("/test/file4.png"),
        ]
        result = upload_to_gcs_batch(file_paths, mock_config)

        assert result.success_count == 2
        assert result.failed_count == 2
        assert result.total_count == 4
        assert len(result.results) == 4

        # Verify individual results (order preserved)
        assert result.results[0].success is True
        assert result.results[0].gcs_url == "https://storage.googleapis.com/bucket/file1.png"

        assert result.results[1].success is False
        assert result.results[1].error == "Upload failed for file2"
        assert result.results[1].gcs_url is None

        assert result.results[2].success is True
        assert result.results[3].success is False

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    def test_progress_callback_called_correctly(self, mock_get_token, mock_upload, mock_config):
        """Test progress_callback is called with correct (current, total) values."""
        mock_get_token.return_value = "test-token"
        mock_upload.side_effect = [
            "https://storage.googleapis.com/bucket/file1.png",
            "https://storage.googleapis.com/bucket/file2.png",
            "https://storage.googleapis.com/bucket/file3.png",
        ]

        file_paths = [Path("/test/file1.png"), Path("/test/file2.png"), Path("/test/file3.png")]
        callback_calls = []

        def progress_callback(current, total):
            callback_calls.append((current, total))

        upload_to_gcs_batch(file_paths, mock_config, progress_callback=progress_callback)

        # With parallel execution, all 3 callbacks should be called but order may vary
        assert len(callback_calls) == 3
        # All calls should have total=3
        assert all(total == 3 for _, total in callback_calls)
        # Current values should be 1, 2, 3 (in some order due to parallel execution)
        current_values = sorted(current for current, _ in callback_calls)
        assert current_values == [1, 2, 3]

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    def test_progress_callback_called_on_failure_too(self, mock_get_token, mock_upload, mock_config):
        """Test progress_callback is called even when uploads fail."""
        mock_get_token.return_value = "test-token"
        mock_upload.side_effect = [
            "https://storage.googleapis.com/bucket/file1.png",
            Exception("Upload failed"),
        ]

        file_paths = [Path("/test/file1.png"), Path("/test/file2.png")]
        callback_calls = []

        def progress_callback(current, total):
            callback_calls.append((current, total))

        upload_to_gcs_batch(file_paths, mock_config, progress_callback=progress_callback)

        assert len(callback_calls) == 2
        # All calls should have total=2
        assert all(total == 2 for _, total in callback_calls)
        # Current values should be 1, 2 (in some order due to parallel execution)
        current_values = sorted(current for current, _ in callback_calls)
        assert current_values == [1, 2]

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    def test_gcs_prefix_passed_to_upload(self, mock_get_token, mock_upload, mock_config):
        """Test that gcs_prefix and access_token are passed to individual uploads."""
        mock_get_token.return_value = "test-token"
        mock_upload.return_value = "https://storage.googleapis.com/bucket/prefix/file.png"

        file_paths = [Path("/test/file.png")]
        upload_to_gcs_batch(file_paths, mock_config, gcs_prefix="my/prefix")

        mock_upload.assert_called_once_with(
            Path("/test/file.png"),
            mock_config,
            gcs_prefix="my/prefix",
            access_token="test-token"
        )


# =============================================================================
# upload_manifest_images() tests
# =============================================================================


class TestUploadManifestImages:
    """Tests for the upload_manifest_images() function."""

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    @patch('pathlib.Path.exists')
    def test_manifest_entries_get_gcs_url_on_success(
        self, mock_exists, mock_get_token, mock_upload, mock_config
    ):
        """Test manifest entries get gcs_url added on success."""
        mock_exists.return_value = True
        mock_get_token.return_value = "test-token"
        mock_upload.return_value = "https://storage.googleapis.com/bucket/image1.png"

        manifest = [
            {"filename": "image1.png", "page": 1, "caption": "Test image"},
        ]

        result = upload_manifest_images(manifest, mock_config, base_path="/images")

        assert len(result) == 1
        assert result[0]["gcs_url"] == "https://storage.googleapis.com/bucket/image1.png"
        assert result[0]["filename"] == "image1.png"
        assert result[0]["page"] == 1
        assert result[0]["caption"] == "Test image"
        assert "error" not in result[0]
        # Token should be fetched only once
        mock_get_token.assert_called_once()

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('pathlib.Path.exists')
    def test_missing_file_adds_error_field(
        self, mock_exists, mock_upload, mock_config
    ):
        """Test missing file adds error field instead of crashing."""
        mock_exists.return_value = False

        manifest = [
            {"filename": "missing.png", "page": 1},
        ]

        result = upload_manifest_images(manifest, mock_config, base_path="/images")

        assert len(result) == 1
        assert "error" in result[0]
        assert "File not found" in result[0]["error"]
        assert "gcs_url" not in result[0]
        # Original fields preserved
        assert result[0]["filename"] == "missing.png"
        assert result[0]["page"] == 1
        # upload_to_gcs should not have been called
        mock_upload.assert_not_called()

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    def test_missing_filename_key_adds_error_field(self, mock_upload, mock_config):
        """Test missing filename_key field adds error field."""
        manifest = [
            {"page": 1, "caption": "No filename here"},
        ]

        result = upload_manifest_images(manifest, mock_config)

        assert len(result) == 1
        assert "error" in result[0]
        assert "Missing 'filename' field" in result[0]["error"]
        # Original fields preserved
        assert result[0]["page"] == 1
        assert result[0]["caption"] == "No filename here"
        mock_upload.assert_not_called()

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    def test_custom_filename_key(self, mock_get_token, mock_upload, mock_config, tmp_path):
        """Test using a custom filename_key."""
        # Create a test file
        test_file = tmp_path / "image.png"
        test_file.write_bytes(b"test content")

        mock_get_token.return_value = "test-token"
        mock_upload.return_value = "https://storage.googleapis.com/bucket/image.png"

        manifest = [
            {"image_path": "image.png", "page": 1},
        ]

        result = upload_manifest_images(
            manifest,
            mock_config,
            base_path=str(tmp_path),
            filename_key="image_path"
        )

        assert len(result) == 1
        assert result[0]["gcs_url"] == "https://storage.googleapis.com/bucket/image.png"

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    def test_original_manifest_fields_preserved(self, mock_get_token, mock_upload, mock_config, tmp_path):
        """Test original manifest fields are preserved."""
        # Create a test file
        test_file = tmp_path / "image.png"
        test_file.write_bytes(b"test content")

        mock_get_token.return_value = "test-token"
        mock_upload.return_value = "https://storage.googleapis.com/bucket/image.png"

        manifest = [
            {
                "filename": "image.png",
                "page": 5,
                "caption": "A beautiful image",
                "width": 800,
                "height": 600,
                "custom_field": {"nested": "data"},
            },
        ]

        result = upload_manifest_images(manifest, mock_config, base_path=str(tmp_path))

        assert len(result) == 1
        assert result[0]["filename"] == "image.png"
        assert result[0]["page"] == 5
        assert result[0]["caption"] == "A beautiful image"
        assert result[0]["width"] == 800
        assert result[0]["height"] == 600
        assert result[0]["custom_field"] == {"nested": "data"}
        assert result[0]["gcs_url"] == "https://storage.googleapis.com/bucket/image.png"

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    def test_original_manifest_not_mutated(self, mock_get_token, mock_upload, mock_config, tmp_path):
        """Test that the original manifest is not mutated."""
        test_file = tmp_path / "image.png"
        test_file.write_bytes(b"test content")

        mock_get_token.return_value = "test-token"
        mock_upload.return_value = "https://storage.googleapis.com/bucket/image.png"

        original_manifest = [
            {"filename": "image.png", "page": 1},
        ]

        result = upload_manifest_images(original_manifest, mock_config, base_path=str(tmp_path))

        # Original should not have gcs_url
        assert "gcs_url" not in original_manifest[0]
        # Result should have it
        assert "gcs_url" in result[0]

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    @patch('pathlib.Path.exists')
    def test_upload_error_adds_error_field(
        self, mock_exists, mock_get_token, mock_upload, mock_config
    ):
        """Test that upload errors add error field to entry."""
        mock_exists.return_value = True
        mock_get_token.return_value = "test-token"
        mock_upload.side_effect = Exception("Network error")

        manifest = [
            {"filename": "image.png", "page": 1},
        ]

        result = upload_manifest_images(manifest, mock_config, base_path="/images")

        assert len(result) == 1
        assert "error" in result[0]
        assert "Network error" in result[0]["error"]
        assert "gcs_url" not in result[0]

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    @patch('pathlib.Path.exists')
    def test_mixed_success_and_errors(
        self, mock_exists, mock_get_token, mock_upload, mock_config
    ):
        """Test manifest with mixed success and error cases."""
        # First file exists and uploads successfully
        # Second file doesn't exist
        # Third file exists but upload fails
        mock_exists.side_effect = [True, False, True]
        mock_get_token.return_value = "test-token"
        mock_upload.side_effect = uploads_by_name({
            "image1.png": "https://storage.googleapis.com/bucket/image1.png",
            "image3.png": Exception("Upload failed"),
        })

        manifest = [
            {"filename": "image1.png", "page": 1},
            {"filename": "missing.png", "page": 2},
            {"filename": "image3.png", "page": 3},
        ]

        result = upload_manifest_images(manifest, mock_config, base_path="/images")

        assert len(result) == 3

        # First: success
        assert result[0]["gcs_url"] == "https://storage.googleapis.com/bucket/image1.png"
        assert "error" not in result[0]

        # Second: file not found
        assert "File not found" in result[1]["error"]
        assert "gcs_url" not in result[1]

        # Third: upload error
        assert "Upload failed" in result[2]["error"]
        assert "gcs_url" not in result[2]

    @patch('doc_parse_convert.conversion.storage.upload_to_gcs')
    @patch('doc_parse_convert.conversion.storage.get_gcs_token')
    def test_gcs_prefix_passed_to_upload(self, mock_get_token, mock_upload, mock_config, tmp_path):
        """Test that gcs_prefix and access_token are passed to upload_to_gcs."""
        test_file = tmp_path / "image.png"
        test_file.write_bytes(b"test content")

        mock_get_token.return_value = "test-token"
        mock_upload.return_value = "https://storage.googleapis.com/bucket/prefix/image.png"

        manifest = [{"filename": "image.png"}]

        upload_manifest_images(
            manifest,
            mock_config,
            base_path=str(tmp_path),
            gcs_prefix="my/prefix"
        )

        mock_upload.assert_called_once()
        call_kwargs = mock_upload.call_args
        assert call_kwargs.kwargs['gcs_prefix'] == "my/prefix"
        assert call_kwargs.kwargs['access_token'] == "test-token"
