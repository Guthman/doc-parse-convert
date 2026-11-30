"""
Cloud storage utilities for document processing.
"""

import json
import mimetypes
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests

from doc_parse_convert.config import ProcessingConfig, logger

# Default number of concurrent upload threads
DEFAULT_MAX_WORKERS = 10


@dataclass
class UploadResult:
    """Result of a single file upload attempt."""
    file_path: str
    gcs_url: str | None
    success: bool
    error: str | None = None


@dataclass
class BatchUploadResult:
    """Result of a batch upload operation."""
    success_count: int
    failed_count: int
    results: list[UploadResult]

    @property
    def total_count(self) -> int:
        return self.success_count + self.failed_count


def get_gcs_token(service_account_json: str) -> str:
    """
    Get an access token from a service account JSON string.

    Args:
        service_account_json (str): Service account credentials JSON as a string

    Returns:
        str: Access token for GCS API requests

    Raises:
        ValueError: If the service account JSON is invalid
    """
    try:
        from google.oauth2 import service_account
        import google.auth.transport.requests
    except ImportError as e:
        raise ImportError(
            "GCS uploads require optional dependencies. "
            'Install them with: pip install "doc_parse_convert[gcs]"'
        ) from e

    try:
        # Parse the service account JSON string
        credentials_info = json.loads(service_account_json)

        # Create credentials object
        credentials = service_account.Credentials.from_service_account_info(
            credentials_info,
            scopes=['https://www.googleapis.com/auth/devstorage.read_write']
        )

        # Get token
        auth_req = google.auth.transport.requests.Request()
        credentials.refresh(auth_req)

        return credentials.token
    except json.JSONDecodeError as e:
        logger.error(f"Invalid service account JSON: {str(e)}")
        raise ValueError(f"Invalid service account JSON: {str(e)}")
    except Exception as e:
        logger.error(f"Error getting GCS token: {str(e)}")
        raise


def _detect_content_type(file_path: Path) -> str:
    """
    Detect MIME type from file extension.

    Args:
        file_path: Path to file

    Returns:
        MIME type string (defaults to 'application/octet-stream')
    """
    mime_type, _ = mimetypes.guess_type(str(file_path))
    return mime_type or 'application/octet-stream'


def upload_to_gcs(
        file_path: str | Path,
        config: ProcessingConfig,
        *,
        gcs_prefix: str | None = None,
        content_type: str | None = None,
        access_token: str | None = None,
) -> str:
    """
    Uploads a file to Google Cloud Storage using the JSON API and returns the public URL.

    Args:
        file_path (str | Path): Path to the file to upload
        config (ProcessingConfig): Processing configuration with GCS settings
        gcs_prefix: Optional path prefix for the object (overrides config.gcs_default_prefix)
        content_type: Optional MIME type (auto-detected if not provided)
        access_token: Optional pre-fetched access token (fetched if not provided)

    Returns:
        str: The public URL for accessing the uploaded file

    Raises:
        ValueError: If required configuration parameters are missing
    """
    if not config.service_account_json:
        logger.error("Service account JSON not provided in config")
        raise ValueError("Service account JSON is required for GCS upload")

    if not config.gcs_bucket_name:
        logger.error("GCS bucket name not provided in config")
        raise ValueError("GCS bucket name is required for GCS upload")

    bucket_name = config.gcs_bucket_name
    upload_url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket_name}/o"

    if access_token is None:
        logger.info(f"Getting GCS token for bucket: {bucket_name}")
        access_token = get_gcs_token(config.service_account_json)

    file_path = Path(file_path)

    with open(file_path, 'rb') as f:
        file_content = f.read()

    # Determine the object path using prefix
    prefix = gcs_prefix or getattr(config, 'gcs_default_prefix', None)
    filename = file_path.name
    if prefix:
        object_name = f"{prefix}/{filename}"
    else:
        object_name = filename

    params = {
        'name': object_name,
        'uploadType': 'media'
    }

    # Determine content type
    resolved_content_type = content_type or _detect_content_type(file_path)

    headers = {
        'Authorization': f'Bearer {access_token}',
        'Content-Type': resolved_content_type,
        'Content-Length': str(len(file_content))
    }

    upload_response = requests.post(
        upload_url,
        params=params,
        headers=headers,
        data=file_content
    )

    if upload_response.status_code != 200:
        raise Exception(f"Failed to upload file: {upload_response.text}")

    # Return the public URL
    public_url = f"https://storage.googleapis.com/{bucket_name}/{object_name}"
    return public_url


def upload_to_gcs_batch(
        file_paths: list[str | Path],
        config: ProcessingConfig,
        *,
        gcs_prefix: str | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        max_workers: int = DEFAULT_MAX_WORKERS,
) -> BatchUploadResult:
    """
    Upload multiple files to GCS in parallel, continuing on individual errors.

    Args:
        file_paths: List of local files to upload
        config: ProcessingConfig with GCS settings
        gcs_prefix: Optional path prefix for all files
        progress_callback: Optional callback(current, total) for progress tracking
        max_workers: Maximum number of concurrent upload threads (default: 10)

    Returns:
        BatchUploadResult with success/failure counts and individual results
    """
    if not file_paths:
        return BatchUploadResult(success_count=0, failed_count=0, results=[])

    # Get token once for all uploads
    access_token = get_gcs_token(config.service_account_json)

    results: dict[str, UploadResult] = {}
    total = len(file_paths)
    completed = 0

    def upload_single(file_path: str | Path) -> UploadResult:
        try:
            url = upload_to_gcs(
                file_path, config, gcs_prefix=gcs_prefix, access_token=access_token
            )
            return UploadResult(file_path=str(file_path), gcs_url=url, success=True)
        except Exception as e:
            logger.warning(f"Failed to upload {file_path}: {e}")
            return UploadResult(
                file_path=str(file_path), gcs_url=None, success=False, error=str(e)
            )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_path = {
            executor.submit(upload_single, path): path for path in file_paths
        }

        for future in as_completed(future_to_path):
            path = future_to_path[future]
            result = future.result()
            results[str(path)] = result
            completed += 1

            if progress_callback:
                progress_callback(completed, total)

    # Preserve original order
    ordered_results = [results[str(path)] for path in file_paths]
    success_count = sum(1 for r in ordered_results if r.success)
    failed_count = len(ordered_results) - success_count

    return BatchUploadResult(
        success_count=success_count,
        failed_count=failed_count,
        results=ordered_results
    )


def upload_manifest_images(
        manifest: list[dict],
        config: ProcessingConfig,
        *,
        gcs_prefix: str | None = None,
        base_path: str | Path | None = None,
        filename_key: str = "filename",
        max_workers: int = DEFAULT_MAX_WORKERS,
) -> list[dict]:
    """
    Upload images from a manifest in parallel and add gcs_url to each entry.

    Args:
        manifest: List of dicts, each containing at minimum a filename field
        config: ProcessingConfig with GCS settings
        gcs_prefix: Optional path prefix for uploads
        base_path: Directory containing the manifest files
        filename_key: Key in manifest dicts for the filename (default: "filename")
        max_workers: Maximum number of concurrent upload threads (default: 10)

    Returns:
        Updated manifest with gcs_url field added (or error field on failure)
    """
    if not manifest:
        return []

    base = Path(base_path) if base_path else Path(".")

    # Pre-validate entries and collect uploadable items
    entries_to_upload: list[tuple[int, dict, Path]] = []  # (index, entry, file_path)
    updated_manifest: list[dict] = [dict(entry) for entry in manifest]

    for i, entry in enumerate(manifest):
        filename = entry.get(filename_key)
        if not filename:
            updated_manifest[i]["error"] = f"Missing '{filename_key}' field"
            continue

        file_path = base / filename
        if not file_path.exists():
            updated_manifest[i]["error"] = f"File not found: {file_path}"
            continue

        entries_to_upload.append((i, entry, file_path))

    if not entries_to_upload:
        return updated_manifest

    # Get token once for all uploads
    access_token = get_gcs_token(config.service_account_json)

    def upload_single(item: tuple[int, dict, Path]) -> tuple[int, str | None, str | None]:
        idx, _, file_path = item
        try:
            url = upload_to_gcs(
                file_path, config, gcs_prefix=gcs_prefix, access_token=access_token
            )
            return idx, url, None
        except Exception as e:
            logger.warning(f"Failed to upload {file_path}: {e}")
            return idx, None, str(e)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(upload_single, item) for item in entries_to_upload]

        for future in as_completed(futures):
            idx, url, error = future.result()
            if url:
                updated_manifest[idx]["gcs_url"] = url
            if error:
                updated_manifest[idx]["error"] = error

    return updated_manifest
