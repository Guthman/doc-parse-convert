"""
Client for interacting with Gemini (via Vertex AI or the Gemini Developer API).

Requires the optional [ai] extra: pip install "doc_parse_convert[ai]"
"""

import json
from typing import Any, Iterable, List, Optional

try:
    from google import genai
    from google.genai import errors, types
    from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential, RetryError
except ImportError as e:
    raise ImportError(
        "AI features require optional dependencies. "
        'Install them with: pip install "doc_parse_convert[ai]"'
    ) from e

from doc_parse_convert.config import ProcessingConfig, logger
from doc_parse_convert.models.document import Chapter
from doc_parse_convert.exceptions import AIExtractionError

# Safety settings for Gemini model
GEMINI_SAFETY_SETTINGS = [
    types.SafetySetting(category=category, threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH)
    for category in (
        types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
    )
]

# HTTP status codes of client errors that are worth retrying
RETRYABLE_CLIENT_ERROR_CODES = {408, 429}


def _is_retryable(e: BaseException) -> bool:
    """Retry everything except client errors that will fail again (bad request, auth, not found)."""
    if isinstance(e, errors.ClientError):
        return e.code in RETRYABLE_CLIENT_ERROR_CODES
    return True


class AIClient:
    """Manages interactions with AI APIs."""

    def __init__(self, config: ProcessingConfig, client: Optional["genai.Client"] = None):
        """
        Args:
            config: Processing configuration. Uses the Gemini Developer API when
                `gemini_api_key` is set, otherwise Vertex AI.
            client: Optional pre-configured `google.genai.Client` (e.g. a fake in tests).
        """
        self.config = config
        self.model = config.gemini_model_name
        if self.model:
            logger.info(f"Initializing AI model with {self.model}")
        else:
            logger.warning("No Gemini model name provided in config")
        self.client = client if client is not None else self._create_client(config)

    @staticmethod
    def _create_client(config: ProcessingConfig) -> "genai.Client":
        """Create a genai client for the Gemini Developer API or Vertex AI."""
        if config.gemini_api_key:
            logger.info("Using the Gemini Developer API")
            # JSON mode (structured output) is only available on v1beta of the Gemini Developer API
            return genai.Client(
                api_key=config.gemini_api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )

        credentials = None
        if config.service_account_file and not config.use_application_default_credentials:
            from google.oauth2 import service_account
            credentials = service_account.Credentials.from_service_account_file(
                config.service_account_file,
                scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )

        # Project and location fall back to GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION
        # and Application Default Credentials when not set in the config
        logger.info("Using Vertex AI")
        return genai.Client(
            vertexai=True,
            project=config.project_id,
            location=config.vertex_ai_location,
            credentials=credentials,
        )

    def _call_model_with_retry(
        self,
        parts: List[types.Part],
        temperature: float = 0.0,
        response_mime_type: str = None,
        response_schema: dict = None,
    ) -> types.GenerateContentResponse:
        """
        Call the AI model with configurable retry logic.

        Uses exponential backoff for more robust error handling.
        Retry behavior can be configured via ProcessingConfig.
        Client errors other than timeouts and rate limits are not retried.
        """
        if not self.model:
            logger.error("AI model not initialized")
            raise ValueError("AI model not initialized")

        # Create retry decorator with config values
        retry_decorator = retry(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(self.config.retry_attempts),
            wait=wait_exponential(
                min=self.config.retry_min_wait,
                max=self.config.retry_max_wait
            ),
            reraise=True
        )

        @retry_decorator
        def _call():
            try:
                # Log request details
                logger.debug(f"API Request - Parts count: {len(parts)}")
                logger.debug(f"API Request - Temperature: {temperature}")
                if response_schema:
                    logger.debug(f"API Request - Response schema present")

                generation_config = types.GenerateContentConfig(
                    temperature=temperature,
                    candidate_count=1,
                    response_mime_type=response_mime_type,
                    response_schema=response_schema,
                    safety_settings=GEMINI_SAFETY_SETTINGS,
                )

                logger.debug("Calling AI model")
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=parts,
                    config=generation_config,
                )

                if not response.text:
                    logger.error("Received invalid or empty response from model")
                    raise ValueError("Invalid or empty response from model")

                logger.debug("Successfully received valid response from model")
                return response

            except Exception as e:
                logger.error(f"Error during model call: {e.__class__.__name__} {str(e)}")

                # Log detailed error information
                if hasattr(e, 'details'):
                    logger.error(f"Error details: {e.details}")
                if hasattr(e, 'code'):
                    logger.error(f"Error code: {e.code}")

                # Debug API request for invalid argument errors
                if getattr(e, 'code', None) == 400:
                    logger.error("API request contains invalid arguments")
                    logger.error("Check image sizes and request structure")

                    # Save debug info if enabled
                    self._save_debug_info(e, parts, response_schema)

                raise

        try:
            return _call()
        except RetryError as e:
            logger.error(f"All {self.config.retry_attempts} retry attempts failed")
            raise AIExtractionError(
                f"Failed after {self.config.retry_attempts} attempts"
            ) from e.last_attempt.exception()

    def _save_debug_info(self, e, parts, response_schema):
        # Placeholder for the _save_debug_info logic mentioned in the plan
        pass

    def generate_json(
        self,
        images: Iterable[dict],
        prompt: str,
        response_schema: dict,
        temperature: float = 0.0,
    ) -> Any:
        """
        Send images and an instruction prompt to the model and return the parsed JSON response.

        Args:
            images: Image dictionaries with 'data' (bytes) and '_mime_type' (str) keys
            prompt: Instruction text appended after the images
            response_schema: Response schema for structured JSON output
            temperature: Sampling temperature

        Returns:
            The decoded JSON response

        Raises:
            ValueError: If no valid images were provided
            json.JSONDecodeError: If the model response is not valid JSON
        """
        parts = []
        for i, img in enumerate(images):
            try:
                logger.debug(f"Processing image {i + 1}")
                parts.append(types.Part.from_bytes(data=img["data"], mime_type=img["_mime_type"]))
            except Exception as e:
                logger.warning(f"Failed to process image {i + 1}: {str(e)}")
                continue

        if not parts:
            logger.error("No valid images to process")
            raise ValueError("No valid images to process")

        logger.debug("Adding instruction text to parts")
        parts.append(types.Part.from_text(text=prompt))

        response = self._call_model_with_retry(
            parts,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema
        )

        logger.debug("Parsing JSON response")
        return json.loads(response.text)

    def extract_structure_from_images(self, images) -> List[Chapter]:
        """
        Extract structural information from document images using AI.

        Args:
            images: Either a list or generator of image dictionaries

        Returns:
            List of extracted chapters, ordered by start page

        Note:
            For memory efficiency, pass a generator from
            convert_to_images_generator() instead of a list.
        """
        logger.info("Starting structure extraction from images")

        if not self.model:
            logger.error("AI model not initialized")
            raise ValueError("AI model not initialized")

        from doc_parse_convert.ai.schemas import get_toc_response_schema
        response_schema = get_toc_response_schema()

        # Convert to generator if it's a list
        if isinstance(images, list):
            images = iter(images)

        # Process in batches
        all_chapters = []
        batch = []

        for img in images:
            batch.append(img)

            # Process when batch is full
            if len(batch) >= self.config.image_batch_size:
                chapters = self._process_image_batch(batch, response_schema)
                all_chapters.extend(chapters)
                batch = []

        # Process remaining images
        if batch:
            chapters = self._process_image_batch(batch, response_schema)
            all_chapters.extend(chapters)

        # Batches are processed independently, so order and link chapters across batches
        all_chapters.sort(key=lambda x: (x.start_page, x.level))
        for i in range(len(all_chapters) - 1):
            all_chapters[i].end_page = all_chapters[i + 1].start_page
        if all_chapters:
            all_chapters[-1].end_page = None

        logger.info(f"Successfully extracted {len(all_chapters)} chapters")
        return all_chapters

    def _process_image_batch(self, batch: List[dict], response_schema: dict) -> List[Chapter]:
        """Process a batch of images for structure extraction."""
        from doc_parse_convert.ai.prompts import get_toc_prompt

        try:
            logger.debug("Calling AI model with retry")
            toc_data = self.generate_json(batch, get_toc_prompt(), response_schema)
        except Exception as e:
            logger.error(f"Error processing batch: {str(e)}")
            raise AIExtractionError(
                "Failed to extract structure from AI response. "
                "Check logs for detailed error information."
            ) from e

        if not isinstance(toc_data, list):
            logger.error(f"Invalid response format: expected list, got {type(toc_data)}")
            raise AIExtractionError(f"Expected list response, got {type(toc_data)}")

        chapters = []
        for i, item in enumerate(toc_data):
            if not isinstance(item, dict):
                logger.warning(f"Skipping invalid item {i} in response: {item}")
                continue

            try:
                title = str(item.get("t", "")).strip()
                page = int(item.get("p", 1))
                level = int(item.get("l", 1))

                chapters.append(Chapter(
                    title=title,
                    start_page=page - 1,  # Convert to 0-based
                    level=level
                ))
            except (KeyError, ValueError, TypeError) as e:
                logger.warning(f"Failed to process chapter item {i + 1}: {str(e)}")
                continue

        return chapters
