"""
Image content extraction module for extracting structured data from images.

This module provides functionality to analyze images from documents and extract
quantitative data including tables (as markdown) and chart data points.

The extraction uses a simplified flat schema designed to minimize API errors
by avoiding nested structures and recursive definitions.
"""

from doc_parse_convert.image_extraction.schemas import (
    ExtractedImageData,
    DataPoint,
)
from doc_parse_convert.image_extraction.extractor import ImageContentExtractor

__all__ = [
    "ExtractedImageData",
    "DataPoint",
    "ImageContentExtractor",
]
