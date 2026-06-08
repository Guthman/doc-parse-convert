"""
Pydantic schemas and Gemini response schemas for image content extraction.

This module uses a simplified, flat schema designed to minimize API errors
by avoiding nested structures and recursive definitions.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class DataPoint(BaseModel):
    """A single data point extracted from a chart or graph."""

    label: str = Field(
        description="The label for the data point (e.g., category name, x-axis value)."
    )
    value: float = Field(
        description="The numeric value of the data point."
    )


class ExtractedImageData(BaseModel):
    """
    Main result of image content extraction.

    Uses a flat structure where the model populates whichever field
    is appropriate for the image content (table or chart data).
    """

    markdown_table: Optional[str] = Field(
        None,
        description="If the image contains a table, its full content in GitHub-flavored Markdown format."
    )
    chart_data: Optional[List[DataPoint]] = Field(
        None,
        description="If the image contains a chart/graph, the extracted data points."
    )


def get_image_extraction_schema() -> dict:
    """
    Get the simplified response schema for image content extraction.

    This flat schema is designed to reduce 503 errors by:
    - Avoiding nested objects
    - Removing recursive structures
    - Focusing only on quantitative data extraction

    Returns:
        dict: Image extraction response schema for Gemini API
    """
    return {
        "type": "OBJECT",
        "properties": {
            "markdown_table": {
                "type": "STRING",
                "description": "If the image contains a table, extract its full content in GitHub-flavored Markdown format."
            },
            "chart_data": {
                "type": "ARRAY",
                "description": "If the image contains a chart or graph, extract the data points.",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "label": {
                            "type": "STRING",
                            "description": "The label for this data point (category, x-axis value, etc.)."
                        },
                        "value": {
                            "type": "NUMBER",
                            "description": "The numeric value of this data point."
                        }
                    },
                    "required": ["label", "value"]
                }
            }
        }
    }
