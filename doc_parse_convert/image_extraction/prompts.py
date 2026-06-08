"""
AI prompts for image content extraction.
"""

import json


def get_image_extraction_prompt(metadata: dict = None) -> str:
    """
    Get the prompt for image content extraction.

    This prompt is designed to be concise and focused on quantitative data extraction,
    reducing complexity to minimize API errors.

    Args:
        metadata: Optional freeform dictionary containing contextual information about the image

    Returns:
        str: The image extraction prompt
    """
    base_prompt = """Extract quantitative data from this image.

If the image contains a TABLE:
- Extract the complete table as a GitHub-flavored Markdown table in the 'markdown_table' field
- Preserve all headers, rows, and data values exactly as shown

If the image contains a CHART or GRAPH (bar chart, pie chart, line graph, etc.):
- Extract each data point into the 'chart_data' array
- Each data point needs a 'label' (category/x-axis value) and 'value' (the number)
- For pie charts: label=category name, value=percentage
- For bar charts: label=category/x-axis, value=bar height
- For line graphs: label=x-axis point, value=y-axis value
- Extract ALL visible data points

If the image contains BOTH a table AND a chart, populate both fields.

If the image contains neither (e.g., a photograph, diagram, or text), leave both fields empty.
"""

    # Add metadata context if provided
    if metadata:
        context_str = json.dumps(metadata, indent=2)
        base_prompt += f"\nContext: {context_str}\n"

    return base_prompt
