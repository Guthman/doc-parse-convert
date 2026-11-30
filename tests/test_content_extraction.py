"""
Tests for content extraction functionality.
"""

import pytest
import pymupdf

from doc_parse_convert.utils.image import ImageConverter
from doc_parse_convert.models.document import Chapter
from doc_parse_convert.config import ExtractionStrategy


def test_extract_structure_from_images(ai_client, fake_genai_client, pdf_sample_path):
    """Test extracting structure from document images."""
    doc = None
    try:
        doc = pymupdf.open(pdf_sample_path)
        images = ImageConverter.convert_to_images(doc, num_pages=5, start_page=0)

        chapters = ai_client.extract_structure_from_images(images)

        assert len(fake_genai_client.models.calls) == 1
        assert chapters
        for chapter in chapters:
            assert isinstance(chapter, Chapter)
            assert chapter.title
            assert chapter.start_page >= 0

        # Ordered by page with each chapter ending where the next one starts
        start_pages = [c.start_page for c in chapters]
        assert start_pages == sorted(start_pages)
        for current, following in zip(chapters, chapters[1:]):
            assert current.end_page == following.start_page
        assert chapters[-1].end_page is None
    finally:
        if doc:
            doc.close()


def test_content_extraction_with_native(pdf_sample_path):
    """Test content extraction with NATIVE strategy."""
    # Create config with explicit NATIVE strategy
    from doc_parse_convert.config import ProcessingConfig
    from doc_parse_convert.utils.factory import ProcessorFactory
    config = ProcessingConfig(
        toc_extraction_strategy=ExtractionStrategy.NATIVE,
        content_extraction_strategy=ExtractionStrategy.NATIVE
    )

    # Create processor with this config
    processor = ProcessorFactory.create_processor(pdf_sample_path, config)

    try:
        # Try to get TOC, but we may get an exception if no native TOC is found
        try:
            chapters = processor.get_table_of_contents()
            # If we get here, we have chapters, so test extraction
            if chapters:
                # Extract content from the first chapter
                chapter_content = processor.extract_chapter_text(chapters[0])

                # Verify the result
                assert chapter_content is not None
                assert chapter_content.title == chapters[0].title
                assert hasattr(chapter_content, 'pages')
                assert isinstance(chapter_content.pages, list)
                assert len(chapter_content.pages) > 0

                # Check that we have pages with content
                page = chapter_content.pages[0]
                assert hasattr(page, 'chapter_text')
                assert isinstance(page.chapter_text, str)
                assert len(page.chapter_text) > 0

                # Verify page numbering makes sense
                assert chapter_content.start_page == chapters[0].start_page
                assert chapter_content.end_page > chapter_content.start_page
        except ValueError as e:
            # Expected for test files without native TOC
            if "No native TOC found in document" in str(e):
                # Create a synthetic chapter for testing content extraction
                synthetic_chapter = Chapter(
                    title="Test Chapter",
                    start_page=0,
                    end_page=1,  # Only extract first page for speed
                    level=1
                )

                # Test content extraction with this synthetic chapter
                chapter_content = processor.extract_chapter_text(synthetic_chapter)

                # Verify the result
                assert chapter_content is not None
                assert hasattr(chapter_content, 'pages')
                assert isinstance(chapter_content.pages, list)
                assert len(chapter_content.pages) > 0

                # Check that we have pages with content
                page = chapter_content.pages[0]
                assert hasattr(page, 'chapter_text')
                assert isinstance(page.chapter_text, str)
                assert len(page.chapter_text) > 0
            else:
                # If it's a different error, re-raise it
                raise
    finally:
        processor.close()


def test_content_extraction_with_ai(pdf_processor, fake_genai_client):
    """Test content extraction with AI strategy."""
    chapter = Chapter(title="Test Chapter", start_page=4, end_page=6, level=1)

    chapter_content = pdf_processor.extract_chapter_text(chapter)

    # One request containing one image per page, followed by the instruction prompt
    assert len(fake_genai_client.models.calls) == 1
    contents = fake_genai_client.models.calls[0]["contents"]
    assert [part.inline_data.mime_type for part in contents[:-1]] == ["image/png", "image/png"]
    assert contents[-1].text

    assert chapter_content.title == "Test Chapter"
    assert chapter_content.start_page == 4
    assert chapter_content.end_page == 6
    assert len(chapter_content.pages) > 0
    for page in chapter_content.pages:
        assert isinstance(page.chapter_text, str)
        assert page.chapter_text
        assert isinstance(page.text_boxes, list)
        assert isinstance(page.tables, list)
        assert isinstance(page.figures, list)


def test_content_extraction_with_ai_toc(pdf_processor, fake_genai_client):
    """Test content extraction with AI strategy for both TOC and content."""
    chapters = pdf_processor.get_table_of_contents()
    assert chapters

    small_chapter = Chapter(
        title=chapters[0].title,
        start_page=chapters[0].start_page,
        end_page=chapters[0].start_page + 2,
        level=chapters[0].level
    )
    chapter_content = pdf_processor.extract_chapter_text(small_chapter)

    assert chapter_content.title == small_chapter.title
    assert len(chapter_content.pages) > 0
    assert chapter_content.pages[0].chapter_text


def test_content_extraction_with_ai_requires_model(processing_config, pdf_sample_path, fake_genai_client):
    """AI extraction fails clearly when no model is configured."""
    from doc_parse_convert.ai.client import AIClient
    from doc_parse_convert.utils.factory import ProcessorFactory

    processing_config.gemini_model_name = None
    ai_client = AIClient(processing_config, client=fake_genai_client)
    processor = ProcessorFactory.create_processor(pdf_sample_path, processing_config, ai_client=ai_client)
    try:
        with pytest.raises(ValueError, match="AI model not initialized"):
            processor.extract_chapter_text(Chapter(title="Test", start_page=0, end_page=1))
        assert fake_genai_client.models.calls == []
    finally:
        processor.close()


def test_convert_to_images_static_method(pdf_sample_path):
    """Test the static convert_to_images method."""
    doc = None
    try:
        doc = pymupdf.open(pdf_sample_path)
        # Convert 3 pages to images (returns a generator)
        images_gen = ImageConverter.convert_to_images(doc, num_pages=3, start_page=0)

        # Convert generator to list for testing
        images = list(images_gen)

        # Verify the result
        assert images is not None
        assert isinstance(images, list)
        assert len(images) == 3

        # Check each image
        for img in images:
            assert 'data' in img
            assert '_mime_type' in img
            assert img['_mime_type'] == 'image/png'
            assert len(img['data']) > 0
    finally:
        if doc:
            doc.close()
