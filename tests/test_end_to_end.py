"""
End-to-end tests for the document processing pipeline.
"""

import pytest
from doc_parse_convert.config import ProcessingConfig, ExtractionStrategy
from doc_parse_convert.utils.factory import ProcessorFactory
from doc_parse_convert.extraction.structure import DocumentStructureExtractor
from doc_parse_convert.models.document import Chapter
from doc_parse_convert.utils.image import ImageConverter


def test_complete_pdf_processing_pipeline(pdf_sample_path, temp_output_dir):
    """Test the complete PDF processing pipeline with native extraction."""
    # Create config with NATIVE extraction strategies to avoid requiring AI credentials
    config = ProcessingConfig(
        toc_extraction_strategy=ExtractionStrategy.NATIVE,
        content_extraction_strategy=ExtractionStrategy.NATIVE
    )

    # 1. Create processor
    processor = None
    try:
        processor = ProcessorFactory.create_processor(pdf_sample_path, config)

        # 2. Extract document structure
        structure_extractor = DocumentStructureExtractor(processor)
        structure = structure_extractor.extract_structure()

        # Verify structure
        assert structure is not None
        assert structure.title is not None

        # 3. Create a synthetic chapter for testing
        synthetic_chapter = Chapter(
            title="Test Chapter",
            start_page=0,
            end_page=2,  # First two pages
            level=1
        )

        # 4. Extract chapter content
        chapter_content = processor.extract_chapter_text(synthetic_chapter)

        # Verify chapter content
        assert chapter_content is not None
        assert chapter_content.title == synthetic_chapter.title
        assert len(chapter_content.pages) > 0

        # Check page content
        first_page = chapter_content.pages[0]
        assert first_page.chapter_text is not None
        assert len(first_page.chapter_text) > 0

        # 5. Export structure as JSON
        json_structure = structure_extractor.export_structure(output_format="json")
        assert json_structure is not None

        # 6. Extract text by section
        section_texts = structure_extractor.extract_text_by_section(str(temp_output_dir))
        assert section_texts is not None
        assert len(section_texts) > 0

        # Verify files were created
        text_files = list(temp_output_dir.glob("*.txt"))
        assert len(text_files) > 0

    finally:
        if processor:
            processor.close()


def test_document_to_images_conversion(pdf_sample_path, temp_output_dir):
    """Test converting a document to images."""
    # Already imported at the top

    # Create output directories
    png_dir = temp_output_dir / "png"
    png_dir.mkdir()

    # Convert first 3 pages to PNG
    with ImageConverter(pdf_sample_path, format="png") as converter:
        # Only convert the first 3 pages to keep the test fast
        for i, (page_number, page_data) in enumerate(converter):
            if i >= 3:
                break

            # Save the image
            output_path = png_dir / f"page_{page_number + 1:03d}.png"
            with open(output_path, 'wb') as f:
                f.write(page_data)

            # Verify the file exists
            assert output_path.exists()
            assert output_path.stat().st_size > 0


@pytest.mark.integration
def test_ai_toc_extraction_with_real_api(pdf_sample_path, live_processing_config):
    """Test AI-based TOC extraction with the real Gemini API."""
    live_processing_config.content_extraction_strategy = ExtractionStrategy.NATIVE
    # Keep the request small: the TOC pages are at the start of the document
    live_processing_config.max_pages_for_preview = 5

    processor = ProcessorFactory.create_processor(pdf_sample_path, live_processing_config)
    try:
        chapters = processor.get_table_of_contents()

        # Model output varies between runs, so only check its shape
        assert len(chapters) > 0
        for chapter in chapters:
            assert chapter.title
            assert chapter.start_page >= 0
            assert chapter.level > 0
        start_pages = [c.start_page for c in chapters]
        assert start_pages == sorted(start_pages)
    finally:
        processor.close()


@pytest.mark.integration
def test_ai_content_extraction_with_real_api(pdf_sample_path, live_processing_config):
    """Test AI-based content extraction with the real Gemini API."""
    live_processing_config.toc_extraction_strategy = ExtractionStrategy.NATIVE

    processor = ProcessorFactory.create_processor(pdf_sample_path, live_processing_config)
    try:
        # Two pages keep the test fast and cheap
        chapter = Chapter(title="Test Chapter", start_page=4, end_page=6, level=1)
        chapter_content = processor.extract_chapter_text(chapter)

        assert chapter_content.title == chapter.title
        assert len(chapter_content.pages) > 0
        assert chapter_content.pages[0].chapter_text
    finally:
        processor.close()
