"""
The core library must work without the optional [ai] and [gcs] dependencies.

Runs in a subprocess that blocks those packages from being imported, so the check
holds even when they are installed in the test environment.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

BLOCKED_PACKAGES = ["google", "vertexai", "pydantic", "tenacity"]

BLOCKER = textwrap.dedent(f"""
    import importlib.abc
    import sys

    BLOCKED = {BLOCKED_PACKAGES!r}

    class BlockOptionalDependencies(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ModuleNotFoundError(f"No module named {{name!r}} (blocked by test)", name=name)
            return None

    sys.meta_path.insert(0, BlockOptionalDependencies())
""")


def run_without_optional_dependencies(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", BLOCKER + textwrap.dedent(code)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        cwd=Path(__file__).parent.parent,
        timeout=120,
    )


def test_core_features_work_without_optional_dependencies(pdf_sample_path):
    result = run_without_optional_dependencies(f"""
        import sys
        # Some environments register namespace packages (e.g. 'google') at startup via .pth files
        preloaded = set(sys.modules)

        import doc_parse_convert
        from doc_parse_convert import ProcessingConfig, ExtractionStrategy, ProcessorFactory, Chapter
        from doc_parse_convert.conversion import convert_epub_to_html, upload_to_gcs

        config = ProcessingConfig(content_extraction_strategy=ExtractionStrategy.NATIVE)
        processor = ProcessorFactory.create_processor({pdf_sample_path!r}, config)
        try:
            content = processor.extract_chapter_text(Chapter(title="First page", start_page=0, end_page=1))
            assert content.pages[0].chapter_text
            assert processor.ai_client is None
        finally:
            processor.close()

        loaded = [m for m in set(sys.modules) - preloaded if m.split(".")[0] in {BLOCKED_PACKAGES!r}]
        assert not loaded, loaded
        print("OK")
    """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("OK")


def test_ai_features_explain_missing_extra():
    result = run_without_optional_dependencies("""
        try:
            from doc_parse_convert.ai.client import AIClient
        except ImportError as e:
            print(e)
    """)
    assert result.returncode == 0, result.stderr
    assert 'pip install "doc_parse_convert[ai]"' in result.stdout


def test_gcs_upload_explains_missing_extra():
    result = run_without_optional_dependencies("""
        from doc_parse_convert.conversion import get_gcs_token
        try:
            get_gcs_token("{}")
        except ImportError as e:
            print(e)
    """)
    assert result.returncode == 0, result.stderr
    assert 'pip install "doc_parse_convert[gcs]"' in result.stdout
