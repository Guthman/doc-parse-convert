from setuptools import setup, find_packages

setup(
    name="doc_parse_convert",
    version="0.7.0",
    author="Guthman",
    description="Utilities for document content extraction and conversion",
    long_description=open("README.md", "r", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "pymupdf>=1.25.0,<3.0.0",
        "pillow>=13.0.0,<14.0.0",
        "ebooklib>=0.17.0,<1.0.0",
        "beautifulsoup4>=4.9.0,<5.0.0",
        "requests>=2.32.4,<3.0.0",
        "pathvalidate>=3.0.0,<4.0.0",
    ],
    extras_require={
        # AI-assisted extraction (Gemini via Vertex AI or the Gemini Developer API)
        "ai": [
            "google-genai>=3.0.0,<4.0.0",
            "google-auth>=2.0.0,<3.0.0",
            "pydantic>=2.0.0,<3.0.0",
            "tenacity>=8.0.0,<10.0.0",
        ],
        # Google Cloud Storage uploads (HTML -> Markdown pipeline)
        "gcs": [
            "google-auth>=2.0.0,<3.0.0",
        ],
        "all": [
            "google-genai>=3.0.0,<4.0.0",
            "google-auth>=2.0.0,<3.0.0",
            "pydantic>=2.0.0,<3.0.0",
            "tenacity>=8.0.0,<10.0.0",
        ],
    },
    python_requires=">=3.11",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
