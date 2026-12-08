import html
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Set

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from langchain_core.documents import Document

from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.logger import GLOBAL_LOGGER as log

# File types Docling parses natively.
DOCLING_EXTENSIONS: Set[str] = {".pdf", ".docx", ".pptx", ".md", ".html", ".htm"}
# Plain text is not a Docling input format, so it is wrapped in simple HTML instead.
TEXT_EXTENSIONS: Set[str] = {".txt"}
SUPPORTED_EXTENSIONS: Set[str] = DOCLING_EXTENSIONS | TEXT_EXTENSIONS

MAX_PAGES = 100
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


def create_docling_converter(
    artifacts_path: Optional[str] = None,
    accurate_tables: bool = True,
) -> DocumentConverter:
    """
    Build a Docling DocumentConverter.

    artifacts_path should point to a folder of pre-downloaded Docling models
    (for offline/air-gapped containers). When it is None, Docling downloads
    the models it needs into the Hugging Face cache on first use.
    """
    pipeline_options = PdfPipelineOptions(
        do_table_structure=True,
        enable_remote_services=False,
    )
    if artifacts_path:
        pipeline_options.artifacts_path = artifacts_path

    pipeline_options.table_structure_options.mode = (
        TableFormerMode.ACCURATE if accurate_tables else TableFormerMode.FAST
    )
    pipeline_options.table_structure_options.do_cell_matching = False

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )


@lru_cache(maxsize=1)
def get_converter() -> DocumentConverter:
    """
    Shared converter, created once per process (model loading is slow).

    Uses DOCLING_ARTIFACTS_PATH only if it points to a non-empty folder;
    an empty artifacts folder would make Docling fail instead of downloading.
    """
    artifacts = os.getenv("DOCLING_ARTIFACTS_PATH")
    if artifacts and Path(artifacts).is_dir() and any(Path(artifacts).iterdir()):
        log.info("Using pre-downloaded Docling models", path=artifacts)
    else:
        if artifacts:
            log.warning("DOCLING_ARTIFACTS_PATH is missing or empty; Docling will download models", path=artifacts)
        artifacts = None
    return create_docling_converter(artifacts_path=artifacts, accurate_tables=True)


def _text_file_to_html(path: Path) -> str:
    """Wrap a plain-text file in <p> paragraphs so the HTML chunker can process it."""
    text = path.read_text(encoding="utf-8", errors="replace")
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return "\n".join(f"<p>{html.escape(p)}</p>" for p in paragraphs)


def load_documents(
    paths: Iterable[Path],
    converter: Optional[DocumentConverter] = None,
    export_as_html: bool = True,
) -> List[Document]:
    """
    Parse files into LangChain Documents.

    Docling formats are exported as structural HTML (or Markdown when
    export_as_html=False) so headings can drive chunking downstream.
    """
    docs: List[Document] = []
    try:
        for p in paths:
            ext = p.suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                log.warning("Unsupported extension skipped", path=str(p))
                continue
            if not p.exists():
                log.warning("File path does not exist, skipping", path=str(p))
                continue

            if ext in TEXT_EXTENSIONS:
                page_content, total_pages, fmt = _text_file_to_html(p), 0, "html"
            else:
                conv = converter or get_converter()
                result = conv.convert(str(p), max_num_pages=MAX_PAGES, max_file_size=MAX_FILE_SIZE)
                page_content = (
                    result.document.export_to_html()
                    if export_as_html
                    else result.document.export_to_markdown()
                )
                total_pages = len(result.document.pages) if result.document.pages else 0
                fmt = "html" if export_as_html else "markdown"

            docs.append(
                Document(
                    page_content=page_content,
                    metadata={
                        "source": str(p),
                        "filename": p.name,
                        "extension": ext,
                        "pages": total_pages,
                        "format": fmt,
                    },
                )
            )

        log.info("Documents loaded", count=len(docs))
        return docs

    except Exception as e:
        log.error("Failed loading documents", error=str(e))
        raise DocumentPortalException("Error loading documents", e) from e
