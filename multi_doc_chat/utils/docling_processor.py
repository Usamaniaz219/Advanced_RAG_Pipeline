import logging
from pathlib import Path
from typing import List, Iterable, Set, Optional
import os

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from langchain_core.documents import Document
from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.logger import GLOBAL_LOGGER as log


# Initialize structured logger matching your template
# log = logging.getLogger(__name__)

# Core Configuration Constants
SUPPORTED_EXTENSIONS: Set[str] = {".pdf", ".docx", ".txt"}


def create_docling_converter(
    artifacts_path: Optional[str] = None,
    accurate_tables: bool = True
) -> DocumentConverter:
    """Initializes and configures the Docling DocumentConverter."""
    pipeline_options = PdfPipelineOptions(
        do_table_structure=True,
        enable_remote_services=False  # Crucial for air-gapped / containerized apps
    )
    
    if artifacts_path:
        pipeline_options.artifacts_path = artifacts_path

    pipeline_options.table_structure_options.mode = (
        TableFormerMode.ACCURATE if accurate_tables else TableFormerMode.FAST
    )
    pipeline_options.table_structure_options.do_cell_matching = False

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


# Initialize the converter instance once globally for reuse
# (In Docker, pass or set the explicit local cache path if needed)
# converter = create_docling_converter()


def load_documents(
    paths: Iterable[Path], 
    export_as_html: bool = True
) -> List[Document]:
    """
    Load docs using Docling layout parsing based on allowed extensions.
    
    Args:
        paths: An iterable collection of pathlib.Path objects.
        export_as_html: True to export layout as structural HTML, False for Markdown.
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

            # Parse structural layout natively via Docling
            result = converter.convert(
                str(p),
                max_num_pages=100,
                max_file_size=20 * 1024 * 1024
            )

            # Choose serialization representation format
            page_content = (
                result.document.export_to_html() 
                if export_as_html 
                else result.document.export_to_markdown()
            )
            
            total_pages = len(result.document.pages) if result.document.pages else 0

            # Package directly into LangChain's schema
            docs.append(
                Document(
                    page_content=page_content,
                    metadata={
                        "source": str(p),
                        "filename": p.name,
                        "extension": ext,
                        "pages": total_pages,
                        "format": "html" if export_as_html else "markdown"
                    }
                )
            )
            
        log.info("Documents loaded", count=len(docs))
        return docs

    except Exception as e:
        log.error("Failed loading documents", error=str(e))
        raise DocumentPortalException("Error loading documents", e) from e
    

