from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from langchain_core.documents import Document
from langchain_milvus import Milvus

from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.utils.docling_processor import load_documents
from multi_doc_chat.utils.file_io import save_uploaded_files
from multi_doc_chat.utils.hybrid_chunking import DocumentProcessor
from multi_doc_chat.utils.model_loader import ModelLoader, milvus_uri

SESSION_ID_RE = re.compile(r"^session_\d{8}_\d{6}_[0-9a-f]{8}$")


def generate_session_id() -> str:
    """Generate a unique session ID with timestamp, e.g. session_20260101_120000_ab12cd34."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = uuid.uuid4().hex[:8]
    return f"session_{timestamp}_{unique_id}"


def session_filter(session_id: str) -> str:
    """Milvus boolean expression that restricts a search to one session's chunks."""
    if not SESSION_ID_RE.match(session_id or ""):
        raise ValueError(f"Invalid session_id: {session_id!r}")
    return f'session_id == "{session_id}"'


class ChatIngestor:
    """Save uploaded files, parse them with Docling, chunk them and index them in Milvus."""

    def __init__(
        self,
        temp_base: str = "data",
        use_session_dirs: bool = True,
        session_id: Optional[str] = None,
    ):
        try:
            self.model_loader = ModelLoader()

            self.use_session = use_session_dirs
            self.session_id = session_id or generate_session_id()

            self.temp_base = Path(temp_base)
            self.temp_base.mkdir(parents=True, exist_ok=True)
            self.temp_dir = self._resolve_dir(self.temp_base)

            log.info(
                "ChatIngestor initialized",
                session_id=self.session_id,
                temp_dir=str(self.temp_dir),
                sessionized=self.use_session,
            )
        except Exception as e:
            log.error("Failed to initialize ChatIngestor", error=str(e))
            raise DocumentPortalException("Initialization error in ChatIngestor", e) from e

    def _resolve_dir(self, base: Path) -> Path:
        if self.use_session:
            d = base / self.session_id  # e.g. data/session_20260101_120000_ab12cd34
            d.mkdir(parents=True, exist_ok=True)
            return d
        return base

    def built_retriver(
        self,
        uploaded_files: Iterable,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        k: int = 5,
        search_type: str = "mmr",
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
    ):
        """Index the uploaded files for this session and return a session-scoped retriever."""
        try:
            paths = save_uploaded_files(uploaded_files, self.temp_dir)
            if not paths:
                raise ValueError("No supported files were uploaded")

            docs = load_documents(paths)
            if not docs:
                raise ValueError("No valid documents loaded")

            processor = DocumentProcessor()
            chunks = processor.process_html_content(
                raw_html_docs=docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )

            milvus_manager = MilvusManager(
                uri=milvus_uri(self.model_loader.config), model_loader=self.model_loader
            )
            vs = milvus_manager.load_or_create()
            added = milvus_manager.add_documents(chunks, session_id=self.session_id)
            log.info("Milvus collection updated", added=added, session_id=self.session_id)

            search_kwargs: Dict[str, Any] = {"k": k, "expr": session_filter(self.session_id)}
            if search_type == "mmr":
                search_kwargs["fetch_k"] = fetch_k
                search_kwargs["lambda_mult"] = lambda_mult
                log.info("Using MMR search", k=k, fetch_k=fetch_k, lambda_mult=lambda_mult)

            return vs.as_retriever(search_type=search_type, search_kwargs=search_kwargs)

        except Exception as e:
            log.error("Failed to build retriever", error=str(e))
            raise DocumentPortalException("Failed to build retriever", e) from e


class MilvusManager:
    """
    Thin wrapper around a LangChain Milvus vector store.

    All sessions share one collection; every chunk carries its session_id so
    searches can be filtered to the documents a user uploaded.
    """

    # Every chunk gets exactly these metadata keys. Milvus infers the collection
    # schema from the first insert, so the keys and types must never vary.
    METADATA_FIELDS = ("session_id", "filename", "source", "extension", "section", "subsection", "topic", "page")

    def __init__(
        self,
        uri: str,
        model_loader: Optional[ModelLoader] = None,
        collection_name: Optional[str] = None,
    ):
        self.uri = uri
        self.model_loader = model_loader or ModelLoader()
        self.collection_name = collection_name or self.model_loader.config.get("vector_store", {}).get(
            "collection_name", "multi_doc_chat"
        )
        self.emb = self.model_loader.load_embeddings()
        self.vs: Optional[Milvus] = None

    @staticmethod
    def _fingerprint(text: str, metadata: Dict[str, Any]) -> str:
        """Stable chunk ID: identical chunks in the same session map to the same ID."""
        key = ":".join(
            str(metadata.get(f, "")) for f in ("session_id", "source", "page", "section", "subsection", "topic")
        )
        return hashlib.sha256(f"{key}:{text}".encode("utf-8")).hexdigest()

    def _prepare_document(self, doc: Document, session_id: str) -> Document:
        md = doc.metadata or {}
        source = str(md.get("source", ""))
        doc.metadata = {
            "session_id": session_id,
            "filename": str(md.get("filename") or Path(source).name),
            "source": source,
            "extension": str(md.get("extension") or Path(source).suffix.lower()),
            "section": str(md.get("section", "")),
            "subsection": str(md.get("subsection", "")),
            "topic": str(md.get("topic", "")),
            "page": int(md.get("page", 0) or 0),
        }
        return doc

    def load_or_create(self) -> Milvus:
        if self.vs is not None:
            return self.vs

        self.vs = Milvus(
            embedding_function=self.emb,
            collection_name=self.collection_name,
            connection_args={"uri": self.uri},
            auto_id=False,
        )
        return self.vs

    def add_documents(self, docs: List[Document], session_id: str) -> int:
        """Tag, de-duplicate and insert chunks. Returns the number of chunks inserted."""
        if self.vs is None:
            raise RuntimeError("Call load_or_create() first.")

        prepared: Dict[str, Document] = {}
        for doc in docs:
            doc = self._prepare_document(doc, session_id)
            # Milvus does not enforce unique primary keys, so drop duplicates here.
            prepared.setdefault(self._fingerprint(doc.page_content, doc.metadata), doc)

        if not prepared:
            return 0

        self.vs.add_documents(list(prepared.values()), ids=list(prepared.keys()))
        return len(prepared)
