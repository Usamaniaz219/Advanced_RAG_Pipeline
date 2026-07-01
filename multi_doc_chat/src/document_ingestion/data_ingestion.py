from __future__ import annotations
from pathlib import Path
from typing import Iterable,List,Optional,Dict,Any
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from multi_doc_chat.utils.model_loader import ModelLoader
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.exception.custom_exception import DocumentPortalException
import json
import uuid
from datetime import datetime
import hashlib
import sys
from multi_doc_chat.utils.file_io import save_uploaded_files
from multi_doc_chat.utils.docling_processor import create_docling_converter, load_documents
import random
import time
import os
from multi_doc_chat.utils.hybrid_chunking import DocumentProcessor
from langchain_milvus import Milvus


def generate_session_id()->str:
    """Generate a unique session ID with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = uuid.uuid4().hex[:8]
    return f"session_{timestamp}_{unique_id}"


class ChatIngestor:

    def __init__( self,
        temp_base: str = "data",
        faiss_base: str = "faiss_index",
        use_session_dirs: bool = True,
        session_id: Optional[str] = None,
    ):
        try:
            self.model_loader = ModelLoader()

            self.use_session = use_session_dirs
            self.session_id = session_id or generate_session_id()

            self.temp_base = Path(temp_base); self.temp_base.mkdir(parents=True, exist_ok=True)
            self.faiss_base = Path(faiss_base); self.faiss_base.mkdir(parents=True, exist_ok=True)

            self.temp_dir = self._resolve_dir(self.temp_base)
            self.faiss_dir = self._resolve_dir(self.faiss_base)

            log.info("ChatIngestor initialized",
                      session_id=self.session_id,
                      temp_dir=str(self.temp_dir),
                      faiss_dir=str(self.faiss_dir),
                      sessionized=self.use_session)
        except Exception as e:
            log.error("Failed to initialize ChatIngestor", error=str(e))
            raise DocumentPortalException("Initialization error in ChatIngestor", e) from e
        
    def _resolve_dir(self, base: Path):
        if self.use_session:
            d = base / self.session_id # e.g. "faiss_index/session_index"
            d.mkdir(parents=True, exist_ok=True) # creates dir if not exists
            return d
        return base 
    
    
    def built_retriver( self,
        uploaded_files: Iterable,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        k: int = 5,
        search_type: str = "mmr",
        fetch_k: int = 20,
        lambda_mult: float = 0.5):
        try:
            paths = save_uploaded_files(uploaded_files, self.temp_dir)
            models_dir = os.getenv("DOCLING_SERVE_ARTIFACTS_PATH", "./docling_models")
            models_path = Path(models_dir)

            # 2. Make sure the directory structure exists
            models_path.mkdir(parents=True, exist_ok=True)

            # 3. Check if the directory is empty
            is_empty = not any(models_path.iterdir())
            if is_empty:
                log.info(f"📥 First-time run detected. Models will be downloaded into: {models_path.resolve()}")
            else:
                log.info(f"✅ Existing models detected in: {models_path.resolve()}. Skipping download step.")

            converter = create_docling_converter(
                artifacts_path=str(models_path.resolve()), 
                accurate_tables=True
            )
            
            docs = load_documents(paths)
            if not docs:
                raise ValueError("No valid documents loaded")

            # chunks = self._split(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            processor = DocumentProcessor()
            chunks = processor.process_html_content(raw_html_docs=docs,chunk_size=1000, chunk_overlap=150)

            ## FAISS manager very very important class for the docchat
            # fm = FaissManager(self.faiss_dir, self.model_loader)

            milvus_manager = MilvusManager(uri="http://localhost:19530",model_loader=self.model_loader)

            try:
                vs = milvus_manager.load_or_create()
            except Exception:
                vs = milvus_manager.load_or_create()

            added = milvus_manager.add_documents(chunks)
            log.info("Milvus collection updated",added=added)

            # Configure search parameters based on search type
            search_kwargs = {"k": k}

            if search_type == "mmr":
                # MMR needs fetch_k (docs to fetch) and lambda_mult (diversity parameter)
                search_kwargs["fetch_k"] = fetch_k
                search_kwargs["lambda_mult"] = lambda_mult
                log.info("Using MMR search", k=k, fetch_k=fetch_k, lambda_mult=lambda_mult)
            
            return vs.as_retriever(search_type=search_type, search_kwargs=search_kwargs)
        
        except Exception as e:
            log.error("Failed to build retriever", error=str(e))
            raise DocumentPortalException("Failed to build retriever", e) from e

            
class MilvusManager:

    COLLECTION_NAME = "documents"

    def __init__(self,uri: str,model_loader: Optional[ModelLoader] = None,):
        self.uri = uri

        self.model_loader = model_loader or ModelLoader()

        self.emb = self.model_loader.load_embeddings()

        self.vs: Optional[Milvus] = None


    @staticmethod
    def _fingerprint(text: str,metadata: Dict[str, Any]) -> str:

        source = metadata.get("source", "")

        page = metadata.get("page", 0)

        section = metadata.get("section", "")

        return hashlib.sha256(f"{source}:{page}:{section}:{text}".encode()).hexdigest()


    def _prepare_document(self,doc: Document) -> Document:

        md = doc.metadata or {}

        doc.metadata = {

            "id": self._fingerprint(
                doc.page_content,
                md
            ),

            "filename":
                Path(md.get("source", "")).name,

            "source":
                md.get("source", ""),

            "document_type":
                md.get(
                    "document_type",
                    "general"
                ),

            "section":
                md.get("section", ""),

            "subsection":
                md.get("subsection", ""),

            "page":
                md.get("page", 0),

            "extension":
                Path(
                    md.get("source", "")
                ).suffix.lower()
        }

        return doc


    def load_or_create(self):

        if self.vs is not None:
            return self.vs

        self.vs = Milvus(embedding_function=self.emb,collection_name=self.COLLECTION_NAME,connection_args={
                "uri": self.uri
            },

            auto_id=False,
        )

        return self.vs


    def add_documents(self,docs: List[Document]) -> int:

        if self.vs is None:
            raise RuntimeError(
                "Call load_or_create() first."
            )

        prepared_docs = [self._prepare_document(doc) for doc in docs]

        self.vs.add_documents(prepared_docs)

        return len(prepared_docs)