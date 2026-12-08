from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from multi_doc_chat.src.document_ingestion.data_ingestion import ChatIngestor
from multi_doc_chat.src.document_chat.retriever import ConversationalRAG
from langchain_core.messages import HumanMessage, AIMessage
from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.guardrails.service import GuardrailsService
from multi_doc_chat.utils.docling_processor import SUPPORTED_EXTENSIONS


# ----------------------------
# FastAPI initialization
# ----------------------------
app = FastAPI(title="MultiDocChat", version="0.1.0")

# CORS (optional for local dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static and templates
BASE_DIR = Path(__file__).resolve().parent
static_dir = BASE_DIR / "static"
templates_dir = BASE_DIR / "templates"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(templates_dir))


# ----------------------------
# In-memory sessions
# ----------------------------
# session_id -> {"history": [{"role", "content"}, ...], "guardrails": GuardrailsService | None}
# Sessions live in process memory: they are lost on restart and are not shared
# between multiple uvicorn workers.
SESSIONS: Dict[str, Dict[str, Any]] = {}


# ----------------------------
# Adapters
# ----------------------------
class FastAPIFileAdapter:
    """Adapt FastAPI UploadFile to a simple object with .name and .getbuffer()."""
    def __init__(self, uf: UploadFile):
        self._uf = uf
        self.name = uf.filename or "file"

    def getbuffer(self) -> bytes:
        self._uf.file.seek(0)
        return self._uf.file.read()


# ----------------------------
# Models
# ----------------------------
class UploadResponse(BaseModel):
    session_id: str
    indexed: bool
    message: str | None = None


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str


# ----------------------------
# Routes
# ----------------------------
@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


# Sync handler on purpose: parsing and embedding are CPU/IO heavy, and FastAPI
# runs sync handlers in a thread pool instead of blocking the event loop.
@app.post("/upload", response_model=UploadResponse)
def upload(files: List[UploadFile] = File(...)) -> UploadResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    if not any(Path(f.filename or "").suffix.lower() in SUPPORTED_EXTENSIONS for f in files):
        raise HTTPException(
            status_code=400,
            detail=f"No supported files. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    try:
        # Wrap FastAPI files to preserve filename/ext and provide a read buffer
        wrapped_files = [FastAPIFileAdapter(f) for f in files]

        ingestor = ChatIngestor(use_session_dirs=True)
        session_id = ingestor.session_id

        # Save, parse, chunk, embed and index into Milvus (tagged with this session_id)
        ingestor.built_retriver(
            uploaded_files=wrapped_files,
            search_type="mmr",
            fetch_k=20,
            lambda_mult=0.5
        )

        # Guardrails (and the RAG chain inside them) are built lazily on the first chat.
        SESSIONS[session_id] = {"history": [], "guardrails": None}

        return UploadResponse(session_id=session_id, indexed=True, message="Indexing complete with MMR")
    except DocumentPortalException as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    session_id = req.session_id
    message = req.message.strip()

    if not session_id or session_id not in SESSIONS:
        raise HTTPException(
            status_code=400,
            detail="Invalid or expired session_id. Re-upload documents."
        )

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    try:
        session = SESSIONS[session_id]

        # -------------------------------------------------------
        # Create RAG + Guardrails once per session
        # -------------------------------------------------------
        if session.get("guardrails") is None:

            rag = ConversationalRAG(session_id=session_id)

            rag.load_retriever_from_milvus(
                search_type="mmr",
                fetch_k=20,
                lambda_mult=0.5,
            )

            session["guardrails"] = GuardrailsService(rag)

        guardrails = session["guardrails"]

        # -------------------------------------------------------
        # Convert history to LangChain messages
        # -------------------------------------------------------
        lc_history = []

        for m in session["history"]:

            if m["role"] == "user":
                lc_history.append(
                    HumanMessage(content=m["content"])
                )

            elif m["role"] == "assistant":
                lc_history.append(
                    AIMessage(content=m["content"])
                )

        # -------------------------------------------------------
        # Execute through NeMo Guardrails
        # -------------------------------------------------------
        answer = await guardrails.chat(
            user_message=message,
            chat_history=lc_history,
        )

        # -------------------------------------------------------
        # Save conversation history
        # -------------------------------------------------------
        session["history"].append(
            {
                "role": "user",
                "content": message,
            }
        )

        session["history"].append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

        return ChatResponse(answer=answer)

    except DocumentPortalException as e:
        raise HTTPException(status_code=500, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {e}")



# Uvicorn entrypoint for `python main.py` (optional)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8080")))

