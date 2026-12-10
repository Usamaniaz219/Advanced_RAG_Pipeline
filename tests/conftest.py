import os
import pathlib
import sys

import pytest

os.environ.setdefault("GOOGLE_API_KEY", "dummy")
os.environ.setdefault("LLM_PROVIDER", "google")

# Make the repository root importable for `import main`.
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402


FAKE_CONFIG = {
    "embedding_model": {"model_name": "fake-embed"},
    "vector_store": {"uri": "http://milvus.test:19530", "collection_name": "test_collection"},
    "reranker": {"model_name": "fake-reranker", "top_n": 3},
    "llm": {
        "google": {
            "provider": "google",
            "model_name": "fake-llm",
            "temperature": 0.0,
            "max_output_tokens": 128,
        }
    },
}

SESSION_ID = "session_20260101_120000_ab12cd34"


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def clear_sessions():
    main.SESSIONS.clear()
    yield
    main.SESSIONS.clear()


@pytest.fixture
def tmp_dirs(tmp_path: pathlib.Path):
    """Run the test inside an empty temp folder so `data/` is created there."""
    cwd = pathlib.Path.cwd()
    os.chdir(tmp_path)
    try:
        yield {"data": tmp_path / "data"}
    finally:
        os.chdir(cwd)


class _StubEmbeddings:
    def embed_query(self, text: str):
        return [0.0, 0.1, 0.2]

    def embed_documents(self, texts):
        return [[0.0, 0.1, 0.2] for _ in texts]


class _StubLLM:
    def invoke(self, input):
        return "stubbed answer"


class FakeModelLoader:
    def __init__(self):
        self.config = FAKE_CONFIG

    def load_embeddings(self):
        return _StubEmbeddings()

    def load_llm(self):
        return _StubLLM()


@pytest.fixture
def stub_model_loader(monkeypatch):
    """Replace ModelLoader everywhere it was imported, so no API keys or network are needed."""
    import multi_doc_chat.src.document_chat.retriever as r
    import multi_doc_chat.src.document_ingestion.data_ingestion as di
    import multi_doc_chat.utils.model_loader as ml

    for mod in (ml, di, r):
        monkeypatch.setattr(mod, "ModelLoader", FakeModelLoader)
    monkeypatch.setattr(r, "load_reranker", lambda model_name, top_n: object())
    yield FakeModelLoader


@pytest.fixture
def stub_ingestor(monkeypatch):
    class FakeIngestor:
        def __init__(self, use_session_dirs=True, **kwargs):
            self.session_id = SESSION_ID

        def built_retriver(self, uploaded_files, **kwargs):
            return None

    monkeypatch.setattr(main, "ChatIngestor", FakeIngestor)
    yield FakeIngestor


@pytest.fixture
def stub_rag_and_guardrails(monkeypatch):
    """Fake RAG + guardrails that record what /chat passes to them."""
    created = {"rag": 0, "guardrails": 0, "calls": []}

    class FakeRAG:
        def __init__(self, session_id=None, retriever=None):
            self.session_id = session_id
            created["rag"] += 1

        def load_retriever_from_milvus(self, **kwargs):
            return None

    class FakeGuardrails:
        def __init__(self, rag):
            self.rag = rag
            created["guardrails"] += 1

        async def chat(self, user_message, chat_history=None):
            created["calls"].append((user_message, list(chat_history or [])))
            return f"answer to: {user_message}"

    monkeypatch.setattr(main, "ConversationalRAG", FakeRAG)
    monkeypatch.setattr(main, "GuardrailsService", FakeGuardrails)
    yield created
