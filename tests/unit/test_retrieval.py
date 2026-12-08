import pytest

import multi_doc_chat.src.document_chat.reteriver as r
from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.prompts.prompt_library import get_prompt
from tests.conftest import SESSION_ID


def test_invoke_before_loading_retriever_raises(stub_model_loader):
    rag = r.ConversationalRAG(session_id=SESSION_ID)
    with pytest.raises(DocumentPortalException):
        rag.invoke("hello")


def test_retriever_is_filtered_to_the_session(stub_model_loader, monkeypatch):
    captured = {}

    class FakeStore:
        def as_retriever(self, search_type, search_kwargs):
            captured.update(search_type=search_type, **search_kwargs)
            return object()

    class FakeMilvusManager:
        def __init__(self, uri, model_loader, collection_name=None):
            captured["uri"] = uri
            self.collection_name = "test_collection"

        def load_or_create(self):
            return FakeStore()

    monkeypatch.setattr(r, "MilvusManager", FakeMilvusManager)
    monkeypatch.setattr(r, "ContextualCompressionRetriever", lambda **kw: "compressed")
    monkeypatch.setattr(r.ConversationalRAG, "_build_lcel_chain", lambda self: None)
    monkeypatch.delenv("MILVUS_URI", raising=False)

    rag = r.ConversationalRAG(session_id=SESSION_ID)
    rag.load_retriever_from_milvus(k=4, fetch_k=12)

    assert captured["expr"] == f'session_id == "{SESSION_ID}"'
    assert captured["search_type"] == "mmr" and captured["k"] == 4 and captured["fetch_k"] == 12
    assert captured["uri"] == "http://milvus.test:19530"  # from config


def test_milvus_uri_env_var_overrides_config(stub_model_loader, monkeypatch):
    from multi_doc_chat.utils.model_loader import milvus_uri

    monkeypatch.setenv("MILVUS_URI", "http://milvus:19530")
    assert milvus_uri({"vector_store": {"uri": "http://localhost:19530"}}) == "http://milvus:19530"


def test_prompts_used_by_rag_are_registered():
    assert "chat_history" in get_prompt("query_rewriter").input_variables
    assert "context" in get_prompt("answer_generator").input_variables
    with pytest.raises(KeyError):
        get_prompt("missing")
