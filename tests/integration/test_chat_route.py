import main
from langchain_core.messages import AIMessage, HumanMessage

from tests.conftest import SESSION_ID


def _new_session():
    main.SESSIONS[SESSION_ID] = {"history": [], "guardrails": None}


def test_chat_invalid_session_returns_400(client, clear_sessions, stub_rag_and_guardrails):
    resp = client.post("/chat", json={"session_id": "nope", "message": "hi"})
    assert resp.status_code == 400
    assert "Invalid or expired" in resp.json()["detail"]


def test_chat_empty_message_returns_400(client, clear_sessions, stub_rag_and_guardrails):
    _new_session()
    resp = client.post("/chat", json={"session_id": SESSION_ID, "message": "   "})
    assert resp.status_code == 400
    assert "Message cannot be empty" in resp.json()["detail"]


def test_chat_builds_guardrails_once_and_appends_history(client, clear_sessions, stub_rag_and_guardrails):
    """Regression: a freshly uploaded session has guardrails=None and must still be initialized."""
    _new_session()

    r1 = client.post("/chat", json={"session_id": SESSION_ID, "message": "Hello"})
    r2 = client.post("/chat", json={"session_id": SESSION_ID, "message": "And then?"})

    assert r1.status_code == 200 and r1.json()["answer"] == "answer to: Hello"
    assert r2.status_code == 200
    assert stub_rag_and_guardrails["guardrails"] == 1  # reused on the second turn
    assert len(main.SESSIONS[SESSION_ID]["history"]) == 4


def test_chat_passes_previous_turns_as_history(client, clear_sessions, stub_rag_and_guardrails):
    _new_session()
    client.post("/chat", json={"session_id": SESSION_ID, "message": "First"})
    client.post("/chat", json={"session_id": SESSION_ID, "message": "Second"})

    _, history = stub_rag_and_guardrails["calls"][1]
    assert isinstance(history[0], HumanMessage) and history[0].content == "First"
    assert isinstance(history[1], AIMessage) and history[1].content == "answer to: First"


def test_chat_failure_returns_500(client, clear_sessions, monkeypatch):
    from multi_doc_chat.exception.custom_exception import DocumentPortalException

    class BoomRAG:
        def __init__(self, session_id=None):
            pass

        def load_retriever_from_milvus(self, *a, **k):
            raise DocumentPortalException("fail load", None)

    monkeypatch.setattr(main, "ConversationalRAG", BoomRAG)
    _new_session()
    resp = client.post("/chat", json={"session_id": SESSION_ID, "message": "hi"})
    assert resp.status_code == 500
    assert "fail load" in resp.json()["detail"].lower()
