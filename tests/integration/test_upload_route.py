import io

from tests.conftest import SESSION_ID


def test_upload_success_returns_session_and_indexed(client, clear_sessions, stub_ingestor, tmp_dirs):
    files = {"files": ("note.txt", io.BytesIO(b"hello world"), "text/plain")}
    resp = client.post("/upload", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["indexed"] is True
    assert data["session_id"] == SESSION_ID
    import main
    assert main.SESSIONS[SESSION_ID] == {"history": [], "guardrails": None}


def test_upload_no_files_validation_error(client, clear_sessions, stub_ingestor):
    resp = client.post("/upload", files=[])
    assert resp.status_code == 422


def test_upload_unsupported_type_returns_400(client, clear_sessions, stub_ingestor):
    files = {"files": ("data.xlsx", io.BytesIO(b"x"), "application/octet-stream")}
    resp = client.post("/upload", files=files)
    assert resp.status_code == 400
    assert "Supported types" in resp.json()["detail"]


def test_upload_ingestor_failure_returns_500(client, clear_sessions, monkeypatch, tmp_dirs):
    import main
    from multi_doc_chat.exception.custom_exception import DocumentPortalException

    class Boom:
        def __init__(self, *a, **k):
            self.session_id = SESSION_ID

        def built_retriver(self, *a, **k):
            raise DocumentPortalException("boom", None)

    monkeypatch.setattr(main, "ChatIngestor", Boom)
    files = {"files": ("note.txt", io.BytesIO(b"hello world"), "text/plain")}
    resp = client.post("/upload", files=files)
    assert resp.status_code == 500
    assert "boom" in resp.json()["detail"].lower()
