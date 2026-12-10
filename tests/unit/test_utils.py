import io

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from multi_doc_chat.guardrails.service import DEFAULT_CONFIG_PATH, to_rails_messages
from multi_doc_chat.utils.docling_processor import SUPPORTED_EXTENSIONS, load_documents
from multi_doc_chat.utils.file_io import save_uploaded_files
from multi_doc_chat.utils.model_loader import ApiKeyManager


class _Upload:
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def getbuffer(self):
        return self._data


def test_api_key_manager_get_returns_the_key(monkeypatch):
    monkeypatch.delenv("apikeyliveclass", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "abc123")
    assert ApiKeyManager().get("GOOGLE_API_KEY") == "abc123"


def test_api_key_manager_reads_ecs_json_secret(monkeypatch):
    monkeypatch.setenv("apikeyliveclass", '{"GOOGLE_API_KEY": "from-secret"}')
    assert ApiKeyManager().get("GOOGLE_API_KEY") == "from-secret"


def test_save_uploaded_files_keeps_name_and_skips_unsupported(tmp_path):
    saved = save_uploaded_files(
        [_Upload("My Report.TXT", b"hi"), _Upload("sheet.xlsx", b"x")], tmp_path
    )
    assert len(saved) == 1
    assert saved[0].name.startswith("my_report_") and saved[0].suffix == ".txt"
    assert saved[0].read_bytes() == b"hi"


def test_txt_files_load_without_docling(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("First paragraph.\n\nSecond <b>para</b>.", encoding="utf-8")
    docs = load_documents([p], converter=object())  # converter must not be used for .txt
    assert len(docs) == 1
    assert docs[0].page_content == "<p>First paragraph.</p>\n<p>Second &lt;b&gt;para&lt;/b&gt;.</p>"
    assert docs[0].metadata["filename"] == "notes.txt"


def test_supported_extensions_include_common_types():
    assert {".pdf", ".docx", ".txt"} <= SUPPORTED_EXTENSIONS
    assert ".xlsx" not in SUPPORTED_EXTENSIONS


def test_to_rails_messages_converts_history():
    msgs = to_rails_messages([HumanMessage(content="q1"), AIMessage(content="a1")], "q2")
    assert msgs == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]


def test_rails_config_loads():
    from nemoguardrails import RailsConfig

    cfg = RailsConfig.from_path(str(DEFAULT_CONFIG_PATH))
    flows = cfg.rails.input.flows + cfg.rails.output.flows
    assert flows == ["self check input", "self check output"]
    prompts = {p.task: p.content for p in cfg.prompts}
    assert "Should the user message be blocked (Yes or No)?" in prompts["self_check_input"]
