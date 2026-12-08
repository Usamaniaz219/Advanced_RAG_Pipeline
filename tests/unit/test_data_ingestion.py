import pytest
from langchain_core.documents import Document

from multi_doc_chat.src.document_ingestion.data_ingestion import (
    ChatIngestor,
    MilvusManager,
    generate_session_id,
    session_filter,
)
from multi_doc_chat.utils.hybrid_chunking import DocumentProcessor
from tests.conftest import SESSION_ID


def test_generate_session_id_format_and_uniqueness():
    a, b = generate_session_id(), generate_session_id()
    assert a != b
    assert a.startswith("session_") and len(a.split("_")) == 4
    assert session_filter(a) == f'session_id == "{a}"'


@pytest.mark.parametrize("bad", ["", "nope", 'session_1" or session_id != "x', "session_20260101_120000_ZZZZZZZZ"])
def test_session_filter_rejects_unexpected_ids(bad):
    with pytest.raises(ValueError):
        session_filter(bad)


def test_chat_ingestor_uses_session_dirs(tmp_dirs, stub_model_loader):
    ing = ChatIngestor(temp_base="data", use_session_dirs=True)
    assert str(ing.temp_dir).endswith(ing.session_id)
    assert ing.temp_dir.is_dir()


def test_html_chunking_keeps_headers_and_respects_size():
    html = "<h1>Intro</h1><p>" + "A" * 1200 + "</p><h2>Details</h2><p>short</p>"
    chunks = DocumentProcessor().process_html_content(
        [Document(page_content=html, metadata={"source": "x.pdf"})], chunk_size=500, chunk_overlap=50
    )
    assert len(chunks) >= 3
    assert all(len(c.page_content) <= 500 for c in chunks)
    assert chunks[0].metadata["section"] == "Intro"
    assert chunks[-1].metadata["subsection"] == "Details"
    assert all(c.metadata["source"] == "x.pdf" for c in chunks)


class _RecordingStore:
    def __init__(self):
        self.calls = []

    def add_documents(self, docs, ids=None):
        self.calls.append((docs, ids))


def _manager(stub_model_loader):
    mm = MilvusManager(uri="http://milvus.test:19530", model_loader=stub_model_loader())
    mm.vs = _RecordingStore()
    return mm


def test_milvus_manager_tags_session_and_uses_fixed_metadata(stub_model_loader):
    mm = _manager(stub_model_loader)
    assert mm.collection_name == "test_collection"

    added = mm.add_documents(
        [Document(page_content="hello", metadata={"source": "data/s/a_123456.pdf", "section": "Intro", "extra": 1})],
        session_id=SESSION_ID,
    )
    docs, ids = mm.vs.calls[0]
    assert added == 1 and len(ids) == 1
    assert set(docs[0].metadata) == set(MilvusManager.METADATA_FIELDS)
    assert docs[0].metadata["session_id"] == SESSION_ID
    assert docs[0].metadata["filename"] == "a_123456.pdf"
    assert docs[0].metadata["page"] == 0


def test_milvus_manager_dedupes_within_session_but_not_across(stub_model_loader):
    mm = _manager(stub_model_loader)
    doc = lambda: Document(page_content="same text", metadata={"source": "a.pdf"})

    assert mm.add_documents([doc(), doc()], session_id=SESSION_ID) == 1
    other = "session_20260101_120000_00000000"
    mm.add_documents([doc()], session_id=other)
    assert mm.vs.calls[0][1] != mm.vs.calls[1][1]


def test_milvus_manager_requires_load_first(stub_model_loader):
    mm = MilvusManager(uri="http://milvus.test:19530", model_loader=stub_model_loader())
    with pytest.raises(RuntimeError):
        mm.add_documents([Document(page_content="x")], session_id=SESSION_ID)
