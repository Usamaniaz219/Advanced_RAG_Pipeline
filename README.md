# Advanced RAG Pipeline (MultiDocChat)

Upload your documents, then chat with them. Answers are grounded only in the files you uploaded, and every user session is isolated from every other.

The pipeline combines layout-aware parsing (Docling), heading-aware chunking, a Milvus vector store, MMR retrieval with cross-encoder reranking, conversational query rewriting, and NeMo Guardrails on both input and output, all served by a FastAPI app with a simple web UI.

## How it works

```
                 ┌──────────────── Ingestion (POST /upload) ────────────────┐
  PDF / DOCX /   │  Docling parse   →  HTML header   →  Gemini      →  Milvus  │
  PPTX / MD /  ──▶│  (layout, tables)   chunking         embeddings     (tagged │
  HTML / TXT     │                     h1/h2/h3 + size                 session_id)
                 └──────────────────────────────────────────────────────────┘
                 ┌──────────────── Chat (POST /chat) ───────────────────────┐
  User question  │  NeMo input   →  Query     →  MMR search  →  Cross-encoder │
  + history    ──▶│  self-check      rewriter     (session      reranker      │
                 │                  (Gemini)      filter)       bge-reranker  │
                 │                                    ↓                       │
                 │  NeMo output  ←  Answer generator (Gemini, context only)  │──▶ Answer
                 │  self-check                                                │
                 └──────────────────────────────────────────────────────────┘
```

1. **Upload.** Files are saved under `data/<session_id>/` with their original (sanitized) names.
2. **Parse.** Docling converts PDF, DOCX, PPTX, Markdown and HTML into structural HTML, including tables. Plain-text files are wrapped in paragraphs instead, because Docling does not read `.txt`.
3. **Chunk.** `HTMLHeaderTextSplitter` splits on `h1`/`h2`/`h3` and records them as `section`/`subsection`/`topic` metadata. `RecursiveCharacterTextSplitter` then caps each chunk at 1,000 characters with 150 characters of overlap.
4. **Index.** Chunks are embedded with `gemini-embedding-001` and stored in one Milvus collection. Each chunk carries its `session_id` and a content hash as its ID, so duplicate chunks are dropped.
5. **Retrieve.** For each question, the query rewriter turns the conversation into a standalone question. MMR search (k=5, fetch_k=20) runs **only over the current session's chunks**, and a `BAAI/bge-reranker-v2-m3` cross-encoder keeps the best 5.
6. **Answer.** Gemini answers from the retrieved context only, and replies "I don't know" when the answer isn't there.
7. **Guard.** NeMo Guardrails checks each message for prompt injection, requests for system prompts and abusive content before the RAG flow runs, and checks the reply before it is returned. Greetings, thanks and goodbyes get canned responses.

## Tech stack

| Area | Tools |
| --- | --- |
| API and UI | FastAPI, Uvicorn, Jinja2 |
| LLM and embeddings | Google Gemini (`gemini-2.5-flash`, `gemini-embedding-001`) via LangChain |
| Parsing | Docling (layout analysis, TableFormer, OCR) |
| Chunking | LangChain HTML header splitter + recursive character splitter |
| Vector store | Milvus (`langchain-milvus`) |
| Reranking | Sentence-Transformers cross-encoder `BAAI/bge-reranker-v2-m3` |
| Safety | NVIDIA NeMo Guardrails (Colang 1.0) |
| Logging | structlog (JSON logs to console and `logs/`) |
| Tooling | uv, pytest, Docker, GitHub Actions → Amazon ECR / ECS Fargate |

## Project structure

```
├── main.py                         # FastAPI app: /, /health, /upload, /chat
├── multi_doc_chat/
│   ├── config/config.yaml          # Models, Milvus, retriever and reranker settings
│   ├── src/
│   │   ├── document_ingestion/data_ingestion.py   # ChatIngestor, MilvusManager
│   │   └── document_chat/reteriver.py             # ConversationalRAG (LCEL chain)
│   ├── guadrails/
│   │   ├── service.py              # GuardrailsService (wraps LLMRails)
│   │   ├── actions.py              # rag_search action → ConversationalRAG
│   │   └── config/                 # config.yaml (prompts, rails) + rails.co (flows)
│   ├── utils/                      # Docling loader, chunker, file saving, model loader
│   ├── prompts/prompt_library.py   # Query-rewrite and answer prompts
│   ├── logger/  exception/  model/
├── templates/  static/             # Web UI
├── tests/                          # Unit + integration tests (no network needed)
├── Dockerfile
└── .github/workflows/              # CI (tests) and CD (ECR + ECS Fargate)
```

## Getting started

### Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker (to run Milvus locally)
- A Google AI Studio API key for Gemini

### 1. Install

```bash
git clone https://github.com/Usamaniaz219/Advanced_RAG_Pipeline.git
cd Advanced_RAG_Pipeline
uv sync
```

PyTorch is installed from the CPU-only index to keep the install small. The first upload downloads the Docling models, and the first chat downloads the reranker (about 2 GB) into the Hugging Face cache.

### 2. Start Milvus

The simplest option is Milvus Standalone from the official compose file:

```bash
curl -L https://github.com/milvus-io/milvus/releases/download/v2.5.4/milvus-standalone-docker-compose.yml -o milvus-compose.yml
docker compose -f milvus-compose.yml up -d
```

Milvus then listens on `http://localhost:19530`. Alternatively, point `MILVUS_URI` at a Zilliz Cloud cluster.

### 3. Configure

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your-gemini-api-key
# Optional
MILVUS_URI=http://localhost:19530
LLM_PROVIDER=google
DOCLING_ARTIFACTS_PATH=/path/to/pre-downloaded/docling/models
```

Model names, chunk retrieval settings and the Milvus collection name are in `multi_doc_chat/config/config.yaml`.

### 4. Run

```bash
uv run uvicorn main:app --port 8080 --reload
```

Open http://localhost:8080, upload one or more files, and start asking questions.

### API

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| `GET` | `/health` | | `{"status": "ok"}` |
| `POST` | `/upload` | multipart `files` (one or more) | `{"session_id", "indexed", "message"}` |
| `POST` | `/chat` | `{"session_id", "message"}` | `{"answer"}` |

```bash
curl -F "files=@report.pdf" http://localhost:8080/upload
curl -H "Content-Type: application/json" \
     -d '{"session_id": "<id from upload>", "message": "Summarize the key findings"}' \
     http://localhost:8080/chat
```

Supported file types: `.pdf`, `.docx`, `.pptx`, `.md`, `.html`, `.htm`, `.txt` (up to 100 pages / 20 MB each).

## Tests

```bash
uv run pytest -q
```

The tests stub out the LLM, embeddings, Milvus and the reranker, so they need no API key, network or running database. They cover the routes, session isolation, metadata and de-duplication, chunking, file handling, key loading and the guardrails configuration.

## Docker and deployment

```bash
docker build -t multi-doc-chat .
docker run -p 8080:8080 -e GOOGLE_API_KEY=... -e MILVUS_URI=http://host.docker.internal:19530 multi-doc-chat
```

The image installs the exact versions from `uv.lock` and runs with `ENV=production`, which skips loading `.env`.

**CI/CD:** on every push to `main`, the `CI` workflow runs the tests. When they pass, the `CI/CD to ECS Fargate` workflow builds the image, pushes it to Amazon ECR and deploys the task definition in `.github/workflows/task_defination.json`. In ECS, the Gemini key comes from AWS Secrets Manager. `MILVUS_URI` must also be set on the task to a Milvus endpoint the service can reach.

## Limitations

- Sessions and chat history are kept in memory: they are lost on restart and are not shared between multiple Uvicorn workers or ECS tasks. Run a single worker, or move sessions to Redis for scale-out.
- Uploaded files and their Milvus chunks are never cleaned up automatically.
- Page numbers are not preserved through Docling's HTML export, so the `page` field is currently always `0`.
