# Grounded Doc Chat

[![CI](https://github.com/Usamaniaz219/grounded-doc-chat/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Usamaniaz219/grounded-doc-chat/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Milvus](https://img.shields.io/badge/vector%20store-Milvus-00A1EA)](https://milvus.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Upload your documents, then chat with them. Answers are grounded only in the files you uploaded, and every user session is isolated from every other.

The pipeline combines layout-aware parsing (Docling), heading-aware chunking, a Milvus vector store, MMR retrieval with cross-encoder reranking, conversational query rewriting, and NeMo Guardrails on both input and output, all served by a FastAPI app with a simple web UI.

## How it works

The app runs two pipelines: an **indexing pipeline** when you upload files, and a **question-answering pipeline** every time you ask something. Both are scoped to your session, so each user only ever searches their own documents.

```mermaid
flowchart TD
    subgraph Indexing["Indexing · POST /upload"]
        direction TB
        F[Your files] --> P[Docling parsing] --> C[Heading-aware chunking] --> E[Gemini embeddings] --> M[(Milvus)]
    end
    subgraph Answering["Question answering · POST /chat"]
        direction TB
        Q[Question + chat history] --> G1{{Input guardrail}} --> R[Query rewriter] --> S[MMR search] --> X[Cross-encoder reranker] --> A[Answer generator] --> G2{{Output guardrail}} --> O[Answer]
    end
    M -. session-filtered search .-> S
```

### Indexing pipeline

1. **Save.** Uploaded files are stored under `data/<session_id>/`, keeping their original (sanitized) names so answers can point back to a recognizable file.
2. **Parse.** [Docling](https://github.com/docling-project/docling) reads PDF, DOCX, PPTX, Markdown and HTML with layout analysis, so headings, reading order and tables survive the conversion. The result is exported as structural HTML. Plain-text files skip Docling and are wrapped into paragraphs directly.
3. **Chunk.** The HTML is split at `h1`, `h2` and `h3` headings first, and each chunk records the headings it sits under as `section`, `subsection` and `topic`. Long sections are then cut into chunks of at most 1,000 characters with 150 characters of overlap, so no chunk loses its context.
4. **Embed and store.** Each chunk is embedded with Gemini's `gemini-embedding-001` and written to Milvus together with its session ID and metadata. Chunk IDs are hashes of the content and its location, so the same chunk is never stored twice.

### Question-answering pipeline

1. **Input guardrail.** NeMo Guardrails screens the message first. Prompt-injection attempts, requests for the system prompt and abusive content are refused before any retrieval happens. Greetings, thanks and goodbyes get a short canned reply.
2. **Rewrite the question.** Follow-ups like "what about the second one?" depend on earlier turns, so Gemini rewrites the question into a standalone one using the chat history.
3. **Retrieve.** Milvus runs a Maximal Marginal Relevance (MMR) search restricted to the current session's chunks: it fetches the 20 closest chunks and picks 5 that are both relevant and different from each other, so the context is not five near-identical passages.
4. **Rerank.** The `BAAI/bge-reranker-v2-m3` cross-encoder reads the question and each chunk together and re-orders the chunks by relevance, putting the best evidence first. This is more precise than vector similarity alone.
5. **Answer.** Gemini (`gemini-2.5-flash`) answers using only the retrieved context and the conversation, and says it doesn't know when the documents don't contain the answer.
6. **Output guardrail.** The reply is checked once more for offensive content and for leaks of internal instructions before it is returned to the user.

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
│   │   └── document_chat/retriever.py             # ConversationalRAG (LCEL chain)
│   ├── guardrails/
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
git clone https://github.com/Usamaniaz219/grounded-doc-chat.git
cd grounded-doc-chat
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
docker build -t grounded-doc-chat .
docker run -p 8080:8080 -e GOOGLE_API_KEY=... -e MILVUS_URI=http://host.docker.internal:19530 grounded-doc-chat
```

The image installs the exact versions from `uv.lock` and runs with `ENV=production`, which skips loading `.env`.

**CI/CD:** on every push to `main`, the `CI` workflow runs the tests. When they pass, the `CI/CD to ECS Fargate` workflow builds the image, pushes it to Amazon ECR and deploys the task definition in `.github/workflows/task_definition.json`. In ECS, the Gemini key comes from AWS Secrets Manager. `MILVUS_URI` must also be set on the task to a Milvus endpoint the service can reach.

## License

Released under the [MIT License](LICENSE).
