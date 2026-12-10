
# Architecture Table

| Module            | Responsibility            | Type           |
| ----------------- | ------------------------- | -------------- |
| Upload API        | Receive files             | API            |
| Chat API          | Chat endpoint             | API            |
| ChatIngestor      | Parse and index documents | Business Logic |
| ConversationalRAG | Retrieval pipeline        | Business Logic |
| Guardrails        | Safety                    | Business Logic |
| Milvus            | Vector database           | Infrastructure |
| Session Memory    | Conversation state        | Infrastructure |


# Step 2 — Draw the Current Request Flow

Today your upload request looks like

```text
Browser
    │
    ▼
FastAPI
    │
    ▼
UploadFile
    │
    ▼
ChatIngestor
    │
    ▼
Chunk Documents
    │
    ▼
Embedding Model
    │
    ▼
Milvus
```



Chat flow

```text
Browser
    │
    ▼
FastAPI
    │
    ▼
History
    │
    ▼
Guardrails
    │
    ▼
ConversationalRAG
    │
    ▼
Retriever
    │
    ▼
LLM
```


# Step 3 — Find Every AI Model

## Table

| Model         | Framework            | Location          |
| ------------- | -------------------- | ----------------- |
| Embedding     | SentenceTransformers | ChatIngestor      |
| Cross Encoder | HuggingFace          | ConversationalRAG |
| LLM           | OpenAI               | Guardrails        |
| OCR           | PyTorch              | OCR Module        |

Only **models** will eventually move to Triton.

---

# Step 4 — Find Business Logic

Business logic must stay in FastAPI.


```
session_id generation

history management

upload validation

HTTPException

Guardrails

routing

prompt construction

retrieval logic
```

## Table

| Component  | Keep?   |
| ---------- | ------- |
| Session    | FastAPI |
| Upload     | FastAPI |
| History    | FastAPI |
| Prompt     | FastAPI |
| Guardrails | FastAPI |

---


# Step 5 — Find Infrastructure

Infrastructure is never Triton.

Examples

```
Milvus

Redis

Postgres

S3

Filesystem

Logging
```

## Table

| Component | Future Location |
| --------- | --------------- |
| Milvus    | Infrastructure  |
| Postgres     | Infrastructure  |
| Logs      | Infrastructure  |

---


# Step 6 — Detect Tight Coupling

Open every major class.

For example

```
ChatIngestor
```

Ask

Does it

```
Read files?

↓

Split?

↓

Generate embeddings?

↓

Write Milvus?
```

If yes

it has **multiple responsibilities**.

Draw it.

```text
ChatIngestor

Read Files

Split

Embedding

Milvus
```

Eventually

```text
Document Loader

↓

Document Splitter

↓

Embedding Service

↓

Vector Store
```

Each becomes independent.

Repeat for

```
ConversationalRAG

Guardrails

Retriever

OCR

etc.
```

---


# Step 7 — Dependency Graph

Draw dependency arrows.

Example

```text
Chat API
      │
      ▼
Guardrails
      │
      ▼
ConversationalRAG
      │
      ▼
Retriever
      │
      ▼
Embedding Model
      │
      ▼
Milvus
```

You'll later replace only

```text
Embedding Model
```

with

```text
Triton Client
```

Everything else stays.

---

# Step 8 — Classify Every Function

Every function belongs to one category.

Example

| Function            | Category       |
| ------------------- | -------------- |
| upload()            | API            |
| chat()              | API            |
| built_retriever()   | Business       |
| invoke()            | Business       |
| embed_documents()   | AI             |
| rerank()            | AI             |
| similarity_search() | Infrastructure |

---

# Step 9 — Define Future Boundaries

Only write boundaries.

## Gateway

Responsible for

```
HTTP

Authentication

Validation

Session

History

Business Logic

Guardrails

```

---

## Triton

Responsible for

```
Embedding

Cross Encoder

OCR

Classifier

NER

Image Models
```

---

## Infrastructure

Responsible for

```
Milvus

Redis

Postgres

Storage

Logging

Monitoring
```

---

