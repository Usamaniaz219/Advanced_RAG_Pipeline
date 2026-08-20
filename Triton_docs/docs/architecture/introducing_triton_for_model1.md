For your project, I recommend making the **embedding model the first Triton migration candidate**. We will leave the reranker, LLM, Guardrails, Milvus, and RAG logic alone for now.

The architecture becomes:

```text
FastAPI
   │
   ▼
ConversationalRAG
   │
   ▼
EmbeddingService
   │
   ▼
TritonEmbeddingService
   │
   │ HTTP/gRPC
   ▼
Triton Server
   │
   ▼
Embedding Model
```

Triton is specifically designed to serve models from a model repository and expose inference through HTTP/gRPC; its ONNX Runtime backend can execute ONNX models. ([NVIDIA Docs][1])

---


# Phase 2 — Implement Triton for the Embedding Model

## What we will accomplish

At the end of Phase 2:

```text
FastAPI
   │
   ▼
RAG
   │
   ▼
EmbeddingService
   │
   ▼
Triton Client
   │
   ▼
Triton
   │
   ▼
ONNX Embedding Model
```

And importantly:

**FastAPI will not contain `SentenceTransformer(...)` anymore.**

---

# Phase 2.1 — Freeze the Phase 1 Contract

From Phase 1, we should already have:

```python
class EmbeddingService:

    def embed_documents(self, texts):
        ...

    def embed_query(self, text):
        ...
```

This interface is now our **contract**.

The implementation changes from:

```text
LocalEmbeddingService
        │
        ▼
SentenceTransformer
```

to:

```text
TritonEmbeddingService
        │
        ▼
Triton Client
        │
        ▼
Triton
```

The rest of the application doesn't change.

---

# Phase 2.2 — Decide the Model

Before exporting anything, identify your actual embedding model.

For example, if you currently use:

```python
SentenceTransformer("BAAI/bge-base-en-v1.5")
```

then Phase 2 will deploy that model.

For this example I'll use:

```text
BAAI/bge-base-en-v1.5
```

**Replace this with the exact model your Phase 1 implementation currently uses.**

This matters because the ONNX input/output names, dimensions, tokenizer behavior, pooling, and normalization depend on the actual model.

---

# Phase 2.3 — Understand What Triton Should Receive

This is an important design decision.

A Hugging Face/SentenceTransformer embedding model usually doesn't directly consume:

```text
"How do I reset my password?"
```

It consumes tensors such as:

```text
input_ids
attention_mask
token_type_ids
```

and produces something like:

```text
last_hidden_state
```

or a pooled embedding.

Therefore:

```text
                 Text
                  │
                  ▼
             Tokenizer
                  │
       ┌──────────┼──────────┐
       ▼          ▼          ▼
   input_ids  attention   token_type
                  │
                  ▼
               Triton
                  │
                  ▼
             Embedding
```

### Important architectural decision

For **Phase 2**, keep tokenization in the FastAPI/application side.

So:

```text
FastAPI
   │
   ├── Tokenizer
   │
   ▼
Triton
   │
   ▼
Neural Network
```

Later, you can investigate a Triton Python Backend preprocessing/tokenization stage or an ensemble, but don't introduce that complexity yet.

Triton supports multiple backends, including ONNX Runtime and Python Backend, and ensembles can compose models/pipeline stages. ([NVIDIA Docs][2])

---

# Phase 2.4 — Add the Triton Directory

Your repository becomes:

```text
multi-doc-chat/
│
├── src/
│   ├── api/
│   ├── application/
│   ├── models/
│   │   └── embedding/
│   │       ├── base.py
│   │       └── triton.py          # NEW
│   │
│   ├── retrieval/
│   └── ...
│
├── triton/
│   └── model_repository/
│       └── embedding/
│           ├── config.pbtxt
│           └── 1/
│               └── model.onnx
│
├── scripts/
│   └── export_embedding.py
│
├── docker-compose.yml             # later
│
└── main.py
```

Triton expects the model repository to follow a model/version structure such as:

```text
model_repository/
    model_name/
        config.pbtxt
        1/
            model-definition
```

This is the standard Triton model repository layout. ([NVIDIA Docs][3])

---

# Phase 2.5 — Export the Embedding Model

This is where your training/inference environment and Triton environment meet.

Create:

```text
scripts/export_embedding.py
```

But **don't blindly export a SentenceTransformer object**.

We first need to understand the model architecture.

For example:

```text
SentenceTransformer
       │
       ├── Transformer
       │
       ├── Pooling
       │
       └── Normalize
```

If you export only the Transformer, you might get:

```text
last_hidden_state
```

instead of:

```text
sentence_embedding
```

So you need to preserve the **pooling and normalization behavior** used by the original model.

This is critical for RAG because changing the embedding representation can change your vector-search behavior.

---

# Phase 2.6 — Validate Before Triton

Before deploying the ONNX model, compare:

```text
Original Model
      │
      ▼
Embedding A
```

against:

```text
ONNX Model
      │
      ▼
Embedding B
```

For the same input:

```python
text = "What is machine learning?"
```

check:

```text
A.shape
B.shape
```

and:

```text
cosine_similarity(A, B)
```

You want the outputs to be extremely close, subject to expected numerical differences.

### Don't skip this.

Otherwise you could successfully deploy Triton while silently changing your retrieval quality.

---

# Phase 2.7 — Create the Triton Model Repository

Assuming the ONNX model has:

```text
Input:
input_ids
attention_mask

Output:
embeddings
```

your repository becomes:

```text
triton/
└── model_repository/
    └── embedding/
        ├── config.pbtxt
        └── 1/
            └── model.onnx
```

---

# Phase 2.8 — Create `config.pbtxt`

For example:

```protobuf
name: "embedding"
backend: "onnxruntime"

max_batch_size: 32

input [
  {
    name: "input_ids"
    data_type: TYPE_INT64
    dims: [ -1 ]
  },
  {
    name: "attention_mask"
    data_type: TYPE_INT64
    dims: [ -1 ]
  }
]

output [
  {
    name: "embeddings"
    data_type: TYPE_FP32
    dims: [ -1 ]
  }
]
```

**These names and dimensions are examples.**

You must obtain the actual ONNX model's input/output names and shapes before finalizing this file.

Triton's model configuration describes the model's backend, batching, inputs, and outputs; recent Triton versions can auto-generate some configuration, but explicitly defining it is useful when you're learning and when the client needs stable tensor names. ([NVIDIA Docs][4])

---

# Phase 2.9 — Inspect the ONNX Model

Before writing the final config:

```python
import onnx

model = onnx.load("model.onnx")

print("INPUTS")

for input_tensor in model.graph.input:
    print(input_tensor.name)

print("OUTPUTS")

for output_tensor in model.graph.output:
    print(output_tensor.name)
```

You might discover:

```text
INPUTS

input_ids
attention_mask

OUTPUTS

last_hidden_state
```

If so, your `config.pbtxt` must reflect those actual names.

Don't guess.

---

# Phase 2.10 — Start Triton

The official Triton quickstart recommends using the pre-built NGC Triton container for getting started. ([NVIDIA Docs][5])

For example:

```bash
docker run --gpus=all \
  --rm \
  -it \
  --shm-size=256m \
  -p 8000:8000 \
  -p 8001:8001 \
  -p 8002:8002 \
  -v ./triton/model_repository:/models \
  nvcr.io/nvidia/tritonserver:<VERSION>-py3 \
  tritonserver --model-repository=/models
```

The ports are:

```text
8000 → HTTP
8001 → gRPC
8002 → Metrics
```

Triton's documentation describes these server endpoints and the model repository mounting approach. ([NVIDIA Docs][6])

Use a Triton version compatible with your CUDA/driver environment rather than blindly copying an old tutorial version.

---

# Phase 2.11 — Verify Triton Loaded the Model

Don't immediately connect FastAPI.

First verify:

```text
Triton
  │
  ▼
embedding
  │
  ▼
READY
```

You can check the model repository/server logs.

The important state is:

```text
embedding: READY
```

If it isn't ready, **stop here and fix Triton/model configuration first**.

---

# Phase 2.12 — Build a Standalone Triton Client

Create:

```text
src/models/embedding/triton.py
```

Conceptually:

```python
import numpy as np
import tritonclient.http as httpclient

from .base import EmbeddingService


class TritonEmbeddingService(EmbeddingService):

    def __init__(
        self,
        url: str = "localhost:8000",
    ):
        self.client = httpclient.InferenceServerClient(
            url=url
        )

    def embed_documents(self, texts):
        inputs = self._preprocess(texts)

        response = self.client.infer(
            model_name="embedding",
            inputs=inputs,
        )

        return self._postprocess(response)

    def embed_query(self, text):
        return self.embed_documents([text])[0]
```

The important thing is that **this class owns Triton-specific details**.

Your RAG does not.

---

# Phase 2.13 — Separate Tokenization From Triton Communication

I recommend going one step further.

Don't make this:

```text
TritonEmbeddingService
    ├── Tokenizer
    ├── Triton client
    └── Postprocessing
```

Instead:

```text
EmbeddingService
      │
      ├── Tokenizer
      │
      └── Triton Client
```

For example:

```text
models/
└── embedding/
    ├── base.py
    ├── tokenizer.py
    └── triton.py
```

Then:

```python
tokens = tokenizer.encode_batch(texts)

embedding = triton_client.infer(
    tokens
)
```

This gives you another clean boundary.

---

# Phase 2.14 — Create a Generic Triton Client

Rather than every model creating its own HTTP client:

```python
httpclient.InferenceServerClient(...)
```

create:

```text
src/inference/
└── triton_client.py
```

Example:

```python
import tritonclient.http as httpclient


class TritonClient:

    def __init__(self, url: str):
        self.client = httpclient.InferenceServerClient(
            url=url
        )

    def infer(
        self,
        model_name: str,
        inputs,
        outputs=None,
    ):
        return self.client.infer(
            model_name=model_name,
            inputs=inputs,
            outputs=outputs,
        )
```

Then:

```text
TritonEmbeddingService
          │
          ▼
    TritonClient
          │
          ▼
     Triton Server
```

Later:

```text
TritonRerankerService
          │
          ▼
    TritonClient
```

Same infrastructure.

---

# Phase 2.15 — Change Dependency Injection

This is the most important application change.

Previously:

```python
embedding_service = LocalEmbeddingService(...)
```

Change it to:

```python
embedding_service = TritonEmbeddingService(
    url="localhost:8000"
)
```

Everything else stays:

```python
rag = ConversationalRAG(
    embedding_service=embedding_service,
    reranker_service=reranker_service,
    vector_store=vector_store,
)
```

So the architecture is now:

```text
ConversationalRAG
       │
       ▼
EmbeddingService
       │
       ▼
TritonEmbeddingService
       │
       ▼
TritonClient
       │
 HTTP/gRPC
       │
       ▼
Triton
       │
       ▼
ONNX Runtime
       │
       ▼
Embedding Model
```

---

# Phase 2.16 — Your FastAPI `/chat` Does NOT Change

This is the architectural test.

Your endpoint should still look conceptually like:

```python
answer = await guardrails.chat(
    user_message=message,
    chat_history=lc_history,
)
```

You should **not** have:

```python
client.infer(...)
```

inside:

```text
/chat
```

or:

```text
/upload
```

The route doesn't care about Triton.

That's a success.

---

# Phase 2.17 — Upload Pipeline

This is where you'll see the benefit.

Your document ingestion might become:

```text
POST /upload
       │
       ▼
FastAPI
       │
       ▼
ChatIngestor
       │
       ▼
Document Loader
       │
       ▼
Chunking
       │
       ▼
EmbeddingService
       │
       ▼
Triton Client
       │
       ▼
Triton
       │
       ▼
Embedding Model
       │
       ▼
Vectors
       │
       ▼
Milvus
```

The application remains responsible for orchestration.

Triton only computes embeddings.

---

# Phase 2.18 — Chat Retrieval Pipeline

For a query:

```text
User:
"What is the refund policy?"
```

the flow becomes:

```text
FastAPI
   │
   ▼
Guardrails
   │
   ▼
RAG
   │
   ▼
EmbeddingService
   │
   ▼
Triton Client
   │
   ▼
Triton
   │
   ▼
Query Embedding
   │
   ▼
Milvus
   │
   ▼
Retrieved Documents
   │
   ▼
Reranker
   │
   ▼
LLM
   │
   ▼
Answer
```

---

# Phase 2.19 — Test Against the Local Implementation

This is extremely important.

Don't immediately delete:

```text
LocalEmbeddingService
```

Keep both:

```text
EmbeddingService
       │
       ├── LocalEmbeddingService
       │
       └── TritonEmbeddingService
```

Then run the same test set through both.

For example:

```text
20 queries
```

Compare:

```text
Local embedding
       vs
Triton embedding
```

Measure:

```text
Embedding shape
Cosine similarity
Top-K retrieval
Retrieved documents
RAG answer
Latency
```

---

# Phase 2.20 — Add a Configuration Switch

This is how I would make your migration safe.

Use:

```env
EMBEDDING_BACKEND=local
```

during development.

Then:

```env
EMBEDDING_BACKEND=triton
```

when you're ready.

Your factory:

```python
def create_embedding_service(settings):

    if settings.embedding_backend == "local":
        return LocalEmbeddingService(
            settings.embedding_model
        )

    if settings.embedding_backend == "triton":
        return TritonEmbeddingService(
            url=settings.triton_url
        )

    raise ValueError(
        f"Unsupported backend: {settings.embedding_backend}"
    )
```

Now you have:

```text
                    EmbeddingService
                           │
                  ┌────────┴────────┐
                  │                 │
                 Local            Triton
                  │                 │
             PyTorch/HF        Triton Client
                                    │
                                    ▼
                                 Triton
```

This is much safer than permanently replacing the local implementation immediately.

---

# Phase 2.21 — What About GPU Assignment?

Don't optimize this yet.

For now:

```protobuf
instance_group [
  {
    kind: KIND_GPU
    count: 1
  }
]
```

can be considered later.

The important point is that Triton allows model-level configuration, so different models can eventually have different serving configurations. This is one of the reasons the architecture is useful for your multi-model scenario. ([NVIDIA Docs][4])

For example, later:

```text
GPU 0
 ├── Embedding
 └── Reranker

GPU 1
 └── LLM

GPU 2
 └── OCR
```

But **don't tune GPU placement during Phase 2**.

First make it correct.

---

# Phase 2.22 — Don't Introduce Dynamic Batching Yet

You may be tempted to immediately add:

```protobuf
dynamic_batching {}
```

Don't.

First establish:

```text
Correctness
   ↓
Equivalent outputs
   ↓
Correct RAG results
   ↓
Stable Triton deployment
```

Then Phase 3 can benchmark:

```text
batch size 1
batch size 8
batch size 16
batch size 32
```

and determine whether batching actually helps your workload.

---

# Phase 2 Deliverables

At the end of Phase 2 your repository should approximately look like:

```text
multi-doc-chat/
│
├── src/
│   │
│   ├── inference/
│   │   └── triton_client.py
│   │
│   ├── models/
│   │   └── embedding/
│   │       ├── base.py
│   │       ├── local.py
│   │       ├── triton.py
│   │       └── tokenizer.py
│   │
│   ├── application/
│   ├── retrieval/
│   ├── guardrails/
│   └── api/
│
├── triton/
│   └── model_repository/
│       └── embedding/
│           ├── config.pbtxt
│           └── 1/
│               └── model.onnx
│
├── scripts/
│   └── export_embedding.py
│
└── tests/
    ├── test_embedding_local.py
    ├── test_embedding_triton.py
    └── test_embedding_equivalence.py
```

---

# Phase 2 Success Criteria

Don't move to Phase 3 until all of these work.

### 1. Triton starts

```text
Triton
  ↓
embedding
  ↓
READY
```

### 2. Standalone Triton client works

```text
Python
   ↓
Triton
   ↓
Embedding
```

### 3. FastAPI works with Triton

```text
FastAPI
   ↓
RAG
   ↓
Triton
   ↓
Milvus
   ↓
LLM
```

### 4. Local and Triton outputs are equivalent

```text
Local Vector
      ≈
Triton Vector
```

### 5. FastAPI contains no model-loading code

You should **not** see:

```python
SentenceTransformer(...)
```

inside the application/RAG layer.

### 6. Switching backends requires configuration only

```env
EMBEDDING_BACKEND=local
```

or:

```env
EMBEDDING_BACKEND=triton
```

### 7. Triton-specific code is isolated

The only layer that knows about:

```python
tritonclient.http
```

should be your inference/model adapter layer.

---

## The key architectural achievement

Before Phase 2:

```text
RAG
 │
 └── SentenceTransformer
```

After Phase 2:

```text
RAG
 │
 └── EmbeddingService
          │
          └── TritonEmbeddingService
                    │
                    └── Triton
```

That is the real objective of Phase 2.

**Don't think of Phase 2 as "put my model inside Triton." Think of it as "replace local inference with a remote inference service without changing my application."**

That distinction will make the later phases—reranking, multiple models, batching, GPU placement, model versioning, monitoring, and eventually LoRA/LLM serving—much easier.

[1]: https://docs.nvidia.com/deeplearning/triton-inference-server/?utm_source=chatgpt.com "NVIDIA Deep Learning Triton Inference Server Documentation"
[2]: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html?utm_source=chatgpt.com "NVIDIA Triton Inference Server — NVIDIA Triton Inference Server"
[3]: https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2620/user-guide/docs/user_guide/model_repository.html?utm_source=chatgpt.com "Model Repository — NVIDIA Triton Inference Server"
[4]: https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2450/user-guide/docs/user_guide/model_configuration.html?utm_source=chatgpt.com "Model Configuration — NVIDIA Triton Inference Server"
[5]: https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2650/user-guide/docs/getting_started/quickstart.html?utm_source=chatgpt.com "Quickstart — NVIDIA Triton Inference Server"
[6]: https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton_inference_server_220/user-guide/docs/run.html?utm_source=chatgpt.com "Running Triton — NVIDIA Triton Inference Server 2.2.0 documentation"
