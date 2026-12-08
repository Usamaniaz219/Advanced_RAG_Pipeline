import os
import sys
import json
from functools import lru_cache

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

from multi_doc_chat.utils.config_loader import load_config
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.exception.custom_exception import DocumentPortalException


class ApiKeyManager:
    """Resolve API keys from an ECS JSON secret (`apikeyliveclass`) or individual env vars."""

    REQUIRED_KEYS = ["GOOGLE_API_KEY"]

    def __init__(self):
        self.api_keys = {}
        raw = os.getenv("apikeyliveclass")

        if raw:
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("API keys secret is not a JSON object")
                self.api_keys = parsed
                log.info("Loaded API keys from ECS secret")
            except Exception as e:
                log.warning("Failed to parse API keys secret as JSON", error=str(e))

        for key in self.REQUIRED_KEYS:
            if not self.api_keys.get(key):
                env_val = os.getenv(key)
                if env_val:
                    self.api_keys[key] = env_val
                    log.info("Loaded API key from environment variable", key=key)

        missing = [k for k in self.REQUIRED_KEYS if not self.api_keys.get(k)]
        if missing:
            log.error("Missing required API keys", missing_keys=missing)
            raise DocumentPortalException("Missing API keys", sys)
        # Log key names only, never key material.
        log.info("API keys loaded", keys=sorted(self.api_keys))

    def get(self, key: str) -> str:
        val = self.api_keys.get(key)
        if not val:
            raise KeyError(f"API key for {key} is missing")
        return val


class ModelLoader:
    """Loads embedding models and LLMs based on config and environment."""

    def __init__(self):
        if os.getenv("ENV", "local").lower() != "production":
            load_dotenv()
            log.info("Running in LOCAL mode: .env loaded")
        else:
            log.info("Running in PRODUCTION mode")

        self.api_key_mgr = ApiKeyManager()
        self.config = load_config()

    def load_embeddings(self):
        """Load the Google Generative AI embedding model named in config."""
        try:
            model_name = self.config["embedding_model"]["model_name"]
            log.info("Loading embedding model", model=model_name)
            return GoogleGenerativeAIEmbeddings(
                model=model_name,
                google_api_key=self.api_key_mgr.get("GOOGLE_API_KEY"),
            )
        except Exception as e:
            log.error("Error loading embedding model", error=str(e))
            raise DocumentPortalException("Failed to load embedding model", sys)

    def load_llm(self):
        """Load the chat model for the provider selected by LLM_PROVIDER (default: google)."""
        llm_block = self.config["llm"]
        provider_key = os.getenv("LLM_PROVIDER", "google")

        if provider_key not in llm_block:
            log.error("LLM provider not found in config", provider=provider_key)
            raise ValueError(f"LLM provider '{provider_key}' not found in config")

        llm_config = llm_block[provider_key]
        provider = llm_config.get("provider")
        model_name = llm_config.get("model_name")
        temperature = llm_config.get("temperature", 0.2)
        max_tokens = llm_config.get("max_output_tokens", 2048)

        log.info("Loading LLM", provider=provider, model=model_name)

        if provider == "google":
            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=self.api_key_mgr.get("GOOGLE_API_KEY"),
                temperature=temperature,
                max_output_tokens=max_tokens,
            )

        log.error("Unsupported LLM provider", provider=provider)
        raise ValueError(f"Unsupported LLM provider: {provider}")


def milvus_uri(config: dict) -> str:
    """Milvus endpoint: MILVUS_URI env var, falling back to config."""
    return os.getenv("MILVUS_URI") or config.get("vector_store", {}).get("uri", "http://localhost:19530")


@lru_cache(maxsize=1)
def load_reranker(model_name: str, top_n: int):
    """Load the cross-encoder reranker once per process (the model is large)."""
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder
    from langchain_classic.retrievers.document_compressors import CrossEncoderReranker

    log.info("Loading cross-encoder reranker", model=model_name)
    return CrossEncoderReranker(model=HuggingFaceCrossEncoder(model_name=model_name), top_n=top_n)


if __name__ == "__main__":
    loader = ModelLoader()

    embeddings = loader.load_embeddings()
    print(f"Embedding Model Loaded: {embeddings}")
    print(f"Embedding Result: {embeddings.embed_query('Hello, how are you?')[:5]}...")

    llm = loader.load_llm()
    print(f"LLM Loaded: {llm}")
    print(f"LLM Result: {llm.invoke('Hello, how are you?').content}")
