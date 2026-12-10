import sys
from pathlib import Path
from typing import List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from nemoguardrails import LLMRails, RailsConfig

from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.guardrails.actions import RAGActions
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.src.document_chat.retriever import ConversationalRAG

# Rails definition (config.yaml + rails.co) lives next to this module.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config"


def to_rails_messages(chat_history: List[BaseMessage], user_message: str) -> List[dict]:
    """Convert LangChain history plus the new user turn into NeMo Guardrails message dicts."""
    messages = []
    for m in chat_history:
        if isinstance(m, HumanMessage):
            messages.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            messages.append({"role": "assistant", "content": m.content})
    messages.append({"role": "user", "content": user_message})
    return messages


class GuardrailsService:
    """
    Loads NeMo Guardrails, registers the RAG action and runs guarded turns.

    The rails use the same LLM as the RAG pipeline (passed in directly), so the
    whole app runs on one provider and one API key.
    """

    def __init__(self, rag: ConversationalRAG, config_path: Optional[str] = None):
        try:
            self.rag = rag
            path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
            log.info("Loading Guardrails configuration", path=str(path))

            self.config = RailsConfig.from_path(str(path))
            self.rails = LLMRails(self.config, llm=rag.llm)

            self.actions = RAGActions(self.rag)
            self.rails.register_action(self.actions.rag_search, name="rag_search")

            log.info("Guardrails initialized successfully", session_id=rag.session_id)

        except Exception as e:
            log.error("Failed to initialize Guardrails", error=str(e))
            raise DocumentPortalException("Failed to initialize Guardrails", e) from e

    async def chat(self, user_message: str, chat_history: Optional[List[BaseMessage]] = None) -> str:
        """Run one guarded conversation turn and return the assistant's reply."""
        chat_history = chat_history or []
        try:
            self.actions.chat_history = chat_history
            response = await self.rails.generate_async(
                messages=to_rails_messages(chat_history, user_message)
            )
            if isinstance(response, dict):
                return response.get("content", "")
            return str(response)

        except Exception as e:
            log.error("Guardrails chat failed", error=str(e))
            raise DocumentPortalException("Guardrails execution failed", e) from e

    def explain(self):
        """Execution trace of the last turn (LLM calls, Colang history). Useful for debugging."""
        return self.rails.explain()
