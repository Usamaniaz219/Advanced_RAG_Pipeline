import asyncio
from typing import List, Optional

from langchain_core.messages import BaseMessage
from nemoguardrails.actions import action

from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.src.document_chat.reteriver import ConversationalRAG


class RAGActions:
    """
    NeMo Guardrails actions that call the LangChain ConversationalRAG pipeline.

    One instance belongs to one session. GuardrailsService sets `chat_history`
    before each turn so the RAG query rewriter sees the conversation so far.
    """

    def __init__(self, rag: ConversationalRAG):
        self.rag = rag
        self.chat_history: List[BaseMessage] = []

    @action(name="rag_search")
    async def rag_search(self, query: str) -> str:
        """Answer `query` from the session's documents."""
        try:
            log.info("Executing RAG search", query=query, session_id=self.rag.session_id)

            # ConversationalRAG.invoke is synchronous (LLM + reranker calls);
            # run it in a worker thread so the event loop stays responsive.
            answer = await asyncio.to_thread(
                self.rag.invoke,
                user_input=query,
                chat_history=list(self.chat_history),
            )

            if not answer:
                return "I couldn't find enough information in the uploaded documents to answer that question."
            return answer

        except DocumentPortalException as e:
            log.error("RAG search failed", error=str(e), session_id=self.rag.session_id)
            return "An internal error occurred while searching the knowledge base."

        except Exception as e:
            log.exception("Unexpected RAG error", error=str(e))
            return "An unexpected error occurred while processing your request."
