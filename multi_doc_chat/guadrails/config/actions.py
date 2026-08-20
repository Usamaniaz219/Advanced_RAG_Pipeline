from typing import Optional, List

from nemoguardrails.actions import action
from langchain_core.messages import BaseMessage

from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.src.chat.conversational_rag import ConversationalRAG


class RAGActions:
    """
    Registers all NeMo Guardrails actions that interact with the
    LangChain ConversationalRAG pipeline.
    """

    def __init__(self, rag: ConversationalRAG):
        self.rag = rag

    @action(name="rag_search")
    async def rag_search(
        self,
        query: str,
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> str:
        """
        Execute the LangChain Conversational RAG pipeline.

        Args:
            query: User question.
            chat_history: Previous conversation.

        Returns:
            Assistant answer.
        """

        try:
            log.info(
                "Executing RAG search",
                query=query,
                session_id=self.rag.session_id,
            )

            answer = self.rag.invoke(
                user_input=query,
                chat_history=chat_history or [],
            )

            if not answer:
                return (
                    "I couldn't find enough information in the uploaded "
                    "documents to answer that question."
                )

            return answer

        except DocumentPortalException as e:

            log.error(
                "RAG search failed",
                error=str(e),
                session_id=self.rag.session_id,
            )

            return (
                "An internal error occurred while searching the "
                "knowledge base."
            )

        except Exception as e:

            log.exception(
                "Unexpected RAG error",
                error=str(e),
            )

            return (
                "An unexpected error occurred while processing your request."
            )