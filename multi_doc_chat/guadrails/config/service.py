import os
import sys
from typing import Optional, List

from langchain_core.messages import BaseMessage
from nemoguardrails import LLMRails, RailsConfig

from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.logger import GLOBAL_LOGGER as log

from multi_doc_chat.src.chat.conversational_rag import ConversationalRAG

from config.actions import RAGActions


class GuardrailsService:
    """
    Service responsible for:
      - Loading NeMo Guardrails
      - Registering custom actions
      - Executing guarded conversations
    """

    def __init__(
        self,
        rag: ConversationalRAG,
        config_path: str = "guardrails/config",
    ):

        try:
            self.rag = rag

            log.info(
                "Loading Guardrails configuration",
                path=config_path,
            )

            self.config = RailsConfig.from_path(config_path)

            self.rails = LLMRails(self.config)

            self.actions = RAGActions(self.rag)

            self._register_actions()

            log.info("Guardrails initialized successfully")

        except Exception as e:

            log.error(
                "Failed to initialize Guardrails",
                error=str(e),
            )

            raise DocumentPortalException(
                "Failed to initialize Guardrails",
                sys,
            )

    def _register_actions(self):
        """
        Register all custom Python actions.
        """

        self.rails.register_action(
            self.actions.rag_search,
            name="rag_search",
        )

        log.info("Guardrails actions registered")

    async def chat(
        self,
        user_message: str,
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> str:
        """
        Execute a guarded conversation.

        Args:
            user_message:
                User query.

            chat_history:
                Previous LangChain messages.

        Returns:
            Assistant response.
        """

        try:

            response = await self.rails.generate_async(
                messages=[
                    {
                        "role": "user",
                        "content": user_message,
                    }
                ]
            )

            if isinstance(response, dict):
                return response["content"]

            return response

        except Exception as e:

            log.error(
                "Guardrails chat failed",
                error=str(e),
            )

            raise DocumentPortalException(
                "Guardrails execution failed",
                sys,
            )

    def explain(self):
        """
        Return execution trace.
        Useful for debugging.
        """

        return self.rails.explain()