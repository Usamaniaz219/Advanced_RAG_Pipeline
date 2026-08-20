import sys
import os
from operator import itemgetter
from typing import List, Optional, Dict, Any

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS

from multi_doc_chat.utils.model_loader import ModelLoader
from multi_doc_chat.exception.custom_exception import DocumentPortalException
from multi_doc_chat.logger import GLOBAL_LOGGER as log
# from multi_doc_chat.prompts.prompt_library import PROMPT_REGISTRY
from multi_doc_chat.prompts.prompt_library import get_prompt, get_prompt_metadata, PROMPT_MANAGER
from multi_doc_chat.model.models import PromptType, ChatAnswer
from pydantic import ValidationError
from multi_doc_chat.src.document_ingestion.data_ingestion import MilvusManager
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder



class ConversationalRAG:
    """
    LCEL-based Conversational RAG with lazy retriever initialization.

    Usage:
        rag = ConversationalRAG(session_id="abc")
        rag.load_retriever_from_faiss(index_path="faiss_index/abc", k=5, index_name="index")
        answer = rag.invoke("What is ...?", chat_history=[])
    """
    
    def __init__(self, session_id: Optional[str], retriever=None):
        try:
            self.session_id = session_id

            # Load LLM and prompts once
            self.llm = self._load_llm()
            # Load reranker only once
            self.reranker = self._load_reranker()
             # Load prompts from Prompt Manager
            self.contextualize_prompt: ChatPromptTemplate = get_prompt(
                    "query_rewriter"
                )

            self.qa_prompt: ChatPromptTemplate = get_prompt(
                    "answer_generator"
                )

            self.retriever = retriever
            self.chain = None
            if self.retriever is not None:
                self._build_lcel_chain()

            log.info("ConversationalRAG initialized", session_id=self.session_id)
        except Exception as e:
            log.error("Failed to initialize ConversationalRAG", error=str(e))
            raise DocumentPortalException("Initialization error in ConversationalRAG", sys)
        

    def load_retriever_from_milvus(self,uri: str = "http://localhost:19530",collection_name: str = "documents",
        k: int = 5,search_type: str = "mmr",fetch_k: int = 20,lambda_mult: float = 0.5,search_kwargs: Optional[Dict[str, Any]] = None,):
        """
        Connect to an existing Milvus collection and build a retriever.

        Args:
            uri: Milvus server URI.
            collection_name: Name of the Milvus collection.
            k: Number of documents to retrieve.
            search_type: similarity | mmr | similarity_score_threshold
            fetch_k: Number of documents fetched before MMR re-ranking.
            lambda_mult: Diversity parameter for MMR.
            search_kwargs: Optional custom search kwargs.
        """

        try:

            model_loader = ModelLoader()

            milvus_manager = MilvusManager(uri=uri,model_loader=model_loader)

            vectorstore = milvus_manager.load_or_create()

            if search_kwargs is None:

                search_kwargs = {"k": k}

                if search_type == "mmr":
                    search_kwargs["fetch_k"] = fetch_k
                    search_kwargs["lambda_mult"] = lambda_mult

            self.base_retriever = vectorstore.as_retriever(search_type=search_type,search_kwargs=search_kwargs)
            self.retriever = ContextualCompressionRetriever(base_compressor=self.reranker,base_retriever=self.base_retriever)
            self._build_lcel_chain()

            log.info(
                "Milvus retriever loaded successfully",
                collection_name=collection_name,
                search_type=search_type,
                k=k,
                fetch_k=fetch_k if search_type == "mmr" else None,
                lambda_mult=lambda_mult if search_type == "mmr" else None,
                session_id=self.session_id,
            )

            return self.retriever

        except Exception as e:

            log.error(
                "Failed to load retriever from Milvus",
                error=str(e),
            )

            raise DocumentPortalException(
                "Loading error in ConversationalRAG",
                e,
            ) from e
        
    def invoke(self, user_input: str, chat_history: Optional[List[BaseMessage]] = None) -> str:
        """Invoke LCEL the pipeline."""

        try:
            if self.chain is None:
                raise DocumentPortalException(
                    "RAG chain not initialized. Call load_retriever_from_faiss() before invoke().", sys
                )
            
            chat_history = chat_history or []
            payload = {"input": user_input, "chat_history": chat_history}
            answer = self.chain.invoke(payload)

            if not answer:
                log.warning(
                    "No answer generated", user_input=user_input, session_id=self.session_id
                )
                return "no answer generated."
            
            # Validate answer type and length using Pydantic model
            try:
                validated = ChatAnswer(answer=str(answer))
                answer = validated.answer

            except ValidationError as ve:
                log.error("Invalid chat answer", error=str(ve))
                raise DocumentPortalException("Invalid chat answer", sys)
            
            log.info(
                "Chain invoked successfully",
                session_id=self.session_id,
                user_input=user_input,
                answer_preview=str(answer)[:150],
            )

            return answer
        
        except Exception as e:
            log.error("Failed to invoke ConversationalRAG", error=str(e))
            raise DocumentPortalException("Invocation error in ConversationalRAG", sys)
        

    def _load_llm(self):
        try:
            llm = ModelLoader().load_llm()
            if not llm:
                raise ValueError("LLM could not be loaded")
            log.info("LLM loaded successfully", session_id=self.session_id)
            return llm
        except Exception as e:
            log.error("Failed to load LLM", error=str(e))
            raise DocumentPortalException("LLM loading error in ConversationalRAG", sys)
        
    def _load_reranker(self):
        """
        Load the CrossEncoder reranker once and reuse it.

        Returns:
            CrossEncoderReranker
        """
        try:
            cross_encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3")

            reranker = CrossEncoderReranker(model=cross_encoder,top_n=5)

            log.info("CrossEncoder reranker loaded successfully",session_id=self.session_id,)

            return reranker

        except Exception as e:
            log.error("Failed to load reranker",error=str(e),session_id=self.session_id,)

            raise DocumentPortalException("Failed to load reranker",sys,)
        
    @staticmethod
    def _format_docs(docs) -> str:
        return "\n\n".join(getattr(d, "page_content", str(d)) for d in docs)
    

    def _build_lcel_chain(self):
        try:
            if self.retriever is None:
                raise DocumentPortalException("No retriever set before building chain", sys)
            
            # 1) Rewrite user question with chat history context
            question_rewriter = (
                {"input": itemgetter("input"), "chat_history": itemgetter("chat_history")}
                | self.contextualize_prompt
                | self.llm
                | StrOutputParser())
            
            # 2) Retrieve docs for rewritten question
            retrieve_docs = question_rewriter | self.retriever | self._format_docs

            # 3) Answer using retrieved context + original input + chat history
            self.chain = (
                {
                    "context": retrieve_docs,
                    "input": itemgetter("input"),
                    "chat_history": itemgetter("chat_history"),
                }
                | self.qa_prompt
                | self.llm
                | StrOutputParser()
            )

            log.info("LCEL graph built successfully", session_id=self.session_id)

        except Exception as e:
            log.error("Failed to build LCEL chain", error=str(e), session_id=self.session_id)
            raise DocumentPortalException("Failed to build LCEL chain", sys)
            
            

     