from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

contextualize_question_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "Given a conversation history and the most recent user query, rewrite the query as a standalone question "
        "that makes sense without relying on the previous context. Do not provide an answer—only reformulate the "
        "question if necessary; otherwise, return it unchanged."
    )),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Prompt for answering based on context
context_qa_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an assistant designed to answer questions using the provided context. Rely only on the retrieved "
        "information to form your response. If the answer is not found in the context, respond with 'I don't know.' "
        "Keep your answer concise and no longer than three sentences.\n\n{context}"
    )),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Central dictionary to register prompts.
# "query_rewriter" / "answer_generator" are the names used by ConversationalRAG.
PROMPT_REGISTRY = {
    "contextualize_question": contextualize_question_prompt,
    "context_qa": context_qa_prompt,
    "query_rewriter": contextualize_question_prompt,
    "answer_generator": context_qa_prompt,
}


def get_prompt(name: str) -> ChatPromptTemplate:
    """Return a registered prompt by name, raising KeyError with the valid names if unknown."""
    try:
        return PROMPT_REGISTRY[name]
    except KeyError:
        raise KeyError(f"Unknown prompt '{name}'. Available: {sorted(PROMPT_REGISTRY)}") from None
