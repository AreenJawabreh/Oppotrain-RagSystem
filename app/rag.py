import os
from typing import List

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import ChatOpenAI

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
PINECONE_API_KEY   = os.getenv("PINECONE_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
EMBEDDING_MODEL    = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
PINECONE_INDEX     = os.getenv("PINECONE_INDEX", "cv-rag")
OPENROUTER_MODEL   = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct:free")
RETRIEVER_TOP_K    = int(os.getenv("RETRIEVER_TOP_K", 5))


# ── Globals ───────────────────────────────────────────────────────────────────
_retriever = None
_rag_chain = None


# ── Retriever ────────────────────────────────────────────────────────────────
class PineconeRetriever(BaseRetriever):
    """LangChain-compatible retriever backed by Pinecone."""

    index: object
    embed_model: object
    top_k: int = 5

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str) -> List[Document]:
        vector = self.embed_model.encode(
            [query], normalize_embeddings=True
        ).tolist()[0]

        response = self.index.query(
            vector=vector,
            top_k=self.top_k,
            include_metadata=True
        )

        docs = []
        for match in response["matches"]:
            docs.append(
                Document(
                    page_content=match["metadata"].get("text", ""),
                    metadata={
                        "doc_name": match["metadata"].get("doc_name", "unknown"),
                        "score": round(match["score"], 4),
                    },
                )
            )

        return docs


# ── Format context ────────────────────────────────────────────────────────────
def format_docs(docs: List[Document]) -> str:
    parts = []
    for doc in docs:
        header = (
            f"[Source: {doc.metadata.get('doc_name','unknown')} "
            f"| Score: {doc.metadata.get('score','?')}]"
        )
        parts.append(f"{header}\n{doc.page_content}")
    return "\n---\n".join(parts)


# ── Init RAG ─────────────────────────────────────────────────────────────────
def init_rag():
    global _retriever, _rag_chain

    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX)

    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    _retriever = PineconeRetriever(
        index=index,
        embed_model=embed_model,
        top_k=RETRIEVER_TOP_K,
    )

    SYSTEM_TEMPLATE = """\
You are an expert technical recruiter assistant.

RULES:
- Use ONLY the provided CV context.
- If missing info, say so clearly.
- Always cite CV filename when possible.

---- CV CONTEXT ----
{context}
--------------------
"""

    HUMAN_TEMPLATE = "{question}"

    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_TEMPLATE),
        HumanMessagePromptTemplate.from_template(HUMAN_TEMPLATE),
    ])

    llm = ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        model_name=OPENROUTER_MODEL,
        temperature=0.2,
        default_headers={
            "HTTP-Referer": "https://github.com/AreenJawabreh/oppotrain_rag_task",
            "X-Title": "CV-RAG-FastAPI",
        },
    )

    _rag_chain = (
        {
            "context": _retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print("RAG chain initialized successfully.")


# ── Query ─────────────────────────────────────────────────────────────────────
def run_query(question: str, show_context: bool = False) -> dict:
    answer = _rag_chain.invoke(question)

    result = {
        "question": question,
        "answer": answer
    }

    if show_context:
        docs = _retriever.invoke(question)   # ✅ FIXED (modern LangChain)
        result["context"] = format_docs(docs)

    return result


# ── Streaming ────────────────────────────────────────────────────────────────
def run_query_stream(question: str):
    for chunk in _rag_chain.stream(question):
        yield chunk