import os
import asyncio
from typing import Dict, List
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from pypdf import PdfReader

from autogen_agentchat.agents import AssistantAgent
from autogen_core.memory import MemoryContent, MemoryMimeType
from autogen_ext.memory.chromadb import (
    ChromaDBVectorMemory,
    PersistentChromaDBVectorMemoryConfig,
    SentenceTransformerEmbeddingFunctionConfig,
)
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.openai._model_info import ModelInfo

# -------------------------------------------------
# ENV
# -------------------------------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

PDF_PATH = "100-English-Short-Stories.pdf"
PERSIST_DIR = "./vector_store_fast"

# -------------------------------------------------
# FASTAPI APP
# -------------------------------------------------
app = FastAPI(title="PDF Conversational RAG API")

# -------------------------------------------------
# GLOBAL STATE
# -------------------------------------------------
vector_memory: ChromaDBVectorMemory | None = None
assistant: AssistantAgent | None = None

# Session-based chat memory
CHAT_SESSIONS: Dict[str, List[dict]] = {}

# -------------------------------------------------
# MODELS
# -------------------------------------------------
class ChatRequest(BaseModel):
    session_id: str
    question: str


class ChatResponse(BaseModel):
    answer: str
    chat_history: List[dict]

# -------------------------------------------------
# PDF HELPERS
# -------------------------------------------------
def load_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() for page in reader.pages)


def chunk_text(text: str, chunk_size=500, overlap=100):
    chunks, start = [], 0
    if overlap >= chunk_size:
        overlap = chunk_size // 2

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap

    return chunks

# -------------------------------------------------
# VECTOR STORE
# -------------------------------------------------
async def build_vector_store():
    text = load_pdf_text(PDF_PATH)
    chunks = chunk_text(text)

    vm = ChromaDBVectorMemory(
        config=PersistentChromaDBVectorMemoryConfig(
            collection_name="pdf_docs",
            persistence_path=PERSIST_DIR,
            k=3,
            score_threshold=0.55,
            embedding_function_config=SentenceTransformerEmbeddingFunctionConfig(
                model_name="all-mpnet-base-v2"
            ),
        )
    )

    for chunk in chunks:
        await vm.add(
            MemoryContent(
                content=chunk,
                mime_type=MemoryMimeType.TEXT,
            )
        )

    return vm


async def retrieve_context(question: str):
    response = await vector_memory.query(question)
    if not response.results:
        return ""

    return "\n".join(
        item[0].content if isinstance(item, tuple) else item.content
        for item in response.results
    )

# -------------------------------------------------
# CHAT PROMPT
# -------------------------------------------------
def build_chat_context(history: List[dict], max_turns=5):
    recent = history[-(max_turns * 2):]
    return "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in recent
    )

# -------------------------------------------------
# STARTUP
# -------------------------------------------------
@app.on_event("startup")
async def startup():
    global vector_memory, assistant

    vector_memory = await build_vector_store()

    client = OpenAIChatCompletionClient(
        model="llama-3.1-8b-instant",
        api_key=groq_api_key,
        base_url="https://api.groq.com/openai/v1",
        model_info=ModelInfo(
            model_name="llama-3.1-8b-instant",
            provider="groq",
            family="llama",
            max_context_length=8192,
            function_calling=True,
            json_output=True,
            vision=False,
        ),
    )

    assistant = AssistantAgent(
        name="rag_assistant",
        model_client=client
    )

# -------------------------------------------------
# CHAT ENDPOINT
# -------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id = req.session_id
    question = req.question

    if session_id not in CHAT_SESSIONS:
        CHAT_SESSIONS[session_id] = []

    history = CHAT_SESSIONS[session_id]

    doc_context = await retrieve_context(question)
    chat_context = build_chat_context(history)

    prompt = f"""
You are a document-based conversational assistant.

RULES:
- Use DOCUMENT CONTEXT to answer factual questions.
- Use CHAT HISTORY only for reference resolution.
- If user asks about previous questions, answer from CHAT HISTORY.
- If answer is not in document, say:
  "This question is out of the document scope."

CHAT HISTORY:
{chat_context}

DOCUMENT CONTEXT:
{doc_context}

QUESTION:
{question}
"""

    result = await assistant.run(task=prompt)
    answer = result.messages[-1].content

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})

    return ChatResponse(
        answer=answer,
        chat_history=history
    )
