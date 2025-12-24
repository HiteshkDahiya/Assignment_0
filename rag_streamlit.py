import streamlit as st
import asyncio
import os
from dotenv import load_dotenv
from pypdf import PdfReader

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_core.memory import MemoryContent, MemoryMimeType
from autogen_ext.memory.chromadb import (
    ChromaDBVectorMemory,
    PersistentChromaDBVectorMemoryConfig,
    SentenceTransformerEmbeddingFunctionConfig,
)
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.openai._model_info import ModelInfo

# ----------------------------------
# ENV
# ----------------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

PERSIST_DIR = "./vector_store_st"
PDF_PATH = "100-English-Short-Stories.pdf"

# ----------------------------------
# STREAMLIT CONFIG
# ----------------------------------
st.set_page_config(page_title="PDF RAG Assistant", layout="wide")
st.title("📄 PDF RAG Assistant (AutoGen + ChromaDB)")

# ----------------------------------
# PDF HELPERS
# ----------------------------------
def load_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def chunk_text(text: str, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    text_len = len(text)

    if overlap >= chunk_size:
        overlap = chunk_size // 2

    while start < text_len:
        end = start + chunk_size
        if end < text_len:
            last_space = text.rfind(" ", start, end)
            if last_space != -1 and last_space > start:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap
        if start >= end:
            start = end

    return chunks

# ----------------------------------
# VECTOR STORE (cached)
# ----------------------------------
async def build_vector_store():
    text = load_pdf_text(PDF_PATH)
    chunks = chunk_text(text)

    vector_memory = ChromaDBVectorMemory(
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
        await vector_memory.add(
            MemoryContent(
                content=chunk,
                mime_type=MemoryMimeType.TEXT,
            )
        )

    return vector_memory


async def retrieve_context(vector_memory, question: str):
    response = await vector_memory.query(question)

    if not response.results:
        return None

    contexts = []
    for item in response.results:
        value = item[0] if isinstance(item, tuple) else item
        contexts.append(value.content)

    return "\n".join(contexts)

# ----------------------------------
# MODEL + AGENT (cached)
# ----------------------------------
def get_agent():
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

    return AssistantAgent(
        name="rag_assistant",
        model_client=client
    )

# ----------------------------------
# SESSION STATE INIT
# ----------------------------------
if "vector_memory" not in st.session_state:
    with st.spinner("📚 Indexing PDF..."):
        st.session_state.vector_memory = asyncio.run(build_vector_store())
        st.success("Vector store ready!")

if "agent" not in st.session_state:
    st.session_state.agent = get_agent()

# ----------------------------------
# QUESTION ANSWERING
# ----------------------------------
async def answer_question(question: str):
    vector_memory = st.session_state.vector_memory
    agent = st.session_state.agent

    context = await retrieve_context(vector_memory, question)

    prompt = f"""
You are a document-based assistant.

RULES:
- Answer ONLY using the provided context.
- If the answer is not in the context, say:
  "This question is out of the document scope."

CONTEXT:
{context}

QUESTION:
{question}
"""

    result = await agent.run(task=prompt)
    return result.messages[-1].content

# ----------------------------------
# UI
# ----------------------------------
question = st.text_input("Ask a question from the PDF")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question")
    else:
        with st.spinner("🤖 Thinking..."):
            answer = asyncio.run(answer_question(question))
            st.markdown("### 📌 Answer")
            st.write(answer)
