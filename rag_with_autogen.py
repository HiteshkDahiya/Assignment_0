from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_core.memory import MemoryContent, MemoryMimeType
from autogen_ext.memory.chromadb import (
    ChromaDBVectorMemory,
    PersistentChromaDBVectorMemoryConfig,
    SentenceTransformerEmbeddingFunctionConfig,
)
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.openai._model_info import ModelInfo
from dotenv import load_dotenv
import asyncio
import os

load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

PERSIST_DIR = "./vector_store" 

from pypdf import PdfReader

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

    # Safety check to prevent infinite loops
    if overlap >= chunk_size:
        overlap = chunk_size // 2

    while start < text_len:
        # Define the end of the chunk
        end = start + chunk_size
        
        # If we aren't at the very end of the text, 
        # try to find a space so we don't cut a word in half
        if end < text_len:
            # Look for the last space within the chunk to find a clean break
            last_space = text.rfind(" ", start, end)
            if last_space != -1 and last_space > start:
                end = last_space

        # Extract the chunk
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move the start pointer forward, but subtract the overlap
        # This is where the 'contextual bridge' happens
        start = end - overlap
        
        # If the loop isn't moving forward, force it (safety)
        if start >= end:
            start = end

    return chunks


async def build_vector_store(pdf_path: str):
    text = load_pdf_text(pdf_path)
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
        contexts.append(value.content if hasattr(value, "content") else value)

    return "\n".join(contexts)


groq_api_key = os.getenv('GROQ_API_KEY')

# Create an OpenAI model client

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

from autogen_agentchat.messages import TextMessage

async def answer_question(vector_memory, question: str):
    # 1️⃣ Retrieve context from ChromaDB
    context = await retrieve_context(vector_memory, question)

    # 2️⃣ Debug print 
    # print("\n[DEBUG] Retrieved context:\n", context)

    # # 3️⃣ Guardrail: out-of-scope
    # if not context or not context.strip():
    #     return "❌ This question is out of the document scope."

    # 4️⃣ Build prompt
    prompt = f"""
You are a document-based assistant.

RULES:
- Answer ONLY using the provided context.
- if user is asking question in twisted manner then understand user's intention and answer the question if it follows first rule.
- If the answer is not in the context, say:
  "This question is out of the document scope."

CONTEXT:
{context}

QUESTION:
{question}
"""

    # 5️⃣ Call the agent
    result = await assistant.run(task=prompt)

    # 6️⃣ Return assistant reply
    return result.messages[-1].content






import asyncio

async def main():
    vector_memory = await build_vector_store("100-English-Short-Stories.pdf")

    while True:
        q = input("\nAsk a question (type exit): ")
        if q.lower() == "exit":
            break

        answer = await answer_question(vector_memory, q)
        

        print("\nAnswer:", answer)

    await vector_memory.close()
    await client.close()


asyncio.run(main())
