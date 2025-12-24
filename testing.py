from pypdf import PdfReader
from autogen_core.memory import MemoryContent, MemoryMimeType
from autogen_ext.memory.chromadb import (
    ChromaDBVectorMemory,
    PersistentChromaDBVectorMemoryConfig,
    SentenceTransformerEmbeddingFunctionConfig,
)

PERSIST_DIR = "./testing_vector_store" 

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
            score_threshold=0.45, 
            embedding_function_config=SentenceTransformerEmbeddingFunctionConfig(
                model_name="all-MiniLM-L6-v2"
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


async def main():
    vector_memory = await build_vector_store("100-English-Short-Stories.pdf")
    response = await vector_memory.query('In which country, everyone has a bicycle.')

    print("\nAnswer:", response.results[0].content)

    await vector_memory.close()


import asyncio

asyncio.run(main())