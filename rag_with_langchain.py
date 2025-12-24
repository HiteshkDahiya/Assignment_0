from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_core.output_parsers import StrOutputParser
import time

loader = PyPDFLoader('100-English-Short-Stories.pdf')
data = loader.load()


text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 30)
splits = text_splitter.split_documents(data)


# embeddings = GoogleGenerativeAIEmbeddings(
#     model="models/embedding-001",
#     google_api_key="AIzaSyC_RpqNq_7L78N391aQmJqJHFHsxf_9mQ4"
# )



embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vectordb = Chroma.from_documents(documents=splits, embedding=embeddings, persist_directory='./chroma_db')



retriever = vectordb.as_retriever()


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash",
    api_key="AIzaSyC_RpqNq_7L78N391aQmJqJHFHsxf_9mQ4",)

# str_output = StrOutputParser()
# chain = llm|str_output
# response = chain.invoke('give me brief introduction about prime minister of india?')
# print(response)

def build_prompt(context: str, question: str) -> str:
    return f"""
You are a question-answering smart assistant.
you study the context and give best answer.

RULES:
- Answer ONLY using the information provided in the CONTEXT.
- If the answer is NOT present in the context, reply exactly:
  "Answer not found in the provided document."
- Do NOT use outside knowledge.
- Do NOT guess or infer.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
def ask_pdf_question(question: str):
    docs = retriever.invoke(question)

    
    if not docs:
        docs = vectordb.similarity_search(question, k=2)

        if not docs:
            return "Answer not found in the provided document."

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = build_prompt(context, question)
    response = llm.invoke(prompt)

    return response.content


# print(ask_pdf_question('I am a student from France but where i live?'))


# response = retriever.invoke('I am a student from France but where i live?')[0].page_content
# print(f'\n\n\n\n{response}')

def chat_with_pdf():
    print("📄 PDF Q&A Chat")
    print("Type your question. Type 'exit' to quit.\n")

    while True:
        user_question = input("You: ").strip()

        # 🔚 Exit condition
        if user_question.lower() == "exit":
            print("👋 Exiting PDF chat.")
            break

        # Empty input guard
        if not user_question:
            print("🤖 Please ask a question.")
            continue

        # RAG answer
        answer = ask_pdf_question(user_question)
        print(f"🤖 {answer}\n")

chat_with_pdf()