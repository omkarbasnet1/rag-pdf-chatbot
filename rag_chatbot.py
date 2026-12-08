"""
RAG PDF Question-Answering Chatbot
----------------------------------
Ask questions about a PDF and get answers grounded in its content.

Pipeline: PDF -> text chunks -> MiniLM embeddings -> ChromaDB -> retrieve top
chunks -> Groq-hosted LLM answers using only those chunks (or says "I don't know").

Usage:
    export GROQ_API_KEY="your_key_here"
    python rag_chatbot.py path/to/file.pdf
"""

import os
import sys
import getpass
import warnings

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

warnings.filterwarnings("ignore")

# Groq retires models from time to time. Check https://console.groq.com/docs/models
# and change this (or set the GROQ_MODEL environment variable) if it stops working.
DEFAULT_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant that answers questions about a PDF document.
Use ONLY the context below to answer. If the answer is not in the context,
reply exactly with "I don't know."

Previous conversation:
{chat_history}

Context:
{context}

Question: {question}
Answer:"""
)


def get_groq_api_key() -> str:
    """Read the Groq API key from Colab Secrets, an environment variable, or a prompt.

    The key is never stored in the code, so it is safe to share this file publicly.
    """
    try:  # Google Colab: add the key under the key icon (Secrets) as GROQ_API_KEY
        from google.colab import userdata  # type: ignore

        key = userdata.get("GROQ_API_KEY")
        if key:
            return key
    except Exception:
        pass

    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key

    return getpass.getpass("Enter your Groq API key: ")


class PDFChatbot:
    def __init__(self, vector_db_path: str = "./vector_db/"):
        self.vector_db_path = vector_db_path
        os.makedirs(vector_db_path, exist_ok=True)

        # Turns text into vectors so similar meanings end up close together
        self.embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

        # LLM served by Groq (fast inference API)
        self.llm = ChatGroq(
            model=os.environ.get("GROQ_MODEL", DEFAULT_MODEL),
            api_key=get_groq_api_key(),
            temperature=0,
        )

        self.chain = PROMPT | self.llm | StrOutputParser()
        self.chat_history = []  # list of (question, answer) pairs
        self.retriever = None

    def load_pdf(self, filepath: str):
        """Load a PDF into LangChain documents (one per page)."""
        return PyPDFLoader(filepath).load()

    def process_pdf(self, pages):
        """Split pages into chunks, embed them and store them in ChromaDB."""
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(pages)

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_model,
            persist_directory=self.vector_db_path,
        )
        self.retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        print(f"Processed {len(chunks)} chunks from the PDF.")
        return vector_store

    def answer_query(self, question: str) -> str:
        """Retrieve the most relevant chunks and ask the LLM to answer from them."""
        docs = self.retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)
        history = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in self.chat_history[-3:])

        try:
            answer = self.chain.invoke(
                {"context": context, "question": question, "chat_history": history or "(none)"}
            )
        except Exception as e:
            return f"An error occurred: {e}"

        self.chat_history.append((question, answer))
        return answer

    def run(self, filepath: str = None):
        """Load a PDF, then answer questions in a loop until the user types 'quit'."""
        if not filepath:
            filepath = input("Please enter the full path of the PDF file: ").strip()

        if not os.path.isfile(filepath) or not filepath.lower().endswith(".pdf"):
            print("Invalid file path. Please provide a valid PDF file.")
            return

        pages = self.load_pdf(filepath)
        if not pages:
            print("No content found in the provided PDF.")
            return

        self.process_pdf(pages)
        print(f"\nLoaded PDF: {os.path.basename(filepath)}")

        while True:
            question = input("\nWhat is your question? (or 'quit' to exit): ").strip()
            if question.lower() == "quit":
                print("Exiting the chatbot. Have a nice day!")
                break
            if not question:
                continue
            print("\nChatbot Response:", self.answer_query(question))


if __name__ == "__main__":
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else None
    PDFChatbot().run(pdf_path)
