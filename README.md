# RAG PDF Question-Answering Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about the content of a PDF.
Upload a PDF, ask questions in plain English, and get answers grounded in the document.
If the answer is not in the PDF, the bot says **"I don't know."** instead of making something up.

## How it works

```
PDF ──► split into chunks ──► MiniLM embeddings ──► ChromaDB (vector store)
                                                          │
Question ──► embed ──► retrieve top 4 similar chunks ◄────┘
                              │
                              ▼
            Groq LLM answers using ONLY those chunks
```

1. **Load** the PDF page by page with `PyPDFLoader`.
2. **Chunk** the text into 1,000-character pieces with 200-character overlap (`RecursiveCharacterTextSplitter`).
3. **Embed** each chunk with Hugging Face `sentence-transformers/all-MiniLM-L6-v2`.
4. **Store** the vectors in a local **ChromaDB** database (`./vector_db/`).
5. **Retrieve** the 4 chunks most similar to the user's question.
6. **Generate** an answer with an LLM served by the **Groq API**, using a prompt that restricts it to the retrieved context. Recent questions and answers are passed along so follow-up questions work.

## Tech stack

| Part | Tool |
|---|---|
| Orchestration | LangChain |
| Embeddings | Hugging Face `all-MiniLM-L6-v2` (sentence-transformers) |
| Vector database | ChromaDB |
| LLM | Groq API (default `openai/gpt-oss-120b`, configurable) |
| PDF parsing | pypdf |
| Environment | Python 3.10+, Google Colab or local |

## Project files

| File | What it is |
|---|---|
| `RAG_PDF_Chatbot.ipynb` | Colab notebook: install, add key, upload a PDF, chat |
| `rag_chatbot.py` | Same chatbot as a plain Python script |
| `requirements.txt` | Python packages |

## Run it in Google Colab (easiest)

1. Open `RAG_PDF_Chatbot.ipynb` in Colab (File → Open notebook → GitHub tab → paste this repo's URL).
2. Get a free Groq API key at <https://console.groq.com/keys>.
3. In Colab, click the **key icon (Secrets)** on the left, add `GROQ_API_KEY` with your key, and enable notebook access.
4. Run all cells. Upload a PDF when asked, then type questions. Type `quit` to exit.

## Run it locally

```bash
git clone https://github.com/<your-username>/rag-pdf-chatbot.git
cd rag-pdf-chatbot
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

export GROQ_API_KEY="your_key_here"   # Windows PowerShell: $env:GROQ_API_KEY="your_key_here"
python rag_chatbot.py path/to/document.pdf
```

To use a different Groq model, set `GROQ_MODEL` (for example `export GROQ_MODEL=openai/gpt-oss-20b`).
Groq retires models from time to time; see the current list at <https://console.groq.com/docs/models>.

## Example session

```
Loaded PDF: L1-Introduction (1).pdf

What is your question? (or 'quit' to exit): What is the background  on Artificial Intelligence?

Chatbot Response: The background on Artificial Intelligence covered in the course includes a brief history that starts with the **gestation period (1943‑1955)**, driven by two main motivations:

* **From the brain** – early work such as **McCulloch and Pitts’ model of artificial neurons** and **Minsky’s computer built on neurons**.
* **From the computer** – **Alan Turing’s “Computing Machinery and Intelligence”** paper.

The field’s formal birth occurred in **1956** with the **Dartmouth workshop** (a two‑month meeting of ten attendees that coined the term “Artificial Intelligence”) and the development of **Newell and Simon’s Logic Theorist**.

What is your question? (or 'quit' to exit): Who won the 2022 World Cup?

Chatbot Response: I don't know.

What is your question? (or 'quit' to exit): What is AI?

Chatbot Response: AI is the effort to mimic or achieve human intelligence using computers.  It is often described in terms of different perspectives, such as systems that act humanly, think humanly, act rationally, or think rationally.

What is your question? (or 'quit' to exit): tell me about Thinking humanly: cognitive  modelin

Chatbot Response: Thinking humanly — cognitive modeling is about understanding how humans think.  According to the course material, this is explored by:

* Asking **how humans think** and investigating it through **introspection** (e.g., thinking aloud) and **psychological experiments**.  
* Using **cognitive science** to build **theories of mind** that are expressed as **computer models**.  
* Applying **experimental techniques from psychology** to test and refine those models.

What is your question? (or 'quit' to exit): quit
Exiting the chatbot. Have a nice day!!
```

*(Illustrative example; answers depend on the PDF you upload.)*

## Security note

The API key is read from Colab Secrets or the `GROQ_API_KEY` environment variable and is never stored in the code.
`.env` files and the generated `vector_db/` folder are excluded by `.gitignore`.

## Possible improvements

- Support multiple PDFs at once
- Show page numbers / source citations with each answer
- Add a Streamlit or Gradio web interface

## Author

**Omkar Basnet**
