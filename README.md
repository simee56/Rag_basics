# RAG Pipeline — Basics

A simple Retrieval-Augmented Generation (RAG) pipeline that lets you ask questions about a PDF document. It loads a PDF, splits it into chunks, embeds those chunks, stores them in a Pinecone vector database, and then answers questions by retrieving relevant chunks and passing them to a Gemini LLM.

## How It Works

The pipeline has two independent stages: **ingestion** (runs once per document) and **query** (runs every time the user asks a question).

### 1. Ingestion — `app.py`

```
PDF file  →  Chunking  →  Embedding  →  Pinecone
(source)    (1000 chars    (Gemini,     (vector
             each)          768-dim)     storage)
```

- **Load** — Read the PDF file into memory using `PyPDFLoader`.
- **Chunk** — Split the document into overlapping text chunks (`chunk_size=1000`, `chunk_overlap=200`) so they fit well within embedding and retrieval limits.
- **Embed** — Convert each chunk into a 768-dimension numerical vector using Google's Gemini embedding model.
- **Store** — Upload the vectors to a Pinecone index for fast similarity search. Uploads happen in batches with delays to respect free-tier rate limits.

### 2. Query — `query.py`

```
User question → Rewrite query → Retrieve chunks → Build context → Generate answer
  (typed in       (uses chat       (Pinecone         (join top-k    (LLM answers
   terminal)        history)        similarity        chunks)        from context
                                     search, top 5)                   only)
```

- **User question** — Typed at the terminal prompt each turn.
- **Rewrite query** — A lightweight LLM turns follow-up questions (e.g. "explain it in detail") into standalone questions using the prior chat history, so retrieval doesn't miss context from earlier turns.
- **Retrieve chunks** — The standalone query is embedded and used to run a similarity search against Pinecone, returning the top-k most relevant chunks.
- **Build context** — Retrieved chunks are joined into a single context string.
- **Generate answer** — The context, chat history, and question are sent to the LLM, which is instructed to answer only from the provided context.

## Tech Stack

| Component | Tool |
|---|---|
| Framework | LangChain |
| PDF Loader | `PyPDFLoader` (langchain_community) |
| Text Splitter | `RecursiveCharacterTextSplitter` (langchain_text_splitters) |
| Embeddings | `GoogleGenerativeAIEmbeddings` — `gemini-embedding-2-preview` (768 dimensions) |
| Vector Database | Pinecone (`langchain_pinecone`) |
| LLM (answers + query rewriting) | `gemini-3.5-flash-lite` (used for both roles) |

## Project Structure

```
local-repo/
├── app.py           # Ingestion pipeline: load PDF → chunk → embed → upload to Pinecone
├── query.py         # Query pipeline: ask questions, retrieve context, get LLM answers
├── .env             # API keys (not committed to version control)
└── README.md
```

## Setup

### 1. Install dependencies

```bash
pip install -U langchain-community langchain-text-splitters langchain-google-genai langchain-pinecone pinecone pypdf python-dotenv
```

### 2. Environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your-google-api-key
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX_NAME=your-index-name
```

### 3. Add your own PDF

This project is a generic RAG template meant to work with any PDF.


## Usage

### Step 1 — Ingest the PDF

```bash
python app.py
```

This loads the PDF, splits it into chunks, embeds them, and uploads them to Pinecone in batches (to stay within free-tier rate limits).

### Step 2 — Ask questions

```bash
python query.py
```

## Key Design Choices

- **Chunking** — `chunk_size=1000`, `chunk_overlap=200`. Overlap helps preserve context across chunk boundaries.
- **Embedding dimension** — Fixed at 768 (via `output_dimensionality=768`) to keep the embedding model and the Pinecone index dimension in sync. If you change the embedding model or dimension, you must also recreate the Pinecone index with a matching dimension.
- **Two-LLM-call setup** — one call to `gemini-3.5-flash-lite` rewrites follow-up questions (e.g. "explain it in detail") into standalone questions using chat history, and a second call to the same model generates the final answer from the retrieved context. Using two separate calls (rather than one) significantly improves retrieval accuracy for multi-turn conversations, since the retrieval step always searches with a self-contained query.
- **Grounded answers** — The system prompt instructs the LLM to answer only from the retrieved context, and to say "I don't know" if the answer isn't present — reducing hallucination.

## Known Limitations

- **Free-tier rate limits** — The Gemini embedding API free tier allows a limited number of requests per minute. Large PDFs are uploaded in batches with delays to avoid hitting this limit.
- **Retrieval quality depends on source content** — If a topic isn't covered in the source PDF, the model will (correctly) respond that it doesn't know, rather than making something up.
- **No persistent chat history** — Conversation history is stored in memory only and resets each time the script restarts.