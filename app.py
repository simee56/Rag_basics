import os, time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()

# 1. Load
loader = PyPDFLoader("RAG\local-repo\Dsa.pdf")
document = loader.load()

# 2. Chunk
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(document)

# 3. Embed
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    output_dimensionality=768
)

# 4. Pinecone client init
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
pc_index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

# 5. Langchain will convert this into chunks
vector_store = PineconeVectorStore(index=pc_index, embedding=embeddings)

batch_size = 50
for i in range(0, len(chunks), batch_size):
    batch = chunks[i:1 + batch_size]
    try:
        vector_store.add_documents(batch)
        print(f"Batch {i // batch_size + 1} uploaded ({len(batch)} chunks)")
    except Exception as e:
        print(f"Error on batch {i // batch_size + 1}: {e}")
        time.sleep(20)  
    time.sleep(15)

print(f"Total {len(chunks)} chunks uploaded")
