import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    output_dimensionality=768
)

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
pc_index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))
vector_store = PineconeVectorStore(index=pc_index, embedding=embeddings)

# Main LLM (final answer generate karne ke liye)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# Dusra LLM (chhota/fast model) — sirf query rewrite karne ke liye
rewriter_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

def extract_text(response):
    if isinstance(response.content, list):
        return "".join(
            block.get("text", "") for block in response.content if isinstance(block, dict)
        )
    return response.content

def rewrite_query(chat_history, current_query):
    if not chat_history:
        return current_query 

    history_text = "\n".join(
        [f"Q: {turn['question']}\nA: {turn['answer']}" for turn in chat_history]
    )

    rewrite_prompt = [
        SystemMessage(content=(
            "You are a query rewriting assistant. Given the conversation history and a "
            "follow-up question, rewrite the follow-up question into a standalone question "
            "that includes all necessary context. Only output the rewritten question, nothing else."
        )),
        HumanMessage(content=f"Conversation history:\n{history_text}\n\nFollow-up question: {current_query}\n\nStandalone question:")
    ]

    response = rewriter_llm.invoke(rewrite_prompt)
    return extract_text(response).strip()

chat_history = []

while True:
    query = input("\nAsk Question (type 'exit' to quit): ")

    if query.strip().lower() == "exit":
        print("Goodbye! 👋")
        break

    # Step 1: Query ko rewrite karo (standalone banane ke liye)
    standalone_query = rewrite_query(chat_history, query)

    # Step 2: Retrieval — rewritten query use karo
    results = vector_store.similarity_search(standalone_query, k=5)
    context = "\n\n".join([doc.page_content for doc in results])

    # Step 3: Final answer generate karo
    messages = [SystemMessage(content="You are a helpful assistant. Answer only based on the provided context. If the answer isn't in the context, say you don't know.")]

    for turn in chat_history:
        messages.append(HumanMessage(content=turn["question"]))
        messages.append(AIMessage(content=turn["answer"]))

    messages.append(HumanMessage(content=f"Context:\n{context}\n\nQuestion: {standalone_query}"))

    response = llm.invoke(messages)
    answer = extract_text(response)

    print("\n--- Answer ---")
    print(answer)

    chat_history.append({"question": query, "answer": answer})