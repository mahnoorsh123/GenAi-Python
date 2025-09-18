import os
import re
import hashlib
from pathlib import Path
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI


# ------------------ Load environment & Token ------------------
load_dotenv("token.env")
hf_token = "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"   # direct token
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
Embed_model = "sentence-transformers/all-MiniLM-L6-v2"

# ------------------ PDF Path ------------------
PDF_PATH = r"C:\Users\mahnoor.shakir\Downloads\Reconfigurable-Intelligent-Surface-Aided_Vehicular_Edge_Computing_Joint_Phase-Shift_Optimization_and_Multiuser_Power_Allocation.pdf"

# ------------------ Helpers ------------------
def sha1_of_file(path: str, buf_size: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def sanitize(s: str) -> str:
    return "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in s)

def clean_text(txt: str) -> str:
    """Remove headers/footers & boilerplate + normalize whitespace."""
    lines = txt.splitlines()
    drop_patterns = [
        r"^Page\s*\d+", r"^Power Purchase Agreement", r"^Confidential",
        r"^Draft", r"^Executed Version", r"^Table of Contents",
        r"^\s*PPA\s*$", r"^Downloaded on .*", r"^©\s*\d{4}"
    ]
    drop_re = re.compile("|".join(drop_patterns), re.IGNORECASE)
    kept = [ln for ln in lines if ln.strip() and not drop_re.search(ln)]
    text = re.sub(r"\s+\n", "\n", "\n".join(kept))
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

# ------------------ Chunking ------------------
def get_chunks_from_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # Clean page text
    for d in docs:
        d.page_content = clean_text(d.page_content)

    splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=1000,
        chunk_overlap=50,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    print(f"✅ Loaded {len(chunks)} text chunks from {pdf_path}\n")

    for i, chunk in enumerate(chunks[:5]):
        print(f"\n--- Chunk {i+1} ---")
        print(chunk.page_content[:300], "...")
        print("Metadata:", chunk.metadata)

    return chunks

# ------------------ Persist Path ------------------
file_hash = sha1_of_file(PDF_PATH)
embed_tag = sanitize(Embed_model.replace("/", "_"))
PERSIST_DIR = f"./chroma_store/{embed_tag}/{file_hash[:12]}"
COLLECTION_NAME = f"collection_{file_hash[:6]}"

# ------------------ GET CHUNKS, EMBEDDINGS & STORE IN CHROMA DB ALONG ITS DIRECTORY ------------------
chunks = get_chunks_from_pdf(PDF_PATH)

embeddings = HuggingFaceEmbeddings(
    model_name=Embed_model,
    model_kwargs={"use_auth_token": hf_token}
)

Path(PERSIST_DIR).mkdir(parents=True, exist_ok=True)

vectordb = Chroma(
    documents=chunks,
    embedding=embeddings,
    collection_name=COLLECTION_NAME,
    persist_directory=PERSIST_DIR,
)
vectordb.persist()
print(f"✅ Stored embeddings in {PERSIST_DIR}")

# -------------------- 4) RAG Query Function --------------------
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GEMINI_API_KEY)

def rag_query(user_query: str, top_k: int = 3):
    # expand query slightly for better recall
    expanded_query = f"Answer the question based on legal fees context: {user_query}"
    
    # similarity search
    results = vectordb.similarity_search(expanded_query, k=top_k)
    context = "\n\n".join([doc.page_content for doc in results])

    # build prompt for LLM
    prompt = f"""You are a helpful assistant.
Use the following context to answer the question.

Context:
{context}

Question: {user_query}
Answer:"""

    response = llm.invoke(prompt)
    return response.content

# -------------------- 5) Interactive Loop --------------------
if __name__ == "__main__":
    while True:
        query = input("\nEnter your question (or 'exit'): ")
        if query.lower() in ["exit", "quit"]:
            break
        answer = rag_query(query)
        print("\n🔹 Answer:", answer)
