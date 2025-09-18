import re
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings,GoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


#gemini loading
Gemini_token="AIzaSyAQ67pr0uC5nwlfuJorkIonbmW0QgIclWU"
llm_model="gemini-1.5-flash"
embedding_model="models/text-embedding-004"
if Gemini_token:
    print("✅ Gemini API key loaded successfully!")


#document loading
Document= r"C:\Users\mahnoor.shakir\Downloads\HBS-PPA signed (Reduced).pdf"
docs = []
#for d in Document:
loader = PyPDFLoader(Document)
docs=loader.load()

print(f"✅ Total {len(docs)} pages loaded from document")

### clean the document 
def clean_text(text: str) -> str:
    # 1. Remove page numbers (lines that are only digits)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    # 2. Remove "Table of Contents" section (case insensitive)
    text = re.sub(r"(?is)table of contents.*?(?=\n[A-Z])", "", text)
    # 3. Remove excessive blank spaces/newlines
    text = re.sub(r"\n\s*\n", "\n", text)   # collapse multiple newlines
    text = re.sub(r"\s{2,}", " ", text)     # collapse multiple spaces

    return text.strip()
print("✅ PDF text cleaned (page numbers, TOC, blank spaces removed)")

#chunking
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(docs)
print(f"✂️ Created {len(chunks)} text chunks for embedding")

#embeddings
embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model, google_api_key=Gemini_token)

#vector db
vectorstore = Chroma.from_documents(chunks, embeddings)
print("✅ Embeddings created and stored in Chroma vector database")
 
#prompt
custom_prompt = PromptTemplate(
    template="""
You are an AI assistant. Use the following document context to answer the question.
If the answer is not in the context, say "The document doesn't spcify that".

Context:
{context}
Question: {question}
Answer:
""",
    input_variables=["context", "question"],
)

#RAG FOR LLM
llm = GoogleGenerativeAI(
    model=llm_model,
    google_api_key=Gemini_token,
    temperature=0.2
)
#EXPANDED QUERY
def _expanded_queries(q: str):
    ql = q.lower()
    extras = []
    if any(w in ql for w in ["tariff", "payment", "price", "billing", "invoice"]):
        extras += ["tariff structure", "billing terms", "payment obligations", "invoice procedure"]
    if any(w in ql for w in ["term", "duration", "expiry", "tenure", "renewal"]):
        extras += ["term of agreement", "expiry date", "initial term", "renewal period"]
    if any(w in ql for w in ["termination", "default", "breach", "remedy"]):
        extras += ["termination events", "events of default", "remedies", "liquidated damages"]
    if any(w in ql for w in ["rights", "obligations", "duties", "responsibility", "liability"]):
        extras += ["obligations of seller", "obligations of purchaser", "rights of parties"]
    if any(w in ql for w in ["law", "jurisdiction", "arbitration", "dispute"]):
        extras += ["governing law", "dispute resolution", "arbitration clause"]
    return list(dict.fromkeys([q] + extras))  # original + expanded
#Retrieval QA
qqa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    chain_type="stuff",
    chain_type_kwargs={"prompt": custom_prompt}
)
print("✅ RAG pipeline ready!")

# ---------------------- USER INPUT LOOP ----------------------
import streamlit as st

# --- User input ---
st.title("📑 RAG Chatbot with Gemini")
query = st.text_input("Ask a question about the document:")

if query:
    if query.lower() == "exit":
        st.warning("👋 Exiting chatbot. Goodbye!")
    else:
        expanded_queries = _expanded_queries(query)
        st.write("🔍 Expanded Queries:", expanded_queries)

        answers = []
        last_result = None
        for q in expanded_queries:
            result = qqa_chain.invoke({"query": q})
            last_result = result
            answers.append(result["result"])

        answers = list(dict.fromkeys(answers))
        best_answer = " ".join(answers)

        st.subheader("📌 Answer")
        st.write(best_answer)

        if last_result and "source_documents" in last_result:
            st.subheader("🔎 Sources")
            for doc in last_result["source_documents"]:
                st.write(f"- Page {doc.metadata.get('page', 'N/A')}")