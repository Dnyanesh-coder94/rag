import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.retrievers import BM25Retriever
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import SystemMessage, HumanMessage
import chromadb
from langchain_chroma import Chroma
import hashlib
from langchain_core.documents import Document

collection_name1 = "gst_docs"
collection_name2 = "ai_docs"
# ---------------------------------
# Streamlit Config
# ---------------------------------
st.set_page_config(page_title="Hybrid RAG Agent", layout="wide")
st.title("📚 RAG APPLICATION")

# ---------------------------------
# Ollama Models
# ---------------------------------
url = "http://192.168.2.36:11434"

embeddings = OllamaEmbeddings(
    model="nomic-embed-text:v1.5",
    base_url=url
)

llm = ChatOllama(
    model="gpt-oss:20b",
    temperature=0,
    base_url=url
)

# ---------------------------------
# Sidebar PDF Upload
# ---------------------------------
st.sidebar.header("📄 Upload PDFs")
gst_pdf = st.sidebar.file_uploader("Upload GST PDF", type=["pdf"])
ai_pdf = st.sidebar.file_uploader("Upload AI PDF", type=["pdf"])

# ---------------------------------
# Load & Split PDF
# ---------------------------------
def load_and_split(file_input):
    if not file_input:
        return []

    # CASE 1: file path (string)
    if isinstance(file_input, str):
        path = file_input

    # CASE 2: uploaded file (FastAPI / Streamlit)
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_input.read())
            path = tmp.name

    loader = PyPDFLoader(path)
    pages = loader.load()

    # delete temp file ONLY if it was uploaded
    if not isinstance(file_input, str):
        os.remove(path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = []
    for page_doc in pages:
        page_chunks = splitter.split_documents([page_doc])
        for c in page_chunks:
            c.metadata["page"] = page_doc.metadata.get("page")
        chunks.extend(page_chunks)

    return chunks



# ---------------------------------
# Create Vector Stores
# ---------------------------------


def make_doc_id(doc: Document, i: int):
    base = f"{doc.metadata.get('source','doc')}_{doc.metadata.get('page')}_{i}"
    return hashlib.md5(base.encode()).hexdigest()


def data_ingest(pdf, collection_name):
    if pdf is None:
        return 0

    chunks = load_and_split(pdf)
    if not chunks:
        return 0

    # add source metadata
    for c in chunks:
        c.metadata["collection"] = collection_name
        c.metadata["source"] = pdf.name

    vector = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory="./chroma_db",
    )

    ids = [make_doc_id(c, i) for i, c in enumerate(chunks)]

    vector.add_documents(
        documents=chunks,
        ids=ids   # ✅ makes it UPSERT, not duplicate insert
    )

    return len(chunks)


@st.cache_resource
def get_vectorstore(collection_name):
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory="./chroma_db",
    )

def get_retriever(collection_name):
    return get_vectorstore(collection_name).as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 10}
    )



# ---------------------------------
# Tools
# ---------------------------------
@tool
def gst_search(query: str) -> str:
    """Search GST documents"""
    docs = get_retriever(collection_name1).invoke(query)
    if not docs:
        return "No GST content found."
    return "\n\n".join(d.page_content[:800] for d in docs)


@tool
def ai_search(query: str) -> str:
    """Search AI documents"""
    docs = get_retriever(collection_name2).invoke(query)
    if not docs:
        return "No AI content found."
    return "\n\n".join(d.page_content[:800] for d in docs)


tools = [gst_search, ai_search]


system_prompt = SystemMessage(
    content="""
You are a legal AI assistant.

Rules:
- You MUST use the provided tools.
- Answer ONLY from retrieved context.
- Cite section / rule numbers.
- If not found, say:
  Not found in the provided documents.
"""
)

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt
)

def ask_agent(query: str):
    result = agent.invoke(
        {"messages": [HumanMessage(content=query)]}
    )
    return result["messages"][-1].content

# ---------------------------------
# UI
# ---------------------------------
st.sidebar.subheader("📥 Index Documents")

if st.sidebar.button("Upsert GST PDF"):
    with st.spinner("Indexing GST PDF..."):
        count = data_ingest(gst_pdf, collection_name=collection_name1)

    st.sidebar.success(f"GST indexed: {count} chunks")

if st.sidebar.button("Upsert AI PDF"):
    with st.spinner("Indexing AI PDF..."):
        count = data_ingest(ai_pdf, collection_name=collection_name2)
    st.sidebar.success(f"AI indexed: {count} chunks")

query = st.text_input("Ask a question")
if st.button("Ask") and query:
    with st.spinner("Thinking..."):
        answer = ask_agent(query)
    st.success(answer)
