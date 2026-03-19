import os
import streamlit as st
from dotenv import load_dotenv
import langchain_community.document_loaders
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="C++ RAG Chatbot")
st.title("🤖 C++ RAG Chatbot")
st.write("Ask any question related to C++ programming")

load_dotenv()

@st.cache_resource
def load_vector_store():
    loader = langchain_community.document_loaders.TextLoader("C++_Introduction (1).txt", encoding="utf-8")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    final_docs = text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(final_docs, embeddings)
    return db

db = load_vector_store()

query = st.text_input("Enter your question about C++:")
if query:
    documents = db.similarity_search(query, k=3)
    st.subheader("📕 Retrieved Context:")
    for i, doc in enumerate(documents):
        st.markdown(f"**Result : {i+1}**")
        st.write(doc.page_content)