import os
import streamlit as st
from dotenv import load_dotenv

#Langchain imports
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Step 1: Page Configuration
st.set_page_config(page_title="C++ RAG Chatbot")
st.title("🤖 C++ RAG Chatbot"),
st.write("Ask any question related to C++ programming")

# Step 2: load Environment Variables
load_dotenv()

# Step 3: cache document loading
@st.cache_resource
def load_vector_store():
    # Step A: Load documents
    loader = TextLoader("C++_Introduction (1).txt", encoding="utf-8");
    documents = loader.load();

    # Step B: split text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20);
    #chunk_size: the maximum size of each chunk of text, in characters. 
    #chunk_overlap: helps maintain context continuity

    final_docs = text_splitter.split_documents(documents);

    # Step C: embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    # This is the embedding model

    # Step D: Create FAISS vector store
    # Converts each chunk to embedding, then stores them and makes searchable
    db = FAISS.from_documents(final_docs, embeddings)
    #return faiss database
    return db

# Vector databse runs only once because of cache concepts
db = load_vector_store();

#User input
query = st.text_input("Enter your question about C++:")
if(query):
    # converts users questions to embeddings
    #searches faiss database
    #returns top 3 similar chunks
    documents = db.similarity_search(query, k=3)
    st.subheader("📕 Retrieved context:");
  
    for i , doc in enumerate(documents):
        st.markdown(f"**Result : {i+1}**")
        st.write(doc.page_content)