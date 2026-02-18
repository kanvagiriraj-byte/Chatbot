import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="C++ RAG Chatbot")
st.title("C++ RAG Chatbot")
st.write("Ask any question related to C++ Introduction")

@st.cache_resource
def load_vectorstore():
  
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    final_documents = text_splitter.split_documents(documents)

    
    embedding = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    
    db = FAISS.from_documents(final_documents, embedding)

    return db


# Load DB
db = load_vectorstore()

# User Input
query = st.text_input("Enter your question")

if query:
    docs = db.similarity_search(query)

    st.subheader("Answer:")
    for doc in docs:
        st.write(doc.page_content)
