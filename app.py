import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from chatbot import create_chatbot, get_response
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="Contract Intel Chatbot", page_icon="📄")
st.title("📄 Contract Intel Chatbot")
st.markdown("Ask questions about your contracts and agreements.")

# Sidebar - File Upload
with st.sidebar:
    st.header("📁 Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    
    if uploaded_file:
        if st.button("Process Document"):
            with st.spinner("Processing..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                
                loader = PyPDFLoader(tmp_path)
                docs = loader.load()
                splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
                chunks = splitter.split_documents(docs)
                embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                vectorstore = FAISS.from_documents(chunks, embeddings)
                vectorstore.save_local("vectorstore")
                os.unlink(tmp_path)
                
                st.session_state.retriever, st.session_state.llm = create_chatbot()
                st.session_state.chat_history = []
                st.session_state.messages = []
                st.success(f"✅ Processed {len(chunks)} chunks!")
                
if "retriever" not in st.session_state:
    with st.spinner("Loading chatbot..."):
        st.session_state.retriever, st.session_state.llm = create_chatbot()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about your contract..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = get_response(
                prompt,
                st.session_state.chat_history,
                st.session_state.retriever,
                st.session_state.llm
            )

        st.markdown(answer)

        if sources:
            with st.expander("📚 Sources"):
                for doc in sources:
                    st.markdown(f"**Page {doc.metadata.get('page', '?')}:** {doc.page_content[:200]}...")

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.chat_history.append(HumanMessage(content=prompt))
    st.session_state.chat_history.append(AIMessage(content=answer))