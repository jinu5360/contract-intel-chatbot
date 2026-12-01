import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

def create_chatbot():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local("vectorstore", embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)
    return retriever, llm

def get_response(question, chat_history, retriever, llm):
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert document analyst and legal assistant. 
Your job is to carefully read and analyze the provided document context and answer questions accurately.

Document Context:
{context}

Guidelines:
- Answer ONLY based on the provided context
- If information is not in the document, clearly say "This information is not found in the document"
- Be concise but complete
- Quote relevant parts when helpful
- For contracts: highlight important clauses, dates, parties, and obligations
- Always mention which part of the document your answer comes from"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    
    messages = prompt.format_messages(
        context=context,
        chat_history=chat_history,
        question=question
    )
    
    response = llm.invoke(messages)
    return response.content, docs