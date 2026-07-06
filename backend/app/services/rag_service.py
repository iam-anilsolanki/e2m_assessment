import os
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from app.core.config import settings

class RAGService:
    def __init__(self):
        self.vector_store = None
        self.llm = None
        self.embeddings = None
        self.retriever = None
        
        # Initialize automatically since Ollama doesn't need an API key
        self.initialize_services()

    def initialize_services(self):
        """Initialize embeddings, vector store, and LLM."""
        # Initialize embeddings using local Ollama model
        self.embeddings = OllamaEmbeddings(
            model="nomic-embed-text"
        )
        
        # Initialize LLM using local Ollama model
        self.llm = ChatOllama(
            model="llama3.2:latest",
            temperature=0.7
        )
        
        # Initialize Vector Store
        os.makedirs(settings.CHROMA_PERSIST_DIRECTORY, exist_ok=True)
        self.vector_store = Chroma(
            persist_directory=settings.CHROMA_PERSIST_DIRECTORY,
            embedding_function=self.embeddings
        )
        
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})

    def add_documents(self, documents: List[Document]) -> int:
        """Add documents to the vector store."""
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Please ensure Ollama is running.")
        
        # Add documents to ChromaDB
        # It automatically persists to disk
        ids = self.vector_store.add_documents(documents=documents)
        return len(ids)

    def query(self, question: str) -> Dict[str, Any]:
        if not self.vector_store or not self.llm:
            raise ValueError("RAG components not initialized. Please ensure Ollama is running.")
            
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful AI assistant. Use the following retrieved context to answer the user's question.\n\nContext:\n{context}"),
            ("human", "{input}")
        ])
        
        # Retrieve context
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})
        retrieved_docs = retriever.invoke(question)
        context_str = "\n\n".join(doc.page_content for doc in retrieved_docs)
        
        # Generate answer
        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context_str, "input": question})
        
        # Format citations
        citations = []
        for doc in retrieved_docs:
            citations.append({
                "page_content": doc.page_content,
                "metadata": doc.metadata
            })
            
        return {
            "answer": answer,
            "citations": citations
        }
