from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
from app.services.document_processor import DocumentProcessor
from app.services.rag_service import RAGService

router = APIRouter()

# Initialize services (in a real app, these might be injected)
doc_processor = DocumentProcessor()
rag_service = RAGService()

class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]

@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Endpoint to upload a PDF or Text file, process it, chunk it, 
    and store it in the vector database.
    """
    if not rag_service.vector_store:
        raise HTTPException(status_code=500, detail="RAG Service is not initialized. Please ensure Ollama is running.")
        
    try:
        # Process and chunk the file
        chunks = await doc_processor.process_file(file)
        
        if not chunks:
            raise HTTPException(status_code=400, detail="No extractable text found in the document.")
            
        # Add to vector store
        num_chunks = rag_service.add_documents(chunks)
        
        return {
            "message": f"Successfully processed '{file.filename}'",
            "chunks_added": num_chunks
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Endpoint to query the vector database and get an AI response
    based on the document context.
    """
    if not rag_service.vector_store:
        raise HTTPException(status_code=500, detail="RAG Service is not initialized. Please ensure Ollama is running.")
        
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
        
    try:
        result = rag_service.query(request.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")
