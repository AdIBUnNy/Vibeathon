import os
import shutil
import uuid
from typing import List, Dict
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.models import DocumentMetadata, ChatRequest, ChatResponse, SummaryResponse, FlashcardResponse, QuizResponse
from app.services.ingestion import IngestionService
from app.services.rag import RagService
from app.services.summarization import SummarizationService
from app.services.study_features import StudyFeaturesService

app = FastAPI(title="DocChat API", version="1.0.0")

study_features_service = StudyFeaturesService()

# ... existing endpoints ...

@app.post("/flashcards/{doc_id}", response_model=FlashcardResponse)
async def get_flashcards(doc_id: str):
    if doc_id not in documents_db:
         raise HTTPException(status_code=404, detail="Document not found")
         
    meta = documents_db[doc_id]
    file_path = f"backend/uploads/{doc_id}.{meta.file_type}"
    
    if not os.path.exists(file_path):
        # Trying to find it with original name if stored differently?
        # But we stored as uuid.ext.
        # Check ingestion service if we can re-process or if we should store text.
        # Ideally we stored text. Re-processing is okay for prototype.
        raise HTTPException(status_code=404, detail="Source file missing")
        
    docs = await ingestion_service.process_file(file_path, meta.file_type)
    flashcards = await study_features_service.generate_flashcards(docs)
    
    return FlashcardResponse(flashcards=flashcards)

@app.post("/quiz/{doc_id}", response_model=QuizResponse)
async def get_quiz(doc_id: str):
    if doc_id not in documents_db:
         raise HTTPException(status_code=404, detail="Document not found")
         
    meta = documents_db[doc_id]
    file_path = f"backend/uploads/{doc_id}.{meta.file_type}"
    
    docs = await ingestion_service.process_file(file_path, meta.file_type)
    quiz = await study_features_service.generate_quiz(docs)
    
    return QuizResponse(quiz=quiz)

origins = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:3001",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage for metadata (DB would be better for prod)
documents_db: Dict[str, DocumentMetadata] = {}

# Services
rag_service = RagService()
ingestion_service = IngestionService()
summarization_service = SummarizationService()

@app.get("/")
async def root():
    return {"message": "Welcome to DocChat API"}

@app.post("/upload", response_model=DocumentMetadata)
async def upload_file(file: UploadFile = File(...)):
    """
    Uploads a file, extracts text, and indexes it.
    """
    allowed_types = ["pdf", "docx", "pptx", "vnd.openxmlformats-officedocument.wordprocessingml.document", "vnd.openxmlformats-officedocument.presentationml.presentation", "application/pdf"]
    # Simple extension check
    ext = file.filename.split(".")[-1].lower()
    if ext not in ["pdf", "docx", "pptx"]:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    doc_id = str(uuid.uuid4())
    upload_dir = "backend/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    file_path = f"{upload_dir}/{doc_id}.{ext}"
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Process
    print(f"Processing file: {file_path}")
    try:
        docs = await ingestion_service.process_file(file_path, file.content_type or ext)
        print(f"Extracted {len(docs)} documents")
    except Exception as e:
        print(f"Ingestion error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    if not docs:
         print("No documents extracted")
         raise HTTPException(status_code=500, detail="Failed to extract content from file")

    # Index
    rag_service.add_documents(docs)
    
    # Store metadata
    metadata = DocumentMetadata(
        id=doc_id,
        filename=file.filename,
        file_type=ext,
        page_count=len(docs),
        upload_timestamp=datetime.now().isoformat()
    )
    documents_db[doc_id] = metadata
    
    # Cleanup? Maybe keep file for reference, but we have vector store.
    # ingestion_service.cleanup_file(file_path) # Optional: remove if space is concern
    
    return metadata

@app.get("/documents", response_model=List[DocumentMetadata])
async def list_documents():
    return list(documents_db.values())

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    # Retrieve
    docs = rag_service.search(request.question, k=4)
    
    # Generate
    answer = rag_service.generate_answer(request.question, docs)
    
    sources = list(set([d.metadata.get("source", "Unknown") for d in docs]))
    
    return ChatResponse(answer=answer, sources=sources)

@app.get("/summary/{doc_id}", response_model=SummaryResponse)
async def get_summary(doc_id: str):
    if doc_id not in documents_db:
         raise HTTPException(status_code=404, detail="Document not found")
         
    # To summarize a specific doc, we'd ideally fetch it from vector store by ID.
    # But vector store might split it. 
    # For now, let's just cheat and say we summarize based on re-reading the file or if we stored the text.
    # Since we didn't store full text in SQL, only in VectorStore (which is hard to query by ID for *all* chunks efficiently without metadata filtering), 
    # let's assume we re-read the file if it exists.
    
    meta = documents_db[doc_id]
    file_path = f"backend/uploads/{doc_id}.{meta.file_type}"
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Source file missing")
        
    docs = await ingestion_service.process_file(file_path, meta.file_type)
    summary = await summarization_service.summarize_documents(docs)
    
    return SummaryResponse(summary=summary, key_topics=[])
