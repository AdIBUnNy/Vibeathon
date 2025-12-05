from pydantic import BaseModel
from typing import List, Optional

class DocumentMetadata(BaseModel):
    id: str
    filename: str
    file_type: str
    page_count: int
    upload_timestamp: str

class ChatRequest(BaseModel):
    question: str
    document_ids: List[str] # Filter by documents if needed, or chat with all

class ChatResponse(BaseModel):
    answer: str
    sources: List[str]

class SummaryResponse(BaseModel):
    summary: str
    key_topics: List[str]

class Flashcard(BaseModel):
    front: str
    back: str

class FlashcardResponse(BaseModel):
    flashcards: List[Flashcard]

class QuizQuestion(BaseModel):
    id: int
    question: str
    options: List[str]
    correct_answer: int # Index of the correct option

class QuizResponse(BaseModel):
    quiz: List[QuizQuestion]
