import os
from typing import List
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
import json
from app.models import Flashcard, QuizQuestion

class StudyFeaturesService:
    def __init__(self):
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if self.api_key:
            self.llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=self.api_key, temperature=0.5)
        else:
            self.llm = None

    async def generate_flashcards(self, documents: List[Document], limit: int = 5) -> List[Flashcard]:
        if not self.llm or not documents:
            return []

        # Combine text (limit to avoid token issues, though Gemini is generous)
        context_text = "\n".join([d.page_content for d in documents[:30]]) 
        
        prompt = f"""
        You are an educational AI. Identify 5-10 key concepts from the text below and create flashcards.
        Return a JSON array of objects with 'front' (term/concept) and 'back' (definition/answer).
        Strictly return ONLY the JSON array.
        
        Text:
        {context_text[:10000]}
        """

        try:
            response = self.llm.invoke(prompt)
            content = response.content.strip()
            # Clean possible markdown code blocks
            if content.startswith("```json"):
                content = content[7:-3]
            elif content.startswith("```"):
                content = content[3:-3]
            
            data = json.loads(content)
            flashcards = [Flashcard(**item) for item in data]
            return flashcards
        except Exception as e:
            print(f"Error generating flashcards: {e}")
            # Mock fallback for demo if API quota is hit or other error
            return [
                Flashcard(front="Error/Quota Hit", back=f"Could not generate real cards: {str(e)[:50]}..."),
                Flashcard(front="Fallback Concept 1", back="This is a placeholder flashcard."),
                Flashcard(front="Fallback Concept 2", back="This appears when the API is down."),
            ]

    async def generate_quiz(self, documents: List[Document], num_questions: int = 5) -> List[QuizQuestion]:
        if not self.llm or not documents:
            print("LLM not initialized or no docs")
            return []
            
        context_text = "\n".join([d.page_content for d in documents[:30]])
        
        prompt = f"""
        You are an educational AI. Create a {num_questions}-question multiple choice quiz from the text.
        Return a JSON array of objects with fields:
        - 'id' (number)
        - 'question' (string)
        - 'options' (array of 4 strings)
        - 'correct_answer' (index of the correct option, 0-3)

        Strictly return ONLY the JSON array.
        
        Text:
        {context_text[:10000]}
        """
        
        try:
            response = self.llm.invoke(prompt)
            content = response.content.strip()
             # Clean possible markdown code blocks
            if content.startswith("```json"):
                content = content[7:-3]
            elif content.startswith("```"):
                content = content[3:-3]
                
            data = json.loads(content)
            quiz = [QuizQuestion(**item) for item in data]
            return quiz
        except Exception as e:
            print(f"Error generating quiz: {e}")
            return []
