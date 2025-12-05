import os
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage

# Global vector store instance
vector_store = None

class RagService:
    def __init__(self):
        self._initialize_vector_store()

    def _initialize_vector_store(self):
        global vector_store
        
        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key:
            # Gemini Embeddings
            embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)
            print("Using Google Gemini Embeddings")
        else:
            print("GOOGLE_API_KEY not found. Using local HuggingFace embeddings.")
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            
        # Initialize Chroma (persistent)
        persist_dir = "./backend/db"
        vector_store = Chroma(
            collection_name="doc_chat",
            embedding_function=embeddings,
            persist_directory=persist_dir
        )

    def add_documents(self, documents: List[Document]):
        """Adds documents to the vector store."""
        if not documents:
            return
        try:
            # Simple persistence: just add to the collection
            # ids = [str(uuid.uuid4()) for _ in documents] # Chroma handles IDs if not provided?
            # actually we might want stable IDs or let chroma do it.
            vector_store.add_documents(documents)
            vector_store.persist()
        except Exception as e:
            print(f"Error adding documents to vector store (likely Quota Exceeded): {e}")
            # Do not raise, just log. This allows the file to be "uploaded" even if RAG fails.
            pass

    def search(self, query: str, k: int = 4) -> List[Document]:
        """Similarity search."""
        if not vector_store:
             return []
        try:
            return vector_store.similarity_search(query, k=k)
        except Exception as e:
            print(f"Error searching vector store (likely Quota Exceeded): {e}")
            return []

    def get_retriever(self):
        if not vector_store:
            return None
        return vector_store.as_retriever()

    def generate_answer(self, query: str, context_docs: List[Document]) -> str:
        """
        Generates an answer based on the query and context documents.
        """
        api_key = os.getenv("GOOGLE_API_KEY")
        context_text = "\n\n".join([d.page_content for d in context_docs])
        
        if api_key:
            # Using specific version if generic alias fails
            llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=api_key, temperature=0.3)
            
            messages = [
                SystemMessage(content=f"You are a helpful assistant. Answer the question using ONLY the following context:\n\n{context_text}"),
                HumanMessage(content=query)
            ]
            try:
                response = llm.invoke(messages)
                return response.content
            except Exception as e:
                print(f"Error generating answer: {e}")
                return f"I'm sorry, I encountered an error with the AI service ({str(e)}). Here is the relevant context I found:\n\n{context_text[:500]}..."
        else:
            return "GOOGLE_API_KEY not found. I found these relevant snippets:\n" + context_text[:1000] + "..."
