import os
from typing import List
from langchain_core.documents import Document
from langchain.chains.summarize import load_summarize_chain
from langchain_google_genai import ChatGoogleGenerativeAI

class SummarizationService:
    @staticmethod
    async def summarize_documents(documents: List[Document]) -> str:
        """
        Generates a summary for the provided documents.
        """
        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key and documents:
            llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=api_key, temperature=0.3)
            chain = load_summarize_chain(llm, chain_type="stuff") # 'stuff' is usually fine for Gemini's context window
            
            try:
                # Limit tokens just in case, though Gemini has large context.
                # If too large, we would use map_reduce.
                summary = chain.run(documents)
            except Exception as e:
                return f"Error generating summary: {e}"
        else:
            summary = "GOOGLE_API_KEY not set or no content. Mock summary based on content:\n"
            for doc in documents[:3]: 
                summary += f"- {doc.page_content[:200]}...\n"
        
        return summary
