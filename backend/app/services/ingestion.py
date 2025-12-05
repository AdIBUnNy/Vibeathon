import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredPowerPointLoader
from langchain_core.documents import Document

class IngestionService:
    @staticmethod
    async def process_file(file_path: str, file_type: str) -> List[Document]:
        """
        Extracts text from the given file and returns a list of LangChain Documents.
        """
        documents = []
        try:
            if "pdf" in file_type.lower():
                loader = PyPDFLoader(file_path)
                documents = loader.load()
            elif "doc" in file_type.lower(): # matches docx
                loader = Docx2txtLoader(file_path)
                documents = loader.load()
            elif "ppt" in file_type.lower(): # matches pptx
                loader = UnstructuredPowerPointLoader(file_path)
                documents = loader.load()
            else:
                # Fallback for text files or unsupported, though we only target specific types
                pass
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            import traceback
            traceback.print_exc()
            # Return empty or raise
            return []
        
        return documents

    @staticmethod
    def cleanup_file(file_path: str):
        """Removes the temporary file after processing."""
        if os.path.exists(file_path):
            os.remove(file_path)
