import tempfile
import os
from fastapi import UploadFile
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            is_separator_regex=False,
        )

    async def process_file(self, file: UploadFile) -> list[Document]:
        file_extension = os.path.splitext(file.filename)[1].lower()
        
        # Save uploaded file to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name

        try:
            if file_extension == ".pdf":
                loader = PyPDFLoader(temp_file_path)
                documents = loader.load()
            elif file_extension in [".txt", ".md"]:
                loader = TextLoader(temp_file_path)
                documents = loader.load()
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")

            # Add source metadata
            for doc in documents:
                doc.metadata["source_file"] = file.filename

            chunks = self.text_splitter.split_documents(documents)
            return chunks
        finally:
            # Clean up the temporary file
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
