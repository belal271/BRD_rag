import os
import hashlib
import PyPDF2
from docx import Document
from datetime import datetime
import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def file_hash(path: str) -> str:
    """Generate a stable MD5 hash of a file for change detection."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def clean_text(text: str) -> str:
    """Remove NUL characters and other problematic characters from text."""
    text = text.replace('\x00', '')
    text = ''.join(char for char in text if char == '\n' or char == '\t' or ord(char) >= 32)
    return text.strip()


def get_document_type(filename: str) -> str:
    """Determine document type from filename."""
    filename_lower = filename.lower()
    if "brd" in filename_lower or "business requirement" in filename_lower:
        return "brd"
    if "policy" in filename_lower or "policies" in filename_lower:
        return "policy"
    if "tech" in filename_lower or "system" in filename_lower or "arch" in filename_lower:
        return "technical"
    if "manual" in filename_lower or "guide" in filename_lower:
        return "manual"
    return "other"


def load_documents(folder_path: str):
    """
    Read all supported files from a folder and return them as a list of 
    dictionaries with text and metadata.
    """
    docs = []
    if not os.path.isdir(folder_path):
        logger.warning(f"Folder not found: {folder_path}")
        return []
        
    for file in os.listdir(folder_path):
        path = os.path.join(folder_path, file)
        if not os.path.isfile(path):
            continue
        if not file.lower().endswith((".pdf", ".txt", ".docx")):
            logger.info(f"Skipping unsupported file: {file}")
            continue

        try:
            text = ""
            if file.endswith(".pdf"):
                with open(path, "rb") as f:
                    reader = PyPDF2.PdfReader(f)
                    text = "".join([page.extract_text() or "" for page in reader.pages])
            elif file.endswith(".txt"):
                with open(path, "r", encoding="utf-8", errors='ignore') as f:
                    text = f.read()
            elif file.endswith(".docx"):
                doc = Document(path)
                text = "\n".join([p.text for p in doc.paragraphs])
            
            text = clean_text(text)
            
            if not text:
                logger.warning(f"Skipping empty or unreadable document: {file}")
                continue

            # --- NEW METADATA LOGIC ---
            doc_type = get_document_type(file)
            # --- END NEW LOGIC ---

            docs.append({
                "text": text,
                "metadata": {
                    "filename": file,
                    "path": path,
                    "hash": file_hash(path),
                    "timestamp": datetime.fromtimestamp(os.path.getmtime(path)).isoformat(),
                    "doc_type": doc_type  # <-- WE ADD THE NEW TAG HERE
                }
            })
        except Exception as e:
            logger.error(f"Error processing {file}: {str(e)}")
            continue
    
    logger.info(f"Loaded {len(docs)} documents from {folder_path}")
    return docs


def chunk_texts(docs: list, chunk_size: int = 1000, chunk_overlap: int = 200) -> list:
    """
    Split a list of document dictionaries into overlapping LangChain Document objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    
    langchain_docs = []
    for d in docs:
        chunks = splitter.create_documents(
            [d["text"]], 
            metadatas=[d["metadata"]] # The metadata (with "doc_type") is passed here
        )
        langchain_docs.extend(chunks)
    
    logger.info(f"Split {len(docs)} documents into {len(langchain_docs)} chunks.")
    return langchain_docs