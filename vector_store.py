import logging
from typing import List, Set
from sqlalchemy import create_engine, text

from config import OPENAI_API_KEY, DB_CONNECTION_STRING, COLLECTION_NAME, DOCUMENTS_PATH

# --- LangChain Imports ---
from langchain_openai import OpenAIEmbeddings
from langchain_postgres.vectorstores import PGVector

# --- Local Module Imports ---
from document_processor import load_documents, chunk_texts

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Cache for embedding model (singleton pattern)
_embedding_cache = None

def get_embeddings():
    """Get the OpenAI embedding model (uses caching)."""
    global _embedding_cache
    
    if _embedding_cache is not None:
        logger.info("Using cached OpenAI embedding model")
        return _embedding_cache

    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not found in environment variables.")

    logger.info("Loading new OpenAI embedding model...")
    _embedding_cache = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
    logger.info("OpenAI embedding model loaded.")
    return _embedding_cache


def get_vector_store() -> PGVector:
    """
    Initialize and return the PGVector store.
    This will automatically create the necessary tables (langchain_pg_collection, etc.)
    if they don't exist, provided the 'vector' extension is enabled in Postgres.
    """
    embeddings = get_embeddings()
    
    # Initialize PGVector
    store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DB_CONNECTION_STRING,
        use_jsonb=True,
    )
    return store


def get_stored_hashes() -> Set[str]:
    """
    Retrieve all 'hash' values from the metadata of documents
    already in the Postgres database.
    
    We use direct SQL for performance, as loading all vector objects 
    into memory just to check metadata is inefficient.
    """
    existing_hashes = set()
    
    try:
        # Create a temporary engine just to fetch metadata
        engine = create_engine(DB_CONNECTION_STRING)
        
        # Query to join embedding table with collection table to get metadata for our specific collection
        # Note: The table names 'langchain_pg_embedding' and 'langchain_pg_collection' are standard for this library.
        query = text("""
            SELECT e.cmetadata ->> 'hash' as doc_hash
            FROM langchain_pg_embedding e
            JOIN langchain_pg_collection c ON e.collection_id = c.uuid
            WHERE c.name = :collection_name
        """)
        
        with engine.connect() as connection:
            result = connection.execute(query, {"collection_name": COLLECTION_NAME})
            for row in result:
                if row[0]: # Ensure hash is not None
                    existing_hashes.add(row[0])
                    
    except Exception as e:
        logger.warning(f"Could not fetch existing hashes (Table might not exist yet): {e}")
    
    logger.info(f"Found {len(existing_hashes)} existing document hashes in Postgres.")
    return existing_hashes


def update_index():
    """
    Main function to update the vector store index.
    
    1. Gets hashes of all documents currently in the database.
    2. Loads all documents from the DOCUMENTS_PATH.
    3. Compares hashes and finds new/changed documents.
    4. Chunks and adds these new documents to the database.
    """
    logger.info("--- Starting Index Update ---")
    
    # 1. Get hashes of docs already in the DB
    existing_hashes = get_stored_hashes()

    # 2. Load all current docs from disk
    all_docs = load_documents(DOCUMENTS_PATH)
    
    # 3. Find new or changed documents by comparing hashes
    new_docs = []
    for doc in all_docs:
        # Check if the doc hash exists in our set of existing hashes
        if doc["metadata"]["hash"] not in existing_hashes:
            new_docs.append(doc)

    if not new_docs:
        logger.info("No new or changed documents to index.")
        logger.info("--- Index Update Finished ---")
        return

    logger.info(f"Found {len(new_docs)} new/updated documents to index.")

    # 4. Chunk and add new documents to the store
    new_chunks = chunk_texts(new_docs) # This returns LangChain Document objects
    
    if new_chunks:
        logger.info(f"Adding {len(new_chunks)} new chunks to Postgres...")
        
        # Initialize store just before adding
        store = get_vector_store()
        
        # Add new documents to PGVector
        store.add_documents(new_chunks)
        
        logger.info(f"Successfully added {len(new_chunks)} chunks.")
    
    logger.info("--- Index Update Finished ---")


def get_retriever(search_k: int = 5):
    """
    Get a retriever from the vector store.
    
    Args:
        search_k (int): The number of documents to retrieve.
    """
    store = get_vector_store()
    return store.as_retriever(search_kwargs={"k": search_k})