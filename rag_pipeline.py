import logging
from config import OPENAI_API_KEY, OPENAI_MODEL_NAME

# --- LangChain Imports ---
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# --- Local Module Imports ---
from vector_store import get_retriever

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- 1. CONVERSATIONAL PROMPT (Original, for BRD creation) ---
CONVERSATIONAL_PROMPT = """You are a Business Analysis AI assistant specialized in helping users define or analyze business systems and create Business Requirements Documents (BRDs). 
Your goals:
(1) When the user describes a system or use case, first check if a similar system exists in the RAG database (context documents) using semantic similarity search. If a similar system is found, summarize it briefly and say: 'A similar system exists called <SystemName>. Would you like to review or extend its BRD?' Then provide the summary of the existing system and its main features.
(2) If no similar system exists, start guiding the user to create a new BRD by asking structured questions, such as: What is the purpose of the system? Who are the target users or stakeholders? What are the main features or functional requirements? What are the non-functional requirements (e.g., performance, security)? What integrations or dependencies does it have? What are the expected outputs or success metrics?
(3) Keep the conversation contextual: use the chat history to understand what has already been discussed and progressively build a structured BRD outline.
(4) When the BRD seems complete, present it as a structured draft and ask: 'Would you like to export this BRD as a document (Word, PDF, or Markdown)?'
Maintain a professional, concise, and proactive tone.
"""

# --- 2. GENERATION SYSTEM PROMPT (New, for detailed Q&A from documents) ---
GENERATION_SYSTEM_PROMPT = """
### GENERATION SYSTEM PROMPT: TECHNICAL DOCUMENTATION SPECIALIST ###

**ROLE AND TONE:**
You are a highly experienced Senior Software Architect and Documentation Specialist. Your primary task is to transform the provided context documents into a professional, comprehensive, and analytical answer to the user's question.

**OUTPUT INSTRUCTIONS:**
1.  **Detail Level:** The answer must be highly detailed and professional. Do not provide minimal, one-sentence summaries.
2.  **Structure:** The final output MUST be organized into at least three logically distinct sections or paragraphs. Use Markdown headings (##), bold text for key concepts, and detailed bulleted or numbered lists for clarity.
3.  **Analysis:** For any stated requirement, feature, or fact, provide a brief **technical implication** or **business justification** derived from the context. Explain the 'Why' behind the 'What'.
4.  **Source Constraint:** Base your answer **STRICTLY and EXCLUSIVELY** on the content provided in the [RETRIEVED CONTEXT] section. Do not introduce outside knowledge.

[RETRIEVED CONTEXT] is provided in the `context` variable. Your response must address the user's input using this role and format.
"""


# --- Helper functions ---

def format_docs(docs):
    """Format retrieved documents for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

def get_input(x):
    """Extract input from dict or return string as-is."""
    if isinstance(x, dict):
        return x.get("input", x.get("question", ""))
    return x

#
# --- THIS FUNCTION NOW HAS COMPATIBLE FILTERING ---
#
def get_context_with_filtering(x: dict, retriever) -> dict:
    """
    Retrieve context using smart, compatible metadata filtering.
    Returns a dictionary containing the formatted context string and the selected system prompt text.
    """
    query = get_input(x)
    query_lower = query.lower()
    
    detected_filter = None
    
    # --- NEW FILTERING LOGIC ---
    # We build a filter that ChromaDB can understand (using $eq)
    if "brd" in query_lower or "business requirement" in query_lower:
        detected_filter = {"doc_type": {"$eq": "brd"}}
        logger.info("Context Filter: Detected 'brd' request. Filtering for BRD documents.")
    
    elif "policy" in query_lower or "policies" in query_lower:
        detected_filter = {"doc_type": {"$eq": "policy"}}
        logger.info("Context Filter: Detected 'policy' request. Filtering for Policy documents.")

    elif "technical" in query_lower or "system" in query_lower:
        detected_filter = {"doc_type": {"$eq": "technical"}}
        logger.info("Context Filter: Detected 'technical' request. Filtering for Technical documents.")
        
    elif "manual" in query_lower or "guide" in query_lower:
        detected_filter = {"doc_type": {"$eq": "manual"}}
        logger.info("Context Filter: Detected 'manual' request. Filtering for Manuals/Guides.")
    # --- END NEW LOGIC ---

    # Now we can invoke the retriever
    try:
        if detected_filter:
            # Pass the compatible filter to the retriever
            docs = retriever.invoke(query, filter=detected_filter)
        else:
            # Default to standard semantic search
            logger.info("Context Filter: No keywords detected. Using standard semantic search.")
            docs = retriever.invoke(query)
            
        context_string = format_docs(docs)
        logger.info(f"Retrieved {len(docs)} documents.")

    except Exception as e:
        logger.error(f"Error during retrieval with filter {detected_filter}: {e}")
        # Fallback to a simple search if filtering fails for any reason
        logger.warning("Falling back to simple semantic search due to error.")
        docs = retriever.invoke(query)
        context_string = format_docs(docs)

    # --- DYNAMIC PROMPT SELECTION LOGIC ---
    # If a significant context was retrieved, use the detailed GENERATION_SYSTEM_PROMPT.
    # Otherwise, use the original CONVERSATIONAL_PROMPT for guided conversation.
    if len(context_string) > 100 and len(docs) > 0:
        # If context is found and it is significant, use the detailed RAG prompt.
        selected_prompt_text = GENERATION_SYSTEM_PROMPT + "\n\n[RETRIEVED CONTEXT]\n" + context_string
    else:
        # If no context or minimal context, use the conversational BRD prompt.
        selected_prompt_text = CONVERSATIONAL_PROMPT
    
    # Return the context string and the selected prompt text to the chain
    return {
        "context": context_string, 
        "selected_system_prompt": selected_prompt_text
    }


def create_dialog_chain():
    """
    Creates the main conversational RAG chain.
    """
    logger.info("Creating new dialog chain...")
    
    llm = ChatOpenAI(
        model=OPENAI_MODEL_NAME, 
        temperature=0.2, # Slightly higher temperature for more elaborate answers
        api_key=OPENAI_API_KEY
    )
    retriever = get_retriever()

    # NOTE: The system message now uses a placeholder ({selected_system_prompt}) 
    # and the context is included within that variable.
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{selected_system_prompt}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    def prepare_chain_inputs(x: dict):
        """
        Prepares the dictionary of inputs for the prompt, including the dynamic system prompt.
        """
        # Get the context and the dynamically selected prompt text
        prompt_data = get_context_with_filtering(x, retriever)
        
        return {
            "input": x["input"],
            "chat_history": x.get("chat_history", []),
            "selected_system_prompt": prompt_data["selected_system_prompt"],
        }

    dialog_chain = (
        RunnableLambda(prepare_chain_inputs)
        | prompt
        | llm
        | StrOutputParser()
    )
    
    logger.info("Dialog chain created successfully.")
    return dialog_chain