import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

# Import your custom modules
from rag_pipeline import create_dialog_chain
from vector_store import update_index

# --- Page Configuration ---
# Set this as the very first Streamlit command
st.set_page_config(
    page_title="Business Analyst AI",
    page_icon="🤖",
    layout="wide"
)

# --- Sidebar ---
with st.sidebar:
    st.header("Document Management")
    st.write("Update the AI's knowledge base with the documents from your folder.")
    
    if st.button("Update Document Index"):
        with st.spinner("Scanning documents and updating index... This may take a moment."):
            try:
                # Call the function from vector_store.py
                update_index()
                st.success("Index updated successfully!")
            except Exception as e:
                st.error(f"An error occurred during indexing: {e}")

    st.divider()
    st.caption("Powered by LangChain and OpenAI.")


# --- Main Application Title ---
st.title("🤖 Business Analyst AI Assistant")
st.caption("I'm here to help you analyze existing systems or create new Business Requirements Documents (BRDs).")

# --- RAG Chain Initialization ---
# Cache the chain in the session state to avoid re-creating it on every re-run
if "dialog_chain" not in st.session_state:
    st.write("Initializing RAG chain... (This happens once)")
    st.session_state.dialog_chain = create_dialog_chain()
    
# --- Chat History Initialization ---
# This is where we store the conversation
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Add the initial greeting
    st.session_state.messages.append(
        {"role": "assistant", "content": "Hello! How can I assist with your business requirements today?"}
    )

# --- Display Existing Chat Messages ---
# Iterate over the messages stored in session state
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Handle User Input ---
if prompt := st.chat_input("Ask about an existing system or describe a new one..."):
    
    # 1. Add and display the user's message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate and display the AI's response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            
            # 3. Format the chat history for the RAG chain
            # The chain expects a list of HumanMessage/AIMessage objects
            chat_history_for_chain = []
            for msg in st.session_state.messages[:-1]: # Get all messages *except* the new one
                if msg["role"] == "user":
                    chat_history_for_chain.append(HumanMessage(content=msg["content"]))
                else:
                    chat_history_for_chain.append(AIMessage(content=msg["content"]))

            # 4. Call the RAG chain
            # The chain input is a dictionary
            response = st.session_state.dialog_chain.invoke({
                "input": prompt,
                "chat_history": chat_history_for_chain
            })
            
            # 5. Display and save the AI's response
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})