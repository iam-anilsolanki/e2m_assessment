import streamlit as st
import os
from dotenv import load_dotenv
from api_client import APIClient

# Load environment variables
load_dotenv()

# Initialize API Client
API_URL = os.getenv("API_URL", "http://localhost:8000")
api_client = APIClient(base_url=API_URL)

# Configure Streamlit page
st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for file upload
with st.sidebar:
    st.title("📄 Document Upload")
    st.markdown("Upload a PDF or Text file to chat with it.")
    
    uploaded_file = st.file_uploader("Choose a file", type=["pdf", "txt", "md"])
    
    if st.button("Process Document"):
        if uploaded_file is not None:
            with st.spinner("Processing and analyzing document..."):
                try:
                    file_content = uploaded_file.read()
                    response = api_client.upload_file(file_content, uploaded_file.name)
                    st.success(f"Success! {response.get('message', 'File processed.')}")
                    st.info(f"Created {response.get('chunks_added', 0)} searchable chunks.")
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
        else:
            st.warning("Please upload a file first.")

# Main chat interface
st.title("🤖 RAG AI Assistant")
st.markdown("Ask questions about your uploaded documents.")

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display citations if they exist
        if "citations" in message and message["citations"]:
            with st.expander("View Sources"):
                for i, citation in enumerate(message["citations"]):
                    st.markdown(f"**Source {i+1}** (from `{citation['metadata'].get('source_file', 'Unknown')}`):")
                    st.text(citation["page_content"])

# Accept user input
if prompt := st.chat_input("What would you like to know?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("Thinking...")
        
        try:
            # Call API
            response = api_client.chat(prompt)
            answer = response.get("answer", "I could not generate an answer.")
            citations = response.get("citations", [])
            
            # Display answer
            message_placeholder.markdown(answer)
            
            # Display citations
            if citations:
                with st.expander("View Sources"):
                    for i, citation in enumerate(citations):
                        st.markdown(f"**Source {i+1}** (from `{citation['metadata'].get('source_file', 'Unknown')}`):")
                        st.text(citation["page_content"])
                        
            # Add assistant response to chat history
            st.session_state.messages.append({
                "role": "assistant", 
                "content": answer,
                "citations": citations
            })
            
        except Exception as e:
            error_msg = f"Error: Could not connect to API or received an error. Make sure the backend is running and API key is set. Details: {str(e)}"
            message_placeholder.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
