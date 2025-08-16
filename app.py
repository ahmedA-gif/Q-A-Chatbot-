# app.py
import streamlit as st
from chatbot_utils import initialize_chatbot, get_response, preprocess_text
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Domain-Specific Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Available domains
DOMAINS = {
    "🏥 Healthcare": "healthcare",
    "🎓 Education": "education",
    "🛒 E-commerce": "ecommerce",
    "💰 Finance": "finance",
    "✈️ Travel": "travel"
}

# Sidebar for domain selection
with st.sidebar:
    st.title("Domain Selection")
    selected_domain = st.radio(
        "Choose a domain:",
        list(DOMAINS.keys()),
        index=0
    )
    
    st.markdown("---")
    st.markdown("### Advanced Options")
    similarity_threshold = st.slider(
        "Response similarity threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.05
    )
    
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Initialize chatbot for selected domain
chatbot_data = initialize_chatbot(DOMAINS[selected_domain])

# Main chat interface
st.title(f"{selected_domain} Chatbot")
st.markdown("Ask me anything about this domain!")

# Display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Type your question here..."):
    # Add user message to chat history
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get bot response
    response = get_response(chatbot_data, prompt)
    
    # Add bot response to chat history
    st.session_state.chat_history.append({"role": "assistant", "content": response})
    
    # Display bot response
    with st.chat_message("assistant"):
        st.markdown(response)

# Knowledge base viewer
with st.expander("View Knowledge Base"):
    st.dataframe(chatbot_data['knowledge_base'][['question', 'answer']])
    
    # Option to add new Q&A pairs
    with st.form("add_knowledge"):
        st.write("Add new question and answer to knowledge base")
        new_question = st.text_input("Question")
        new_answer = st.text_area("Answer")
        
        if st.form_submit_button("Add to Knowledge Base"):
            if new_question and new_answer:
                new_row = pd.DataFrame({
                    'question': [new_question],
                    'answer': [new_answer],
                    'processed_question': [preprocess_text(new_question)]
                })
                chatbot_data['knowledge_base'] = pd.concat(
                    [chatbot_data['knowledge_base'], new_row],
                    ignore_index=True
                )
                chatbot_data['question_vectors'] = chatbot_data['vectorizer'].transform(
                    chatbot_data['knowledge_base']['processed_question']
                )
                chatbot_data['knowledge_base'].to_csv(
                    f"knowledge_bases/{DOMAINS[selected_domain]}.csv",
                    index=False
                )
                st.success("Added to knowledge base!")
                st.rerun()