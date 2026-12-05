import streamlit as st
import ollama

st.title("Local AI Workspace")
uploaded_file = st.sidebar.file_uploader(
    "Upload a text file", type=["txt", "md"])
prompt = st.chat_input("Ask a question...")

if prompt:
    context = uploaded_file.read().decode("utf-8") \
        if uploaded_file else ""
    full_prompt = (f"Context:\n{context}\n\n"
                   f"Question: {prompt}") \
        if context else prompt

    st.chat_message("user").write(prompt)
    reply = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": full_prompt}])
    st.chat_message("assistant").write(reply["message"]["content"])
