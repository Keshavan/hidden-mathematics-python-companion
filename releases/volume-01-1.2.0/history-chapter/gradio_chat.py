import gradio as gr
import ollama


def chat_with_ai(message, history):
    # Convert Gradio's chat history into Ollama's format
    messages = [{"role": h["role"], "content": h["content"]}
                for h in history]
    messages.append({"role": "user", "content": message})

    response = ollama.chat(model="llama3.2",
                           messages=messages)
    return response["message"]["content"]


# Launch a web UI with a shareable public link
demo = gr.ChatInterface(
    fn=chat_with_ai,
    title="My Local AI Assistant",
    description="Powered by Ollama & Llama 3.2"
)
demo.launch(share=True)
