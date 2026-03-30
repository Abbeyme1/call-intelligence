import gradio as gr
from langchain_ollama import OllamaEmbeddings
from store import VectorStore
from query import ask

store = VectorStore(OllamaEmbeddings(model="nomic-embed-text"))

def handle(user_input):
    return ask(user_input, store)

gr.Interface(
    fn=handle,
    inputs=gr.Textbox(label="Your question"),
    outputs=gr.Textbox(label="Answer")
).launch()
