import gradio as gr
from embedder import Embedder
from store import VectorStore
from query import ask

embedder = Embedder()
store = VectorStore()

def handle(user_input):
    return ask(user_input, embedder, store)

gr.Interface(
    fn=handle,
    inputs=gr.Textbox(label="Your question"),
    outputs=gr.Textbox(label="Answer")
).launch()