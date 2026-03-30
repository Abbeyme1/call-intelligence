from langchain_ollama import OllamaEmbeddings

class Embedder:

    def __init__(self):
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")

    def embed_one(self, text):
        return self.embeddings.embed_query(text)

    def embed_batch(self, texts):
        if not texts:
            return []
        return self.embeddings.embed_documents(texts)
