import ollama

class Embedder:

    def __init__(self):
        self.model = "nomic-embed-text"

    def embed_one(self, text):
        response = ollama.embeddings(
            model=self.model,
            prompt=text
        )
        return response["embedding"]

    def embed_batch(self, texts):
        if not texts:
            return []
        return [self.embed_one(text) for text in texts]