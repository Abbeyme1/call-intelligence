import chromadb

class VectorStore:

    def __init__(self):
        client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = client.get_or_create_collection(name="call_transcriptions", metadata={"hnsw:space": "cosine"})


    def upsert(self, id, embedding, document, metadata):
        self.collection.upsert(ids=[id], embeddings=[embedding], documents=[document], metadatas=[metadata])


    def search(self, query_embedding, n_results=5):
        return self.collection.query(query_embeddings=[query_embedding], n_results=n_results)    