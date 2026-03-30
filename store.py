from langchain_chroma import Chroma
from langchain_core.documents import Document

class VectorStore:

    def __init__(self, embeddings):
        self.db = Chroma(
            collection_name="call_transcriptions",
            embedding_function=embeddings,
            persist_directory="./chroma_db",
            collection_metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, id, document, metadata):
        doc = Document(page_content=document, metadata=metadata)
        self.db.add_documents([doc], ids=[id])

    def search(self, query, n_results=5):
        return self.db.similarity_search(query, k=n_results)

    def count(self):
        return self.db._collection.count()
