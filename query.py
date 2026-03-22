import ollama

def get_relevant_chunks(question, embedder, store, n_results = 5):
    query_vector = embedder.embed_one(question)
    results = store.search(query_vector, n_results)
    chunks = results["documents"][0]
    return chunks

def rag(question, relevant_chunks):
    excerpts = ""
    for i, chunk in enumerate(relevant_chunks, start=1):
        excerpts += f"\n--- chunk {i} ---\n{chunk}\n"

    response = ollama.chat(
        model="llama3.2",
        messages = [
            {"role": "system", "content": "You are a call center analyst. Answer based only on the transcript excerpts provided. Do not make anything up."},
            {"role": "user", "content": f"Question: {question}\n\nExcerpts:\n{excerpts}"}
        ])

    return response["message"]["content"]
    
def ask(question, embedder, store, n_results = 5):
    # get relevant chunks matching matching with the question
    relevant_chunks = get_relevant_chunks(question, embedder, store, n_results)

    # feed question, chunks and guide prompt to LLM
    return rag(question, relevant_chunks)