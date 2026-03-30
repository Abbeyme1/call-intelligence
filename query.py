from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def get_relevant_chunks(question, store, n_results=5):
    results = store.search(question, n_results)
    return results

def rag(question, relevant_chunks):
    excerpts = ""
    for i, chunk in enumerate(relevant_chunks, start=1):
        excerpts += f"\n--- chunk {i} ---\n{chunk.page_content}\n"

    llm = ChatOllama(model="llama3.2")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a call center analyst. Answer based only on the transcript excerpts provided. Do not make anything up."),
        ("human", "Question: {question}\n\nExcerpts:\n{excerpts}")
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"question": question, "excerpts": excerpts})

def ask(question, store, n_results=5):
    # get relevant chunks matching matching with the question
    relevant_chunks = get_relevant_chunks(question, store, n_results)
    # feed question, chunks and guide prompt to LLM
    return rag(question, relevant_chunks)