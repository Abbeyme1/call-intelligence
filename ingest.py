from langchain_text_splitters import RecursiveCharacterTextSplitter

def ingest(record, store, enricher):
    call_t = record["text"]

    metadata = enricher.enrich(call_t)
    topics = metadata.get("topics", [])

    if isinstance(topics, list):
        metadata["topics"] = ",".join(topics) # enricher.enrich() returns topics as a list like ["billing", "cancellation"]. so to flaten it for db to store it
    else:
        metadata["topics"] = str(topics)

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_text(call_t)

    for i, c in enumerate(chunks):
        id = f"{record['filename']}_chunk_{i}"
        store.upsert(id, c, {**metadata, "chunk_idx": i})
