from chunker import chunk_generator

def ingest(record, embedder, store, enricher):
    call_t = record["text"]

    metadata = enricher.enrich(call_t)
    topics = metadata.get("topics", [])

    if isinstance(topics, list):
        metadata["topics"] = ",".join(topics) # enricher.enrich() returns topics as a list like ["billing", "cancellation"]. so to flaten it for db to store it
    else:
        metadata["topics"] = str(topics)

    chunks = chunk_generator(call_t)

    for c,i in chunks:
        id = f"{record['filename']}_chunk_{i}"
        metadata["chunk_idx"] = i
        store.upsert(id, embedder.embed_one(c), c, metadata)