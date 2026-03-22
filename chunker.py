def chunk_generator(text, chunk_size=120, overlap=20):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        if(chunk):
            chunks.append((chunk, len(chunks)))

    return chunks  