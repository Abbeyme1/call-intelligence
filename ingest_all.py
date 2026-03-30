import zipfile, json, pandas as pd
from huggingface_hub import hf_hub_download
from langchain_ollama import OllamaEmbeddings
from store import VectorStore
from enricher import Enricher
from ingest import ingest


zip_path = hf_hub_download(
    repo_id="AIxBlock/92k-real-world-call-center-scripts-english",
    repo_type="dataset",
    filename="customer_service_general_inbound.zip",
)

records = []
with zipfile.ZipFile(zip_path) as zf:
    real_files = [
        f for f in zf.namelist()
        if not f.startswith("__MACOSX") and not f.endswith("/")
    ]
    for name in real_files[:300]:
        with zf.open(name) as f:
            raw = f.read().decode("utf-8", errors="replace").strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"raw": raw}
        records.append({"filename": name, **data} if isinstance(data, dict) else {"filename": name, "content": data})

df_calls = pd.DataFrame(records)
print(f"loaded {len(df_calls)} calls")


#  ingest all 300 calls to have real data to query against
store = VectorStore(OllamaEmbeddings(model="nomic-embed-text"))
enricher = Enricher()

for i, row in df_calls.iterrows():
    try:
        record = row.to_dict()
        ingest(record, store, enricher)
        if (i + 1) % 10 == 0:
            print(f"{i+1} calls ingested — {store.count()} chunks in store")
    except Exception as e:
        print(f"error on record {i}: {e}")

print(f"\nDone. Total chunks: {store.count()}")
