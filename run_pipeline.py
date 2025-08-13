# run_pipeline.py
import os
from scripts.pinecone_utils import process_file_and_upsert

def run():
    folder = "docs"
    for fname in os.listdir(folder):
        if not fname.endswith(".pdf"):
            continue
        path = os.path.join(folder, fname)
        with open(path, "rb") as f:
            buffer = f.read()
        from io import BytesIO
        print(f"\nProcesando: {fname}")
        process_file_and_upsert(
            buffer=BytesIO(buffer),
            mime_type="application/pdf",
            file_id=fname,
            file_name=fname,
            folder_name="galileo"
        )

if __name__ == "__main__":
    run()
