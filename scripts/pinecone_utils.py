# scripts/pinecone_utils.py

import os
import io
from typing import List, Optional
import openai
import pinecone
from pinecone import Pinecone, ServerlessSpec
from scripts.text_utils import convert_file_to_text, chunk_by_sentences, clean_text
from langdetect import detect
from dotenv import load_dotenv

# Carga de configuración de entorno
load_dotenv()

# --- Inicialización de Pinecone ---
def init_pinecone() -> pinecone.Index:
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    region = os.getenv("PINECONE_REGION", "us-east-1")

    client = Pinecone(api_key=api_key)
    if index_name not in client.list_indexes().names():
        client.create_index(
            name=index_name,
            dimension=1536,  # compatible con text-embedding-3-large
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region=region)
        )
    return client.Index(index_name)

# Índice global
index = init_pinecone()

# --- Helpers de chunking ---
def chunk_by_char_boundaries(text: str, max_chars: int = 2000, overlap_chars: int = 200) -> List[str]:
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            # buscar espacio para no cortar palabra
            space = text.rfind(' ', start, end)
            if space > start:
                end = space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap_chars
    return chunks

# --- Embeddings con manejo de errores ---
def generate_embeddings_openai(
    texts: List[str],
    model: str = "text-embedding-3-large"
) -> List[List[float]]:
    openai.api_key = os.getenv("OPENAI_API_KEY")
    if not openai.api_key:
        raise RuntimeError("Falta la variable OPENAI_API_KEY en el entorno")

    inputs = [t for t in texts if t and t.strip()]
    if not inputs:
        return []

    try:
        resp = openai.Embedding.create(input=inputs, model=model)
        return [d["embedding"] for d in resp["data"]]
    except openai.error.InvalidRequestError as e:
        print(f"[BATCH EMBEDDING ERROR] {e}")
        embeddings = []
        for t in inputs:
            try:
                r = openai.Embedding.create(input=[t], model=model)
                embeddings.append(r["data"][0]["embedding"])
            except Exception as err:
                print(f"  Omite chunk por error: {err}")
        return embeddings

# --- Upsert en batches ---
def upsert_to_pinecone(
    idx: pinecone.Index,
    embeddings: List[List[float]],
    ids: List[str],
    namespace: str,
    metadata_list: Optional[List[dict]] = None
):
    batch_size = 200
    vectors = []
    for vid, emb in zip(ids, embeddings):
        meta = metadata_list and metadata_list[ids.index(vid)] or {}
        vectors.append((vid, emb, meta))
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i : i + batch_size]
        idx.upsert(vectors=batch, namespace=namespace)

# --- Procesamiento de archivos y upsert ---
def process_file_and_upsert(
    buffer: io.BytesIO,
    mime_type: str,
    file_id: str,
    file_name: str,
    folder_name: str
) -> int:
    # 1) Extracción y limpieza
    raw = convert_file_to_text(mime_type, buffer)
    if not raw:
        print(f"⚠️ {file_name}: no se extrajo texto.")
        return 0
    cleaned = clean_text(raw)

    # 2) Chunking semántico (sentencias)
    sem_chunks = chunk_by_sentences(cleaned, max_chars=2000, overlap_chars=200)

    # 3) Subdividir sem_chunks muy largos respetando palabras
    final_chunks = []
    for chunk in sem_chunks:
        if len(chunk) > 2000:
            final_chunks.extend(chunk_by_char_boundaries(chunk, max_chars=2000, overlap_chars=200))
        else:
            final_chunks.append(chunk)

    # 4) Filtrar fragments triviales (<3 palabras)
    filtered = [c for c in final_chunks if len(c.split()) >= 3]
    print(f"📑 {file_name}: {len(final_chunks)} chunks generados, {len(filtered)} tras filtrado.")
    if not filtered:
        return 0

    # 5) Generar embeddings
    embeddings = generate_embeddings_openai(filtered)

    # 6) Preparar IDs y metadata
    ids = [f"{file_id}_chunk_{i}" for i in range(len(filtered))]
    metadata_list = []
    for i, c in enumerate(filtered):
        try:
            lang = detect(c)
        except:
            lang = None
        metadata_list.append({
            "file_name": file_name,
            "folder": folder_name,
            "chunk_index": i,
            "language": lang,
            "text": c
        })

    # 7) Upsert de embeddings válidos
    if embeddings:
        upsert_to_pinecone(index, embeddings, ids, namespace=folder_name, metadata_list=metadata_list)
        print(f"✅ {file_name}: subidos {len(embeddings)} chunks en '{folder_name}'.")
        return len(embeddings)
    else:
        print(f"❌ {file_name}: no se generaron embeddings.")
        return 0
