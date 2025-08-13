# app/embedding.py

import os
import openai
from langdetect import detect, DetectorFactory
from scripts.pinecone_utils import index

# ——— Inicialización de API Key ———
openai.api_key = os.getenv("OPENAI_API_KEY")
if not openai.api_key:
    raise RuntimeError("Falta la variable OPENAI_API_KEY en el entorno")

# Semilla para detección de idioma
DetectorFactory.seed = 0

# ——— Parámetros estáticos ———
EMBEDDING_MODEL = "text-embedding-3-large"
CHAT_MODEL      = "gpt-3.5-turbo-16k"
TOP_K           = 30
MAX_CHARS       = 3000
SCORE_THRESHOLD = 0.01  # Umbral más bajo para no descartar resultados útiles

# ——— Generar embedding para la consulta ———
def generate_query_embedding(query: str, model: str = EMBEDDING_MODEL) -> list[float]:
    resp = openai.Embedding.create(input=[query], model=model)
    return resp["data"][0]["embedding"]

# ——— Consulta a Pinecone con filtro de idioma y logging ———
def query_index(
    query: str,
    namespace: str,
    top_k: int = TOP_K,
    model: str = EMBEDDING_MODEL
) -> dict:
    embedding = generate_query_embedding(query, model)
    try:
        lang = detect(query)
    except:
        lang = None
    filters = {"language": lang} if lang else None
    print(f"[RAG] Querying Pinecone namespace='{namespace}' top_k={top_k} filter={filters}")
    result = index.query(
        vector=embedding,
        namespace=namespace,
        top_k=top_k,
        filter=filters,
        include_metadata=True
    )
    # Log de los primeros matches para depuración
    for m in result.get("matches", [])[:5]:
        txt = m.metadata.get("text", "").replace("\n", " ")[:60]
        print(f"  match score={m.score:.3f}: {txt}...")
    return result

# ——— Construir contexto a partir de los resultados ———
def build_context_from_hits(hits: list, max_chars: int = MAX_CHARS) -> str:
    pieces = []
    total = 0
    for hit in hits:
        score = getattr(hit, "score", hit.get("score", 0))
        if score < SCORE_THRESHOLD:
            continue
        text = hit.metadata.get("text", "").strip()
        if not text:
            continue
        if total + len(text) > max_chars:
            break
        pieces.append(text)
        total += len(text)
    context = "\n\n".join(pieces)
    print(f"[RAG] Context length: {len(context)} chars from {len(pieces)} snippets")
    return context

# ——— Prompt de sistema especializado para información de marcas ———
def get_system_prompt(namespace: str = None) -> str:
    brand = namespace or "la marca"
    return (
        f"Eres un asistente experto en información de {brand}. "
        f"Al responder, asegúrate de:\n"
        f"1. Usar el idioma predominante en el contexto.\n"
        f"2. Ser claro, completo y detallado, con ejemplos breves si aportan valor.\n"
        f"3. Organizar la respuesta en párrafos y bullet points.\n"
        f"4. Explicar términos técnicos a la primera.\n"
        f"5. Si no hay suficiente información, decir: 'No hay información suficiente en la base de datos para contestar esto. Por favor, proporciona más detalles o reformula la pregunta.'"
    )

# ——— Función principal: pipeline RAG completo ———
def get_answer_from_context(
    query: str,
    namespace: str,
    top_k: int = TOP_K
) -> str:
    # 1) Recuperar snippets de Pinecone
    result = query_index(query, namespace, top_k)
    hits = result.get("matches", [])
    context = build_context_from_hits(hits)

    # 2) Fallback si no hay contexto válido
    if not context:
        return (
            "No hay información suficiente en la base de datos para contestar esto. "
            "Por favor, proporciona más detalles o reformula la pregunta."
        )

    # 3) Construcción del prompt
    prompt = f"Contexto relevante:\n{context}\n\nPregunta: {query}"
    system_msg = get_system_prompt(namespace)

    # 4) Llamada a ChatCompletion
    chat = openai.ChatCompletion.create(
        model=CHAT_MODEL,
        temperature=0.3,
        max_tokens=512,
        top_p=0.9,
        frequency_penalty=0.2,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": prompt}
        ]
    )

    return chat.choices[0].message.content
    if not folder:
        return jsonify({"error": f"No se encontró la carpeta '{folder_name}'"}), 404     