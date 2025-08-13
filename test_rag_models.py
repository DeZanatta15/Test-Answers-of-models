import os
import csv
from dotenv import load_dotenv
from pinecone import Pinecone
import cohere
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# ====================
# CONFIGURACIÓN
# ====================
load_dotenv()

# Inicializar Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

# Cliente OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# Lista de 15 preguntas
preguntas = [
    "Un bloque se desliza por un plano inclinado de 30° sin fricción. Calcula la aceleración y la velocidad tras recorrer 4 m.",
    "Una bola de masa 0.5 kg choca contra una pared con velocidad de 10 m/s y rebota con la misma velocidad. Si el contacto dura 0.02 s, calcula la fuerza promedio ejercida.",
    "Un resorte de constante 200 N/m se comprime 0.1 m. ¿Qué energía almacena y cuál será la velocidad de un objeto de 0.5 kg lanzado con esa energía?",
    "Explica por qué en caída libre todos los cuerpos caen con la misma aceleración, ignorando la resistencia del aire.",
    "Describe cómo el principio de mínima acción se aplica en la trayectoria de un rayo de luz.",
    "¿Qué diferencias existen entre un sistema inercial y uno no inercial? Da ejemplos."
]

# ====================
# FUNCIONES
# ====================
def search_pinecone(query, top_k=3):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_emb = model.encode(query).tolist()
    res = index.query(vector=query_emb, top_k=top_k, include_metadata=True)
    return [(m["score"], m["metadata"].get("text", "")) for m in res["matches"]]

def build_prompt(query, docs):
    context = "\n".join(f"- {doc}" for _, doc in docs)
    return f"""Eres un tutor experto en física olímpica. El estudiante pregunta:

{query}

Usa la siguiente información recuperada de documentos para explicar y resolver el problema paso a paso:

{context}

Responde en español con claridad."""

def ask_cohere(prompt):
    co = cohere.Client(os.getenv("COHERE_API_KEY"))
    resp = co.generate(model='command-r-plus', prompt=prompt, max_tokens=300, temperature=0.3)
    return resp.generations[0].text.strip()

def ask_openrouter(prompt, model):
    try:
        resp = client.chat.completions.create(
            extra_headers={"HTTP-Referer": "http://localhost", "X-Title": "Test Galileo"},
            model=model,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"❌ Error: {e}"

# ====================
# MODELOS
# ====================
tested_modelsatis = {
    "gpt-oss-20b": "openai/gpt-oss-20b:free",
    "Z.AI: GLM 4.5 Air": "z-ai/glm-4.5-air:free",
    "TNG: DeepSeek R1T2 Chimera": "tngtech/deepseek-r1t2-chimera:free",
    "DeepSeek R1 0528 Qwen3 8B": "deepseek/deepseek-r1-0528-qwen3-8b:free",
    "DeepSeek R1 0528": "deepseek/deepseek-r1-0528:free",
    "Gemini 2.0":"google/gemini-2.0-flash-exp:free",
}

# ====================
# EJECUCIÓN
# ====================
with open("ultimos modelos.csv", mode="w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Modelo", "Pregunta", "Respuesta"])

    for pregunta in preguntas:
        docs = search_pinecone(pregunta)
        prompt = build_prompt(pregunta, docs)

        for nombre, modelo in tested_modelsatis.items():
            if nombre == "Cohere":
                respuesta = ask_cohere(prompt)
            else:
                respuesta = ask_openrouter(prompt, modelo)

            print(f"\n[{nombre}] Pregunta: {pregunta}\nRespuesta: {respuesta[:150]}...\n")
            writer.writerow([nombre, pregunta, respuesta])

print("\n✅ Resultados guardados en 'resultados_modelos.csv'")
