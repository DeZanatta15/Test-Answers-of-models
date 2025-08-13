# ask_galileo.py
from app.embedding import get_answer_from_context

def main():
    while True:
        q = input("📌 Pregunta: ")
        if q.strip().lower() in ("exit", "salir"):
            break
        answer = get_answer_from_context(q, namespace="galileo")
        print(f"\n🧠 Respuesta:\n{answer}\n")

if __name__ == "__main__":
    main()
