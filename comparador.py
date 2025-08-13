import openai
import requests
import os
from dotenv import load_dotenv

load_dotenv()

def consultar_openai(prompt):
    openai.api_key = os.getenv("OPENAI_API_KEY")
    respuesta = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Eres un experto en física olímpica"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.5,
        max_tokens=400
    )
    return respuesta.choices[0].message.content.strip()

def consultar_gemini(prompt):
    API_KEY = os.getenv("GEMINI_API_KEY")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent?key={API_KEY}"
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    r = requests.post(url, json=body)
    return r.json()['candidates'][0]['content']['parts'][0]['text']

if __name__ == "__main__":
    pregunta = input("📌 Escribe una pregunta de física: ")
    print("\n🧠 OpenAI:\n", consultar_openai(pregunta))
    print("\n🔍 Gemini:\n", consultar_gemini(pregunta))
