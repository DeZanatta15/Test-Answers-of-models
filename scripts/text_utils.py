# scripts/text_utils.py

import os
import re
from io import BytesIO
from typing import List
from dotenv import load_dotenv
from google.oauth2 import service_account
from google.cloud.documentai_v1 import DocumentProcessorServiceClient
from google.cloud.documentai_v1.types import RawDocument, ProcessRequest
from PyPDF2 import PdfReader, PdfWriter
import tiktoken
import openai
from langdetect import detect, DetectorFactory

# Carga de variables de entorno
dotenv_loaded = load_dotenv()

# Configurar OpenAI para traducción
openai.api_key = os.getenv("OPENAI_API_KEY")

# Inicializar Detector para detección de idioma
DetectorFactory.seed = 0

# --- Configuración de Document AI ---
PROJECT_ID   = os.getenv("DOCUMENT_AI_PROJECT_ID")
LOCATION     = os.getenv("DOCUMENT_AI_LOCATION", "us")
PROCESSOR_ID = os.getenv("DOCUMENT_AI_PROCESSOR_ID")
SA_PATH      = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "service_account.json")

_creds     = service_account.Credentials.from_service_account_file(SA_PATH)
_client    = DocumentProcessorServiceClient(credentials=_creds)
_processor = _client.processor_path(PROJECT_ID, LOCATION, PROCESSOR_ID)
_MAX_PAGES = 15

# --- Funciones de extracción ---
def _split_pdf(buffer: BytesIO, pages_per_chunk: int = _MAX_PAGES):
    buffer.seek(0)
    reader = PdfReader(buffer)
    total_pages = len(reader.pages)
    for start in range(0, total_pages, pages_per_chunk):
        writer = PdfWriter()
        for page in reader.pages[start:start+pages_per_chunk]:
            writer.add_page(page)
        part = BytesIO()
        writer.write(part)
        part.seek(0)
        yield part


def _process_with_document_ai(buffer: BytesIO, mime_type: str) -> str:
    raw = RawDocument(content=buffer.getvalue(), mime_type=mime_type)
    req = ProcessRequest(name=_processor, raw_document=raw)
    res = _client.process_document(request=req)
    return res.document.text or ""


def extract_text_with_document_ai(buffer: BytesIO, mime_type: str) -> str:
    if mime_type == "application/pdf":
        tmp = BytesIO(buffer.getvalue())
        reader = PdfReader(tmp)
        if len(reader.pages) > _MAX_PAGES:
            parts: List[str] = []
            for chunk in _split_pdf(buffer):
                parts.append(_process_with_document_ai(chunk, mime_type))
            return "\n".join(parts)
    return _process_with_document_ai(buffer, mime_type)

# --- Limpieza avanzada ---
def clean_text(text: str) -> str:
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[\\/]{2,}', ' ', text)
    text = re.sub(r'[\\/]', ' ', text)
    text = re.sub(r'^\s*\d+\s*/\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[•\-*]\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[A-ZÁÉÍÓÚÑ0-9 ,\.\-]{10,}$', '', text, flags=re.MULTILINE)
    text = re.sub(r'-\s*\n\s*', '', text)
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    text = re.sub(r'[^\w\s\.,;:!?\-]', ' ', text)
    text = re.sub(r'\b\d+\b', ' ', text)
    lines = text.splitlines()
    meaningful = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if len(line.split()) < 3:
            continue
        meaningful.append(line)
    text = ' '.join(meaningful)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# --- Traducción al español ---
def translate_to_spanish(text: str) -> str:
    """
    Traduce texto al español usando OpenAI Chat.
    """
    if not openai.api_key:
        return text
    try:
        resp = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that translates text to Spanish."},
                {"role": "user", "content": f"Traduce al español manteniendo el significado: '''{text}'''"}
            ],
            temperature=0
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return text

# --- Convertir y traducir ---
def convert_file_to_text(mime_type: str, buffer: BytesIO) -> str:
    SUPPORTED = {"application/pdf", "image/jpeg", "image/png", "image/tiff"}
    if mime_type not in SUPPORTED:
        raise ValueError(f"Formato no soportado: {mime_type}")
    raw = extract_text_with_document_ai(buffer, mime_type)
    cleaned = clean_text(raw)
    try:
        lang = detect(cleaned)
    except:
        lang = "es"
    if lang != "es":
        return translate_to_spanish(cleaned)
    return cleaned

# --- Chunking por oraciones con fallback ---
try:
    import spacy
    nlp = spacy.load("es_core_news_sm")
    def chunk_by_sentences(text: str, max_chars: int = 2000, overlap_chars: int = 200) -> List[str]:
        chunks = []
        current = ''
        doc = nlp(text)
        for sent in doc.sents:
            s = sent.text.strip()
            if len(current) + len(s) + 1 > max_chars:
                chunks.append(current)
                current = current[-overlap_chars:]
            current += ' ' + s
        if current:
            chunks.append(current)
        return chunks
except Exception:
    def chunk_by_sentences(text: str, max_chars: int = 2000, overlap_chars: int = 200) -> List[str]:
        sentences = re.split(r'(?<=[.!?]) +', text)
        chunks = []
        current = ''
        for s in sentences:
            s = s.strip()
            if len(current) + len(s) + 1 > max_chars:
                chunks.append(current)
                current = current[-overlap_chars:]
            current += ' ' + s
        if current:
            chunks.append(current)
        return chunks

# --- Chunking por tokens como respaldo ---
def chunk_text_by_tokens(
    text: str,
    model_name: str = "text-embedding-3-large",
    max_tokens: int = 1500,
    overlap_tokens: int = 100
) -> List[str]:
    enc = tiktoken.encoding_for_model(model_name)
    tokens = enc.encode(text)
    chunks, start = [], 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunks.append(enc.decode(tokens[start:end]))
        start += max_tokens - overlap_tokens
    return chunks
