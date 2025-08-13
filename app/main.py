# app/main.py

from flask import Flask, request, jsonify
from dotenv import load_dotenv
import os
from flask import request
from flask import render_template

from scripts.gdrive_sync import (
    get_drive_service,
    list_subfolders,
    list_files_in_folder,
    download_file_in_memory,
    PINECONE_MIME_TYPES,
    SHEET_MIME_TYPES,
)
from scripts.pinecone_utils import process_file_and_upsert
from app.embedding import get_answer_from_context, build_context_from_hits, query_index
from scripts.text_utils import convert_file_to_text
from scripts.xlsx_utils import spreadsheet_to_json

load_dotenv()
app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

# Carpeta raíz en Drive (definida en .env)
PARENT_FOLDER_ID = os.getenv("PARENT_FOLDER_ID", "ID_DE_TU_CARPETA_PRINCIPAL")

FOLDERS = [
    "APEC", "Bancoppel", "Bioderma", "Esthederm", "Etat-Pur",
    "Honeywell", "Lexema", "Sanfer", "Zoomlion"
]

@app.route("/")
def home():
    service = get_drive_service()
    folders = [f["name"] for f in list_subfolders(service, PARENT_FOLDER_ID)]
    return render_template("index.html", folders=folders)

@app.route("/preview-text-all", methods=["GET"])
def preview_text_all():
    if not PARENT_FOLDER_ID:
        return jsonify({"error": "PARENT_FOLDER_ID no definido."}), 400

    service = get_drive_service()
    subfolders = list_subfolders(service, PARENT_FOLDER_ID)
    results = {}

    for sub in subfolders:
        sub_id   = sub["id"]
        sub_name = sub["name"]
        files    = list_files_in_folder(service, sub_id)
        sub_res  = []

        for f in files:
            mime = f["mimeType"]
            name = f["name"]
            fid  = f["id"]

            if mime in PINECONE_MIME_TYPES:
                try:
                    buf  = download_file_in_memory(service, fid, mime)
                    text = convert_file_to_text(mime, buf)
                    sub_res.append({
                        "file_name": name,
                        "file_id": fid,
                        "text": text
                    })
                except Exception as e:
                    sub_res.append({
                        "file_name": name,
                        "file_id": fid,
                        "error": str(e)
                    })
            else:
                sub_res.append({
                    "file_name": name,
                    "file_id": fid,
                    "error": f"Formato no permitido: {mime}"
                })

        results[sub_name] = sub_res

    return jsonify(results), 200

@app.route("/sync-drive-to-pinecone/<folder_name>", methods=["GET"])
def sync_drive_to_pinecone(folder_name):
    if not PARENT_FOLDER_ID:
        return jsonify({"status": "error", "message": "PARENT_FOLDER_ID no definido"}), 400

    service = get_drive_service()
    subs = list_subfolders(service, PARENT_FOLDER_ID)

    # Buscar carpeta exacta por nombre
    subs = [s for s in subs if s["name"].lower() == folder_name.lower()]
    if not subs:
        return jsonify({
            "status": "error",
            "message": f"No se encontró la carpeta '{folder_name}'"
        }), 404

    sub = subs[0]
    fn = sub["name"]
    fid = sub["id"]
    files = list_files_in_folder(service, fid)

    for f in files:
        mime = f["mimeType"]
        name = f["name"]
        file_id = f["id"]

        if mime not in PINECONE_MIME_TYPES:
            continue

        try:
            buf = download_file_in_memory(service, file_id, mime)
            process_file_and_upsert(buf, mime, file_id, name, fn)
        except Exception as e:
            print(f"[PIPELINE] Error procesando {name}: {e}")

    return jsonify({
        "status": "ok",
        "message": f"Sincronizado Drive → Pinecone (carpeta: {folder_name})"
    }), 200

@app.route("/insight/<namespace>", methods=["POST"])
def insight(namespace):
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Solicitud JSON inválida"}), 400

    query = payload.get("query")
    top_k = payload.get("top_k", 30)
    if not query:
        return jsonify({"error": "Debe incluir 'query' en el payload"}), 400

    # Opcional: obtener también el contexto para debug
    result = query_index(query, namespace, top_k=top_k)
    hits   = result.get("matches", [])
    context = build_context_from_hits(hits)

    if not context:
        return jsonify({
            "query": query,
            "namespace": namespace,
            "top_k": top_k,
            "answer": "No hay información suficiente en la base de datos para contestar esto. Por favor, proporciona más detalles o reformula la pregunta.",
            "context": context
        }), 200

    try:
        answer = get_answer_from_context(query, namespace, top_k=top_k)
        return jsonify({
            "query": query,
            "namespace": namespace,
            "top_k": top_k,
            "context": context,      # opcional
            "answer": answer
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/drive/fetch/<folder_name>", methods=["GET"])
def drive_fetch(folder_name):
    query_str = request.args.get("query", "").strip().lower()
    if not query_str:
        return jsonify({"error": "Debes proporcionar el parámetro 'query'"}), 400

    service = get_drive_service()
    # 1) Listar todas las subcarpetas de la raíz
    subs = list_subfolders(service, PARENT_FOLDER_ID)
    # 2) Buscar la que tenga el nombre indicado (case‑insensitive)
    folder = next(
        (s for s in subs if s["name"].lower() == folder_name.lower()),
        None
    )
    if not folder:
        return jsonify({
            "error": f"No se encontró ninguna carpeta llamada '{folder_name}'"
        }), 404

    folder_id = folder["id"]
    files = list_files_in_folder(service, folder_id)
    results = []

    for f in files:
        name     = f["name"]
        file_id  = f["id"]
        mime     = f["mimeType"]

        # Solo procesamos spreadsheets
        if mime in SHEET_MIME_TYPES and query_str in name.lower():
            try:
                buf  = download_file_in_memory(service, file_id, mime)
                data = spreadsheet_to_json(buf, mime)
                results.append({
                    "file_name": name,
                    "file_id": file_id,
                    "data": data
                })
            except Exception as e:
                results.append({
                    "file_name": name,
                    "file_id": file_id,
                    "error": str(e)
                })

    return jsonify(results), 200

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8080))
    app.run(debug=False, host="0.0.0.0", port=port)
