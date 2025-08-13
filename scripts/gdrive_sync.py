import os
import io
from typing import List, Dict
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

# Mime‑types acordados para cada flujo
PINECONE_MIME_TYPES = {
    "application/pdf",
    "text/csv",
    "application/vnd.google-apps.spreadsheet",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}

SHEET_MIME_TYPES = {
    "text/csv",
    "application/vnd.google-apps.spreadsheet",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}

def get_drive_service():
    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "service_account.json")
    if not os.path.exists(creds_path):
        raise FileNotFoundError(f"No se encontró credencial en: {creds_path}")
    scopes = ["https://www.googleapis.com/auth/drive.readonly"]
    creds = service_account.Credentials.from_service_account_file(creds_path, scopes=scopes)
    return build("drive", "v3", credentials=creds)

def list_subfolders(service, parent_folder_id: str) -> List[Dict]:
    q = (
        f"'{parent_folder_id}' in parents "
        "and mimeType='application/vnd.google-apps.folder' "
        "and trashed=false"
    )
    resp = service.files().list(
        q=q,
        fields="files(id,name)",
        supportsAllDrives=True,
        includeItemsFromAllDrives=True
    ).execute()
    return resp.get("files", [])

def list_files_in_folder(service, folder_id: str) -> List[Dict]:
    q = (
        f"'{folder_id}' in parents "
        "and trashed=false "
        "and mimeType!='application/vnd.google-apps.folder'"
    )
    resp = service.files().list(
        q=q,
        fields="files(id,name,mimeType)",
        supportsAllDrives=True,
        includeItemsFromAllDrives=True
    ).execute()
    return resp.get("files", [])

def download_file_in_memory(service, file_id: str, mime_type: str) -> io.BytesIO:
    buffer = io.BytesIO()
    if mime_type == "application/vnd.google-apps.document":
        request = service.files().export_media(fileId=file_id, mimeType="application/pdf")
    elif mime_type.startswith("image/") or mime_type == "application/pdf":
        request = service.files().get_media(fileId=file_id)
    elif mime_type == "application/vnd.google-apps.spreadsheet":
        request = service.files().export_media(fileId=file_id, mimeType="text/csv")
    else:
        # para XLSX y CSV (binary)
        request = service.files().get_media(fileId=file_id)

    downloader = MediaIoBaseDownload(buffer, request)
    done = False
    while not done:
        status, done = downloader.next_chunk()
        if status:
            print(f"Progreso: {int(status.progress() * 100)}%")
    buffer.seek(0)
    return buffer
