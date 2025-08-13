# scripts/xlsx_utils.py

import pandas as pd
import csv
import io
from io import BytesIO

# Mime‐types que vamos a soportar
CSV_MIME_TYPES = {
    "text/csv",
    "application/vnd.google-apps.spreadsheet",  # Google Sheets (se exporta a CSV)
}
XLSX_MIME_TYPES = {
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}

def csv_to_json(buffer: BytesIO) -> list[dict]:
    buffer.seek(0)
    text = buffer.getvalue().decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(text))
    return [row for row in reader]

def xlsx_to_json(buffer: BytesIO) -> list[dict]:
    buffer.seek(0)
    df = pd.read_excel(buffer, engine="openpyxl")
    # Opcional: rellenar NaN con cadena vacía
    df = df.fillna("")
    return df.to_dict(orient="records")

def spreadsheet_to_json(buffer: BytesIO, mime_type: str) -> list[dict]:
    if mime_type in CSV_MIME_TYPES:
        return csv_to_json(buffer)
    elif mime_type in XLSX_MIME_TYPES:
        return xlsx_to_json(buffer)
    else:
        raise ValueError(f"Formato no soportado: {mime_type}")
