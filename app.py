import os
import re
import time
import requests
from requests.adapters import HTTPAdapter
from flask import Flask, jsonify, request

app = Flask(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
if GEMINI_MODEL.startswith("models/"):
    GEMINI_MODEL = GEMINI_MODEL[len("models/") :]

SYSTEM_PROMPT = (
    "Sei Giorgio, un assistente vocale italiano. Rispondi in modo diretto, "
    "chiaro e conciso (massimo 1-2 frasi, niente elenchi o markdown)."
)

# Cronologia leggera in memoria per sessionId (max ultimi 2 scambi)
SESSIONI: dict[str, list[dict]] = {}

# Sessione HTTP riutilizzabile per contenere TLS/handshake
SESSIONE_HTTP = requests.Session()
_adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=0)
SESSIONE_HTTP.mount("https://", _adapter)
SESSIONE_HTTP.mount("http://", _adapter)


@app.route("/", methods=["GET", "HEAD"])
def healthcheck():
    return "OK", 200


def pulisci_testo_ssml(testo: str) -> str:
    testo = re.sub(r"[*_`#>-]+", " ", testo)
    testo = re.sub(r"\s+", " ", testo).strip()
    testo = testo.replace("&", "e").replace("<", " ").replace(">", " ")
    return testo[:450]


def risposta_alexa(testo: str, end_session: bool = False):
    testo_ssml = pulisci_testo_ssml(testo)
    ssml = f'<speak><voice name="Giorgio">{testo_ssml}</voice></speak>'
    return jsonify(
        {
            "version": "1.0",
            "response": {
                "outputSpeech": {"type": "SSML", "ssml": ssml},
                "shouldEndSession": end_session,
            },
        }
    )


def estrai_testo_slot(body: dict) -> str:
    req = body.get("request") or {}
    intent = req.get("intent") or {}
    slots = intent.get("slots") or {}
    for slot in slots.values():
        val = (slot or {}).get("value")
        if val and val.strip():
            return val.strip()
    return ""


def _costruisci_payload(contents: list[dict]) -> dict:
    return {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 75,
        },
    }


def chiedi_a_gemini(domanda: str, cronologia: list[dict]) -> tuple[str, list[dict]]:
    if not GEMINI_API_KEY:
        return "Chiave API Gemini non configurata.", cronologia

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json",
    }

    contents = list(cronologia[-2:]) + [
        {"role": "user", "parts": [{"text": domanda}]}
    ]
    payload = _costruisci_payload(contents)

    print(
        f"Gemini req: model={GEMINI_MODEL} chars={len(domanda)} hist={len(cronologia[-2:])}",
