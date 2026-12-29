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


def _costruisci_payload(contents: list[dict], includi_thinking_zero: bool) -> dict:
    gen_cfg = {
        "temperature": 0.3,
        "maxOutputTokens": 75,
    }
    if includi_thinking_zero:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

    return {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": gen_cfg,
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

    print(
        f"Gemini req: model={GEMINI_MODEL} chars={len(domanda)} hist={len(cronologia[-2:])}",
        flush=True,
    )

    for idx, use_thinking_zero in enumerate((True, False)):
        payload = _costruisci_payload(contents, includi_thinking_zero=use_thinking_zero)
        t0 = time.monotonic()
        try:
            res = SESSIONE_HTTP.post(
                url, headers=headers, json=payload, timeout=(1.5, 5.5)
            )
            elapsed = time.monotonic() - t0
            print(
                f"Gemini latency: {elapsed:.2f}s (HTTP {res.status_code}, try={idx + 1})",
                flush=True,
            )

            data = res.json() if res.content else {}

            # Se thinkingConfig non è supportato dal modello, riprova una volta senza
            if res.status_code == 400 and use_thinking_zero:
                msg = ((data.get("error") or {}).get("message") or "").lower()
                if "thinking" in msg or "unknown name" in msg:
                    continue

            if res.status_code != 200 or "error" in data:
                print(f"Errore API Gemini: {data.get('error', data)}", flush=True)
                return "Servizio momentaneamente non disponibile. Riprova.", cronologia

            candidati = data.get("candidates") or []
            parti = (
                (candidati[0].get("content") or {}).get("parts") or []
                if candidati
                else []
            )
            testo = "".join(p.get("text", "") for p in parti if isinstance(p, dict)).strip()
            if not testo:
                return "Non ho trovato una risposta breve. Riprova.", cronologia

            nuova_cronologia = contents + [
                {"role": "model", "parts": [{"text": testo}]}
            ]
            return testo, nuova_cronologia[-2:]

        except requests.Timeout:
            elapsed = time.monotonic() - t0
            print(f"WARNING: Gemini timeout dopo {elapsed:.2f}s", flush=True)
            return "Risposta troppo lenta, riprova con una domanda più breve.", cronologia
        except Exception as exc:
            elapsed = time.monotonic() - t0
            print(f"ERROR: eccezione Gemini dopo {elapsed:.2f}s: {exc}", flush=True)
            return "Errore temporaneo del servizio. Riprova.", cronologia

    return "Errore di configurazione del modello.", cronologia


@app.route("/alexa", methods=["POST"])
def alexa_webhook():
    body = request.get_json(silent=True) or {}
    req = body.get("request") or {}
    req_type = req.get("type", "")

    if req_type == "LaunchRequest":
        return risposta_alexa("Ciao, sono Giorgio. Dimmi pure.", end_session=False)

    if req_type == "SessionEndedRequest":
        return jsonify({"version": "1.0", "response": {"shouldEndSession": True}})

    intent_name = ((req.get("intent") or {}).get("name")) or ""
    if intent_name in ("AMAZON.StopIntent", "AMAZON.CancelIntent"):
        return risposta_alexa("A presto.", end_session=True)

    domanda = estrai_testo_slot(body)
    if not domanda:
        return risposta_alexa("Non ho sentito la domanda, riprova.", end_session=False)

    session_id = (
        ((body.get("session") or {}).get("sessionId"))
        or request.remote_addr
        or "default"
    )
    cronologia = SESSIONI.get(session_id, [])
    risposta, nuova_cronologia = chiedi_a_gemini(domanda, cronologia)
    SESSIONI[session_id] = nuova_cronologia

    return risposta_alexa(risposta, end_session=False)
