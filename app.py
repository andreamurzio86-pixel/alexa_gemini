import os
import re
import time
import requests
from requests.adapters import HTTPAdapter
from flask import Flask, jsonify, request

app = Flask(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "qwen/qwen3.8-27b").strip()

SYSTEM_PROMPT = (
    "Sei Giorgio, un assistente vocale italiano. Rispondi in modo diretto, "
    "chiaro e conciso (massimo 1-2 frasi, niente elenchi o markdown)."
)

# Cronologia leggera in memoria per sessionId (max ultimi 2 scambi = 4 messaggi)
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


def _chiama_groq(modello: str, messages: list[dict]) -> tuple[str | None, str]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": modello,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 120,
    }

    t0 = time.monotonic()
    try:
        res = SESSIONE_HTTP.post(
            url, headers=headers, json=payload, timeout=(1.5, 4.5)
        )
        elapsed = time.monotonic() - t0
        print(
            f"Groq latency: {elapsed:.2f}s (model={modello}, HTTP {res.status_code})",
            flush=True,
        )

        data = res.json() if res.content else {}

        if res.status_code == 429:
            print(f"Groq rate limit ({modello}): {res.text[:300]}", flush=True)
            return None, "Ho raggiunto il limite di richieste, riprova tra poco."

        if res.status_code != 200 or "error" in data:
            print(f"Errore API Groq ({modello}): {res.text[:500]}", flush=True)
            return None, "Servizio momentaneamente non disponibile. Riprova."

        choices = data.get("choices") or []
        testo = (
            ((choices[0].get("message") or {}).get("content") or "").strip()
            if choices
            else ""
        )
        if not testo:
            return None, "Non ho trovato una risposta breve. Riprova."
        return testo, ""

    except requests.Timeout:
        elapsed = time.monotonic() - t0
        print(
            f"WARNING: Groq timeout dopo {elapsed:.2f}s (model={modello})",
            flush=True,
        )
        return None, "Risposta troppo lenta, riprova."
    except Exception as exc:
        elapsed = time.monotonic() - t0
        print(
            f"ERROR: eccezione Groq dopo {elapsed:.2f}s (model={modello}): {exc}",
            flush=True,
        )
        return None, "Errore temporaneo del servizio. Riprova."


def chiedi_a_groq(domanda: str, cronologia: list[dict]) -> tuple[str, list[dict]]:
    if not GROQ_API_KEY:
        return "Chiave API Groq non configurata.", cronologia

    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + list(cronologia[-4:])
        + [{"role": "user", "content": domanda}]
    )

    print(
        f"Groq req: model={GROQ_MODEL} chars={len(domanda)} hist={len(cronologia[-4:])}",
        flush=True,
    )

    testo, msg_errore = _chiama_groq(GROQ_MODEL, messages)
    if testo is None and GROQ_FALLBACK_MODEL and GROQ_FALLBACK_MODEL != GROQ_MODEL:
        print(f"Tentativo fallback su {GROQ_FALLBACK_MODEL}...", flush=True)
        testo, msg_errore = _chiama_groq(GROQ_FALLBACK_MODEL, messages)

    if testo is None:
        return msg_errore or "Servizio non disponibile.", cronologia

    nuova_cronologia = list(cronologia[-2:]) + [
        {"role": "user", "content": domanda},
        {"role": "assistant", "content": testo},
    ]
    return testo, nuova_cronologia[-4:]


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
    risposta, nuova_cronologia = chiedi_a_groq(domanda, cronologia)
    SESSIONI[session_id] = nuova_cronologia

    return risposta_alexa(risposta, end_session=False)
