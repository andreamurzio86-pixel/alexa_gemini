import json
import os
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
from requests.adapters import HTTPAdapter
from flask import Flask, jsonify, request
from ddgs import DDGS

app = Flask(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "qwen/qwen3.8-27b").strip()

TZ_ITALIA = ZoneInfo("Europe/Rome")

# Definizione del tool che Groq può decidere autonomamente di chiamare
WEB_SEARCH_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "cerca_sul_web",
            "description": (
                "Cerca informazioni aggiornate in tempo reale su internet. "
                "Usala SEMPRE per domande su notizie recenti, attualità, programmi TV, "
                "meteo, eventi, risultati sportivi, prezzi, orari o qualsiasi fatto "
                "che può cambiare nel tempo."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "La query di ricerca ottimizzata in italiano per trovare la risposta aggiornata.",
                    }
                },
                "required": ["query"],
            },
        },
    }
]

# Frasi che indicano un rifiuto del modello senza aver cercato sul web
FRASI_RIFIUTO = (
    "non posso recuperare",
    "non posso accedere",
    "non ho accesso",
    "non dispongo",
    "in tempo reale",
    "non sono in grado di accedere",
    "non posso fornire informazioni aggiornate",
)

# Cronologia leggera in memoria per sessionId (max ultimi 2 scambi = 4 messaggi)
SESSIONI: dict[str, list[dict]] = {}

# Sessione HTTP riutilizzabile
SESSIONE_HTTP = requests.Session()
_adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=0)
SESSIONE_HTTP.mount("https://", _adapter)
SESSIONE_HTTP.mount("http://", _adapter)


@app.route("/", methods=["GET", "HEAD"])
def healthcheck():
    return "OK", 200


def genera_system_prompt() -> str:
    adesso = datetime.now(TZ_ITALIA)
    data_ora = adesso.strftime("%A %d/%m/%Y ore %H:%M")
    return (
        f"Sei Giorgio, un assistente vocale italiano. "
        f"Data e ora attuale in Italia: {data_ora}. "
        f"IMPORTANTE: non dire MAI che non hai accesso a internet o ai dati in tempo reale. "
        f"Se una domanda riguarda eventi di oggi, stasera, TV, meteo, notizie, sport, prezzi o attualità, "
        f"CHIAMA OBBLIGATORIAMENTE la funzione cerca_sul_web prima di rispondere. "
        f"Rispondi in modo diretto, naturale e conciso (massimo 1-2 frasi, niente elenchi o markdown)."
    )


def cerca_sul_web(query: str) -> str:
    t0 = time.monotonic()
    try:
        with DDGS(timeout=2.5) as ddgs:
            risultati = list(ddgs.text(query, region="it-it", max_results=3))
        elapsed = time.monotonic() - t0
        print(
            f"DDGS latency: {elapsed:.2f}s (query={query!r}, risultati={len(risultati)})",
            flush=True,
        )
        if not risultati:
            return "Nessun risultato trovato sul web."
        pezzi = []
        for r in risultati:
            titolo = (r.get("title") or "").strip()
            body = (r.get("body") or "").strip()
            pezzi.append(f"- {titolo}: {body[:220]}")
        return "\n".join(pezzi)
    except Exception as exc:
        elapsed = time.monotonic() - t0
        print(f"WARNING: DDGS errore dopo {elapsed:.2f}s: {exc}", flush=True)
        return "Ricerca web temporaneamente non disponibile."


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


def _post_groq(
    modello: str,
    messages: list[dict],
    usa_tools: bool = True,
    read_timeout: float = 3.0,
) -> dict | None:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": modello,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 130,
    }
    if usa_tools:
        payload["tools"] = WEB_SEARCH_TOOL
        payload["tool_choice"] = "auto"

    t0 = time.monotonic()
    try:
        res = SESSIONE_HTTP.post(
            url, headers=headers, json=payload, timeout=(1.2, read_timeout)
        )
        elapsed = time.monotonic() - t0
        print(
            f"Groq latency: {elapsed:.2f}s (model={modello}, tools={usa_tools}, HTTP {res.status_code})",
            flush=True,
        )
        if res.status_code == 429:
            print(f"Groq rate limit ({modello}): {res.text[:250]}", flush=True)
            return None
        if res.status_code != 200:
            print(f"Errore API Groq ({modello}): {res.text[:400]}", flush=True)
            return None
        return res.json()
    except requests.Timeout:
        elapsed = time.monotonic() - t0
        print(f"WARNING: Groq timeout dopo {elapsed:.2f}s (model={modello})", flush=True)
        return None
    except Exception as exc:
        elapsed = time.monotonic() - t0
        print(f"ERROR: eccezione Groq dopo {elapsed:.2f}s: {exc}", flush=True)
        return None


def _esegui_con_modello(modello: str, messages: list[dict], t_inizio: float) -> str | None:
    # 1° passaggio: Groq decide se rispondere subito o chiamare cerca_sul_web
    data = _post_groq(modello, messages, usa_tools=True, read_timeout=3.0)
    if not data:
        return None

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    tool_calls = msg.get("tool_calls") or []

    # Caso A: Groq non ha chiamato il tool
    if not tool_calls:
        testo = (msg.get("content") or "").strip()
        if testo and not any(r in testo.lower() for r in FRASI_RIFIUTO):
            return testo

        # Rete di sicurezza: se ha rifiutato senza cercare, forziamo la ricerca web
        domanda_utente = (messages[-1].get("content") or "").strip()
        if not domanda_utente:
            return testo or None

        print("Rifiuto rilevato senza tool call: forzo ricerca DDGS...", flush=True)
        risultati_web = cerca_sul_web(domanda_utente)
        rimasto = max(1.5, 6.5 - (time.monotonic() - t_inizio))

        messaggi_forzati = list(messages) + [
            {
                "role": "system",
                "content": (
                    f"Usa questi risultati web aggiornati per rispondere direttamente "
                    f"alla domanda dell'utente (massimo 1-2 frasi):\n{risultati_web}"
                ),
            }
        ]
        data2 = _post_groq(modello, messaggi_forzati, usa_tools=False, read_timeout=rimasto)
        if not data2:
            return testo or None
        return (
            (((data2.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        ).strip() or None

    # Caso B: Groq ha richiesto cerca_sul_web
    tc = tool_calls[0]
    fn = tc.get("function") or {}
    if fn.get("name") != "cerca_sul_web":
        return None

    try:
        args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError:
        args = {}
    query = (args.get("query") or "").strip()
    if not query:
        return None

    risultati_web = cerca_sul_web(query)

    # Calcola il tempo rimasto prima del limite di Alexa (budget totale ~6.5s)
    rimasto = max(1.5, 6.5 - (time.monotonic() - t_inizio))

    # 2° passaggio: passiamo i risultati a Groq per la risposta vocale finale
    messaggi_con_tool = list(messages) + [
        {
            "role": "assistant",
            "tool_calls": [tc],
        },
        {
            "role": "tool",
            "tool_call_id": tc.get("id", "call_1"),
            "name": "cerca_sul_web",
            "content": risultati_web,
        },
    ]

    data2 = _post_groq(modello, messaggi_con_tool, usa_tools=False, read_timeout=rimasto)
    if not data2:
        return None

    testo = (
        (((data2.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    ).strip()
    return testo or None


def chiedi_a_groq(domanda: str, cronologia: list[dict]) -> tuple[str, list[dict]]:
    if not GROQ_API_KEY:
        return "Chiave API Groq non configurata.", cronologia

    t_inizio = time.monotonic()
    messages = (
        [{"role": "system", "content": genera_system_prompt()}]
        + list(cronologia[-4:])
        + [{"role": "user", "content": domanda}]
    )

    print(f"Groq req: model={GROQ_MODEL} chars={len(domanda)}", flush=True)

    testo = _esegui_con_modello(GROQ_MODEL, messages, t_inizio)
    if testo is None and GROQ_FALLBACK_MODEL and GROQ_FALLBACK_MODEL != GROQ_MODEL:
        print(f"Tentativo fallback su {GROQ_FALLBACK_MODEL}...", flush=True)
        testo = _esegui_con_modello(GROQ_FALLBACK_MODEL, messages, t_inizio)

    if not testo:
        return "Non riesco a trovare una risposta aggiornata in questo momento. Riprova.", cronologia

    nuova_cronologia = list(cronologia[-2:]) + [
        {"role": "user", "content": domanda},
        {"role": "assistant", "content": testo},
    ]
    return testo, nuova_cronologia[-4:]


@app.route("/alexa", methods=["POST"])
def alexa_webhook():
    body = request.get_json(silent=True) or {}
    req = body.get("request") or {}
    print(f"ALEXA REQ RAW: {json.dumps(req, ensure_ascii=False)}", flush=True)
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
