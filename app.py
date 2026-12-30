import json
import os
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
from requests.adapters import HTTPAdapter
from flask import Flask, jsonify, request

app = Flask(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "").strip()

GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b").strip()

SERPER_CACHE_TTL_SEC = int(os.getenv("SERPER_CACHE_TTL_SEC", "600"))
SERPER_CACHE_MAX = int(os.getenv("SERPER_CACHE_MAX", "256"))

TZ_ITALIA = ZoneInfo("Europe/Rome")

WEB_SEARCH_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "cerca_sul_web",
            "description": (
                "Cerca informazioni aggiornate in tempo reale su Google. "
                "Usala SOLO per notizie, meteo, sport, classifiche, programmi TV, "
                "prezzi, orari o fatti recenti. Non usarla per definizioni, "
                "matematica, traduzioni o concetti generali. "
                "Riformula la richiesta in una query breve e asciutta in italiano."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Query di ricerca breve e mirata in italiano.",
                    }
                },
                "required": ["query"],
            },
        },
    }
]

FRASI_RIFIUTO = (
    "non posso recuperare",
    "non posso accedere",
    "non ho accesso",
    "non dispongo",
    "in tempo reale",
    "non sono in grado di accedere",
    "non posso fornire informazioni aggiornate",
)

TERMINI_ATTUALITA = (
    "oggi", "domani", "ieri", "adesso", "ora", "stasera", "stamattina",
    "meteo", "temperatura", "pioggia", "previsioni",
    "risultato", "risultati", "partita", "partite", "classifica", "marcatori",
    "diretta", "live", "quote", "formazioni",
    "notizie", "news", "ultime", "cronaca", "sciopero", "allerta",
    "prezzo", "prezzi", "borsa", "spread", "cambio", "euro", "bitcoin",
    "programmi tv", "in tv", "palinsesto", "film stasera",
    "aperto", "chiuso", "orari", "uscita", "album", "serie tv",
)

# Cronologia leggera in memoria per sessionId (max ultimi 2 scambi = 4 messaggi)
SESSIONI: dict[str, list[dict]] = {}

# Cache TTL in memoria per le risposte Serper: chiave -> (scadenza_monotonic, testo)
CACHE_SERPER: dict[str, tuple[float, str]] = {}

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
        f"Rispondi direttamente senza cercare sul web per definizioni, matematica, "
        f"concetti generali, traduzioni o spiegazioni stabili. "
        f"Chiama cerca_sul_web SOLO per notizie, meteo, sport, classifiche, "
        f"programmi TV, prezzi, orari o fatti recenti con una query breve in italiano. "
        f"Rispondi in modo diretto, naturale e adatto alla voce (1-2 frasi per domande semplici, "
        f"fino a 3-4 frasi per confronti o spiegazioni complesse; niente elenchi o markdown)."
    )


def _normalizza_query_cache(query: str) -> str:
    return re.sub(r"\s+", " ", query.lower().strip())


def _leggi_cache_serper(query: str) -> str | None:
    chiave = _normalizza_query_cache(query)
    entry = CACHE_SERPER.get(chiave)
    if not entry:
        return None
    scadenza, valore = entry
    if time.monotonic() >= scadenza:
        CACHE_SERPER.pop(chiave, None)
        return None
    print(f"Serper cache HIT (q={chiave!r})", flush=True)
    return valore


def _scrivi_cache_serper(query: str, valore: str) -> None:
    if not valore or valore.startswith((
        "Chiave API",
        "Ricerca web temporaneamente",
        "Nessun risultato",
    )):
        return
    chiave = _normalizza_query_cache(query)
    now = time.monotonic()
    if len(CACHE_SERPER) >= SERPER_CACHE_MAX:
        scadute = [k for k, (exp, _) in CACHE_SERPER.items() if exp <= now]
        for k in scadute:
            CACHE_SERPER.pop(k, None)
        if len(CACHE_SERPER) >= SERPER_CACHE_MAX:
            oldest_key = next(iter(CACHE_SERPER))
            CACHE_SERPER.pop(oldest_key, None)
    CACHE_SERPER[chiave] = (now + SERPER_CACHE_TTL_SEC, valore)


def cerca_sul_web(query: str) -> str:
    cached = _leggi_cache_serper(query)
    if cached is not None:
        return cached

    if not SERPER_API_KEY:
        print("ERROR: SERPER_API_KEY non configurata.", flush=True)
        return "Chiave API Serper non configurata."

    t0 = time.monotonic()
    try:
        res = SESSIONE_HTTP.post(
            "https://google.serper.dev/search",
            headers={
                "X-API-KEY": SERPER_API_KEY,
                "Content-Type": "application/json",
            },
            json={"q": query, "gl": "it", "hl": "it", "num": 4},
            timeout=(1.0, 2.5),
        )
        elapsed = time.monotonic() - t0
        print(
            f"Serper latency: {elapsed:.2f}s (HTTP {res.status_code}, q={query!r})",
            flush=True,
        )

        if res.status_code != 200:
            print(f"Errore API Serper: {res.text[:300]}", flush=True)
            return "Ricerca web temporaneamente non disponibile."

        data = res.json()
        pezzi = []

        if data.get("answerBox"):
            ab = data["answerBox"]
            val = ab.get("answer") or ab.get("snippet") or ab.get("title") or ""
            if val:
                pezzi.append(f"RISPOSTA DIRETTA: {val}")

        if data.get("sportsResults"):
            sr = data["sportsResults"]
            pezzi.append(f"SPORT: {json.dumps(sr, ensure_ascii=False)[:500]}")

        for r in (data.get("organic") or [])[:4]:
            titolo = (r.get("title") or "").strip()
            snippet = (r.get("snippet") or "").strip()
            pezzi.append(f"- {titolo}: {snippet[:260]}")

        testo = "\n".join(pezzi) if pezzi else "Nessun risultato trovato."
        _scrivi_cache_serper(query, testo)
        return testo
    except requests.Timeout:
        elapsed = time.monotonic() - t0
        print(f"WARNING: Serper timeout dopo {elapsed:.2f}s (q={query!r})", flush=True)
        return "Ricerca web temporaneamente troppo lenta."
    except Exception as exc:
        elapsed = time.monotonic() - t0
        print(f"WARNING: Serper errore dopo {elapsed:.2f}s: {exc}", flush=True)
        return "Ricerca web temporaneamente non disponibile."


def pulisci_testo_ssml(testo: str) -> str:
    testo = re.sub(r"[*_`#>-]+", " ", testo)
    testo = re.sub(r"\s+", " ", testo).strip()
    testo = testo.replace("&", "e").replace("<", " ").replace(">", " ")
    return testo[:500]


def risposta_alexa(testo: str, end_session: bool = False):
    testo_ssml = pulisci_testo_ssml(testo)
    ssml = f'<speak><voice name="Giorgio">{testo_ssml}</voice></speak>'
    resp = {
        "outputSpeech": {"type": "SSML", "ssml": ssml},
        "shouldEndSession": end_session,
    }
    if not end_session:
        resp["reprompt"] = {
            "outputSpeech": {
                "type": "SSML",
                "ssml": '<speak><voice name="Giorgio">Dimmi pure.</voice></speak>',
            }
        }
    return jsonify({"version": "1.0", "response": resp})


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
    read_timeout: float = 2.8,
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
        "max_tokens": 130 if usa_tools else 300,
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


def _sintetizza_con_web(
    modello: str,
    domanda: str,
    cronologia: list[dict],
    query_usata: str,
    risultati_web: str,
    t_inizio: float,
) -> str | None:
    rimasto = max(1.5, 6.5 - (time.monotonic() - t_inizio))
    messaggi_sintesi = (
        [
            {
                "role": "system",
                "content": (
                    f"{genera_system_prompt()} "
                    f"Non chiamare funzioni o strumenti: rispondi solo a parole."
                ),
            }
        ]
        + list(cronologia[-4:])
        + [
            {
                "role": "user",
                "content": (
                    f"Domanda: {domanda}\n"
                    f"Risultati Google ({query_usata}):\n{risultati_web}\n\n"
                    f"Rispondi in modo diretto, chiaro e adatto alla lettura vocale."
                ),
            }
        ]
    )
    data2 = _post_groq(modello, messaggi_sintesi, usa_tools=False, read_timeout=rimasto)
    if not data2:
        return None
    testo = (
        (((data2.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    ).strip()
    return testo or None


def _esegui_con_modello(
    modello: str,
    domanda: str,
    cronologia: list[dict],
    t_inizio: float,
    cache_web: dict[str, str],
) -> str | None:
    messages = (
        [{"role": "system", "content": genera_system_prompt()}]
        + list(cronologia[-4:])
        + [{"role": "user", "content": domanda}]
    )

    data = _post_groq(modello, messages, usa_tools=True, read_timeout=2.8)
    if not data:
        return None

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    tool_calls = msg.get("tool_calls") or []

    # Caso A: nessuna ricerca attivata dal modello
    if not tool_calls:
        testo = (msg.get("content") or "").strip()
        if testo and not any(r in testo.lower() for r in FRASI_RIFIUTO):
            return testo

        domanda_lc = domanda.lower()
        ha_contesto_recente = any(m.get("role") == "assistant" for m in cronologia[-2:])
        richiede_web = any(t in domanda_lc for t in TERMINI_ATTUALITA)
        if not richiede_web and ha_contesto_recente:
            return testo or None

        # Rete di sicurezza solo su domande plausibilmente aggiornate
        query = domanda
        if query not in cache_web:
            cache_web[query] = cerca_sul_web(query)
        return _sintetizza_con_web(
            modello, domanda, cronologia, query, cache_web[query], t_inizio
        )

    # Caso B: ricerca attivata tramite tool call
    tc = tool_calls[0]
    fn = tc.get("function") or {}
    if fn.get("name") != "cerca_sul_web":
        return None

    try:
        args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError:
        args = {}
    query = (args.get("query") or domanda).strip()

    if query not in cache_web:
        cache_web[query] = cerca_sul_web(query)

    return _sintetizza_con_web(
        modello, domanda, cronologia, query, cache_web[query], t_inizio
    )


def chiedi_a_groq(domanda: str, cronologia: list[dict]) -> tuple[str, list[dict]]:
    if not GROQ_API_KEY:
        return "Chiave API Groq non configurata.", cronologia

    t_inizio = time.monotonic()
    cache_web: dict[str, str] = {}

    print(f"Groq req: model={GROQ_MODEL} chars={len(domanda)}", flush=True)

    testo = _esegui_con_modello(GROQ_MODEL, domanda, cronologia, t_inizio, cache_web)
    if testo is None and GROQ_FALLBACK_MODEL and GROQ_FALLBACK_MODEL != GROQ_MODEL:
        print(f"Tentativo fallback su {GROQ_FALLBACK_MODEL}...", flush=True)
        testo = _esegui_con_modello(
            GROQ_FALLBACK_MODEL, domanda, cronologia, t_inizio, cache_web
        )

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
