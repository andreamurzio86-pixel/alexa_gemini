import os
import re
import time
import requests
from flask import Flask, request, jsonify

app = Flask(__name__)

# Configurazione tramite variabili d'ambiente su Render
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")

# Sessione HTTP persistente per ridurre il tempo di handshake TLS
sessione_http = requests.Session()

def pulisci_testo_ssml(testo):
    """Rimuove caratteri che possono rompere la sintassi XML/SSML di Alexa."""
    if not testo:
        return ""
    testo = re.sub(r"[*_`#]", "", testo)
    testo = testo.replace("&", " e ").replace("<", "").replace(">", "")
    testo = re.sub(r"\s+", " ", testo).strip()
    return testo

def formatta_ssml(testo):
    """Avvolge il testo nel tag SSML usando la voce Giorgio."""
    testo_pulito = pulisci_testo_ssml(testo)
    return f'<speak><voice name="Giorgio">{testo_pulito}</voice></speak>'

def chiedi_a_gemini(domanda, cronologia):
    """Invia la domanda a Gemini e restituisce (risposta, nuova_cronologia)."""
    if not GEMINI_API_KEY:
        print("ERRORE: GEMINI_API_KEY non impostata.", flush=True)
        return "Chiave API mancante. Controlla la configurazione su Render.", cronologia

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )

    # Mantiene solo gli ultimi 2 scambi per ridurre i token in ingresso e velocizzare
    contents = list(cronologia[-2:]) if cronologia else []
    contents.append({
        "role": "user",
        "parts": [{"text": domanda}]
    })

    payload = {
        "system_instruction": {
            "parts": [{
                "text": (
                    "Ti chiami Giorgio e sei un assistente vocale su Alexa. "
                    "Rispondi in italiano, in modo chiaro, diretto e conciso (massimo 2 frasi)."
                )
            }]
        },
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": 120,
            "temperature": 0.7
        }
    }

    t0 = time.monotonic()
    try:
        res = sessione_http.post(url, json=payload, timeout=(2.0, 7.0))
        elapsed = time.monotonic() - t0
        print(f"Gemini latency: {elapsed:.2f}s (HTTP {res.status_code})", flush=True)

        data = res.json()
        if "error" in data:
            print(f"Errore API Gemini: {data['error']}", flush=True)
            return "Errore nella risposta di Gemini. Riprova.", cronologia

        candidati = data.get("candidates") or []
        parti = (candidati[0].get("content") or {}).get("parts") or [] if candidati else []
        testo = parti[0].get("text", "") if parti else ""
        if not testo:
            return "Nessuna risposta generata. Riprova.", cronologia

        testo_pulito = pulisci_testo_ssml(testo)
        nuova_cronologia = contents + [{"role": "model", "parts": [{"text": testo_pulito}]}]
        return testo_pulito, nuova_cronologia[-2:]
    except requests.Timeout:
        print(f"WARNING: Gemini timeout dopo {time.monotonic() - t0:.2f}s", flush=True)
        return "Risposta troppo lenta, riprova con una domanda più breve.", cronologia
    except Exception as exc:
        print(f"ERRORE chiamata Gemini: {exc}", flush=True)
        return "Errore temporaneo del servizio. Riprova.", cronologia

def costruisci_risposta_alexa(testo, session_attributes=None, end_session=False):
    """Costruisce il JSON di risposta standard per Amazon Alexa."""
    return jsonify({
        "version": "1.0",
        "sessionAttributes": session_attributes or {},
        "response": {
            "outputSpeech": {
                "type": "SSML",
                "ssml": formatta_ssml(testo)
            },
            "reprompt": {
                "outputSpeech": {
                    "type": "SSML",
                    "ssml": formatta_ssml("Vuoi chiedermi qualcos'altro?")
                }
            },
            "shouldEndSession": end_session
        }
    })

@app.route("/", methods=["GET", "HEAD"])
def health_check():
    """Rotta per il controllo di stato di Render (evita 404 nei log)."""
    return "OK", 200

@app.route("/alexa", methods=["POST"])
def alexa_webhook():
    req = request.get_json(silent=True) or {}
    req_type = req.get("request", {}).get("type", "")
    session = req.get("session", {})
    session_attributes = session.get("attributes") or {}
    cronologia = session_attributes.get("cronologia", [])

    if req_type == "LaunchRequest":
        return costruisci_risposta_alexa(
            "Ciao, sono Giorgio. Cosa vuoi sapere?",
            session_attributes={"cronologia": []}
        )

    if req_type == "IntentRequest":
        intent = req.get("request", {}).get("intent", {})
        intent_name = intent.get("name", "")

        if intent_name in ("AMAZON.StopIntent", "AMAZON.CancelIntent"):
            return costruisci_risposta_alexa("A presto!", end_session=True)

        if intent_name == "AMAZON.HelpIntent":
            return costruisci_risposta_alexa(
                "Puoi farmi qualsiasi domanda e ti risponderò subito.",
                session_attributes=session_attributes
            )

        # Estrae il testo della domanda dallo slot (adatta il nome slot se diverso)
        slots = intent.get("slots", {})
        domanda = ""
        for slot_val in slots.values():
            if isinstance(slot_val, dict) and slot_val.get("value"):
                domanda = slot_val["value"]
                break

        if not domanda:
            return costruisci_risposta_alexa(
                "Non ho capito la domanda, puoi ripetere?",
                session_attributes=session_attributes
            )

        risposta, nuova_cronologia = chiedi_a_gemini(domanda, cronologia)
        session_attributes["cronologia"] = nuova_cronologia
        return costruisci_risposta_alexa(risposta, session_attributes=session_attributes)

    if req_type == "SessionEndedRequest":
        return "", 200

    return costruisci_risposta_alexa("Richiesta non supportata.", end_session=True)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
