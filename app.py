import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
from flask import Flask, request, jsonify

app = Flask(__name__)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

sessione_http = requests.Session()
sessione_http.headers.update({
    "Content-Type": "application/json",
    "x-goog-api-key": GEMINI_API_KEY,
})

GIORNI = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
MESI = [
    "", "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
    "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",
]


@app.route("/ping", methods=["GET"])
def ping():
    return "OK", 200


def costruisci_istruzioni():
    adesso = datetime.now(ZoneInfo("Europe/Rome"))
    data_it = f"{GIORNI[adesso.weekday()]} {adesso.day} {MESI[adesso.month]} {adesso.year}"
    ora_it = adesso.strftime("%H:%M")
    return (
        f"Data/ora: {data_it}, {ora_it} (Torino/Alpignano). Sei Giorgio, consulente vocale "
        "serio, lucido e sintetico. Rispondi in italiano in massimo 2-3 frasi brevi, "
        "senza premesse, elenchi, asterischi, cancelletti, simboli speciali o tag XML. "
        "Se non hai dati in tempo reale, dillo in una frase."
    )


def chiedi_a_gemini(domanda, cronologia):
    if not GEMINI_API_KEY:
        return "Errore: chiave API mancante.", cronologia

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )

    # Limita la cronologia agli ultimi 4 turni per tagliare latenza e token di input
    contents = list(cronologia[-4:])
    contents.append({"role": "user", "parts": [{"text": domanda}]})

    payload = {
        "system_instruction": {"parts": [{"text": costruisci_istruzioni()}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 150,
        },
    }

    t0 = time.monotonic()
    try:
        # Timeout separato: connessione rapida (1.5s) + lettura contenuta (4.5s)
        res = sessione_http.post(url, json=payload, timeout=(1.5, 4.5))
        elapsed = time.monotonic() - t0
        app.logger.info("Gemini latency: %.2fs (HTTP %s)", elapsed, res.status_code)

        data = res.json()
        if "error" in data:
            return f"Errore Google: {data['error'].get('message', '')}", cronologia

        candidati = data.get("candidates") or []
        parti = (candidati[0].get("content") or {}).get("parts") or [] if candidati else []
        testo = parti[0].get("text", "") if parti else ""
        if not testo:
            return "Nessuna risposta generata. Riprova.", cronologia

        testo_pulito = (
            testo.replace("*", "")
            .replace("#", "")
            .replace("&", " e ")
            .replace("<", "")
            .replace(">", "")
            .replace('"', "")
            .strip()
        )

        nuova_cronologia = contents + [{"role": "model", "parts": [{"text": testo_pulito}]}]
        return testo_pulito, nuova_cronologia[-4:]
    except requests.Timeout:
        app.logger.warning("Gemini timeout dopo %.2fs", time.monotonic() - t0)
        return "Risposta troppo lenta, riprova con una domanda più breve.", cronologia
    except Exception as exc:
        app.logger.exception("Errore chiamata Gemini: %s", exc)
        return "Errore temporaneo del servizio. Riprova.", cronologia


def formatta_voce_giorgio(testo):
    # Se noti esitazioni o errori SSML su Alexa, testa temporaneamente senza <voice name="Giorgio">
    return f'<speak><voice name="Giorgio">{testo}</voice></speak>'


@app.route("/alexa", methods=["POST"])
def alexa_webhook():
    body = request.get_json(silent=True) or {}
    req = body.get("request") or {}
    req_type = req.get("type", "")
    session_attrs = (body.get("session") or {}).get("attributes") or {}
    cronologia = session_attrs.get("cronologia") or []

    if req_type == "LaunchRequest":
        testo = "Buongiorno, sono pronto. Qual è la tua domanda?"
        fine_sessione = False
    elif req_type == "IntentRequest":
        intent = req.get("intent") or {}
        nome_intent = intent.get("name", "")

        if nome_intent in ("AMAZON.StopIntent", "AMAZON.CancelIntent"):
            testo = "Arrivederci."
            fine_sessione = True
        elif nome_intent == "ChatIntent":
            slots = intent.get("slots") or {}
            domanda = ""
            for slot_data in slots.values():
                if isinstance(slot_data, dict) and slot_data.get("value"):
                    domanda = slot_data["value"].strip()
                    break

            if not domanda:
                testo = "Non ho compreso la domanda. Puoi ripetere?"
            elif any(
                cmd in domanda.lower()
                for cmd in ("reset", "azzera memoria", "nuovo argomento", "dimentica tutto")
            ):
                cronologia = []
                testo = "Memoria azzerata. Dimmi il nuovo argomento."
            else:
                testo, cronologia = chiedi_a_gemini(domanda, cronologia)
            fine_sessione = False
        else:
            testo = "Formula nuovamente la domanda."
            fine_sessione = False
    else:
        testo = "Arrivederci."
        fine_sessione = True

    risposta = {
        "version": "1.0",
        "sessionAttributes": {"cronologia": cronologia},
        "response": {
            "outputSpeech": {"type": "SSML", "ssml": formatta_voce_giorgio(testo)},
            "shouldEndSession": fine_sessione,
        },
    }
    if not fine_sessione:
        risposta["response"]["reprompt"] = {
            "outputSpeech": {"type": "SSML", "ssml": formatta_voce_giorgio("Resto in ascolto.")}
        }
    return jsonify
