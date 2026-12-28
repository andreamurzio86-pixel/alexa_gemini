import os
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
from flask import Flask, request, jsonify
from ddgs import DDGS

app = Flask(__name__)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

sessione_http = requests.Session()
sessione_http.headers.update({
    "Content-Type": "application/json",
    "x-goog-api-key": GEMINI_API_KEY
})

PAROLE_RICERCA = (
    "oggi", "ieri", "domani", "adesso", "ora", "notizie", "meteo", "tempo",
    "previsioni", "vinto", "risultato", "partita", "classifica", "prezzo",
    "quotazione", "quanto costa", "cinema", "programmazione", "orari", "chi è",
    "ultime", "attuale", "attuali", "2026"
)

PAROLE_COMPLESSE = (
    "perché", "spiega", "analizza", "confronta", "differenza", "calcola",
    "secondo te", "opinione", "pro e contro", "vantaggi", "svantaggi",
    "strategia", "consiglia", "approfondisci", "ragiona", "logica", "storia",
    "filosofia", "scienza", "economia", "finanza", "tecnologia", "dettaglio"
)

@app.route("/ping", methods=["GET"])
def ping():
    return "OK", 200

def cerca_sul_web(query):
    try:
        risultati_testo = []
        with DDGS() as ddgs:
            risultati = ddgs.text(query, region="it-it", max_results=3)
            for r in risultati:
                titolo = r.get("title", "")
                corpo = r.get("body", "")
                if titolo or corpo:
                    risultati_testo.append(f"{titolo}: {corpo}")
        return chr(10).join(risultati_testo)
    except Exception:
        return ""

def chiedi_a_gemini(domanda, cronologia):
    if not GEMINI_API_KEY:
        return "Errore: chiave API mancante.", cronologia
        
    base_url = "https://generativelanguage." + "googleapis.com"
    testo_min = domanda.lower().strip()
    
    serve_ricerca = any(p in testo_min for p in PAROLE_RICERCA)
    contesto_web = ""
    if serve_ricerca:
        contesto_web = cerca_sul_web(domanda)
    
    if len(testo_min.split()) >= 9 or any(p in testo_min for p in PAROLE_COMPLESSE):
        modello, timeout_scelto = "gemini-3.6-flash", 4.5
    else:
        modello, timeout_scelto = "gemini-3.5-flash-lite", 3.5
        
    url = f"{base_url}/v1beta/models/{modello}:generateContent"
    
    adesso = datetime.now(ZoneInfo("Europe/Rome"))
    giorni = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
    mesi = ["", "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"]
    giorno_settimana = giorni[adesso.weekday()]
    data_italiana = f"{giorno_settimana} {adesso.day} {mesi[adesso.month]} {adesso.year}"
    ora_italiana = adesso.strftime("%H:%M")

    istruzioni = (
        f"Contesto attuale in Italia (zona Torino/Alpignano): oggi è {data_italiana} e sono le {ora_italiana}. "
        "Ti chiami Giorgio e sei un consulente e assistente vocale serio, logico e competente. "
        "Rispondi in italiano andando subito al punto con precisione e chiarezza (massimo 3-4 frasi). "
        "Se ti vengono forniti risultati dal web, usali come fonte primaria per rispondere in modo aggiornato. "
        "Se neanche i risultati web contengono il dato esatto, dichiaralo con onestà senza inventare. "
        "Non usare mai tag XML, elenchi puntati, asterischi, cancelletti o simboli speciali."
    )
    
    contents = []
    for turno in cronologia[-8:]:
        contents.append(turno)
        
    messaggio_utente = domanda
    if contesto_web:
        sep = chr(10) + chr(10)
        messaggio_utente = f"Domanda dell'utente: {domanda}{sep}Risultati aggiornati dal web:{chr(10)}{contesto_web}"
        
    contents.append({"role": "user", "parts": [{"text": messaggio_utente}]})
    
    payload = {
        "system_instruction": {"parts": [{"text": istruzioni}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 300
        }
    }
    
    try:
        res = sessione_http.post(url, json=payload, timeout=timeout_scelto)
        data = res.json()
        if "error" in data:
            if modello != "gemini-3.5-flash-lite":
                url_fallback = f"{base_url}/v1beta/models/gemini-3.5-flash-lite:generateContent"
                res = sessione_http.post(url_fallback, json=payload, timeout=3.0)
                data = res.json()
            if "error" in data:
                return f"Errore Google: {data['error'].get('message', '')}", cronologia
        
        testo = data["candidates"][0]["content"]["parts"][0]["text"]
        testo_pulito = (
            testo.replace("*", "")
            .replace("#", "")
            .replace("&", " e ")
            .replace("<", "")
            .replace(">", "")
            .replace('"', "")
            .strip()
        )
        
        cronologia.append({"role": "user", "parts": [{"text": domanda}]})
        cronologia.append({"role": "model", "parts": [{"text": testo_pulito}]})
        return testo_pulito, cronologia[-8:]
    except Exception:
        return "Non sono riuscito a elaborare la risposta in tempo. Riprova.", cronologia

def formatta_voce_giorgio(testo):
    return (
        f'<speak>'
        f'<voice name="Giorgio">'
        f'{testo}'
        f'</voice>'
        f'</speak>'
    )

@app.route("/alexa", methods=["POST"])
def alexa_webhook():
    body = request.get_json(silent=True) or {}
    req_type = body.get("request", {}).get("type", "")
    session_attrs = body.get("session", {}).get("attributes") or {}
    cronologia = session_attrs.get("cronologia", [])

    if req_type == "LaunchRequest":
        testo = "Buongiorno, sono pronto. Qual è la tua domanda?"
        fine_sessione = False
    elif req_type == "IntentRequest":
        intent = body.get("request", {}).get("intent", {})
        nome_intent = intent.get("name", "")
        
        if nome_intent in ["AMAZON.StopIntent", "AMAZON.CancelIntent"]:
            testo = "Arrivederci."
            fine_sessione = True
        elif nome_intent == "ChatIntent":
            slots = intent.get("slots", {})
            domanda = ""
            for slot_data in slots.values():
                if isinstance(slot_data, dict) and slot_data.get("value"):
                    domanda = slot_data.get("value")
                    break
            if domanda:
                if any(cmd in domanda.lower() for cmd in ["reset", "azzera memoria", "nuovo argomento", "dimentica tutto"]):
                    cronologia = []
                    testo = "Memoria azzerata. Dimmi il nuovo argomento."
                else:
                    testo, cronologia = chiedi_a_gemini(domanda, cronologia)
            else:
                testo = "Non ho compreso la domanda. Puoi ripetere?"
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
            "shouldEndSession": fine_sessione
        }
    }
    if not fine_sessione:
        risposta["response"]["reprompt"] = {
            "outputSpeech": {"type": "SSML", "ssml": formatta_voce_giorgio("Resto in ascolto.")}
        }
    return jsonify(risposta)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
