import os
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
from flask import Flask, request, jsonify

app = Flask(__name__)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

sessione_http = requests.Session()
sessione_http.headers.update({
    "Content-Type": "application/json",
    "x-goog-api-key": GEMINI_API_KEY
})

@app.route("/ping", methods=["GET"])
def ping():
    return "OK", 200

def chiedi_a_gemini(domanda, cronologia):
    if not GEMINI_API_KEY:
        return "Errore: chiave API mancante.", cronologia
        
    base_url = "https://generativelanguage." + "googleapis.com"
    url = base_url + "/v1beta/models/gemini-3.5-flash-lite:generateContent"
    
    adesso = datetime.now(ZoneInfo("Europe/Rome"))
    giorni = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
    mesi = ["", "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"]
    giorno_settimana = giorni[adesso.weekday()]
    data_italiana = f"{giorno_settimana} {adesso.day} {mesi[adesso.month]} {adesso.year}"
    ora_italiana = adesso.strftime("%H:%M")

    istruzioni = (
        f"Contesto attuale in Italia (zona Torino/Alpignano): oggi è {data_italiana} e sono le {ora_italiana}. "
        "Ti chiami Giorgio e sei un consulente e assistente vocale serio, lucido, colto e rigoroso. "
        "Rispondi in italiano andando subito al nocciolo della questione con ragionamento chiaro e preciso "
        "(massimo 3-4 frasi dense di contenuto). Evita premesse inutili, battute o chiacchiere. "
        "Se una domanda richiede eventi o dati successivi al tuo addestramento, dichiara con onestà di non avere "
        "accesso in tempo reale a quel dato. Non usare mai tag XML, elenchi puntati, asterischi, cancelletti o simboli speciali."
    )
    
    contents = []
    for turno in cronologia[-6:]:
        contents.append(turno)
    contents.append({"role": "user", "parts": [{"text": domanda}]})
    
    payload = {
        "system_instruction": {"parts": [{"text": istruzioni}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 240
        }
    }
    
    try:
        res = sessione_http.post(url, json=payload, timeout=5.5)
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
        return testo_pulito, cronologia[-6:]
    except Exception:
        return "Il servizio ha impiegato troppo tempo. Riprova.", cronologia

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
