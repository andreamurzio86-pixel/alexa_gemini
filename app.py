import os
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
from flask import Flask, request, jsonify

app = Flask(__name__)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

@app.route("/ping", methods=["GET"])
def ping():
    return "OK", 200

def chiedi_a_gemini(domanda, cronologia):
    if not GEMINI_API_KEY:
        return "Errore: chiave API mancante.", cronologia
        
    base_url = "https://generativelanguage." + "googleapis.com"
    url = base_url + "/v1beta/models/gemini-3.5-flash-lite:generateContent"
    
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY
    }
    
    adesso = datetime.now(ZoneInfo("Europe/Rome"))
    giorni = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
    mesi = ["", "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"]
    giorno_settimana = giorni[adesso.weekday()]
    data_italiana = f"{giorno_settimana} {adesso.day} {mesi[adesso.month]} {adesso.year}"
    ora_italiana = adesso.strftime("%H:%M")

    istruzioni = (
        f"Informazioni attuali: in Italia oggi è {data_italiana} e sono le {ora_italiana}. "
        "Sei un assistente intelligente, serio, autorevole e rigoroso. "
        "Rispondi in modo oggettivo, corretto e preciso in italiano, andando subito al punto (massimo 3-4 frasi). "
        "Evita qualsiasi battuta, esclamazione forzata, colloquialismo eccessivo o riempitivo inutile. "
        "Se non conosci un dato aggiornato con certezza, dichiaralo chiaramente senza inventare. "
        "Non usare mai tag XML, elenchi puntati, asterischi, cancelletti o simboli speciali."
    )
    
    contents = []
    for turno in cronologia[-6:]:
        contents.append(turno)
    contents.append({"role": "user", "parts": [{"text": domanda}]})
    
    payload = {
        "system_instruction": {"parts": [{"text": istruzioni}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.2
        }
    }
    
    try:
        res = requests.post(url, headers=headers, json=payload, timeout=9)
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
        return "Non sono riuscito a connettermi al servizio. Riprova.", cronologia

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
