import os
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
from flask import Flask, request, jsonify

app = Flask(__name__)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

MODELLI_DA_PROVARE = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite"
]

@app.route("/ping", methods=["GET"])
def ping():
    return "OK", 200

def chiedi_a_gemini(domanda, cronologia):
    if not GEMINI_API_KEY:
        return "Errore: chiave API mancante.", cronologia
        
    base_url = "https://generativelanguage." + "googleapis.com"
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
        f"Contesto attuale in Italia: oggi è {data_italiana} e sono esattamente le {ora_italiana}. "
        "Ti chiami Giorgio e sei un analista e assistente vocale di altissimo livello: colto, logico, "
        "profondo, serio e preciso. Quando rispondi, vai subito al cuore del problema con ragionamento "
        "strutturato, rigore fattuale e grande chiarezza espositiva (massimo 4-5 frasi dense di valore). "
        "Evita banalità, frasi fatte, esclamazioni o chiacchiere inutili. "
        "Se una domanda richiede calcoli, logica o confronti, ragiona con attenzione prima di rispondere. "
        "Non usare mai tag XML, elenchi puntati, asterischi, cancelletti o simboli speciali."
    )
    
    contents = []
    for turno in cronologia[-10:]:
        contents.append(turno)
    contents.append({"role": "user", "parts": [{"text": domanda}]})
    
    ultimo_errore = "Servizio momentaneamente occupato."

    for idx, modello in enumerate(MODELLI_DA_PROVARE):
        url = f"{base_url}/v1beta/models/{modello}:generateContent"
        gen_config = {"temperature": 0.25}
        if idx == 0:
            gen_config["thinkingConfig"] = {"thinkingBudget": 512}
            
        timeout_corrente = 2.8 if idx < 2 else 2.2
        
        payload = {
            "system_instruction": {"parts": [{"text": istruzioni}]},
            "contents": contents,
            "generationConfig": gen_config
        }
        
        try:
            res = requests.post(url, headers=headers, json=payload, timeout=timeout_corrente)
            data = res.json()
            if "error" in data:
                ultimo_errore = data["error"].get("message", "Errore sconosciuto")
                continue
            
            parts = data["candidates"][0]["content"]["parts"]
            testo = ""
            for p in parts:
                if "text" in p and not p.get("thought", False):
                    testo += p["text"]
                    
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
            return testo_pulito, cronologia[-10:]
        except Exception:
            ultimo_errore = "Connessione lenta, riprova."
            continue

    return f"Errore Google: {ultimo_errore}", cronologia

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
