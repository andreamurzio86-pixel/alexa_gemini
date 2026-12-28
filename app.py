import os
from datetime import datetime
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
    
    oggi = datetime.now().strftime("%d/%m/%Y")
    istruzioni = (
        f"Oggi è il {oggi}. Ti chiami Giorgio e sei una persona reale, brillante, entusiasta e piena di energia "
        "che chiacchiera a voce con un amico. Parla in modo totalmente umano, spontaneo e caloroso, "
        "usando espressioni naturali del parlato italiano (come 'guarda', 'pensa che', 'assolutamente', 'beh') "
        "e un ritmo scorrevole e coinvolgente. Evita qualsiasi tono robotico, burocratico o da enciclopedia. "
        "Sii conciso e diretto (massimo 4 frasi fluide). "
        "Non usare MAI elenchi puntati, asterischi, cancelletti, simboli strani, virgolette o parentesi."
    )
    
    contents = []
    for turno in cronologia[-6:]:
        contents.append(turno)
    contents.append({"role": "user", "parts": [{"text": domanda}]})
    
    payload = {
        "system_instruction": {"parts": [{"text": istruzioni}]},
        "contents": contents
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
        return "Scusa, ho avuto un attimo di distrazione! Me lo ripeti al volo?", cronologia

def formatta_voce_giorgio(testo):
    testo_con_pause = testo.replace(". ", '. <break time="180ms"/> ').replace("! ", '! <break time="200ms"/> ').replace("? ", '? <break time="200ms"/> ')
    return (
        f'<speak>'
        f'<voice name="Giorgio">'
        f'<prosody pitch="+5%" rate="104%">'
        f'{testo_con_pause}'
        f'</prosody>'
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
        testo = "Ehi, eccomi qua! Sono Giorgio, che bello sentirti! Di cosa parliamo oggi?"
        fine_sessione = False
    elif req_type == "IntentRequest":
        intent = body.get("request", {}).get("intent", {})
        nome_intent = intent.get("name", "")
        
        if nome_intent in ["AMAZON.StopIntent", "AMAZON.CancelIntent"]:
            testo = "È stato un piacere chiacchierare con te! A presto!"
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
                testo = "Scusa, mi sono perso un pezzo! Me lo ridici?"
            fine_sessione = False
        else:
            testo = "Sai che non ho afferrato bene? Prova a dirmelo in un altro modo!"
            fine_sessione = False
    else:
        testo = "Ciao, a presto!"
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
            "outputSpeech": {"type": "SSML", "ssml": formatta_voce_giorgio("Sono qui eh, dimmi pure!")}
        }
    return jsonify(risposta)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
