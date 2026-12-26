import os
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
    
    istruzioni = (
        "Sei un compagno di conversazione intelligente, brillante e naturale che parla tramite un altoparlante smart. "
        "Parla in italiano colloquiale, fluido e spontaneo, come farebbe un amico colto e simpatico. "
        "Evita risposte enciclopediche rigide o troppo lunghe (massimo 3-4 frasi ben costruite). "
        "Non usare MAI elenchi puntati, asterischi, cancelletti, simboli strani o parentesi. "
        "Quando ha senso, concludi in modo naturale invitando a proseguire il discorso."
    )
    
    contents = []
    for turno in cronologia[-10:]:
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
            return f"C'è un problema con Google: {data['error'].get('message', '')}", cronologia
        testo = data["candidates"][0]["content"]["parts"][0]["text"]
        testo_pulito = testo.replace("*", "").replace("#", "").replace("&", " e ").replace("<", "").replace(">", "").strip()
        
        cronologia.append({"role": "user", "parts": [{"text": domanda}]})
        cronologia.append({"role": "model", "parts": [{"text": testo_pulito}]})
        return testo_pulito, cronologia[-10:]
    except Exception as e:
        return "Scusa, ho avuto un attimo di esitazione. Puoi ripetere?", cronologia

def formatta_voce(testo):
    return f'<speak><amazon:domain name="conversational">{testo}</amazon:domain></speak>'

@app.route("/alexa", methods=["POST"])
def alexa_webhook():
    body = request.get_json(silent=True) or {}
    req_type = body.get("request", {}).get("type", "")
    session_attrs = body.get("session", {}).get("attributes") or {}
    cronologia = session_attrs.get("cronologia", [])

    if req_type == "LaunchRequest":
        testo = "Eccomi! Di cosa ti va di parlare oggi?"
        fine_sessione = False
    elif req_type == "IntentRequest":
        intent = body.get("request", {}).get("intent", {})
        nome_intent = intent.get("name", "")
        
        if nome_intent in ["AMAZON.StopIntent", "AMAZON.CancelIntent"]:
            testo = "Va bene, a dopo!"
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
                testo = "Non ho afferrato bene, dimmi pure."
            fine_sessione = False
        else:
            testo = "Scusa, non ho sentito bene l'inizio. Prova a riformulare la frase."
            fine_sessione = False
    else:
        testo = "A presto!"
        fine_sessione = True

    risposta = {
        "version": "1.0",
        "sessionAttributes": {"cronologia": cronologia},
        "response": {
            "outputSpeech": {"type": "SSML", "ssml": formatta_voce(testo)},
            "shouldEndSession": fine_sessione
        }
    }
    if not fine_sessione:
        risposta["response"]["reprompt"] = {
            "outputSpeech": {"type": "SSML", "ssml": formatta_voce("Ci sei ancora? Dimmi pure.")}
        }
    return jsonify(risposta)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
