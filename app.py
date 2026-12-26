import os
import requests
from flask import Flask, request, jsonify

app = Flask(__name__)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

def chiedi_a_gemini(domanda):
    if not GEMINI_API_KEY:
        return "Errore: la chiave API su Render risulta vuota."
        
    base_url = "https://generativelanguage." + "googleapis.com"
    url = base_url + "/v1beta/models/gemini-3.5-flash-lite:generateContent"
    
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY
    }
    prompt = f"Rispondi in italiano in modo chiaro, conciso e adatto a un assistente vocale (massimo 4 frasi), senza elenchi puntati, asterischi o markdown: {domanda}"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    
    try:
        res = requests.post(url, headers=headers, json=payload, timeout=9)
        data = res.json()
        if "error" in data:
            msg = data["error"].get("message", "Errore sconosciuto")
            print("ERRORE GOOGLE:", msg)
            return f"Google ha risposto con un errore: {msg}"
        testo = data["candidates"][0]["content"]["parts"][0]["text"]
        return testo.replace("*", "").replace("#", "")
    except Exception as e:
        print("ECCEZIONE:", str(e))
        return f"Errore tecnico di connessione: {str(e)}"

@app.route("/alexa", methods=["POST"])
def alexa_webhook():
    body = request.get_json(silent=True) or {}
    req_type = body.get("request", {}).get("type", "")

    if req_type == "LaunchRequest":
        testo = "Gemini è pronto. Cosa vuoi chiedermi?"
        fine_sessione = False
    elif req_type == "IntentRequest":
        intent = body.get("request", {}).get("intent", {})
        if intent.get("name") == "ChatIntent":
            slots = intent.get("slots", {})
            domanda = ""
            for slot_data in slots.values():
                if isinstance(slot_data, dict) and slot_data.get("value"):
                    domanda = slot_data.get("value")
                    break
            testo = chiedi_a_gemini(domanda) if domanda else "Non ho capito la domanda, puoi ripetere?"
            fine_sessione = False
        else:
            testo = "A presto!"
            fine_sessione = True
    else:
        testo = "A presto!"
        fine_sessione = True

    return jsonify({
        "version": "1.0",
        "response": {
            "outputSpeech": {"type": "PlainText", "text": testo},
            "shouldEndSession": fine_sessione
        }
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
