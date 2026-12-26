import os
import requests
from flask import Flask, request, jsonify

app = Flask(__name__)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

def chiedi_a_gemini(domanda):
    base_url = "https://generativelanguage." + "googleapis.com"
    endpoint = f"/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    url = base_url + endpoint
    
    prompt = f"Rispondi in italiano in modo chiaro, conciso e adatto a un assistente vocale (massimo 4-5 frasi), senza elenchi puntati, asterischi o markdown: {domanda}"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    
    try:
        res = requests.post(url, json=payload, timeout=8)
        data = res.json()
        testo = data["candidates"][0]["content"]["parts"][0]["text"]
        return testo.replace("*", "").replace("#", "")
    except Exception:
        return "Mi dispiace, non sono riuscito a contattare Gemini in questo momento."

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
