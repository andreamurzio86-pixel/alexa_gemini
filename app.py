import os
import re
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

    oggi = datetime.now().strftime("%d/%m/%Y %H:%M")
    istruzioni = (
        f"Sei un assistente vocale intelligente su Amazon Echo. La data e l'ora attuali sono {oggi}. "
        "Usa la ricerca Google quando servono notizie recenti, meteo, risultati sportivi o dati aggiornati. "
        "Rispondi in italiano naturale, brillante e colloquiale (massimo 4 frasi). "
        "Non usare elenchi puntati, asterischi, cancelletti o simboli markdown."
    )

    contents = []
    for turno in cronologia[-6:]:
        contents.append(turno)
    contents.append({"role": "user", "parts": [{"text": domanda}]})

    payload = {
        "system_instruction": {"parts": [{"text": istruzioni}]},
        "contents": contents,
        "tools": [{"google_search": {}}]
    }

    try:
        res = requests.post(url, headers=headers, json=payload, timeout=9)
        data = res.json()
        if "error" in data:
            return f"Errore Google: {data['error'].get('message', '')}", cronologia
        testo = data["candidates"][0]["content"]["parts"][0]["text"]
        testo_pulito = re.sub(r"\[[^\]]*\]", "", testo)
        testo_pulito = testo_pulito.replace("*", "").replace("#", "").strip()

        cronologia.append({"role": "user", "parts": [{"text": domanda}]})
        cronologia.append({"role": "model", "parts": [{"text": testo_pulito}]})
        return testo_pulito, cronologia[-6:]
    except Exception:
        return "Non sono riuscito a connettermi a Gemini. Riprova.", cronologia

@app.route("/alexa", methods=["POST"])
def alexa_webhook():
    body = request.get_json(silent=True) or {}
    req_type = body.get("request", {}).get("type", "")
    session_attrs = body.get("session", {}).get("attributes") or {}
    cronologia = session_attrs.get("cronologia", [])

    if req_type == "LaunchRequest":
        testo = "Eccomi, sono pronto. Cosa vuoi chiedermi?"
        fine_sessione = False
    elif req_type == "IntentRequest":
        intent = body.get("request", {}).get("intent", {})
        nome_intent = intent.get("name", "")

        if nome_intent in ["AMAZON.StopIntent", "AMAZON.CancelIntent"]:
            testo = "A presto!"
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
                testo = "Non ho capito, puoi ripetere?"
            fine_sessione = False
        else:
            testo = "Riprova a farmi la domanda."
            fine_sessione = False
    else:
        testo = "A presto!"
        fine_sessione = True

    risposta = {
        "version": "1.0",
        "sessionAttributes": {"cronologia": cronologia},
        "response": {
            "outputSpeech": {"type": "PlainText", "text": testo},
            "shouldEndSession": fine_sessione
        }
    }
    if not fine_sessione:
        risposta["response"]["reprompt"] = {
            "outputSpeech": {"type": "PlainText", "text": "Dimmi pure."}
        }
    return jsonify(risposta)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
