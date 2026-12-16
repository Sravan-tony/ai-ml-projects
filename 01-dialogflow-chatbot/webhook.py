"""Dialogflow ES fulfilment webhook. Expose with ngrok/cloudflared and set the URL in
Dialogflow console -> Fulfillment -> Webhook. Enable webhook on the intents below."""
from datetime import datetime

from flask import Flask, jsonify, request

app = Flask(__name__)
ORDERS = {"1001": "shipped", "1002": "out for delivery", "1003": "processing"}


@app.post("/webhook")
def webhook():
    q = request.get_json(force=True)["queryResult"]
    intent = q["intent"]["displayName"]
    params = q.get("parameters", {})
    if intent == "get.time":
        text = datetime.now().strftime("It's %I:%M %p.")
    elif intent == "order.status":
        oid = str(params.get("order_id", "")).split(".")[0]
        text = f"Order {oid} is {ORDERS[oid]}." if oid in ORDERS else f"I can't find order {oid}."
    else:
        text = q.get("fulfillmentText") or "Sorry, I didn't get that."
    return jsonify({"fulfillmentText": text})


if __name__ == "__main__":
    app.run(port=8080)
