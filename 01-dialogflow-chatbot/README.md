# Chatbot with Dialogflow (+ Webhook)

**Level:** Basic

A Dialogflow ES agent handles intents; `webhook.py` (Flask) provides dynamic fulfilment (time, weather stub, order status), and `client.py` lets you chat with the agent from the terminal via the Dialogflow API.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `webhook.py`
- `client.py`

## Run
```bash
python webhook.py
python client.py
```
