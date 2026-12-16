"""Terminal chat with your Dialogflow agent.
export GOOGLE_APPLICATION_CREDENTIALS=service-account.json
export DIALOGFLOW_PROJECT_ID=your-project-id"""
import os
import uuid

from google.cloud import dialogflow

project = os.environ["DIALOGFLOW_PROJECT_ID"]
client = dialogflow.SessionsClient()
session = client.session_path(project, str(uuid.uuid4()))

while True:
    text = input("you> ").strip()
    if text in ("quit", "exit"):
        break
    query = dialogflow.QueryInput(text=dialogflow.TextInput(text=text, language_code="en"))
    r = client.detect_intent(request={"session": session, "query_input": query})
    print("bot>", r.query_result.fulfillment_text)
