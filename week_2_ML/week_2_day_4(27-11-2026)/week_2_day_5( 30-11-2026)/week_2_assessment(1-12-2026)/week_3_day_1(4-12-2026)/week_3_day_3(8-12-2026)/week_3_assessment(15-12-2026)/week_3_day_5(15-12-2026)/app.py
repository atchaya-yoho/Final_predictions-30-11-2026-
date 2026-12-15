# ----- FastAPI Application -------

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, field_validator

app = FastAPI()

# load models only once at startup
vectorizer = joblib.load("models/vectorizer.joblib")
cat_model = joblib.load("models/category_model.joblib")
prio_model = joblib.load("models/priority_model.joblib")

class Ticket(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def check_empty(cls, value):
        if value.strip() == "":
            raise ValueError("text cannot be empty")
        return value

class TicketBatch(BaseModel):
    texts: list[str]

def predict_one(text):
    X = vectorizer.transform([text.lower()])
    category = cat_model.predict(X)[0]
    priority = prio_model.predict(X)[0]
    confidence = cat_model.predict_proba(X).max()
    return {
        "category": category,
        "priority": priority,
        "confidence": round(float(confidence), 2)
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(ticket: Ticket):
    return predict_one(ticket.text)

# bonus endpoint
@app.post("/predict-batch")
def predict_batch(batch: TicketBatch):
    return [predict_one(text) for text in batch.texts]