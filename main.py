from fastapi import FastAPI
from transformers import pipeline
from pydantic import BaseModel

class TextInput(BaseModel):
    text: str

app = FastAPI()

classifier = pipeline("sentiment-analysis")


@app.get("/")
def home():
    return {"message": "FastAPI app is runninggggg."}


@app.post("/predict")
def predict(data: TextInput):
    result = classifier(data.text)

    return {
        "input_text": data.text,
        "prediction": result
    }