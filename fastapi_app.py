from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_PATH = "bert_sentiment_detection_model"
MAX_LENGTH = 128
LABEL_NAMES = ["negative", "neutral", "positive"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(
    title="DistilBERT Sentiment Analysis API",
    description="FastAPI for sentiment classification using a fine tuned DistilBERT model.",
    version="1.0.0"
)

class TextRequest(BaseModel):
    text: str

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

@app.get("/")
def home():
    return {"message": "DistilBERT Sentiment Analysis API is running."}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(request: TextRequest):
    try:
        text = request.text.strip()

        if not text:
            raise HTTPException(
                status_code=400,
                detail="Input text cannot be empty."
            )

        inputs = tokenizer(text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(probabilities, dim=-1).item()
        confidence = probabilities[0][predicted_class].item()
        return {
            "text": text,
            "prediction": LABEL_NAMES[predicted_class],
            "confidence": round(confidence, 4)
        }

    except Exception as e:
        return {"error": str(e)}