import streamlit as st
import torch
import logger
from transformers import AutoTokenizer, AutoModelForSequenceClassification

log = logger.get_logger(__name__)

MODEL_PATH = "bert_sentiment_detection_model"
LABEL_NAMES = ["negative", "neutral", "positive"]
MAX_LENGTH = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model():
    try:
        log.info("Loading model...")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        bert_model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        bert_model.to(device)
        bert_model.eval()

        log.info("Model loaded successfully.")
        return tokenizer, bert_model
        
    except Exception as e:
        log.error(f"Failed to load model: {e}")
        st.error(f"Unable to load model: {e}")
        st.stop()

def predict_sentiment(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=MAX_LENGTH)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(probabilities, dim=-1).item()
        confidence = probabilities[0][predicted_class].item()
        return {
            "predicted_label": LABEL_NAMES[predicted_class],
            "confidence": confidence
            }

tokenizer, model = load_model()

st.set_page_config(
    page_title="BERT Sentiment Analysis",
    page_icon="📊"
)

st.title("📊 BERT Sentiment Analysis")
st.write("Enter a sentence and the model will predict whether the sentiment is Positive, Negative or Neutral.")

text = st.text_area(
    "Enter Text",
    height=200,
    placeholder="Type your sentence here"
)

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter some text.")
    else:
        result = predict_sentiment(text, tokenizer, model)
        st.success(f"Prediction: **{result['predicted_label'].upper()}**")
        st.info(f"Confidence: **{result['confidence']:.2%}**")
        
        