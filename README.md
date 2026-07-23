# DistilBERT Sentiment Analysis

This project performs sentiment analysis using a fine-tuned DistilBERT model from Hugging Face. It classifies text into **Positive**, **Neutral**, or **Negative** sentiment.

The project includes:
- A Streamlit web application for interactive predictions
- A FastAPI REST API for inference
- Docker support for containerization
- Deployment on AWS using Amazon ECR and AWS App Runner

---

## Features

- Fine-tuned DistilBERT model
- Sentiment prediction (Positive, Neutral, Negative)
- Streamlit UI
- FastAPI REST API
- Docker support
- GPU support (if CUDA is available)

---

## Project Structure

```text
.
├── bert_sentiment_detection_model/
├── streamlit_app.py
├── fastapi_app.py
├── logger.py
├── requirements.txt
├── Dockerfile.streamlit
├── Dockerfile.fastapi
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/your-repository.git
cd your-repository
```

Create a virtual environment and activate it.

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Run the Streamlit App

```bash
streamlit run streamlit_app.py
```

Open:

```
http://localhost:8501
```

---

## Run the FastAPI Server

```bash
uvicorn fastapi_app:app --reload
```

Swagger UI:

```
http://localhost:8000/docs
```

Health endpoint:

```
http://localhost:8000/health
```

---

## API Example

### Request

```http
POST /predict
```

```json
{
  "text": "I really enjoyed this movie."
}
```

### Response

```json
{
  "text": "I really enjoyed this movie.",
  "prediction": "positive",
  "confidence": 0.9974
}
```

---

## Docker

Build the Streamlit image:

```bash
docker build -f Dockerfile.streamlit -t bert-streamlit .
```

Run it:

```bash
docker run -p 8501:8501 bert-streamlit
```

Build the FastAPI image:

```bash
docker build -f Dockerfile.fastapi -t bert-fastapi .
```

Run it:

```bash
docker run -p 8000:8000 bert-fastapi
```

---

## Deployment

The application is containerized using Docker and deployed on AWS.

Services used:
- Amazon ECR
- AWS App Runner

---

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Streamlit
- FastAPI
- Docker
- AWS (ECR, App Runner)

---

## Notes

- The model is loaded once when the application starts.
- If a CUDA enabled GPU is available it is used automatically.
- Both the Streamlit app and FastAPI API use the same trained DistilBERT model.

---

## Author
**Kshitij Bhanu**
