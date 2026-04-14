from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle
import os

app = FastAPI(
    title="Sentiment Analysis API",
    description="A professional ML Model Serving API using FastAPI.",
    version="1.0.0"
)

class ReviewInput(BaseModel):
    text: str = Field(..., title="Review Text", description="The text of the review to analyze", min_length=2)

class SentimentResponse(BaseModel):
    sentiment: str
    confidence_score: float
    original_text: str

current_dir = os.path.dirname(__file__)
MODEL_PATH = os.path.join(current_dir, 'model.pkl')
VECTORIZER_PATH = os.path.join(current_dir, 'vectorizer.pkl')

try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
    print("Models loaded successfully.")
except FileNotFoundError:
    print("WARNING: Models not found.")
    model = None
    vectorizer = None

@app.get("/")
def root():
    return {"message": "Sentiment API is running. Go to /docs for Swagger UI API documentation."}

@app.post("/predict", response_model=SentimentResponse)
def predict_sentiment(review: ReviewInput):
    if not model or not vectorizer:
        raise HTTPException(status_code=500, detail="Machine Learning model is not loaded.")
        
    text_vec = vectorizer.transform([review.text])
    
    prediction = int(model.predict(text_vec)[0])
    probs = model.predict_proba(text_vec)[0]
    confidence = round(max(probs) * 100, 2)
    
    sentiment_label = "Positive" if prediction == 1 else "Negative"
    
    return SentimentResponse(
        sentiment=sentiment_label,
        confidence_score=confidence,
        original_text=review.text
    )
