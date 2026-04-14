import pandas as pd
import numpy as np
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def generate_mock_reviews():
    print("Generating enhanced mock text data...")
    positive_reviews = [
        "This movie was absolutely fantastic! The acting was superb.",
        "I loved every minute of it. Highly recommended.",
        "A masterpiece of modern cinema.",
        "Great plot, wonderful characters, and a beautiful soundtrack.",
        "Such an uplifting and positive experience.",
        "Brilliant cinematography, a true work of art.",
        "I would definitely watch this again. 10/10.",
        "Incredible performance by the lead actor."
    ] * 50 
    
    negative_reviews = [
        "Terrible movie. I wasted two hours of my life.",
        "The plot made absolutely no sense. Awful acting.",
        "Boring, slow-paced, and completely unoriginal.",
        "I hated the ending, it ruined the whole experience.",
        "Don't waste your money on this garbage.",
        "What a disaster. The CGI was laughable.",
        "Worst movie of the year. I wanted to leave the theater.",
        "The dialogue was extremely cringeworthy."
    ] * 50
    
    reviews = positive_reviews + negative_reviews
    labels = [1] * len(positive_reviews) + [0] * len(negative_reviews)
    
    return pd.DataFrame({'Review': reviews, 'Label': labels})

def train_model():
    print("--- Training Sentiment NLP Model ---")
    df = generate_mock_reviews()
    
    X = df['Review']
    y = df['Label']
    
    vectorizer = TfidfVectorizer(stop_words='english', max_features=2000, ngram_range=(1,2))
    X_vec = vectorizer.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    print("\nClassification Report on Test Set:")
    print(classification_report(y_test, predictions))
    
    os.makedirs(os.path.dirname(__file__), exist_ok=True)
    
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
        
    print("Model and Vectorizer saved successfully.")

if __name__ == "__main__":
    train_model()
