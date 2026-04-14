# Professional Sentiment Analyzer (Microservices Architecture)

This project demonstrates an industry-standard Machine Learning deployment architecture, separating the backend inference API from the frontend user interface. This is highly sought after for Data Analytics and AI roles at top tier consulting firms like Deloitte and Cognizant.

## Architecture
*   **Backend (`api/`)**: Built with **FastAPI**. It provides robust data validation using Pydantic, auto-generated documentation, and fast asynchronous execution.
*   **Frontend (`dashboard/`)**: Built with **Streamlit**. The premier rapid-prototyping framework for Data Science teams.

## How to Run It

To run this decoupled architecture, you must run both services simultaneously (open two separate Terminal/Command Prompt windows).

### 1. Install Dependencies
You will need a few advanced professional libraries for this:
```bash
pip install fastapi uvicorn pydantic scikit-learn pandas numpy streamlit requests
```

### 2. Train the Model
First, generate your `.pkl` model files.
```bash
cd sentiment_analyzer_pro/api
python train_model.py
```

### 3. Start the FastAPI Backend (Terminal 1)
Stay in the `api/` directory and run the API server using Uvicorn.
```bash
# Ensure you are inside sentiment_analyzer_pro/api
uvicorn main:app --reload --port 8000
```
*(Pro-tip: If you visit `http://127.0.0.1:8000/docs`, you will see FastAPI's auto-generated Swagger documentation, which is incredibly impressive in an interview context).*

### 4. Start the Streamlit Dashboard (Terminal 2)
Open a new terminal window, navigate to the `dashboard/` folder, and launch the Streamlit frontend.
```bash
cd sentiment_analyzer_pro/dashboard
streamlit run app.py
```

A browser window will automatically pop open with your highly professional, interactive AI dashboard!
