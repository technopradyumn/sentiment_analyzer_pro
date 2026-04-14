import streamlit as st
import requests

st.set_page_config(
    page_title="AI Sentiment Pro",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    h1 {
        color: #4A90E2;
        text-align: center;
        font-weight: 800;
        margin-bottom: 0rem;
    }
    .subtitle {
        text-align: center;
        color: #A0AEC0;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .stTextArea>div>div>textarea {
        background-color: #1A202C;
        color: white;
        border: 1px solid #2D3748;
        border-radius: 8px;
    }
    .stButton>button {
        background-color: #4A90E2;
        color: white;
        border-radius: 8px;
        width: 100%;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #3182CE;
        border-color: #3182CE;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2.5rem;
    }
</style>
""", unsafe_allow_html=True)

st.title("AI Sentiment Analyzer Pro")
st.markdown("<p class='subtitle'>Powered by FastAPI & Scikit-Learn</p>", unsafe_allow_html=True)

st.markdown("---")

review_text = st.text_area(
    "Enter text, a review, or a corporate statement to analyze its emotional tone:", 
    height=150,
    placeholder="e.g. The Q3 financial results were absolutely outstanding, exceeding all expectations."
)

if st.button("Analyze Sentiment"):
    if not review_text.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing via FastAPI Machine Learning Service..."):
            try:
                api_url = "http://127.0.0.1:8000/predict"
                payload = {"text": review_text}
                
                response = requests.post(api_url, json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    sentiment = data.get("sentiment")
                    confidence = data.get("confidence_score")
                    
                    st.success("Analysis Complete!")
                    
                    col1, col2 = st.columns(2)
                    
                    if sentiment == "Positive":
                        col1.metric(label="Sentiment", value="Positive 🟢")
                    else:
                        col1.metric(label="Sentiment", value="Negative 🔴")
                        
                    col2.metric(label="Algorithm Confidence", value=f"{confidence}%")
                    
                    st.markdown("### Processed Document text")
                    st.info(data.get("original_text"))
                    
                else:
                    st.error(f"Error from API: {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("🚨 Connection Error: Could not reach the FastAPI Backend. Is it running on port 8000?")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

st.markdown("---")
st.caption("Microservice Architecture: Streamlit UI → FastAPI Backend → ML Model")
