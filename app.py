import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from streamlit_lottie import st_lottie
import requests

# Download nltk data
nltk.download('stopwords')
nltk.download('wordnet')

# Load model & vectorizer
with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Text cleaning
def clean_text(text):
    text = re.sub(r'<.*?>', '', str(text))
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# Function to load animation
def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# ---- PAGE CONFIG ----
st.set_page_config(page_title="🎬 CineSenti", page_icon="🎥", layout="centered")

# ---- CUSTOM CSS ----
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
        color: white;
        font-family: 'Segoe UI';
    }
    .stTextArea textarea {
        background-color: #262730;
        color: white;
        border-radius: 10px;
    }
    .stButton>button {
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 0.5em 1em;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #FF7373;
    }
    </style>
""", unsafe_allow_html=True)

# ---- HEADER ----
lottie_movie = load_lottieurl("https://assets2.lottiefiles.com/packages/lf20_jyqtfcrd.json")
if lottie_movie:
    st_lottie(lottie_movie, height=120, key="movie")

st.markdown("""
    <h1 style='color:#FF4B4B; text-align:center; white-space:nowrap;'>
        🎥 CineSenti
    </h1>
    <p style='text-align:center; color:#BBBBBB;'>
        “A Movie Review Sentiment Analyzer"</b>
    </p>
""", unsafe_allow_html=True)


# ---- INPUT ----
review = st.text_area("🎬 Enter movie review here:", height=180, placeholder="Type or paste a movie review...")

col_analyze, col_clear = st.columns(2)

with col_analyze:
    if st.button("🔍 Analyze Sentiment"):
        if not review.strip():
            st.warning("⚠️ Please enter a review before analyzing.")
        else:
            cleaned = clean_text(review)
            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]
            prob = model.predict_proba(vec)[0]
            conf = round(max(prob)*100, 2)
            
            if pred == 1:
                st.markdown("<h3 style='color:#00E676;'>🎬 POSITIVE REVIEW!</h3>", unsafe_allow_html=True)
                st.balloons()
    
        
            else:
                st.markdown("<h3 style='color:#FF5252;'>💔 NEGATIVE REVIEW!</h3>", unsafe_allow_html=True)
                fail_animation = load_lottieurl("https://assets4.lottiefiles.com/packages/lf20_jqad8x.json")
                if fail_animation:
                 st_lottie(fail_animation, height=200, key="fail")






