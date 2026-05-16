import streamlit as st
from transformers import pipeline

# Page title
st.set_page_config(page_title="Sentiment Analysis App")

st.title("Sentiment Analysis Application")
st.write("Enter text to analyze sentiment")

# Load model
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

model = load_model()

# User input
user_input = st.text_area("Enter your text here")

# Predict button
if st.button("Analyze Sentiment"):

    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        result = model(user_input)

        label = result[0]['label']
        score = result[0]['score']

        st.success(f"Sentiment: {label}")
        st.info(f"Confidence Score: {score:.4f}")
