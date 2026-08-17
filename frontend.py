import streamlit as st
import requests
import pandas as pd
from config import API_PORT

st.set_page_config(
    page_title="NLP Engine",
    page_icon="🧠",
    layout="wide"
)

API_URL = f"http://localhost:{API_PORT}/api/analyze"

st.title("🧠 NLP Engine")
st.markdown("Analyze text with **Named Entity Recognition (NER)**, **VADER Sentiment**, **Aspect-Based Sentiment (ABSA)**, and **Profanity Detection**.")

default_text = "The food was delicious, but the service was terrible! Apple's iPhone battery life is phenomenal."
text_input = st.text_area("Enter text to analyze:", value=default_text, height=120)

if st.button("🚀 Analyze Text", type="primary", use_container_width=True):
    if text_input and text_input.strip():
        with st.spinner("Analyzing text..."):
            try:
                response = requests.post(API_URL, json={"text": text_input.strip()}, timeout=15)
                if response.status_code == 200:
                    result = response.json()
                    
                    # Top-level quick metrics
                    sentiment_data = result.get("Sentiment Analysis", {})
                    compound_score = sentiment_data.get("compound", 0.0)
                    overall_sentiment = "Positive" if compound_score >= 0.05 else ("Negative" if compound_score <= -0.05 else "Neutral")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Overall Polarity", overall_sentiment)
                    col2.metric("Compound Score", f"{compound_score:.2f}")
                    col3.metric("Aspects Detected", len(result.get("Aspect Based Sentiment Analysis", {})))
                    profane_list = result.get("Profanity Detection") or []
                    col4.metric("Profanity Count", len(profane_list), delta=None if not profane_list else "Flagged", delta_color="inverse")
                    
                    st.divider()
                    
                    tab1, tab2, tab3, tab4 = st.tabs(["📊 Sentiment & ABSA", "🏷️ Named Entities", "⚠️ Profanity Detection", "🔍 Raw JSON"])
                    
                    with tab1:
                        col_left, col_right = st.columns(2)
                        with col_left:
                            st.markdown("### Overall Sentiment Breakdown")
                            st.markdown(result.get("Sentiment Visualization", ""), unsafe_allow_html=True)
                            if result.get("Sentiment DataFrame"):
                                st.dataframe(pd.DataFrame(result["Sentiment DataFrame"]), use_container_width=True)
                        
                        with col_right:
                            st.markdown("### Aspect-Based Sentiment (ABSA)")
                            st.markdown(result.get("Aspect Visualization", ""), unsafe_allow_html=True)
                            if result.get("Aspect DataFrame"):
                                st.dataframe(pd.DataFrame(result["Aspect DataFrame"]), use_container_width=True)
                            else:
                                st.info("No distinct aspects detected in the text.")

                    with tab2:
                        st.markdown("### Entity Visualizer (displaCy)")
                        st.markdown(result.get("Entity Visualization", ""), unsafe_allow_html=True)
                        st.markdown("### Entity Table")
                        if result.get("Entity DataFrame"):
                            st.dataframe(pd.DataFrame(result["Entity DataFrame"]), use_container_width=True)
                        else:
                            st.info("No named entities found.")

                    with tab3:
                        st.markdown("### Profanity Status")
                        st.markdown(result.get("Profanity Visualization", ""), unsafe_allow_html=True)
                        if result.get("Profanity DataFrame"):
                            st.dataframe(pd.DataFrame(result["Profanity DataFrame"]), use_container_width=True)
                        else:
                            st.success("No profane words detected.")

                    with tab4:
                        st.json(result)

                else:
                    st.error(f"API Error ({response.status_code}): {response.text}")
            except requests.exceptions.ConnectionError:
                st.error(f"⚠️ Could not connect to FastAPI server at `{API_URL}`. Make sure `python api.py` is running!")
            except Exception as e:
                st.error(f"Unexpected error: {str(e)}")
    else:
        st.warning("Please enter some text before analyzing.")
