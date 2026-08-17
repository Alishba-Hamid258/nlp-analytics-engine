import re
from pathlib import Path
import spacy
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk import download
from spacy import displacy
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Download NLTK data if not already present locally
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    try:
        download('vader_lexicon', quiet=True)
    except Exception:
        pass

# Load SpaCy model
nlp = spacy.load("en_core_web_sm")

# Resolve model path dynamically relative to this file
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "absa_model"

absa_tokenizer = None
absa_model = None

if MODEL_PATH.exists():
    try:
        absa_tokenizer = BertTokenizer.from_pretrained(str(MODEL_PATH))
        absa_model = BertForSequenceClassification.from_pretrained(str(MODEL_PATH))
        absa_model.eval()
    except Exception as e:
        print(f"Warning: Failed to load ABSA model from {MODEL_PATH}: {e}")

# Comprehensive profanity list
PROFANE_WORDS = {
    "badword", "curse", "profanity", "damn", "damned", "hell", "shit", 
    "fuck", "fucking", "fucked", "bitch", "asshole", "bastard", "crap", 
    "cunt", "piss", "dick", "fucker", "bullshit", "ass"
}

# Stopwords and modifiers to strip from raw noun chunks
STRIP_WORDS = {
    "the", "a", "an", "this", "that", "these", "those", 
    "my", "your", "his", "her", "its", "our", "their", 
    "some", "any", "all", "both", "each", "every", 
    "damn", "damned", "hell", "badword", "shit", "fucking"
}

PRONOUNS_TO_IGNORE = {
    "it", "they", "them", "he", "she", "him", "her", 
    "i", "me", "we", "us", "you", "who", "what", "which", "someone", "something"
}

def perform_ner(doc):
    entities = [(ent.text, ent.label_, ent.lemma_) for ent in doc.ents]
    return entities

def perform_sentiment_analysis(text: str):
    sia = SentimentIntensityAnalyzer()
    scores = sia.polarity_scores(text)
    return scores

def visualize_sentiment(scores):
    html = f"""
    <table style="border-collapse: collapse; width: 50%;">
        <tr style="background-color: #4CAF50; color: white;">
            <th style="padding: 8px; border: 1px solid #ddd;">Sentiment Type</th>
            <th style="padding: 8px; border: 1px solid #ddd;">Score</th>
        </tr>
        <tr style="border: 1px solid #ddd;">
            <td style="padding: 8px;">Negative</td>
            <td style="padding: 8px;">{scores['neg']:.2f}</td>
        </tr>
        <tr style="border: 1px solid #ddd;">
            <td style="padding: 8px;">Neutral</td>
            <td style="padding: 8px;">{scores['neu']:.2f}</td>
        </tr>
        <tr style="border: 1px solid #ddd;">
            <td style="padding: 8px;">Positive</td>
            <td style="padding: 8px;">{scores['pos']:.2f}</td>
        </tr>
        <tr style="border: 1px solid #ddd;">
            <td style="padding: 8px;">Compound</td>
            <td style="padding: 8px;">{scores['compound']:.2f}</td>
        </tr>
    </table>
    """
    return html

def create_sentiment_dataframe(scores):
    df_data = {
        "Sentiment Type": ["Negative", "Neutral", "Positive", "Compound"],
        "Score": [scores['neg'], scores['neu'], scores['pos'], scores['compound']]
    }
    df = pd.DataFrame(df_data)
    return df.to_dict('records')

def clean_aspect_from_chunk(chunk) -> str:
    noun_tokens = [
        t.text.lower() for t in chunk 
        if t.pos_ in ("NOUN", "PROPN") 
        and t.text.lower() not in PRONOUNS_TO_IGNORE
        and t.text.lower() not in STRIP_WORDS
        and t.text.lower() not in PROFANE_WORDS
    ]
    if noun_tokens:
        cleaned = " ".join(noun_tokens).strip()
        if len(cleaned.split()) <= 3:
            return cleaned
    return ""

def extract_aspect_clause(text: str, aspect: str) -> str:
    clauses = re.split(r'[,;]|\b(?:but|however|although|though|yet|while|and)\b', text, flags=re.IGNORECASE)
    aspect_lower = aspect.lower()
    for clause in clauses:
        if aspect_lower in clause.lower():
            return clause.strip()
    return text

def perform_aspect_based_sentiment(doc, text: str):
    aspects = []
    seen = set()
    
    for chunk in doc.noun_chunks:
        cleaned = clean_aspect_from_chunk(chunk)
        if cleaned and cleaned not in seen:
            aspects.append(cleaned)
            seen.add(cleaned)
    
    # Fallback to individual nouns if no chunks found
    if not aspects:
        for token in doc:
            if (
                token.pos_ in ("NOUN", "PROPN") 
                and token.text.lower() not in PRONOUNS_TO_IGNORE
                and token.text.lower() not in STRIP_WORDS
                and token.text.lower() not in PROFANE_WORDS
            ):
                cleaned = token.text.lower().strip()
                if cleaned and cleaned not in seen:
                    aspects.append(cleaned)
                    seen.add(cleaned)

    sia = SentimentIntensityAnalyzer()
    results = {}
    
    for aspect in aspects:
        context_clause = extract_aspect_clause(text, aspect)
        clause_scores = sia.polarity_scores(context_clause)
        compound = clause_scores["compound"]
        
        # If ABSA model is available, compute model prediction
        bert_sentiment = None
        if absa_tokenizer is not None and absa_model is not None:
            try:
                inputs = absa_tokenizer(
                    context_clause, aspect, 
                    padding='max_length', truncation=True, 
                    max_length=128, return_tensors="pt"
                )
                with torch.no_grad():
                    outputs = absa_model(**inputs)
                    predicted_class = torch.argmax(outputs.logits, dim=1).item()
                    bert_sentiment = {0: "Negative", 1: "Neutral", 2: "Positive"}[predicted_class]
            except Exception:
                bert_sentiment = None
        
        # Combine contextual VADER polarity with model
        if compound >= 0.05:
            sentiment = "Positive"
        elif compound <= -0.05:
            sentiment = "Negative"
        elif bert_sentiment:
            sentiment = bert_sentiment
        else:
            sentiment = "Neutral"
            
        results[aspect] = {
            "sentiment": sentiment,
            "context": context_clause
        }
        
    return results

def visualize_aspect_sentiment(aspect_results):
    if not aspect_results:
        return "<p style='color: #888; font-style: italic;'>No aspects detected.</p>"
    html = "<table style='border-collapse: collapse; width: 70%;'><tr style='background-color: #4CAF50; color: white;'><th style='padding: 8px; border: 1px solid #ddd;'>Aspect</th><th style='padding: 8px; border: 1px solid #ddd;'>Sentiment</th></tr>"
    for aspect, scores in aspect_results.items():
        html += f"<tr style='border: 1px solid #ddd;'><td style='padding: 8px;'>{aspect}</td><td style='padding: 8px;'>{scores['sentiment']}</td></tr>"
    html += "</table>"
    return html

def create_aspect_sentiment_dataframe(aspect_results):
    if not aspect_results:
        return []
    data = [{"Aspect": aspect, "Sentiment": scores["sentiment"]} for aspect, scores in aspect_results.items()]
    return data

def detect_profanity(text: str):
    tokens = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    profane = sorted(list(set(w for w in tokens if w in PROFANE_WORDS)))
    return profane if profane else None

def visualize_profanity(profane_words):
    if not profane_words:
        return "<p style='color: #888; font-style: italic;'>No profanity detected.</p>"
    html = f"<table style='border-collapse: collapse; width: 30%;'><tr style='background-color: #4CAF50; color: white;'><th style='padding: 8px; border: 1px solid #ddd;'>Profane Word</th></tr>"
    for word in profane_words:
        html += f"<tr style='border: 1px solid #ddd;'><td style='padding: 8px;'>{word}</td></tr>"
    html += "</table>"
    return html

def create_profanity_dataframe(profane_words):
    if not profane_words:
        return []
    df_data = {"Profane Word": profane_words}
    df = pd.DataFrame(df_data)
    return df.to_dict('records')

def visualize_entities(doc):
    if not doc.ents:
        return "<p style='color: #888; font-style: italic;'>No named entities detected.</p>"
    html = displacy.render(doc, style="ent", jupyter=False, options={"compact": True})
    return html

def create_entity_dataframe(doc):
    entities = [(ent.text, ent.label_, ent.lemma_) for ent in doc.ents]
    df = pd.DataFrame(entities, columns=['text', 'type', 'lemma'])
    return df.to_dict('records')

def process_text(text: str):
    if not text or not text.strip():
        text = ""
        
    doc = nlp(text)
    
    # 1. NER
    entities = perform_ner(doc)
    entity_viz = visualize_entities(doc)
    entity_df = create_entity_dataframe(doc)
    
    # 2. Sentiment Analysis (Single pass)
    sentiment_scores = perform_sentiment_analysis(text)
    sentiment_viz = visualize_sentiment(sentiment_scores)
    sentiment_df = create_sentiment_dataframe(sentiment_scores)
    
    # 3. Aspect-Based Sentiment Analysis (Single pass)
    aspect_results = perform_aspect_based_sentiment(doc, text)
    aspect_viz = visualize_aspect_sentiment(aspect_results)
    aspect_df = create_aspect_sentiment_dataframe(aspect_results)
    
    # 4. Profanity Detection (Single pass)
    profane_words = detect_profanity(text)
    profanity_viz = visualize_profanity(profane_words)
    profanity_df = create_profanity_dataframe(profane_words)
    
    return {
        "NER": entities,
        "Sentiment Analysis": sentiment_scores,
        "Aspect Based Sentiment Analysis": aspect_results,
        "Profanity Detection": profane_words,
        "Entity Visualization": entity_viz,
        "Entity DataFrame": entity_df,
        "Sentiment Visualization": sentiment_viz,
        "Sentiment DataFrame": sentiment_df,
        "Aspect Visualization": aspect_viz,
        "Aspect DataFrame": aspect_df,
        "Profanity Visualization": profanity_viz,
        "Profanity DataFrame": profanity_df
    }
