# 🧠 NLP Engine

A comprehensive, production-ready Natural Language Processing application for **Named Entity Recognition (NER)**, **Sentiment Analysis**, **Aspect-Based Sentiment Analysis (ABSA)**, and **Profanity Detection**. Powered by **FastAPI** for high-performance backend serving, **Streamlit** for interactive dashboard visualization, and a fine-tuned **BERT** transformer model.

---

## 📸 Screenshots & UI Walkthrough

### 1. Overview & Real-Time Metrics
Input text and immediately receive top-level polarity, compound sentiment score, aspect counts, and profanity flags.

![NLP Engine Overview](assets/overview.png)

### 2. Sentiment & Aspect-Based Sentiment Analysis (ABSA)
Break down sentence polarity and extract target aspects (e.g., `food` -> *Positive*, `service` -> *Negative*) even in contrasting compound sentences.

![Sentiment & ABSA](assets/sentiment_absa.png)

### 3. Named Entity Recognition (NER)
Identify real-world entities (organizations, locations, people, dates) with spaCy entity visualizer highlights and structured tables.

![Named Entities](assets/named_entities.png)

### 4. Profanity Detection
Punctuation-resilient profanity scanning using regex word boundaries.

![Profanity Detection](assets/profanity_detection.png)

### 5. Raw JSON Payload
View the raw structured JSON response from the RESTful FastAPI backend.

![Raw JSON Response](assets/raw_json.png)

---

## 🌟 Key Features

* **🏷️ Named Entity Recognition (NER)**: Identifies entities (organizations, locations, dates, etc.) with spaCy's `en_core_web_sm` and renders visual highlights via displaCy.
* **📊 Sentiment Intensity (VADER)**: Computes positive, neutral, negative, and compound polarity metrics.
* **🎯 Aspect-Based Sentiment Analysis (ABSA)**: Parses target noun chunks and classifies contextual sentiment for each aspect using a fine-tuned BERT sequence classifier.
* **⚠️ Punctuation-Resilient Profanity Filter**: Flags profane words using regex tokenization and word boundaries.
* **⚡ Optimized Single-Pass Execution**: Eliminates redundant inference passes for fast response times.
* **🖥️ Interactive Web UI**: Streamlit dashboard with responsive tabs and data tables.
* **🔌 RESTful API**: Documented FastAPI endpoints with health checks.

---

## 🏗️ Architecture & Pipeline

```mermaid
flowchart LR
    User[User] -->|Input Text| Streamlit[Streamlit UI\nfrontend.py]
    Streamlit -->|POST /api/analyze| FastAPI[FastAPI Server\napi.py]
    
    subgraph Core Engine [models/nlp_models.py]
        FastAPI --> NER[spaCy NER & displaCy]
        FastAPI --> VADER[NLTK VADER Sentiment]
        FastAPI --> ABSA[BERT ABSA Context Classifier]
        FastAPI --> Profanity[Regex Profanity Filter]
    end
    
    Core Engine -->|Structured JSON & HTML Tables| FastAPI
    FastAPI -->|API Response| Streamlit
    Streamlit -->|Render Visualizations & DataFrames| User
```

---

## 📁 File Structure

```text
nlp_engine/
├── assets/                          # UI screenshots and documentation images
│   ├── overview.png
│   ├── sentiment_absa.png
│   ├── named_entities.png
│   ├── profanity_detection.png
│   └── raw_json.png
├── data/
│   └── aspect_sentiment_data.csv    # Multi-domain dataset for ABSA fine-tuning
├── models/
│   ├── absa_model/                  # Fine-tuned BERT weights & tokenizer
│   └── nlp_models.py                # Core NLP pipelines and visualizers
├── routes/
│   └── nlp_routes.py                # FastAPI route controllers
├── api.py                           # FastAPI application entrypoint
├── config.py                        # Configuration and environment loader
├── frontend.py                      # Streamlit web dashboard
├── requirements.txt                 # Project dependencies
├── train_absa.py                    # ABSA BERT fine-tuning script
├── .env                             # Environment variables
├── .gitignore                       # Git ignore rules
└── README.md                        # Documentation
```

---

## ⚙️ Prerequisites

* Python 3.8+
* Git
* Virtual Environment (recommended)

---

## 🚀 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Alishba-Hamid258/nlp-analytics-engine.git
   cd nlp-analytics-engine
   ```

2. **Create and activate a virtual environment**:
   * **Windows (PowerShell)**:
     ```powershell
     python -m venv venv
     venv\Scripts\activate
     ```
   * **Mac / Linux**:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the spaCy English model**:
   ```bash
   python -m spacy download en_core_web_sm
   ```

5. *(Optional)* **Train / Retrain the ABSA Model**:
   ```bash
   python train_absa.py
   ```
   *Fine-tunes BERT on `data/aspect_sentiment_data.csv` and outputs model weights to `models/absa_model/`.*

---

## 🖥️ Usage

### 1. Start the Backend (FastAPI)
```bash
python api.py
```
* Server starts on `http://localhost:8000`.
* Interactive API docs: `http://localhost:8000/docs`
* Health Check: `http://localhost:8000/health`

#### API Request Example:
```bash
curl -X POST "http://localhost:8000/api/analyze" \
     -H "Content-Type: application/json" \
     -d '{"text": "The food was delicious, but the service was terrible!"}'
```

#### API Response:
```json
{
  "NER": [],
  "Sentiment Analysis": {
    "neg": 0.224,
    "neu": 0.657,
    "pos": 0.119,
    "compound": -0.4753
  },
  "Aspect Based Sentiment Analysis": {
    "food": {
      "sentiment": "Positive",
      "context": "The food was delicious"
    },
    "service": {
      "sentiment": "Negative",
      "context": "the service was terrible!"
    }
  },
  "Profanity Detection": null
}
```

### 2. Start the Frontend (Streamlit)
In a separate terminal window (with `venv` activated):
```bash
streamlit run frontend.py
```
* Open your browser at `http://localhost:8501`.
* Enter text and click **🚀 Analyze Text**.

---

## 📦 Dependencies

* **FastAPI** & **Uvicorn**: RESTful backend API server
* **Streamlit**: Web client interface
* **PyTorch** & **Transformers**: BERT fine-tuning and sequence classification
* **spaCy**: Named Entity Recognition, noun chunk parsing, and displaCy visualization
* **NLTK**: VADER sentiment analysis
* **Pandas**: Structured tabular data handling

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests to enhance model accuracy, extend profanity lexicons, or add new NLP tasks.
