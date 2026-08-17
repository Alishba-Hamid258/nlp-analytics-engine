from fastapi import FastAPI
from routes.nlp_routes import router
from config import API_PORT
import uvicorn

app = FastAPI(
    title="NLP Engine API",
    description="Multi-task NLP API for NER, Sentiment, ABSA, and Profanity Detection.",
    version="1.0.0"
)

@app.get("/")
def root():
    return {"status": "ok", "message": "NLP Engine API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

app.include_router(router, prefix="/api")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=API_PORT)