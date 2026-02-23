# AI Wine Recommendation Chatbot (NLP + Flask)

A lightweight NLP-driven chatbot that recommends wines based on flavor preferences and meal pairings using TF-IDF + cosine similarity and rule-based boosts.

## Features
- **NLP text processing**: normalization, tokenization, stop-word removal
- **Similarity search**: TF-IDF vectors + cosine similarity across wine “profiles”
- **Preference boosting**: style (red/white/etc), sweetness, body, and pairing matches
- **Web UI**: Flask app with chat-style interaction

## Tech Stack
Python • Flask • pandas • scikit-learn (TF-IDF, cosine similarity)

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
python app.py