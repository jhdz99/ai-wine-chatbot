import re

STOPWORDS = {
    "a","an","the","and","or","but","if","then","than","that","this","to","of","for","with","on","in","at",
    "is","are","was","were","be","been","being","it","as","by","from","into","about","over","after","before",
    "i","me","my","you","your","we","our","they","their","he","she","his","her","them","us",
    "want","like","love","prefer","recommend","something","wine","wines","please"
}

def normalize_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str) -> list[str]:
    text = normalize_text(text)
    tokens = [t for t in text.split(" ") if t and t not in STOPWORDS and len(t) > 1]
    return tokens

def clean_for_vectorizer(text: str) -> str:
    return " ".join(tokenize(text))