from dataclasses import dataclass
from typing import Optional, Dict, Any
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp_utils import clean_for_vectorizer

@dataclass
class Recommendation:
    id: int
    name: str
    grape: str
    region: str
    style: str
    price_range: str
    notes: str
    pairings: str
    score: float
    why: str

class WineRecommender:
    def __init__(self, csv_path: str = "data/wines.csv"):
        self.df = pd.read_csv(csv_path)
        self.df["profile_text"] = self.df.apply(self._build_profile, axis=1)

        self.vectorizer = TfidfVectorizer(
            preprocessor=clean_for_vectorizer,
            ngram_range=(1, 2),
            min_df=1
        )
        self.matrix = self.vectorizer.fit_transform(self.df["profile_text"].tolist())

    def _build_profile(self, row: pd.Series) -> str:
        parts = [
            str(row.get("name", "")),
            str(row.get("grape", "")),
            str(row.get("region", "")),
            str(row.get("style", "")),
            str(row.get("body", "")),
            str(row.get("acidity", "")),
            str(row.get("tannin", "")),
            str(row.get("sweetness", "")),
            str(row.get("notes", "")),
            str(row.get("pairings", "")),
        ]
        return " ".join([p for p in parts if p and p != "nan"])

    def parse_preferences(self, user_text: str) -> Dict[str, Any]:
        t = (user_text or "").lower()

        prefs: Dict[str, Any] = {
            "style": None,      # red/white/rose/sparkling/dessert
            "sweetness": None,  # dry/off-dry/sweet
            "body": None,       # light/medium/full
        }

        # Style
        if any(w in t for w in ["red", "cabernet", "merlot", "pinot", "syrah", "tempranillo", "malbec"]):
            prefs["style"] = "red"
        if any(w in t for w in ["white", "sauvignon", "chardonnay", "riesling", "chenin"]):
            prefs["style"] = "white"
        if "rose" in t or "rosé" in t:
            prefs["style"] = "rose"
        if any(w in t for w in ["sparkling", "bubbles", "champagne", "cava", "prosecco"]):
            prefs["style"] = "sparkling"
        if any(w in t for w in ["dessert", "sweet wine", "port", "tokaji"]):
            prefs["style"] = "dessert"

        # Sweetness
        if any(w in t for w in ["dry", "crisp", "not sweet", "no sugar"]):
            prefs["sweetness"] = "dry"
        if any(w in t for w in ["off dry", "off-dry", "semi sweet", "semi-sweet"]):
            prefs["sweetness"] = "off-dry"
        if any(w in t for w in ["sweet", "dessert", "sugar", "honey"]):
            prefs["sweetness"] = "sweet"

        # Body
        if any(w in t for w in ["light", "delicate", "refreshing"]):
            prefs["body"] = "light"
        if "medium" in t:
            prefs["body"] = "medium"
        if any(w in t for w in ["full", "bold", "big"]):
            prefs["body"] = "full"

        return prefs

    def recommend(
        self,
        user_text: str,
        meal: Optional[str] = None,
        top_k: int = 5
    ) -> list[Recommendation]:
        query = user_text or ""
        if meal:
            query = f"{query} {meal}"

        prefs = self.parse_preferences(query)

        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()  # base similarity [0..1]

        # Boosting rules
        boost = np.zeros_like(sims)

        if meal:
            meal_l = meal.lower()
            pairings = self.df["pairings"].fillna("").str.lower().values
            boost += np.where(np.char.find(pairings.astype(str), meal_l) >= 0, 0.15, 0.0)

        if prefs["style"]:
            style = self.df["style"].fillna("").str.lower().values
            boost += np.where(style == prefs["style"], 0.12, 0.0)

        if prefs["sweetness"]:
            sweetness = self.df["sweetness"].fillna("").str.lower().values
            boost += np.where(sweetness == prefs["sweetness"], 0.10, 0.0)

        if prefs["body"]:
            body = self.df["body"].fillna("").str.lower().values
            boost += np.where(body == prefs["body"], 0.08, 0.0)

        final = sims + boost
        top_idx = np.argsort(final)[::-1][:top_k]

        recs: list[Recommendation] = []
        for i in top_idx:
            row = self.df.iloc[int(i)]
            why_bits = []
            why_bits.append(f"Matched your flavor/keywords (similarity {sims[i]:.2f}).")
            if meal and meal.lower() in str(row.get("pairings", "")).lower():
                why_bits.append(f"Listed pairing match for “{meal}”.")
            if prefs["style"] and str(row.get("style", "")).lower() == prefs["style"]:
                why_bits.append(f"Matches your style preference ({prefs['style']}).")
            if prefs["sweetness"] and str(row.get("sweetness", "")).lower() == prefs["sweetness"]:
                why_bits.append(f"Matches sweetness preference ({prefs['sweetness']}).")
            if prefs["body"] and str(row.get("body", "")).lower() == prefs["body"]:
                why_bits.append(f"Matches body preference ({prefs['body']}).")

            recs.append(
                Recommendation(
                    id=int(row["id"]),
                    name=str(row["name"]),
                    grape=str(row["grape"]),
                    region=str(row["region"]),
                    style=str(row["style"]),
                    price_range=str(row["price_range"]),
                    notes=str(row["notes"]),
                    pairings=str(row["pairings"]),
                    score=float(final[i]),
                    why=" ".join(why_bits)
                )
            )

        return recs