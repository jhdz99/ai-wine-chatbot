from flask import Flask, render_template, request
from recommender import WineRecommender

app = Flask(__name__)
rec = WineRecommender(csv_path="data/wines.csv")

@app.get("/")
def index():
    return render_template("index.html", results=None, user_text="", meal="")

@app.post("/recommend")
def recommend():
    user_text = request.form.get("user_text", "").strip()
    meal = request.form.get("meal", "").strip() or None

    if not user_text and not meal:
        return render_template("index.html", results=[], user_text=user_text, meal=meal or "")

    results = rec.recommend(user_text=user_text, meal=meal, top_k=5)
    return render_template("index.html", results=results, user_text=user_text, meal=meal or "")

if __name__ == "__main__":
    app.run(debug=True)