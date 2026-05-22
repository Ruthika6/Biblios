from flask import Flask, jsonify, request, render_template
from recommender import get_model, recommend_by_title, recommend_by_genre, search_books
import os

app = Flask(__name__,
            template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
            static_folder=os.path.join(os.path.dirname(__file__), 'static'))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/books")
def books():
    df, _, _ = get_model()
    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 12))
    start = (page - 1) * per_page
    end = start + per_page
    total = len(df)
    data = df.iloc[start:end][["title", "author", "genre", "year", "rating", "description"]].to_dict(orient="records")
    return jsonify({"books": data, "total": total, "page": page, "per_page": per_page})

@app.route("/api/recommend")
def recommend():
    title = request.args.get("title", "").strip()
    if not title:
        return jsonify({"error": "Please provide a book title"}), 400
    df, cosine_sim, indices = get_model()
    results = recommend_by_title(title, df, cosine_sim, indices)
    if not results:
        return jsonify({"error": "Book not found in database"}), 404
    return jsonify({"query": title, "recommendations": results})

@app.route("/api/genre")
def genre():
    name = request.args.get("name", "").strip()
    if not name:
        return jsonify({"error": "Please provide a genre name"}), 400
    df, _, _ = get_model()
    results = recommend_by_genre(name, df)
    return jsonify({"genre": name, "books": results})

@app.route("/api/search")
def search():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "Please provide a search query"}), 400
    df, _, _ = get_model()
    results = search_books(query, df)
    return jsonify({"query": query, "results": results})

@app.route("/api/genres")
def genres():
    df, _, _ = get_model()
    all_genres = sorted(df["genre"].dropna().unique().tolist())
    return jsonify({"genres": all_genres})

if __name__ == "__main__":
    print("Book Recommender running at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)