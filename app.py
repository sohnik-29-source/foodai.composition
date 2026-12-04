import os
import csv
import io
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path

from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file, abort
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = BASE_DIR / "foodai.db"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_IMAGE_SIZE = 8 * 1024 * 1024

app = Flask(__name__)
app.secret_key = os.environ.get("FOODAI_SECRET_KEY", "change-this-key-before-deployment")
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_SIZE

# Nutrition values are illustrative reference estimates per 100 g.
# Replace/expand these with verified food-composition data for a final research submission.
NUTRITION = {
    "hamburger": {"category": "Fast Food", "calories": 250, "protein": 13, "carbs": 24, "fat": 12, "fiber": 1.5},
    "cheeseburger": {"category": "Fast Food", "calories": 295, "protein": 17, "carbs": 30, "fat": 12, "fiber": 1.5},
    "pizza": {"category": "Fast Food", "calories": 266, "protein": 11, "carbs": 33, "fat": 10, "fiber": 2.3},
    "french_fries": {"category": "Fast Food", "calories": 312, "protein": 3.4, "carbs": 41, "fat": 15, "fiber": 3.8},
    "hot_dog": {"category": "Fast Food", "calories": 290, "protein": 10, "carbs": 24, "fat": 17, "fiber": 1.0},
    "chicken_wings": {"category": "Non-Vegetarian", "calories": 203, "protein": 30, "carbs": 0, "fat": 8.1, "fiber": 0},
    "sushi": {"category": "Main Course", "calories": 150, "protein": 6, "carbs": 30, "fat": 0.5, "fiber": 0.5},
    "caesar_salad": {"category": "Salad", "calories": 150, "protein": 7, "carbs": 8, "fat": 10, "fiber": 3},
    "greek_salad": {"category": "Salad", "calories": 100, "protein": 4, "carbs": 6, "fat": 7, "fiber": 2},
    "ice_cream": {"category": "Dessert", "calories": 207, "protein": 3.5, "carbs": 24, "fat": 11, "fiber": 0.7},
    "pancakes": {"category": "Breakfast", "calories": 227, "protein": 6, "carbs": 28, "fat": 10, "fiber": 1.0},
    "spaghetti_bolognese": {"category": "Main Course", "calories": 160, "protein": 8, "carbs": 20, "fat": 5, "fiber": 2},
    "spaghetti_carbonara": {"category": "Main Course", "calories": 191, "protein": 8, "carbs": 25, "fat": 7, "fiber": 1.5},
    "samosa": {"category": "Indian Food", "calories": 262, "protein": 5, "carbs": 32, "fat": 13, "fiber": 3},
    "apple_pie": {"category": "Dessert", "calories": 237, "protein": 2, "carbs": 34, "fat": 11, "fiber": 1.6},
    "chocolate_cake": {"category": "Dessert", "calories": 371, "protein": 5, "carbs": 53, "fat": 16, "fiber": 2.5},
    "fried_rice": {"category": "Main Course", "calories": 163, "protein": 4, "carbs": 26, "fat": 5, "fiber": 1.5},
    "grilled_salmon": {"category": "Non-Vegetarian", "calories": 206, "protein": 22, "carbs": 0, "fat": 12, "fiber": 0},
    "steak": {"category": "Non-Vegetarian", "calories": 271, "protein": 25, "carbs": 0, "fat": 19, "fiber": 0},
    "omelette": {"category": "Breakfast", "calories": 154, "protein": 11, "carbs": 1.5, "fat": 12, "fiber": 0},
    "fruit_salad": {"category": "Fruit", "calories": 60, "protein": 0.8, "carbs": 15, "fat": 0.3, "fiber": 2.0},
}

# Fill missing classes with a conservative generic estimate. The UI clearly labels
# these as estimates and the user can select a serving size in grams.
GENERIC_NUTRITION = {"category": "Food", "calories": 180, "protein": 7, "carbs": 22, "fat": 7, "fiber": 2}

_model = None
_model_error = None

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            image_name TEXT NOT NULL,
            predicted_food TEXT NOT NULL,
            category TEXT NOT NULL,
            confidence REAL NOT NULL,
            serving_grams INTEGER NOT NULL,
            calories REAL NOT NULL,
            protein REAL NOT NULL,
            carbs REAL NOT NULL,
            fat REAL NOT NULL,
            fiber REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )""")

def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def get_classifier():
    global _model, _model_error
    if _model is not None:
        return _model
    if _model_error:
        raise RuntimeError(_model_error)
    try:
        from transformers import pipeline
        _model = pipeline(
            "image-classification",
            model="nateraw/food",
            device=-1
        )
        return _model
    except Exception as exc:
        _model_error = (
            "The AI model could not be loaded. Check your Python environment and internet "
            "connection, then install the requirements again. Technical detail: " + str(exc)
        )
        raise RuntimeError(_model_error)

def nutrition_for(label, grams):
    key = label.lower().replace(" ", "_").replace("-", "_")
    base = NUTRITION.get(key, GENERIC_NUTRITION)
    factor = grams / 100.0
    return {
        "category": base["category"],
        "calories": round(base["calories"] * factor, 1),
        "protein": round(base["protein"] * factor, 1),
        "carbs": round(base["carbs"] * factor, 1),
        "fat": round(base["fat"] * factor, 1),
        "fiber": round(base["fiber"] * factor, 1),
    }

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or not email or len(password) < 8:
            flash("Enter your name, a valid email and a password with at least 8 characters.", "danger")
            return render_template("auth.html", mode="signup")
        try:
            with get_db() as db:
                cur = db.execute(
                    "INSERT INTO users(name,email,password_hash,created_at) VALUES(?,?,?,?)",
                    (name, email, generate_password_hash(password), datetime.now().isoformat(timespec="seconds"))
                )
                session["user_id"] = cur.lastrowid
                session["user_name"] = name
            flash("Your FoodAI account is ready!", "success")
            return redirect(url_for("dashboard"))
        except sqlite3.IntegrityError:
            flash("That email is already registered. Please log in.", "warning")
    return render_template("auth.html", mode="signup")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        with get_db() as db:
            user = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            return redirect(url_for("dashboard"))
        flash("Email or password is incorrect.", "danger")
    return render_template("auth.html", mode="login")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("index"))

@app.route("/scanner")
@login_required
def scanner():
    return render_template("scanner.html")

@app.route("/analyze", methods=["POST"])
@login_required
def analyze():
    upload = request.files.get("food_image")
    grams = request.form.get("serving_grams", "100")
    try:
        grams = max(25, min(1000, int(grams)))
    except ValueError:
        grams = 100
    if not upload or upload.filename == "":
        flash("Choose a food image first.", "warning")
        return redirect(url_for("scanner"))
    if not allowed_file(upload.filename):
        flash("Please upload a PNG, JPG, JPEG or WEBP image.", "danger")
        return redirect(url_for("scanner"))

    safe_name = secure_filename(upload.filename)
    unique_name = datetime.now().strftime("%Y%m%d%H%M%S%f") + "_" + safe_name
    image_path = UPLOAD_DIR / unique_name
    try:
        image = Image.open(upload.stream).convert("RGB")
        image.thumbnail((1200, 1200))
        image.save(image_path, format="JPEG", quality=88)
    except Exception:
        flash("The uploaded file is not a valid image.", "danger")
        return redirect(url_for("scanner"))

    try:
        classifier = get_classifier()
        predictions = classifier(image, top_k=5)
    except Exception as exc:
        image_path.unlink(missing_ok=True)
        flash(str(exc), "danger")
        return redirect(url_for("scanner"))

    best = predictions[0]
    food = best["label"].replace("_", " ").title()
    confidence = float(best["score"]) * 100
    nutrition = nutrition_for(best["label"], grams)

    with get_db() as db:
        cur = db.execute("""INSERT INTO analyses
            (user_id,image_name,predicted_food,category,confidence,serving_grams,
             calories,protein,carbs,fat,fiber,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (session["user_id"], unique_name, food, nutrition["category"], confidence, grams,
             nutrition["calories"], nutrition["protein"], nutrition["carbs"],
             nutrition["fat"], nutrition["fiber"], datetime.now().isoformat(timespec="seconds"))
        )
        analysis_id = cur.lastrowid

    top_predictions = [
        {"label": p["label"].replace("_", " ").title(), "score": round(float(p["score"]) * 100, 2)}
        for p in predictions
    ]
    return render_template(
        "result.html", food=food, confidence=round(confidence, 2),
        nutrition=nutrition, grams=grams, image_name=unique_name,
        predictions=top_predictions, analysis_id=analysis_id
    )

@app.route("/dashboard")
@login_required
def dashboard():
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM analyses WHERE user_id=? ORDER BY id DESC LIMIT 8",
            (session["user_id"],)
        ).fetchall()
        totals = db.execute("""SELECT COUNT(*) AS count, COALESCE(SUM(calories),0) AS calories,
            COALESCE(SUM(protein),0) AS protein, COALESCE(SUM(carbs),0) AS carbs,
            COALESCE(SUM(fat),0) AS fat FROM analyses WHERE user_id=?""",
            (session["user_id"],)
        ).fetchone()
    return render_template("dashboard.html", rows=rows, totals=totals)

@app.route("/history")
@login_required
def history():
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM analyses WHERE user_id=? ORDER BY id DESC",
            (session["user_id"],)
        ).fetchall()
    return render_template("history.html", rows=rows)

@app.route("/report.csv")
@login_required
def report():
    with get_db() as db:
        rows = db.execute(
            "SELECT predicted_food,category,confidence,serving_grams,calories,protein,carbs,fat,fiber,created_at FROM analyses WHERE user_id=? ORDER BY id DESC",
            (session["user_id"],)
        ).fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Food", "Category", "Confidence %", "Serving g", "Calories kcal", "Protein g", "Carbs g", "Fat g", "Fiber g", "Date"])
    for row in rows:
        writer.writerow(list(row))
    mem = io.BytesIO(output.getvalue().encode("utf-8-sig"))
    mem.seek(0)
    return send_file(mem, mimetype="text/csv", as_attachment=True, download_name="foodai_nutrition_report.csv")

@app.errorhandler(413)
def too_large(_error):
    flash("Image is too large. Please upload an image smaller than 8 MB.", "danger")
    return redirect(url_for("scanner"))

with app.app_context():
    init_db()

if __name__ == "__main__":
    app.run(debug=True)
