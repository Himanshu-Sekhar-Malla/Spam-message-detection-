from __future__ import annotations

import csv
import io
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import joblib
import pandas as pd
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_sqlalchemy import SQLAlchemy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
UPLOAD_FOLDER = BASE_DIR / "uploads"

UPLOAD_FOLDER.mkdir(exist_ok=True)
INSTANCE_DIR.mkdir(exist_ok=True)
DATASET_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-this-secret-key")
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{INSTANCE_DIR / 'database.db'}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

db = SQLAlchemy(app)


class Admin(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    message = db.Column(db.Text, nullable=False)
    cleaned_message = db.Column(db.Text, nullable=False)
    prediction = db.Column(db.String(20), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    spam_probability = db.Column(db.Float, nullable=False)
    ham_probability = db.Column(db.Float, nullable=False)
    keywords = db.Column(db.Text, nullable=True)
    source = db.Column(db.String(20), default="single")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    prediction_id = db.Column(db.Integer, db.ForeignKey("prediction.id"), nullable=False)
    feedback = db.Column(db.String(20), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


SPAM_KEYWORDS = {
    "free",
    "winner",
    "won",
    "prize",
    "urgent",
    "offer",
    "limited",
    "claim",
    "cash",
    "reward",
    "click",
    "link",
    "otp",
    "verify",
    "loan",
    "guaranteed",
    "congratulations",
    "call now",
    "exclusive",
    "selected",
}

FALLBACK_DATA = [
    ("ham", "Hey, are we meeting after class today?"),
    ("ham", "Please send me the project notes when you are free."),
    ("ham", "Your package has been delivered to the hostel office."),
    ("ham", "Can you call me when you reach home?"),
    ("ham", "The lab starts at 10 AM tomorrow."),
    ("ham", "Don't forget the assignment submission deadline."),
    ("ham", "Let's revise machine learning together tonight."),
    ("spam", "Congratulations! You have won a free cash prize. Claim now."),
    ("spam", "Urgent alert! Verify your bank OTP immediately to avoid account block."),
    ("spam", "Exclusive loan offer approved. Click link to get money today."),
    ("spam", "Winner selected! Call now and claim guaranteed reward."),
    ("spam", "Limited time offer. Get free recharge by clicking this link."),
    ("spam", "You won a prize. Send OTP to receive your reward now."),
]


def preprocess_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\.\S+", " link ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_dataset() -> Tuple[List[str], List[str]]:
    csv_candidates = [DATASET_DIR / "spam.csv", DATASET_DIR / "sms_spam.csv"]
    for csv_path in csv_candidates:
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            normalized = {c.lower().strip(): c for c in df.columns}
            if "label" in normalized and ("message" in normalized or "text" in normalized):
                label_col = normalized["label"]
                text_col = normalized.get("message") or normalized.get("text")
                labels = df[label_col].astype(str).str.lower().str.strip().tolist()
                texts = df[text_col].astype(str).tolist()
                return labels, texts

    labels, texts = zip(*FALLBACK_DATA)
    return list(labels), list(texts)


def train_and_save_model() -> None:
    labels, texts = load_dataset()
    processed = [preprocess_text(text) for text in texts]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    X = vectorizer.fit_transform(processed)

    model = MultinomialNB()
    model.fit(X, labels)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)


def get_model_objects():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        train_and_save_model()

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_message(message: str) -> dict:
    cleaned = preprocess_text(message)
    model, vectorizer = get_model_objects()
    features = vectorizer.transform([cleaned])

    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    class_map = {label: prob for label, prob in zip(model.classes_, probabilities)}

    spam_probability = float(class_map.get("spam", 0.0))
    ham_probability = float(class_map.get("ham", 0.0))
    confidence = max(spam_probability, ham_probability)

    detected_keywords = sorted({kw for kw in SPAM_KEYWORDS if kw in cleaned})

    warning = (
        "This message looks risky. Avoid clicking links or sharing OTP, passwords, or bank details."
        if prediction == "spam"
        else "This message appears safe, but still verify suspicious links, unknown numbers, or urgent requests."
    )

    return {
        "message": message,
        "cleaned": cleaned,
        "prediction": prediction,
        "confidence": confidence,
        "spam_probability": spam_probability,
        "ham_probability": ham_probability,
        "keywords": detected_keywords,
        "warning": warning,
    }


def save_prediction(result: dict, source: str = "single") -> Prediction:
    record = Prediction(
        message=result["message"],
        cleaned_message=result["cleaned"],
        prediction=result["prediction"],
        confidence=result["confidence"],
        spam_probability=result["spam_probability"],
        ham_probability=result["ham_probability"],
        keywords=", ".join(result["keywords"]),
        source=source,
    )
    db.session.add(record)
    db.session.commit()
    return record


def is_admin_logged_in() -> bool:
    return bool(session.get("admin_id"))


@app.context_processor
def inject_helpers():
    return {"is_admin_logged_in": is_admin_logged_in}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    message = request.form.get("message", "").strip()

    if not message:
        flash("Please enter a message to check.", "error")
        return redirect(url_for("index"))

    result = predict_message(message)
    record = save_prediction(result)

    return render_template("result.html", result=result, prediction_id=record.id)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()

    if not message:
        return jsonify({"error": "Message is required."}), 400

    result = predict_message(message)
    record = save_prediction(result, source="api")
    result["prediction_id"] = record.id

    return jsonify(result)


@app.route("/bulk", methods=["POST"])
def bulk_check():
    file = request.files.get("csv_file")

    if not file or not file.filename:
        flash("Please upload a CSV file.", "error")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    if not filename.lower().endswith(".csv"):
        flash("Only CSV files are allowed.", "error")
        return redirect(url_for("index"))

    content = file.read().decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(content))
    rows = []

    for row in reader:
        message = row.get("message") or row.get("text") or next(iter(row.values()), "")
        if not message:
            continue

        result = predict_message(message)
        save_prediction(result, source="bulk")
        rows.append(result)

    if not rows:
        flash("No valid message column found. Use a CSV with 'message' or 'text'.", "error")
        return redirect(url_for("index"))

    return render_template("bulk_results.html", rows=rows)


@app.route("/feedback/<int:prediction_id>", methods=["POST"])
def submit_feedback(prediction_id: int):
    value = request.form.get("feedback", "").strip().lower()

    if value not in {"correct", "incorrect"}:
        flash("Invalid feedback value.", "error")
        return redirect(url_for("index"))

    prediction = Prediction.query.get_or_404(prediction_id)
    feedback = Feedback(prediction_id=prediction.id, feedback=value)
    db.session.add(feedback)
    db.session.commit()

    flash("Thanks for your feedback.", "success")
    return redirect(url_for("history" if is_admin_logged_in() else "index"))


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        admin = Admin.query.filter_by(username=username).first()

        if admin and check_password_hash(admin.password_hash, password):
            session["admin_id"] = admin.id
            session["admin_username"] = admin.username
            flash("Login successful.", "success")
            return redirect(url_for("dashboard"))

        flash("Invalid username or password.", "error")

    return render_template("admin_login.html")


@app.route("/admin/logout")
def admin_logout():
    session.clear()
    flash("Logged out successfully.", "success")
    return redirect(url_for("index"))


@app.route("/admin/dashboard")
def dashboard():
    if not is_admin_logged_in():
        return redirect(url_for("admin_login"))

    total = Prediction.query.count()
    spam_count = Prediction.query.filter_by(prediction="spam").count()
    ham_count = Prediction.query.filter_by(prediction="ham").count()
    recent_predictions = Prediction.query.order_by(Prediction.created_at.desc()).limit(8).all()

    keyword_counter = Counter()
    for row in Prediction.query.filter(Prediction.keywords.isnot(None)).all():
        for keyword in [k.strip() for k in (row.keywords or "").split(",") if k.strip()]:
            keyword_counter[keyword] += 1

    top_keywords = keyword_counter.most_common(6)
    correct_feedback = Feedback.query.filter_by(feedback="correct").count()
    incorrect_feedback = Feedback.query.filter_by(feedback="incorrect").count()

    return render_template(
        "dashboard.html",
        total=total,
        spam_count=spam_count,
        ham_count=ham_count,
        recent_predictions=recent_predictions,
        top_keywords=top_keywords,
        correct_feedback=correct_feedback,
        incorrect_feedback=incorrect_feedback,
    )


@app.route("/admin/history")
def history():
    if not is_admin_logged_in():
        return redirect(url_for("admin_login"))

    predictions = Prediction.query.order_by(Prediction.created_at.desc()).all()
    return render_template("history.html", predictions=predictions)


@app.route("/admin/retrain", methods=["POST"])
def retrain_model():
    if not is_admin_logged_in():
        return redirect(url_for("admin_login"))

    train_and_save_model()
    flash("Model retrained successfully using the available dataset.", "success")
    return redirect(url_for("dashboard"))


@app.route("/about")
def about():
    return render_template("about.html")


def init_db() -> None:
    db.create_all()
    if not Admin.query.filter_by(username="admin").first():
        admin = Admin(username="admin", password_hash=generate_password_hash("admin123"))
        db.session.add(admin)
        db.session.commit()

with app.app_context():
    init_db()
    get_model_objects()


if __name__ == "__main__":
    app.run(debug=True)