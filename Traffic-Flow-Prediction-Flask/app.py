from pathlib import Path
import os
import pandas as pd
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from werkzeug.utils import secure_filename
from src.traffic_engine import TrafficEngine, REQUIRED_COLUMNS, generate_demo_data

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
UPLOAD_DIR = ROOT / "uploads"
REPORT_DIR = ROOT / "reports"
UPLOAD_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-local-development-key")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
ALLOWED_EXTENSIONS = {"csv"}

engine = TrafficEngine()
DATA_PATH = DATA_DIR / "traffic_history.csv"

def load_engine():
    if not DATA_PATH.exists():
        generate_demo_data(2600).to_csv(DATA_PATH, index=False)
    df = pd.read_csv(DATA_PATH)
    engine.fit(df)

load_engine()

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/")
def dashboard():
    return render_template("index.html", active="dashboard", metrics=engine.dashboard_metrics())

@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    result = None
    if request.method == "POST":
        try:
            payload = {
                "vehicle_count": float(request.form["vehicle_count"]),
                "avg_speed_kmph": float(request.form["avg_speed_kmph"]),
                "weather": request.form["weather"],
                "road_type": request.form["road_type"],
                "time_of_day": request.form["time_of_day"],
            }
            result = engine.predict_one(payload)
        except Exception as exc:
            flash(f"Could not generate prediction: {exc}", "error")
    return render_template("predict.html", active="predict", result=result)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        payload = request.get_json(force=True)
        return jsonify(engine.predict_one(payload))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.route("/analytics")
def analytics():
    return render_template("analytics.html", active="analytics",
                           charts=engine.chart_data(), metrics=engine.dashboard_metrics())

@app.route("/models")
def models():
    return render_template("models.html", active="models", evaluation=engine.evaluation,
                           markov=engine.markov_summary())

@app.route("/dataset", methods=["GET", "POST"])
def dataset():
    if request.method == "POST":
        upload = request.files.get("dataset")
        if not upload or not upload.filename or not allowed_file(upload.filename):
            flash("Choose a CSV file to upload.", "error")
            return redirect(url_for("dataset"))
        filename = secure_filename(upload.filename)
        path = UPLOAD_DIR / filename
        upload.save(path)
        try:
            candidate = pd.read_csv(path)
            engine.fit(candidate)
            candidate.to_csv(DATA_PATH, index=False)
            flash(f"Dataset loaded successfully: {len(candidate):,} rows. Models retrained.", "success")
        except Exception as exc:
            flash(f"Dataset not accepted: {exc}", "error")
        finally:
            if path.exists():
                path.unlink()
        return redirect(url_for("dataset"))
    return render_template("dataset.html", active="dataset",
                           preview=engine.data.head(12).to_dict(orient="records"),
                           columns=list(engine.data.columns), row_count=len(engine.data),
                           required=REQUIRED_COLUMNS)

@app.route("/download-data")
def download_data():
    return redirect(url_for("static", filename="../data/traffic_history.csv"))

@app.route("/about")
def about():
    return render_template("about.html", active="about")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
