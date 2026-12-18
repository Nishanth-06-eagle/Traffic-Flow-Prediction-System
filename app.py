from pathlib import Path
import os
import pandas as pd

from flask import (
    Flask, render_template, request, jsonify,
    redirect, url_for, flash, send_file
)
from werkzeug.utils import secure_filename

from src.traffic_engine import (
    TrafficEngine, REQUIRED_COLUMNS, generate_demo_data
)


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
UPLOAD_DIR = ROOT / "uploads"
REPORT_DIR = ROOT / "reports"

DATA_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "traffic_history.csv"
ALLOWED_EXTENSIONS = {"csv"}

app = Flask(__name__)
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY", "change-this-local-development-key"
)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


# --------------------------------------------------
# INITIALIZE MACHINE LEARNING ENGINE
# --------------------------------------------------
engine = TrafficEngine()


def load_engine():
    if not DATA_PATH.exists():
        generate_demo_data(2600).to_csv(DATA_PATH, index=False)

    training_data = pd.read_csv(DATA_PATH)
    engine.fit(training_data)


load_engine()


def allowed_file(filename):
    return (
        bool(filename)
        and "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------
@app.route("/")
def dashboard():
    return render_template(
        "index.html",
        active="dashboard",
        metrics=engine.dashboard_metrics()
    )


# --------------------------------------------------
# TRAFFIC PREDICTION
# --------------------------------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    result = None
    selected_time = "Morning Peak"

    if request.method == "POST":
        try:
            selected_time = request.form.get("time_of_day", "Morning Peak")
            valid_times = ["Morning Peak", "Midday", "Evening Peak", "Night"]
            if selected_time not in valid_times:
                raise ValueError("Invalid time-of-day selection.")

            payload = {
                "vehicle_count": float(request.form["vehicle_count"]),
                "avg_speed_kmph": float(request.form["avg_speed_kmph"]),
                "weather": request.form["weather"],
                "road_type": request.form["road_type"],
                "time_of_day": selected_time,
            }

            result = engine.predict_one(payload)
            if isinstance(result, dict):
                result["selected_time"] = selected_time

        except (KeyError, TypeError, ValueError) as exc:
            flash(f"Could not generate prediction: {exc}", "error")
        except Exception as exc:
            app.logger.exception("Prediction failed")
            flash(f"Could not generate prediction: {exc}", "error")

    return render_template(
        "predict.html",
        active="predict",
        result=result,
        selected_time=selected_time
    )


# --------------------------------------------------
# JSON PREDICTION API
# --------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        payload = request.get_json(force=True)
        result = engine.predict_one(payload)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


# --------------------------------------------------
# ANALYTICS
# --------------------------------------------------
@app.route("/analytics")
def analytics():
    return render_template(
        "analytics.html",
        active="analytics",
        charts=engine.chart_data(),
        metrics=engine.dashboard_metrics()
    )


# --------------------------------------------------
# MACHINE-LEARNING MODEL EVALUATION
# --------------------------------------------------
@app.route("/models")
def models():
    return render_template(
        "models.html",
        active="models",
        evaluation=engine.evaluation,
        markov=engine.markov_summary()
    )


# --------------------------------------------------
# DATASET MANAGEMENT
# --------------------------------------------------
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
            # Fit first; only save the new dataset after validation/training succeeds.
            engine.fit(candidate)
            candidate.to_csv(DATA_PATH, index=False)
            flash(
                f"Dataset loaded successfully: {len(candidate):,} rows. Models retrained.",
                "success"
            )
        except Exception as exc:
            app.logger.exception("Dataset upload failed")
            flash(f"Dataset not accepted: {exc}", "error")
        finally:
            if path.exists():
                path.unlink()

        return redirect(url_for("dataset"))

    return render_template(
        "dataset.html",
        active="dataset",
        preview=engine.data.head(12).to_dict(orient="records"),
        columns=list(engine.data.columns),
        row_count=len(engine.data),
        required=REQUIRED_COLUMNS
    )


# --------------------------------------------------
# DOWNLOAD DATASET
# --------------------------------------------------
@app.route("/download-data")
def download_data():
    if not DATA_PATH.exists():
        flash("Dataset file not found.", "error")
        return redirect(url_for("dataset"))

    return send_file(
        DATA_PATH,
        as_attachment=True,
        download_name="traffic_history.csv"
    )


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------
@app.route("/about")
def about():
    return render_template("about.html", active="about")


# --------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------
@app.errorhandler(404)
def page_not_found(_error):
    return "Page not found.", 404


@app.errorhandler(413)
def file_too_large(_error):
    flash("Uploaded file is too large. Maximum size is 12 MB.", "error")
    return redirect(url_for("dataset"))


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
