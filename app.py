from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request

from train_model import train_and_save, MODEL_PATH, DATA_PATH

app = Flask(__name__)

REQUIRED_COLUMNS = {
    "crop", "state", "area_hectares", "rainfall_mm", "year", "production_tonnes"
}

def get_model():
    if not MODEL_PATH.exists():
        train_and_save()
    return joblib.load(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    metrics = None

    try:
        model = get_model()
        metrics = joblib.load(MODEL_PATH.with_name("metrics.joblib"))
    except Exception as exc:
        model = None
        error = f"Model setup error: {exc}"

    if request.method == "POST" and model is not None:
        try:
            crop = request.form["crop"]
            state = request.form["state"]
            area = float(request.form["area_hectares"])
            rainfall = float(request.form["rainfall_mm"])
            year = int(request.form["year"])

            if area <= 0 or rainfall < 0:
                raise ValueError("Area must be greater than zero and rainfall cannot be negative.")

            sample = pd.DataFrame([{
                "crop": crop,
                "state": state,
                "area_hectares": area,
                "rainfall_mm": rainfall,
                "year": year
            }])
            value = float(model.predict(sample)[0])
            prediction = max(0, value)
        except (KeyError, ValueError) as exc:
            error = str(exc) or "Please check the values you entered."

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        metrics=metrics
    )

if __name__ == "__main__":
    app.run(debug=True)
