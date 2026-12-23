from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "crop_production_sample.csv"
MODEL_PATH = ROOT / "crop_prediction_model.joblib"

FEATURES = ["crop", "state", "area_hectares", "rainfall_mm", "year"]
TARGET = "production_tonnes"

def train_and_save():
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES]
    y = data[TARGET]

    categorical = ["crop", "state"]
    numerical = ["area_hectares", "rainfall_mm", "year"]

    preprocessing = ColumnTransformer(
        transformers=[
            ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numbers", "passthrough", numerical)
        ]
    )

    pipeline = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", RandomForestRegressor(n_estimators=150, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 2),
        "r2": round(float(r2_score(y_test, predictions)), 3),
        "test_rows": int(len(X_test))
    }

    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(metrics, ROOT / "metrics.joblib")
    print("Model trained and saved.")
    print(f"Mean Absolute Error: {metrics['mae']} tonnes")
    print(f"R-squared: {metrics['r2']}")
    print(f"Test records: {metrics['test_rows']}")
    return pipeline, metrics

if __name__ == "__main__":
    train_and_save()
