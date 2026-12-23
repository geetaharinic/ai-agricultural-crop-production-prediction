# AI Agricultural Crop Production Prediction

A beginner-friendly Flask + machine-learning starter project. It trains a Random Forest regression pipeline using crop, state, cultivated area, rainfall, and year to estimate production.

## Important data note
`data/crop_production_sample.csv` is **synthetic practice data**, created only to demonstrate the workflow. It is not official agricultural data and must not be used for real-world decisions or claimed as measured research. Replace it with a reliable dataset before reporting real performance.

## Setup (Windows PowerShell)

1. Extract the ZIP and open the extracted `AI_Agricultural_Crop_Prediction` folder in VS Code.
2. Create a virtual environment:
   `py -m venv .venv`
3. Activate it:
   `.\.venv\Scripts\Activate.ps1`
4. Install dependencies:
   `python -m pip install -r requirements.txt`
5. Train and evaluate the model:
   `python train_model.py`
6. Start the web app:
   `python app.py`
7. Open `http://127.0.0.1:5000` in your browser.

The app also trains the model automatically on its first launch if no saved model exists.

## Project files
- `app.py` — Flask web application and prediction route
- `train_model.py` — data loading, preprocessing, model training, evaluation, and saving
- `data/crop_production_sample.csv` — synthetic practice dataset
- `templates/index.html` — prediction form and results page
- `requirements.txt` — Python dependencies

## Learning sequence
1. Run the starter project.
2. Understand the CSV and features/target.
3. Learn the train/test split and preprocessing pipeline.
4. Evaluate MAE and R-squared.
5. Replace synthetic data with a verified dataset.
6. Improve the model and document limitations.
