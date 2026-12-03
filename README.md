# Predictive-model-for-Car-value-using-RFR
A machine learning web app built with Python, Scikit-Learn, and Streamlit that trains a Random Forest Regressor on a cleaned car dataset to predict used car prices.
# Predictive Model for Car Value Using Random Forest Regression

A machine learning web application built with **Python**, **Scikit-Learn**, and **Streamlit** that trains a **Random Forest Regressor** on a cleaned dataset of over **37,800 used cars** (`cars_data_clean.csv`) to estimate resale market values.

## Project Structure
* **`proml.py`** — Main Streamlit web application handling data preprocessing, Random Forest model training, evaluation metrics, and the interactive prediction interface.
* **`cars_data_clean.csv`** — Cleaned historical dataset containing 37,800+ used car records used to train and test the model.
* **`faqs.txt`** — Frequently Asked Questions reference integrated into the app to guide users through inputs and predictions.
* **`requirements.txt`** — Python dependencies required to run the application.

## Key Features
* **Random Forest Regression Pipeline:** Combines `OneHotEncoder` for categorical vehicle attributes (`body`, `transmission`, `fuel`, `oem`) with a `RandomForestRegressor` for accurate price estimation.
* **Interactive Prediction UI:** Built with Streamlit so users can input vehicle specifications (Model Year, Kilometers Driven, Fuel Type, Transmission, Body Type, and Brand) and instantly view predicted car prices.
* **Model Evaluation Metrics:** Displays real-time performance metrics (`R² Score`, `MAE`, and `RMSE`) evaluated on a holdout test split.
* **Built-in User Guide:** Includes an FAQ section powered by `faqs.txt` for quick answers on how predictions work.

## How to Run Locally
1. Clone or download this repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit web app:
   ```bash
   python -m streamlit run proml.py
   ```
