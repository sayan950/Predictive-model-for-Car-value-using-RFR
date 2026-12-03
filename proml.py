import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="CarDekho Price Estimator",
    page_icon="🚗",
    layout="wide",
)

DATA_PATH = "cars_data_clean.csv"
FEATURES = ["myear", "km", "body", "transmission", "fuel", "oem"]
NUMERIC = ["myear", "km"]
CATEGORICAL = ["body", "transmission", "fuel", "oem"]


def calculate_hybrid_depreciation(original_price, year_input, km_input, raw_ml_price):
    """Blend the age/mileage rule estimate with the ML price prediction."""
    if year_input < 1995:
        age_reduction_pct = 0.75
    elif year_input < 2005:
        age_reduction_pct = 0.65
    elif year_input < 2012:
        age_reduction_pct = 0.51
    elif year_input < 2018:
        age_reduction_pct = 0.41
    elif year_input < 2023:
        age_reduction_pct = 0.21
    elif year_input <= 2024:
        age_reduction_pct = 0.18
    elif year_input == 2025:
        age_reduction_pct = 0.13
    else:
        age_reduction_pct = 0.08

    if km_input > 250000:
        km_reduction_pct = 0.70
    elif km_input > 150000:
        km_reduction_pct = 0.65
    elif km_input > 100000:
        km_reduction_pct = 0.59
    elif km_input > 50000:
        km_reduction_pct = 0.52
    elif km_input > 20000:
        km_reduction_pct = 0.47
    elif km_input > 10000:
        km_reduction_pct = 0.45
    elif km_input > 5000:
        km_reduction_pct = 0.33
    elif km_input > 1000:
        km_reduction_pct = 0.20
    elif km_input > 200:
        km_reduction_pct = 0.10
    else:
        km_reduction_pct = 0.03

    total_reduction_pct = min(0.95, age_reduction_pct + km_reduction_pct)
    rule_based_price = original_price * (1.0 - total_reduction_pct)
    estimated_price = (rule_based_price * 0.70) + (max(0.0, raw_ml_price) * 0.30)
    estimated_price = max(original_price * 0.05, estimated_price)
    return total_reduction_pct, estimated_price


st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
        color: #f5f7fb;
    }
    .block-container {
        padding-top: 1.5rem;
        max-width: 1300px;
    }
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #102a43, #176b87);
        color: #ffffff;
        margin-bottom: 1rem;
    }
    .hero h1 {
        color: #ffffff !important;
        margin-bottom: 0.25rem;
    }
    .hero p {
        color: #e5f4fb !important;
        margin-bottom: 0;
    }
    div[data-testid="stMetric"] {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
        padding: 1rem !important;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] label p,
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] *,
    div[data-testid="stMetricDelta"] {
        color: #ffffff !important;
    }
    div[data-testid="stAlert"] {
        border-radius: 10px;
    }
    div[data-testid="stAlert"] p {
        color: inherit;
    }
    </style>
    <div class="hero">
        <h1>🚗 CarDekho Price Estimator</h1>
        <p>Estimate a used car's resale listing price using a Random Forest regression model trained on the provided dataset.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading the CarDekho dataset...")
def load_data(path):
    usecols = {"myear", "body", "transmission", "fuel", "km", "oem", "model", "listed_price"}
    df = pd.read_csv(path, usecols=lambda column: column.strip().lower() in usecols)
    df.columns = df.columns.str.strip().str.lower()
    if "listed_price" not in df.columns:
        raise ValueError("The CSV must contain a 'listed_price' column.")
    df = df.rename(columns={"listed_price": "price"})
    needed = ["myear", "km", "body", "transmission", "fuel", "oem", "price"]
    missing = [column for column in needed if column not in df.columns]
    if missing:
        raise ValueError("Missing required CSV columns: " + ", ".join(missing))
    # Keep model for the dataset preview when available, but do not use it as a model feature.
    preview_columns = needed[:-1] + (["model"] if "model" in df.columns else []) + ["price"]
    df = df[preview_columns].copy()
    for column in ["myear", "km", "price"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in CATEGORICAL + (["model"] if "model" in df.columns else []):
        df[column] = df[column].fillna("Unknown").astype(str).str.strip()
        df.loc[df[column].isin(["", "nan", "None"]), column] = "Unknown"
    df = df.dropna(subset=["myear", "km", "price"])
    df = df[(df["price"] >= 20000) & (df["price"] <= df["price"].quantile(0.995))]
    df = df[(df["myear"] >= 1980) & (df["myear"] <= 2026) & (df["km"] >= 0)]
    if df.empty:
        raise ValueError("No usable rows remain after cleaning the CSV.")
    return df


@st.cache_resource(show_spinner="Training the model on the dataset (first load can take a little while)...")
def train_model(_data):
    data = _data
    X = data[FEATURES]
    y = data["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), NUMERIC),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", preprocess),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=22,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    test_predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, test_predictions)
    rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
    r2 = r2_score(y_test, test_predictions)
    model.fit(X, y)
    return model, {"mae": mae, "rmse": rmse, "r2": r2, "rows": len(data)}


if not os.path.exists(DATA_PATH):
    st.error(f"Can't find **{DATA_PATH}**. Put this CSV in the same folder as `app.py`.")
    st.stop()

try:
    data = load_data(DATA_PATH)
    model, metrics = train_model(data)
except Exception as exc:
    st.error(f"Could not load/train the model: {exc}")
    st.stop()

st.caption(
    f"Dataset ready: {metrics['rows']:,} usable car listings. "
    "Target: `listed_price` (the used-car listing price in the CSV)."
)

left, right = st.columns([1.1, 0.9], gap="large")
with left:
    st.subheader("Enter car details")
    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        # Offer current and recent years even if the CSV has no listings for them.
        earliest_year = max(1980, int(data["myear"].min()))
        available_years = list(range(2026, earliest_year - 1, -1))
        year = c1.selectbox("Manufacturing year", available_years, index=0)
        km = c2.number_input(
            "Kilometres driven", min_value=0, max_value=1_000_000, value=60000, step=5000
        )
        original_price = c1.number_input(
            "Original purchase price (₹)",
            min_value=20000,
            max_value=100000000,
            value=1000000,
            step=50000,
        )
        brands = sorted(data["oem"].unique())
        brand = c1.selectbox(
            "Brand / manufacturer",
            brands,
            index=brands.index("maruti") if "maruti" in brands else 0,
        )
        bodies = sorted(data["body"].unique())
        body = c1.selectbox(
            "Body type", bodies, index=bodies.index("hatchback") if "hatchback" in bodies else 0
        )
        fuels = sorted(data["fuel"].unique())
        fuel = c2.selectbox(
            "Fuel type", fuels, index=fuels.index("petrol") if "petrol" in fuels else 0
        )
        transmissions = sorted(data["transmission"].unique())
        transmission = c1.selectbox(
            "Transmission",
            transmissions,
            index=transmissions.index("manual") if "manual" in transmissions else 0,
        )
        submitted = st.form_submit_button(
            "Estimate resale price", type="primary", use_container_width=True
        )

with right:
    st.subheader("Model performance")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"₹{metrics['mae']:,.0f}")
    m2.metric("RMSE", f"₹{metrics['rmse']:,.0f}")
    m3.metric("R² score", f"{metrics['r2']:.2f}")
    st.info(
        "These scores are measured on a held-out test split before the model is refitted "
        "on the full dataset. They describe dataset performance, not a guaranteed market price."
    )
    st.markdown("#### How it works")
    st.write("1. Reads and cleans the CSV.")
    st.write("2. Trains a Random Forest regression pipeline.")
    st.write("3. Uses car age, mileage, brand, fuel and body/transmission details to estimate the listed price.")

if submitted:
    row = pd.DataFrame(
        [
            {
                "myear": int(year),
                "km": float(km),
                "body": body,
                "transmission": transmission,
                "fuel": fuel,
                "oem": brand,
            }
        ]
    )
    raw_ml_prediction = float(model.predict(row[FEATURES])[0])
    depreciation_pct, prediction = calculate_hybrid_depreciation(
        float(original_price), int(year), float(km), raw_ml_prediction
    )
    st.divider()
    st.subheader("Estimated used-car price")
    st.markdown(
        f"""
        <div style="background:#1e293b; border:1px solid #334155;
                    border-radius:12px; padding:20px; color:#ffffff;">
            <div style="font-size:14px; color:#cbd5e1;">Estimated current price</div>
            <div style="font-size:32px; font-weight:700; color:#ffffff;">
                ₹{max(0, prediction):,.0f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        f"Car: {int(year)} {brand.title()} · {km:,.0f} km · "
        f"{fuel.title()} · {transmission.title()}"
    )
    st.caption(
        f"Original purchase price: ₹{original_price:,.0f} · "
        f"Rule-based depreciation: {depreciation_pct:.0%}"
    )
    st.warning(
        "This is an approximate hybrid estimate: 70% age/mileage depreciation rules and "
        "30% ML prediction. It is not a certified valuation; condition, ownership, location, "
        "service history and market demand also affect resale price."
    )

with st.expander("Dataset details"):
    st.write(
        "The target column is `listed_price`, because the uploaded CSV does not contain a "
        "`selling_price` column. The app intentionally excludes `listed_price` from the input "
        "features to avoid feeding the answer into the model. The car model is shown in the preview, "
        "but is not required as a prediction input because the dataset has inconsistent model coverage by brand."
    )
    st.dataframe(
    data.head(10),
    use_container_width=True,
    key="dataset_preview"
)
