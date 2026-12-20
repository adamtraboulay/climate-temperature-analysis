from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_PATH = DATA_DIR / "climate_change_dataset.csv"
CLEAN_PATH = DATA_DIR / "climate_change_cleaned.csv"

TARGET = "Avg Temperature (°C)"
NUMERIC_FEATURES = [
    "Year",
    "CO2 Emissions (Tons/Capita)",
    "Rainfall (mm)",
    "Population",
    "Renewable Energy (%)",
    "Forest Area (%)",
]
LATITUDE = "Latitude"
CATEGORICAL_FEATURES = ["Country"]
FEATURES = NUMERIC_FEATURES + [LATITUDE] + CATEGORICAL_FEATURES
COLUMNS = ["Year", "Country", TARGET, *NUMERIC_FEATURES[1:], LATITUDE]
SPLIT_YEAR = 2018

MISSING_TOKENS = ["", "NA", "N/A", "na", "n/a", "NULL", "null", "None", "none", "-"]
VALID_RANGES = {
    "Year": (2000, 2023),
    "Population": (0, np.inf),
    "Rainfall (mm)": (0, np.inf),
    "CO2 Emissions (Tons/Capita)": (0, np.inf),
    "Renewable Energy (%)": (0, 100),
    "Forest Area (%)": (0, 100),
    "Latitude": (-90, 90),
}


def load_raw(path=RAW_PATH):
    return pd.read_csv(path)


def load_clean(path=CLEAN_PATH):
    return pd.read_csv(path)


def clean(raw):
    data = raw.copy()
    data.columns = data.columns.str.strip()

    missing_columns = sorted(set(COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Expected columns not found: {missing_columns}")

    data["Country"] = data["Country"].astype("string").str.strip()
    data = data.replace(MISSING_TOKENS, np.nan)

    for column in COLUMNS:
        if column != "Country":
            data[column] = pd.to_numeric(
                data[column].astype("string").str.replace(",", "", regex=False),
                errors="coerce",
            )

    return (
        data[COLUMNS]
        .drop_duplicates()
        .dropna(subset=[TARGET])
        .reset_index(drop=True)
    )


def out_of_range_counts(data):
    return pd.Series(
        {
            column: int((data[column].notna() & ~data[column].between(low, high)).sum())
            for column, (low, high) in VALID_RANGES.items()
        },
        name="Out-of-range rows",
    )


def iqr_outlier_counts(data):
    counts = {}
    for column in COLUMNS:
        if column in ("Year", "Country"):
            continue
        q1, q3 = data[column].quantile([0.25, 0.75])
        spread = 1.5 * (q3 - q1)
        counts[column] = int(((data[column] < q1 - spread) | (data[column] > q3 + spread)).sum())
    return pd.Series(counts, name="IQR outliers")


def split_by_year(data, split_year=SPLIT_YEAR):
    is_train = data["Year"] <= split_year
    return data.loc[is_train].copy(), data.loc[~is_train].copy()


def build_model(use_country=True):
    transformers = [
        ("num", StandardScaler(), NUMERIC_FEATURES),
        # Distance from the equator drives temperature in both hemispheres.
        ("lat", Pipeline([("abs", FunctionTransformer(np.abs, feature_names_out="one-to-one")), ("scale", StandardScaler())]), [LATITUDE]),
    ]
    if use_country:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES)
        )
    preprocessing = ColumnTransformer(transformers)
    return Pipeline([("preprocess", preprocessing), ("regress", LinearRegression())])


def regression_metrics(actual, predicted):
    return {
        "MAE (°C)": mean_absolute_error(actual, predicted),
        "RMSE (°C)": root_mean_squared_error(actual, predicted),
        "R²": r2_score(actual, predicted),
    }


def fit_and_evaluate(data, split_year=SPLIT_YEAR):
    train, test = split_by_year(data, split_year)
    models = {
        "Linear regression": build_model(),
        "Linear regression, no country": build_model(use_country=False),
        "Training-mean baseline": DummyRegressor(strategy="mean"),
    }
    results = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train[TARGET])
        results[name] = regression_metrics(test[TARGET], model.predict(test[FEATURES]))
    return models, pd.DataFrame(results).T.rename_axis("Model")


def eta_squared(data, group=CATEGORICAL_FEATURES[0], value=TARGET):
    groups = data.groupby(group)[value]
    overall = data[value].mean()
    between = (groups.count() * (groups.mean() - overall) ** 2).sum()
    total = ((data[value] - overall) ** 2).sum()
    return between / total


def leave_one_country_out(data):
    """Score each model on countries it never saw during training."""
    models = {
        "Linear regression, no country": build_model(use_country=False),
        "Training-mean baseline": DummyRegressor(strategy="mean"),
    }
    results = {}
    for name, model in models.items():
        predicted = cross_val_predict(
            model, data[FEATURES], data[TARGET], groups=data["Country"], cv=LeaveOneGroupOut()
        )
        results[name] = regression_metrics(data[TARGET], predicted)
    return pd.DataFrame(results).T.rename_axis("Model")
