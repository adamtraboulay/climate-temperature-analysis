import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import climate

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def data():
    return climate.clean(climate.load_raw())


def test_clean_matches_committed_csv(data):
    committed = climate.load_clean()
    assert committed.columns.tolist() == climate.COLUMNS
    pd.testing.assert_frame_equal(
        data.astype(committed.dtypes.to_dict()), committed, check_dtype=False
    )


def test_clean_handles_messy_input():
    raw = pd.DataFrame({column: ["1", "1"] for column in climate.COLUMNS})
    raw["Country"] = [" UK ", " UK "]
    raw.loc[2] = raw.loc[0]
    raw.loc[3] = {**raw.loc[0].to_dict(), climate.TARGET: "N/A", "Country": "USA"}
    raw.loc[4] = {**raw.loc[0].to_dict(), "Population": "1,234", "Country": "Japan"}

    cleaned = climate.clean(raw)

    assert cleaned["Country"].tolist() == ["UK", "Japan"]
    assert cleaned["Population"].tolist() == [1, 1234]
    assert cleaned[climate.TARGET].notna().all()


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError, match="Expected columns"):
        climate.clean(pd.DataFrame({"Year": [2000]}))


def test_data_quality(data):
    assert len(data) == 360
    assert not data.duplicated(["Country", "Year"]).any()
    assert data.isna().sum().sum() == 0
    assert climate.out_of_range_counts(data).sum() == 0


def test_split_keeps_country_years_apart(data):
    train, test = climate.split_by_year(data)
    assert len(train) + len(test) == len(data)
    assert train["Year"].max() <= climate.SPLIT_YEAR < test["Year"].min()
    assert set(test["Country"]) <= set(train["Country"])


def test_reported_results_are_reproducible(data):
    models, results = climate.fit_and_evaluate(data)
    assert results.loc["Linear regression", "MAE (°C)"] == pytest.approx(0.360, abs=1e-3)
    assert results.loc["Linear regression, no country", "MAE (°C)"] == pytest.approx(2.650, abs=1e-3)
    assert results.loc["Training-mean baseline", "MAE (°C)"] == pytest.approx(7.178, abs=1e-3)
    assert climate.eta_squared(data) == pytest.approx(0.9971, abs=1e-4)


def test_unseen_country_results(data):
    results = climate.leave_one_country_out(data)
    assert results.loc["Linear regression, no country", "R²"] == pytest.approx(0.223, abs=1e-3)
    assert results.loc["Training-mean baseline", "R²"] < 0


def test_prediction_is_finite_for_unseen_country(data):
    models, _ = climate.fit_and_evaluate(data)
    row = data[climate.FEATURES].iloc[[0]].assign(Country="Atlantis")
    assert np.isfinite(models["Linear regression"].predict(row)).all()


def test_app_eda_page_renders():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not app.exception
    app.selectbox[0].select("Brazil").run()
    assert not app.exception
    assert "Brazil" in app.caption[-1].value


def test_app_prediction_page_predicts():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    app.sidebar.radio[0].set_value("Prediction").run()
    app.button[0].click().run()
    assert not app.exception
    predicted = app.metric[0].value
    assert predicted.endswith("°C")
    assert math.isfinite(float(predicted.split()[0]))
