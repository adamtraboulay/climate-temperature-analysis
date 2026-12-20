# Can Climate Indicators Predict a Country's Average Temperature?

An end-to-end data science project: building a dataset from public sources, cleaning, exploratory analysis, a regression model evaluated against a baseline, and an interactive Streamlit app.

**Result:** on held-out years, a linear regression predicts each country's annual temperature to within 0.36 °C (R² 0.997), against 7.2 °C for a constant-guess baseline. Most of that accuracy comes from knowing the country. Without the country label, the climate indicators still reach R² 0.89, mainly through distance from the equator. For countries the model has never seen, accuracy falls to R² 0.22.

![Model evaluation: predictions track actual temperatures, far better than the baseline](images/model_evaluation.png)

## Results

Trained on 285 country-years from 2000–2018 and tested on 75 from 2019–2023:

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| Linear regression | 0.36 | 0.47 | 0.997 |
| Linear regression, no country | 2.65 | 2.93 | 0.889 |
| Training-mean baseline | 7.18 | 8.81 | −0.003 |

Leave-one-country-out (each country predicted by a model trained on the other 14):

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| Linear regression, no country | 6.30 | 7.87 | 0.223 |
| Training-mean baseline | 7.79 | 9.56 | −0.148 |

- Country explains 99.7 % of the variation in temperature (η²). Year-to-year variation within a country is under 1 °C.
- Distance from the equator is the strongest predictor (r = −0.89).
- CO₂ per capita is negatively correlated with temperature (r = −0.54) because high emitters are mostly northern countries. This is an association, not a causal effect.
- With only 15 countries, cross-country patterns rest on 15 effective data points, which is why generalizing to unseen countries is weak.

![Temperatures differ sharply across countries and vary little within each](images/temperature_by_country.png)

## Data

`data/climate_change_dataset.csv` is built by `scripts/build_dataset.py`, which downloads and merges these public sources into one row per country-year (15 countries, 2000–2023, 360 rows):

| Column | Source |
|---|---|
| Avg Temperature (°C), Rainfall (mm) | Copernicus ERA5 reanalysis, via [Our World in Data](https://ourworldindata.org/grapher/average-monthly-surface-temperature) |
| CO2 Emissions (Tons/Capita), Population | Global Carbon Project, via the [OWID CO₂ dataset](https://github.com/owid/co2-data) |
| Renewable Energy (%) | Energy Institute, via the [OWID energy dataset](https://github.com/owid/energy-data) |
| Forest Area (%) | FAO, via [Our World in Data](https://ourworldindata.org/grapher/forest-area-as-share-of-land-area) |
| Latitude | [Google DSPL country centroids](https://github.com/google/dspl) |

To rebuild it: `python scripts/build_dataset.py` (downloads into `data/sources/`, which is not committed).

An earlier version of this project used a classroom dataset whose columns turned out to be random (the UK and Brazil averaged within 2.4 °C, and every predictor had |r| < 0.07). No model could beat a constant guess on it, so it was replaced with documented data.

## Approach

1. **Cleaning** (`climate.clean`): trim labels, convert placeholder strings to missing values, coerce numeric columns, drop exact duplicates and rows with no target. Values are flagged for review rather than silently deleted.
2. **EDA:** distributions, country comparisons, Pearson and Spearman correlations, the trend over time, and the share of variance explained by country (η²).
3. **Modeling:** a scikit-learn `Pipeline` with `StandardScaler`, absolute latitude, and `OneHotEncoder` feeding `LinearRegression`.
   - The data are split by **time**: train on 2000–2018, test on 2019–2023.
   - A second variant drops Country to test the climate indicators on their own, and a leave-one-country-out evaluation tests unseen countries.
   - Preprocessing is fit on training data only, and every model is compared against a `DummyRegressor` baseline.
4. **App:** a two-page Streamlit app. The EDA page has interactive charts, and the Prediction page has a form that runs the trained pipeline.

## Project structure

```
├── analysis.ipynb          Full analysis: data → cleaning → EDA → modeling → conclusions
├── app.py                  Streamlit app (EDA + Prediction pages)
├── climate.py              Shared cleaning, splitting, and modeling code
├── data/
│   ├── climate_change_dataset.csv   Merged real-world data (built by scripts/build_dataset.py)
│   └── climate_change_cleaned.csv   Output of climate.clean
├── images/                 Figures used in this README
├── scripts/build_dataset.py Downloads public sources and builds the dataset
└── tests/test_climate.py   Tests for cleaning, the split, results, and the app
```

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

jupyter lab analysis.ipynb   # the analysis
streamlit run app.py         # the app
pytest                       # the tests
```

The tests check that the cleaning reproduces the committed CSV, that no country-year appears in both the train and test sets, and that the reported metrics (including leave-one-country-out) are reproducible. They also render both app pages headlessly with Streamlit's `AppTest`.

## Limitations and next steps

- Temperature and rainfall are area averages over each whole country, and latitude is a single centroid, which is crude for countries as large as Russia, Canada, or the USA.
- 15 countries are too few to learn cross-country relationships reliably. The sources cover about 200 countries, so the next step is to widen the sample.
- Other useful features would be elevation, distance to the coast, and area-weighted mean latitude. Regularized and tree-based models could then be compared against the same baseline and splits.
- All relationships are associations across countries and years, not causal effects.
