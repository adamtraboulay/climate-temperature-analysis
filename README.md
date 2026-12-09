# Can Climate Indicators Predict a Country's Average Temperature?

An end-to-end data science project: data cleaning, exploratory analysis, a regression model evaluated against a baseline, and an interactive Streamlit app.

**Result:** on held-out years, a multiple linear regression using nine environmental, climate, and demographic predictors did **not** beat a model that always predicts the average temperature. The main takeaway is about method. A leakage-free, time-based evaluation against a baseline showed that the dataset carries almost no signal, a result an unchecked model score could easily have hidden.

![Model evaluation: predictions cluster near 20 °C and the regression does not beat the baseline](images/model_evaluation.png)

## Results

Trained on 784 rows from 2000–2018 and tested on 216 rows from 2019–2023:

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| Multiple linear regression | 7.32 | 8.40 | −0.037 |
| Training-mean baseline | 7.23 | 8.25 | 0.000 |

- Every numerical predictor has a near-zero correlation with temperature (all |r| < 0.07).
- Country explains only 0.74 % of the variation in temperature. The UK and Brazil average within 2.4 °C of each other.
- Training R² is 0.022, so the model is not overfitting. There is simply very little to learn.
- 922 of the 1,000 rows share a country and year with another row but report different temperatures, so the meaning of a row is unclear.

Together, these point to a dataset that is likely synthetic and lacks the real drivers of temperature, such as latitude, elevation, and season.

![Temperature distributions overlap almost completely across countries](images/temperature_by_country.png)

## Approach

1. **Cleaning** (`climate.clean`): trim labels, convert placeholder strings to missing values, coerce numeric columns, drop exact duplicates and rows with no target. Values are flagged for review rather than silently deleted.
2. **EDA:** distributions, country comparisons, Pearson and Spearman correlations, the trend over time, and the share of variance explained by country (η²).
3. **Modeling:** a scikit-learn `Pipeline` with `StandardScaler` and `OneHotEncoder` feeding `LinearRegression`.
   - The data are split by **time**, not at random. Because of the repeated country-year rows, a random split would leak near-duplicate rows into the test set.
   - Preprocessing is fit on training data only.
   - The model is compared against a `DummyRegressor` baseline.
4. **App:** a two-page Streamlit app. The EDA page has interactive charts, and the Prediction page has a form that runs the trained pipeline.

## Project structure

```
├── analysis.ipynb          Full analysis: cleaning → EDA → modeling → conclusions
├── app.py                  Streamlit app (EDA + Prediction pages)
├── climate.py              Shared cleaning, splitting, and modeling code
├── data/
│   ├── climate_change_dataset.csv   Raw data
│   └── climate_change_cleaned.csv   Output of climate.clean
├── images/                 Figures used in this README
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

The tests check that the cleaning reproduces the committed CSV, that no country-year appears in both the train and test sets, and that the reported metrics are reproducible. They also render both app pages headlessly with Streamlit's `AppTest`.

## Limitations and next steps

- The dataset's original source could not be verified, so the results describe this dataset rather than real-world climate.
- Next, this analysis could be rerun on verified climate data (for example from the World Bank or NOAA) with geographic features. Regularized and tree-based models could then be compared against the same baseline and time-based split.
