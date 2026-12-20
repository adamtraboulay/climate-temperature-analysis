import altair as alt
import pandas as pd
import streamlit as st

from climate import (
    FEATURES,
    LATITUDE,
    NUMERIC_FEATURES,
    SPLIT_YEAR,
    TARGET,
    fit_and_evaluate,
    load_clean,
    split_by_year,
)

ACCENT = "#087E83"
INTEGER_INPUTS = {"Year", "Population"}
LABELS = {"CO2 Emissions (Tons/Capita)": "CO₂ emissions (tons per capita)"}


@st.cache_data
def get_data():
    data = load_clean()
    data["Country"] = data["Country"].str.strip()
    return data


@st.cache_resource
def get_model(data):
    models, results = fit_and_evaluate(data)
    return models["Linear regression"], results.reset_index()


def show_eda(data):
    st.header("Exploratory data analysis")
    st.write(
        "How do recorded temperatures vary across countries and years, "
        "and which measurements are associated with temperature?"
    )

    first_year, last_year = int(data["Year"].min()), int(data["Year"].max())
    observations, countries, coverage = st.columns(3)
    observations.metric("Observations", f"{len(data):,}")
    countries.metric("Countries", data["Country"].nunique())
    coverage.metric("Years covered", f"{first_year}–{last_year}")
    st.caption(
        f"The cleaned data contain {data.isna().sum().sum():,} missing values and "
        f"{data.duplicated().sum():,} exact duplicate rows. Each row is one country-year: "
        "ERA5 temperature and rainfall, Global Carbon Project CO₂, Energy Institute "
        "renewables, FAO forest area, and the country's centroid latitude."
    )

    st.subheader("Country sets the temperature")
    country = (
        data.groupby("Country")[TARGET]
        .agg(Observations="size", Mean="mean", Median="median", SD="std")
        .sort_values("Mean", ascending=False)
    )
    st.write(
        f"Country means range from {country['Mean'].iloc[-1]:.2f} °C ({country.index[-1]}) "
        f"to {country['Mean'].iloc[0]:.2f} °C ({country.index[0]}). "
        "Year-to-year variation within a country is small next to the gaps between countries."
    )
    boxes = alt.Chart(data).mark_boxplot(color=ACCENT, size=13).encode(
        x=alt.X(field=TARGET, type="quantitative", title="Recorded average temperature (°C)",
                scale=alt.Scale(zero=False)),
        y=alt.Y("Country:N", sort=country.index.tolist(), title=None),
    ).properties(height=350)
    st.altair_chart(boxes)
    with st.expander("Country summary table"):
        st.dataframe(country.rename(columns={
            "Mean": "Mean (°C)", "Median": "Median (°C)", "SD": "SD (°C)",
        }).round(2))

    st.subheader("Annual averages over time")
    chosen = st.selectbox("Country filter", ["All countries", *sorted(data["Country"].unique())])
    selected = data if chosen == "All countries" else data.loc[data["Country"] == chosen]
    annual = (
        selected.groupby("Year")[TARGET]
        .agg(Observations="size", Mean="mean", Median="median")
        .reset_index()
    )
    line = alt.Chart(annual).mark_line(point=True, color=ACCENT).encode(
        x=alt.X("Year:Q", scale=alt.Scale(domain=[first_year, last_year]),
                axis=alt.Axis(format="d", tickMinStep=1)),
        y=alt.Y("Mean:Q", title="Mean temperature (°C)", scale=alt.Scale(zero=False)),
        tooltip=["Year:O", "Observations:Q", alt.Tooltip("Mean:Q", format=".2f", title="Mean (°C)")],
    ).properties(height=280)
    st.altair_chart(line)
    st.caption(
        f"Annual means for {chosen} range from {annual['Mean'].min():.2f} to "
        f"{annual['Mean'].max():.2f} °C. Years with no observations have no point."
    )
    with st.expander("Annual summary table"):
        st.dataframe(
            annual.rename(columns={"Mean": "Mean (°C)", "Median": "Median (°C)"}).round(2),
            hide_index=True,
        )

    st.subheader("How predictors correlate with temperature")
    numeric = data[NUMERIC_FEATURES + [TARGET]].assign(**{"Distance from equator (° latitude)": data[LATITUDE].abs()})
    correlations = pd.DataFrame({
        "Pearson r": numeric.corr()[TARGET].drop(TARGET),
        "Spearman ρ": numeric.corr(method="spearman")[TARGET].drop(TARGET),
    }).rename(index=LABELS).rename_axis("Predictor")
    correlations = correlations.reindex(
        correlations["Pearson r"].abs().sort_values(ascending=False).index
    )
    st.write(
        f"{correlations.index[0]} has the largest absolute Pearson correlation "
        f"({correlations['Pearson r'].iloc[0]:.2f}). Places farther from the equator are colder, "
        "and these pairwise correlations are across countries, so they are not causal effects."
    )
    bars = alt.Chart(correlations.reset_index()).mark_bar(color=ACCENT).encode(
        x=alt.X("Pearson r:Q", scale=alt.Scale(domain=[-1, 1])),
        y=alt.Y("Predictor:N", sort=correlations.index.tolist(), title=None),
        tooltip=["Predictor:N", alt.Tooltip("Pearson r:Q", format=".4f")],
    ).properties(height=230)
    st.altair_chart(bars)
    st.dataframe(correlations.round(4))


def show_prediction(data):
    st.header("Predict average temperature")
    model, results = get_model(data)
    train, test = split_by_year(data)
    example = test.iloc[0]
    st.write("Edit the inputs and submit the form to estimate average temperature in °C.")
    st.caption("The form starts with predictor values from one held-out observation.")

    with st.form("temperature_inputs"):
        columns = st.columns(2)
        countries = sorted(train["Country"].unique())
        values = {"Country": columns[0].selectbox(
            "Country", countries, index=countries.index(example["Country"])
        )}
        for position, feature in enumerate(NUMERIC_FEATURES + [LATITUDE], start=1):
            cast = int if feature in INTEGER_INPUTS else float
            values[feature] = columns[position % 2].number_input(
                LABELS.get(feature, feature),
                min_value=-90.0 if feature == LATITUDE else cast(data[feature].min()),
                max_value=90.0 if feature == LATITUDE else cast(data[feature].max()),
                value=cast(example[feature]),
                step=1 if cast is int else 0.1,
            )
        submitted = st.form_submit_button("Predict temperature", type="primary")

    if submitted:
        row = pd.DataFrame([values], columns=FEATURES)
        st.metric("Predicted average temperature", f"{model.predict(row)[0]:.2f} °C")
        st.caption(f"Submitted scenario · {values['Country']}, {values['Year']}")

    st.subheader("How the model performed")
    st.caption(
        f"Trained on {len(train):,} observations through {SPLIT_YEAR}. Evaluated on "
        f"{len(test):,} held-out observations from {int(test['Year'].min())}–{int(test['Year'].max())}."
    )
    st.dataframe(results.round(3), hide_index=True)
    mae, no_country_mae, baseline_mae = results["MAE (°C)"]
    st.info(
        f"Held-out mean absolute error was {mae:.2f} °C for the full regression, "
        f"{no_country_mae:.2f} °C without the country label, and {baseline_mae:.2f} °C for "
        "the training-mean baseline. Most accuracy comes from knowing the country; on "
        "countries the model has never seen, it is far less reliable."
    )


def main():
    st.set_page_config(page_title="Climate and Temperature", layout="wide")
    st.title("Climate and Temperature")
    page = st.sidebar.radio("Page", ["EDA", "Prediction"])
    data = get_data()
    if page == "EDA":
        show_eda(data)
    else:
        show_prediction(data)


if __name__ == "__main__":
    main()
