"""Build data/climate_change_dataset.csv from public sources.

One row per country and year (2000-2023) for 15 countries, merged from:
- Our World in Data / ERA5: average monthly surface temperature (annual mean)
- Our World in Data / ERA5: total precipitation per year
- Our World in Data CO2 dataset (Global Carbon Project): CO2 per capita, population
- Our World in Data energy dataset (Energy Institute): renewables share of energy
- Our World in Data / FAO: forest area as share of land area
- Google DSPL country centroids: latitude

Usage: python scripts/build_dataset.py [download_dir]
"""
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "climate_change_dataset.csv"
GRAPHER = "https://ourworldindata.org/grapher/{}.csv?v=1&csvType=full&useColumnShortNames=true"
SOURCES = {
    "temp.csv": GRAPHER.format("average-monthly-surface-temperature"),
    "rain.csv": GRAPHER.format("average-precipitation-per-year"),
    "forest.csv": GRAPHER.format("forest-area-as-share-of-land-area"),
    "co2.csv": "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
    "energy.csv": "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv",
    "centroids.csv": "https://raw.githubusercontent.com/google/dspl/master/samples/google/canonical/countries.csv",
}
# Display name -> (ISO3 code, ISO2 code)
COUNTRIES = {
    "Argentina": ("ARG", "AR"), "Australia": ("AUS", "AU"), "Brazil": ("BRA", "BR"),
    "Canada": ("CAN", "CA"), "China": ("CHN", "CN"), "France": ("FRA", "FR"),
    "Germany": ("DEU", "DE"), "India": ("IND", "IN"), "Indonesia": ("IDN", "ID"),
    "Japan": ("JPN", "JP"), "Mexico": ("MEX", "MX"), "Russia": ("RUS", "RU"),
    "South Africa": ("ZAF", "ZA"), "UK": ("GBR", "GB"), "USA": ("USA", "US"),
}
YEARS = range(2000, 2024)


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = directory / name
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "dataset-builder"})
            with urllib.request.urlopen(request) as response:
                path.write_bytes(response.read())


def build(directory):
    iso3 = {code: name for name, (code, _) in COUNTRIES.items()}
    iso2 = {code: name for name, (_, code) in COUNTRIES.items()}

    def by_iso3(frame, code_col, year_col, columns):
        frame = frame.loc[frame[code_col].isin(iso3)].copy()
        frame = frame.assign(Country=frame[code_col].map(iso3), Year=frame[year_col])
        return frame[["Country", "Year", *columns]]

    temp = pd.read_csv(directory / "temp.csv")
    temp["year"] = temp["month"].str[:4].astype(int)
    temp = (
        temp[temp["code"].isin(iso3)]
        .groupby(["code", "year"])["temperature_2m"]
        .agg(["mean", "count"])
        .query("count == 12")
        .reset_index()
        .rename(columns={"mean": "Avg Temperature (°C)"})
    )
    temp = by_iso3(temp, "code", "year", ["Avg Temperature (°C)"])

    rain = by_iso3(pd.read_csv(directory / "rain.csv"), "code", "year", ["total_precipitation"])
    forest = by_iso3(pd.read_csv(directory / "forest.csv"), "code", "year", ["forest_share"])
    co2 = by_iso3(pd.read_csv(directory / "co2.csv", low_memory=False), "iso_code", "year",
                  ["co2_per_capita", "population"])
    energy = by_iso3(pd.read_csv(directory / "energy.csv", low_memory=False), "iso_code", "year",
                     ["renewables_share_energy"])

    centroids = pd.read_csv(directory / "centroids.csv", keep_default_na=False)
    centroids = centroids[centroids["country"].isin(iso2)]
    centroids = centroids.assign(Country=centroids["country"].map(iso2))[["Country", "latitude"]]

    grid = pd.MultiIndex.from_product([COUNTRIES, YEARS], names=["Country", "Year"]).to_frame(index=False)
    data = grid
    for frame in (temp, co2, rain, energy, forest):
        data = data.merge(frame, on=["Country", "Year"], how="left")
    data = data.merge(centroids, on="Country", how="left")

    data = data.rename(columns={
        "co2_per_capita": "CO2 Emissions (Tons/Capita)",
        "total_precipitation": "Rainfall (mm)",
        "population": "Population",
        "renewables_share_energy": "Renewable Energy (%)",
        "forest_share": "Forest Area (%)",
        "latitude": "Latitude",
    })
    columns = ["Year", "Country", "Avg Temperature (°C)", "CO2 Emissions (Tons/Capita)",
               "Rainfall (mm)", "Population", "Renewable Energy (%)", "Forest Area (%)", "Latitude"]
    data = data[columns].copy()
    for column in columns[2:]:
        data[column] = data[column].round(3 if column == "Latitude" else 2)
    data["Population"] = data["Population"].astype("Int64")
    return data


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "sources"
    download(directory)
    dataset = build(directory)
    dataset.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(dataset)} rows to {OUT_PATH}")
    print(dataset.isna().sum().to_string())
