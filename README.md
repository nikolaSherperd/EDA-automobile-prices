# EDA and automobile price analysis

This repository contains exploratory analysis for two automobile datasets:

- `car_fuel_efficiency.csv`: fuel efficiency, origin, and vehicle attributes.
- `Prediction/data.csv`: car makes, specifications, and MSRP values.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the analysis

```bash
python automobile_analysis.py
```

The command prints a concise data-quality and modeling report. It also accepts alternate dataset paths:

```bash
python automobile_analysis.py --fuel-efficiency path/to/fuel.csv --car-prices path/to/prices.csv
```

## Notebooks

Open `Analysis.ipynb` for the fuel-efficiency matrix exercise and
`Prediction/Hades.ipynb` for the original car price EDA. Jupyter can be started
with:

```bash
jupyter notebook
```
