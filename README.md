# Predicting US household energy consumption (RECS 2020)

D100/D400 combined project: predicting annual household energy consumption in
million BTU from the US Energy Information Administration's 2020 Residential
Energy Consumption Survey.

## Notebooks

Install the environment with `pixi install`, then start JupyterLab with
`pixi run notebook`. Select the Python 3 kernel to run the notebooks. Generate
the prepared data with the EDA notebook and train the models with
`pixi run train` before running the evaluation notebook.

## Raw data

Call `recs_energy.data.load_data()` to load the raw RECS 2020 public-use
microdata. The CSV is downloaded to `data/raw/` on the first call and checked
against its published SHA-256 digest. The loader does not clean or transform
the data.

Use `recs_energy.data.load_codebook()` to download and load the accompanying
codebook workbook for decoding categorical values.

If the download is unavailable, download
[the RECS 2020 public-use CSV](https://www.eia.gov/consumption/residential/data/2020/csv/recs2020_public_v7.csv)
manually and place it at `data/raw/recs2020_public_v7.csv`, then call
`load_data()` again.
