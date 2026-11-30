# TTC Subway Delays and Weather (2025)

Analysis of TTC subway delay incidents in 2025 combined with daily Toronto weather, and a Streamlit app (`app.py`) to explore the results.

The notebook (`ttc-notebook.ipynb`) cleans three datasets, merges them, and writes `ttc_weather_merged_2025.csv`:

1. TTC subway delay incidents
2. TTC subway delay codes (used to group delays into categories)
3. Daily Toronto weather (temperature, precipitation, rain, snow)

## Requirements

- Python 3.12

## Setup

From the project folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
```

## Data files

Place the following file in the project folder:

```lda_000b21a_e.zip```

## Run the notebook

### VS Code

1. Open the project folder in VS Code (`code .` from the project root).
2. Open `ttc-notebook.ipynb`.
3. Click the kernel picker (top right), choose **Select Another Kernel**, then **Python Environments**, then the `.venv` entry.
4. Run all cells.

### Command line

```bash
jupyter lab
```

Then pick the kernel that belongs to `.venv`.

The final cell saves `ttc_weather_merged_2025.csv` in the project folder.

## Run the app

With the virtual environment active:

```bash
streamlit run app.py
```

Streamlit prints a local URL (usually http://localhost:8501). Open it in a browser.

If the `streamlit` command is not found, run it through Python instead:

```bash
python -m streamlit run app.py
```

## Project structure

```
final-project/
├── app.py
├── ttc-notebook.ipynb
├── requirements.txt
├── TTC Subway Delay Data since 2025.csv
├── ttc-subway-delay-codes.xlsx
├── weatherstats_toronto_daily.csv
└── ttc_weather_merged_2025.csv
```
