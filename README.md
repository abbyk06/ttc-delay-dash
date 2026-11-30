# TTC Subway Delays and Weather (2025)

Analysis of TTC subway delay incidents in 2025 combined with daily Toronto weather, GTFS transit spatial data, and Toronto Census boundaries, along with a Streamlit app (`app.py`) to explore the results.

The notebook (`ttc-notebook.ipynb`) cleans and merges the delay, delay-code, weather, and GTFS stop datasets, performs exploratory data analysis, geospatial mapping, and decision tree classification, and writes `ttc_weather_merged_2025.csv`.

## Datasets & Inputs

1. **TTC Subway Delay Incidents** (`TTC Subway Delay Data since 2025.csv`) — 2025 incident logs including date, time, station, delay code, duration, gap, direction, line, and vehicle.
2. **TTC Subway Delay Codes** (`ttc-subway-delay-codes.xlsx`) — Reference lookup mapping SUB/SRT RMENU codes to descriptions and delay categories.
3. **Daily Toronto Weather** (`weatherstats_toronto_daily.csv`) — Daily temperature, precipitation, rain, snow, humidity, and wind metrics.
4. **TTC GTFS Transit Feed** (`stops.txt`, `routes.txt`, `shapes.txt`, `trips.txt`) — Station coordinates (`stops.txt`) used during the merge, plus route shapes and trip mappings for geospatial visualization.
5. **Statistics Canada Census Boundaries** (`lda_000b21a_e.zip`) — Dissemination area shapefiles used in the geospatial section.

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

## Data files

Place all required input files in the project root folder before running the notebook:

- `TTC Subway Delay Data since 2025.csv`
- `ttc-subway-delay-codes.xlsx`
- `weatherstats_toronto_daily.csv`
- `stops.txt`, `routes.txt`, `shapes.txt`, `trips.txt`
- `lda_000b21a_e.zip`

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

```text
final-project/
├── app.py
├── ttc-notebook.ipynb
├── requirements.txt
├── TTC Subway Delay Data since 2025.csv
├── ttc-subway-delay-codes.xlsx
├── weatherstats_toronto_daily.csv
├── stops.txt
├── routes.txt
├── shapes.txt
├── trips.txt
├── lda_000b21a_e.zip
└── ttc_weather_merged_2025.csv
```
