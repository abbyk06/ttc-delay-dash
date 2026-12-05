# TTC Subway Delays and Weather (2025)
An interactive data-analysis project examining the association between Toronto weather and transit spatial patterns with TTC subway delays in 2025.

The project combines TTC incident records, daily weather observations, GTFS transit data, and Canadian Census geography. It includes:

- A Jupyter notebook for cleaning, merging, exploratory analysis, mapping, and classification
- A Streamlit dashboard for interactive exploration
- A merged 2025 dataset and trained decision-tree model artifacts

## Datasets & Inputs
| Dataset | File/Source |
|---|---|
| TTC Subway Delay Incidents | `TTC Subway Delay Data since 2025.csv` |
| TTC Subway Delay Codes | `ttc-subway-delay-codes.xlsx` |
| Toronto weather data | `weatherstats_toronto_daily.csv` |
| TTC GTFS feed | `stops.txt`, `routes.txt`, `shapes.txt`, `trips.txt` |
| Statistics Canada Census boundaries | [`2021 Census Dissemination Area Boundaries`](https://www12.statcan.gc.ca/census-recensement/2021/geo/sip-pis/boundary-limites/index2021-eng.cfm?year=21) — download file as `lda_000b21a_e.zip` |

## Tech stack

- Python 3.12
- pandas and NumPy
- Jupyter Notebook
- GeoPandas and Shapely
- scikit-learn
- Streamlit
- Matplotlib

## Setup

```bash
git clone https://github.com/abbyk06/ttc-delay-dash.git
cd ttc-delay-dash

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the notebook

### VS Code

1. Open the project folder in VS Code (`code .`).
2. Open `ttc-notebook.ipynb`.
3. Select the `.venv` Python environment as the kernel.
4. Run all cells.

### Alternatively from the Command line

```bash
jupyter lab
```

The notebook creates `ttc_weather_merged_2025.csv` and the saved `.joblib` model artifacts.

## Run the Streamlit App

```bash
streamlit run app.py
```

Open the local URL.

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


