# Fuel economy: statistics, line fitting and k-means clustering

Data science coursework: clustering and fitting on the Auto MPG dataset
(UCI; 398 cars, 1970-82). Source: https://github.com/mwaskom/seaborn-data

## What the code does
- `src/data.py` – loads and cleans the data (duplicates, missing values)
- `src/analysis.py`
  - histogram and summary statistics of mpg
  - linear and inverse line fits of mpg vs weight with `scipy.optimize.curve_fit`, plus 95% bands
  - correlation heatmap
  - elbow and silhouette analysis, then k-means (k = 3) on standardised features

## Run
```bash
pip install -r requirements.txt
python src/analysis.py
```
Plots are saved to `figures/` and numbers to `results.json` (both git-ignored).
Seeds are fixed (`SEED = 42`), so results are reproducible.
