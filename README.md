# Diamond Price Regression

A Jupyter notebook that trains and compares regression models to predict diamond `price` from physical and quality attributes (carat, cut, color, clarity, depth, table, and dimensions).

## Contents

- `diamond_price_regression.ipynb` — the analysis notebook
- `datasets/diamond_prices.csv` — dataset (53,940 diamonds)
- `requirements.txt` — Python dependencies

## Dataset

Each row is one diamond, with columns:

| Column  | Description |
|---------|-------------|
| carat   | Weight of the diamond |
| cut     | Quality of the cut (Fair, Good, Very Good, Premium, Ideal) |
| color   | Diamond color grade (J worst – D best) |
| clarity | Clarity grade (I1 worst – IF best) |
| depth   | Total depth percentage |
| table   | Width of the top facet relative to widest point |
| price   | Price in US dollars (target variable) |
| x, y, z | Length, width, depth in mm |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Make sure `diamond_prices.csv` is in the same folder as the notebook (or update the path in the "Load the data" cell).

## Running

```bash
jupyter notebook diamond_price_regression.ipynb
```

Run all cells top to bottom (Kernel → Restart & Run All).

## What the notebook does

1. **Load & inspect** the raw data
2. **EDA** — price distribution, carat vs. price, correlation heatmap, price by cut/color/clarity
3. **Cleaning** — removes rows with physically impossible zero dimensions and duplicates
4. **Feature engineering** — ordinal-encodes `cut`/`color`/`clarity` by quality rank, adds a `volume` (x·y·z) feature
5. **Preprocessing** — `ColumnTransformer` with ordinal encoding + standard scaling in an sklearn `Pipeline`
6. **Model training** — Linear Regression, Ridge, Random Forest, Gradient Boosting
7. **Evaluation** — RMSE, MAE, R² comparison table and charts, actual-vs-predicted plot
8. **Feature importance** — from the tree-based model
9. **Cross-validation** — 5-fold CV on the best-performing model

## Results (on this dataset)

Random Forest was the strongest performer, with R² ≈ 0.98 and RMSE ≈ 522, notably ahead of plain Linear Regression (R² ≈ 0.91). `carat` (and the derived `volume`) is the dominant price predictor.

## Extending

- Try `XGBoost` or `LightGBM` for potentially better performance (not included by default to keep dependencies light)
- Tune hyperparameters via `GridSearchCV` or `RandomizedSearchCV`
- Add a held-out validation set or nested CV for more robust model selection
