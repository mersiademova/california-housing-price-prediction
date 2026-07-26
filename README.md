# California Housing Price Prediction

An end-to-end machine-learning project for analyzing California housing data and predicting median house values.

The project integrates exploratory data analysis, data preprocessing, custom feature engineering, regression-model comparison, Random Forest hyperparameter tuning, final test-set evaluation, and automatic generation of portfolio-ready result files.

## Project goals

The workflow:

1. loads and validates the California housing dataset;
2. summarizes key statistical properties;
3. identifies missing values and feature distributions;
4. generates exploratory plots;
5. creates three engineered features:
   - `rooms_per_household`,
   - `population_per_household`,
   - `bedrooms_per_room`;
6. imputes missing numerical and categorical values;
7. scales numerical features;
8. one-hot encodes `ocean_proximity`;
9. compares five regression algorithms with cross-validation;
10. tunes a `RandomForestRegressor`;
11. evaluates the final model with RMSE, MAE, and R²;
12. saves the trained model, metrics, predictions, and visualizations.

## Algorithms compared

- Linear Regression
- K-Nearest Neighbors Regressor
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

## Repository structure

```text
california-housing-price-prediction/
├── data/
│   └── README.md
├── models/
│   ├── .gitkeep
│   └── README.md
├── results/
│   ├── .gitkeep
│   └── README.md
├── src/
│   ├── __init__.py
│   └── housing_price_prediction.py
├── .gitignore
├── README.md
├── requirements.txt
└── run.py
```

The dataset itself is intentionally not included in this repository.

## Dataset download

This project uses the Kaggle dataset **California Housing Prices** by Cam Nugent:

```text
https://www.kaggle.com/datasets/camnugent/california-housing-prices
```

Download instructions:

1. Sign in to Kaggle.
2. Open the dataset page.
3. Select **Download**.
4. Extract the archive.
5. Rename the CSV file to `housing.csv` when necessary.
6. Place it here:

```text
data/housing.csv
```

The expected columns are:

```text
longitude
latitude
housing_median_age
total_rooms
total_bedrooms
population
households
median_income
median_house_value
ocean_proximity
```

Do not commit the CSV file. The `.gitignore` file excludes datasets stored in `data/`.

## Installation

Python 3.10 or newer is recommended.

Create a virtual environment:

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running the complete workflow

From the repository root:

```bash
python run.py
```

The default command expects:

```text
data/housing.csv
```

and writes generated files to:

```text
results/
models/
```

## Useful command-line options

Run a faster version while checking that the setup works:

```bash
python run.py --quick
```

Use a different dataset path:

```bash
python run.py --data path/to/housing.csv
```

Use a different output directory:

```bash
python run.py --output custom-results
```

Skip exploratory plots:

```bash
python run.py --skip-eda
```

Set the random seed:

```bash
python run.py --random-state 42
```

Display all available options:

```bash
python run.py --help
```

## Generated outputs

After a successful run, the results directory contains files such as:

```text
dataset_summary.json
descriptive_statistics.csv
missing_values.csv
model_comparison.csv
final_metrics.json
test_predictions.csv
boxplots.png
correlation_matrix.png
median_income_vs_house_value.png
histogram_total_rooms.png
histogram_total_bedrooms.png
histogram_population.png
histogram_households.png
model_comparison.png
actual_vs_predicted.png
residuals.png
feature_importance.png
```

The trained pipeline is stored as:

```text
models/california_housing_random_forest.joblib
```

## Preprocessing pipeline

The fitted pipeline applies the operations in this order:

```text
Raw DataFrame
    ↓
Custom feature engineering
    ↓
Median imputation for numerical features
    ↓
Standard scaling
    ↓
Most-frequent imputation for categorical data
    ↓
One-hot encoding
    ↓
Regression model
```

Keeping preprocessing and prediction in one scikit-learn pipeline reduces data leakage and ensures that the same transformations are used during training and prediction.

## Evaluation metrics

The final tuned model is evaluated on the held-out test set with:

- **RMSE** — root mean squared error;
- **MAE** — mean absolute error;
- **R²** — proportion of target variance explained by the model.

The repository does not contain precomputed results because the dataset is not distributed with the source code. Run the project locally to generate the metrics.

## Notes and limitations

- The dataset describes historical California districts and is intended for learning, not current real-estate valuation.
- Model quality depends on preprocessing choices, feature engineering, validation design, and tuning range.
- The project predicts district-level median values rather than the price of an individual property.
- The default tuning configuration balances quality and practical execution time. Broader searches may improve performance but require more computation.

## Author

Mersie Ademova
