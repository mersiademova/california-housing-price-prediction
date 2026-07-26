# Dataset directory

The dataset is not stored in this repository.

Download **California Housing Prices** by Cam Nugent from Kaggle:

```text
https://www.kaggle.com/datasets/camnugent/california-housing-prices
```

After extracting the download, place the CSV file at:

```text
data/housing.csv
```

The program expects these columns:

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

The `.gitignore` file excludes CSV and archive files inside this directory.
