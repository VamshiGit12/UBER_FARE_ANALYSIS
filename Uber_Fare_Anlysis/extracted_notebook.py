""" 
VS Code compatibility helper: the original notebook uses display(),
which is available in notebook environments but is not a built-in
name in a normal Python process. This import leaves all original
notebook code cells unchanged.
"""
from IPython.display import display

"""
Extracted from Uber_Sai_Vamshi.ipynb.
Original notebook cell order is preserved.
Markdown cells are represented as Python comments; code cells are copied as-is.
"""

# ===== ORIGINAL MARKDOWN CELL 1 =====
# **IMPORT REQUIRED LIBRARIES**

# ===== ORIGINAL CODE CELL 2 =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Improve notebook display
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# ===== ORIGINAL MARKDOWN CELL 3 =====
# LOAD THE DATA SET

# ===== ORIGINAL CODE CELL 4 =====
DATA_PATH = Path("UBER.csv")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_PATH.resolve()}\n"
        "Place the CSV file in the same folder as the notebook "
        "or provide the correct file path."
    )

uber_df = pd.read_csv(DATA_PATH)

# Standardize dataset column names for the analysis
uber_df = uber_df.rename(columns={
    "Id": "id",
    "Fare_Amount($)": "fare_amount",
    "Pickup_Datetime": "pickup_datetime",
    "Pickup_Longitude": "pickup_longitude",
    "Pickup_Latitude": "pickup_latitude",
    "Dropoff_Longitude": "dropoff_longitude",
    "Dropoff_Latitude": "dropoff_latitude",
    "Passenger_Count": "passenger_count"
})

print("Dataset column names standardized.")

# Convert coordinate columns to numeric values
coordinate_columns = [
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude"
]

for column in coordinate_columns:
    uber_df[column] = pd.to_numeric(
        uber_df[column],
        errors="coerce"
    )

print("Coordinate columns converted to numeric successfully.")



print("Dataset loaded successfully.")
print(f"Number of rows   : {uber_df.shape[0]:,}")
print(f"Number of columns: {uber_df.shape[1]}")

# ===== ORIGINAL MARKDOWN CELL 5 =====
# Examine the structure

# ===== ORIGINAL CODE CELL 6 =====
# Dataset dimensions
print("Shape:", uber_df.shape)

# First five rows
display(uber_df.head())

# Column names and data types
uber_df.info()

# Summary of all columns
display(uber_df.describe(include="all").T)

# ===== ORIGINAL MARKDOWN CELL 7 =====
# Available features

# ===== ORIGINAL CODE CELL 8 =====
print(uber_df.columns.tolist())

# ===== ORIGINAL MARKDOWN CELL 9 =====
# working copy

# ===== ORIGINAL CODE CELL 10 =====
# Preserve the original dataset
uber_clean = uber_df.copy()

print("Original dataset shape:", uber_clean.shape)

# ===== ORIGINAL MARKDOWN CELL 11 =====
# missing values

# ===== ORIGINAL CODE CELL 12 =====
missing_summary = pd.DataFrame({
    "missing_count": uber_clean.isna().sum(),
    "missing_percentage": (
        uber_clean.isna().mean() * 100
    ).round(6)
})

display(missing_summary)

# ===== ORIGINAL MARKDOWN CELL 13 =====
# rows containing missing data

# ===== ORIGINAL CODE CELL 14 =====
rows_with_missing_values = uber_clean[
    uber_clean.isna().any(axis=1)
]

print(
    "Number of rows containing at least one missing value:",
    len(rows_with_missing_values)
)

display(rows_with_missing_values)

# ===== ORIGINAL MARKDOWN CELL 15 =====
# percentage of affected rows

# ===== ORIGINAL CODE CELL 16 =====
affected_row_count = uber_clean.isna().any(axis=1).sum()

affected_row_percentage = (
    affected_row_count / len(uber_clean) * 100
)

print(f"Affected rows: {affected_row_count}")
print(f"Affected-row percentage: {affected_row_percentage:.6f}%")

# ===== ORIGINAL MARKDOWN CELL 17 =====
# missing values in important columns

# ===== ORIGINAL CODE CELL 18 =====
target_column = "fare_amount"

important_predictors = [
    "pickup_datetime",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "passenger_count"
]

columns_to_check = [target_column] + important_predictors

display(
    uber_clean[columns_to_check]
    .isna()
    .sum()
    .to_frame(name="missing_count")
)

# ===== ORIGINAL MARKDOWN CELL 19 =====
# rows with missing critical values

# ===== ORIGINAL CODE CELL 20 =====
rows_before = len(uber_clean)

uber_clean = uber_clean.dropna(
    subset=[
        "fare_amount",
        "pickup_datetime",
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
        "passenger_count"
    ]
).copy()

uber_clean.reset_index(drop=True, inplace=True)

rows_after = len(uber_clean)
rows_removed = rows_before - rows_after

print(f"Rows before handling missing data: {rows_before:,}")
print(f"Rows after handling missing data : {rows_after:,}")
print(f"Rows removed                     : {rows_removed:,}")

# ===== ORIGINAL MARKDOWN CELL 21 =====
# result

# ===== ORIGINAL CODE CELL 22 =====
remaining_missing_values = uber_clean.isna().sum()

print("Missing values after treatment:")
display(
    remaining_missing_values.to_frame(
        name="missing_count"
    )
)

print(
    "Total remaining missing values:",
    remaining_missing_values.sum()
)

# ===== ORIGINAL CODE CELL 23 =====
missing_data_treatment = pd.DataFrame({
    "column": [
        "dropoff_longitude",
        "dropoff_latitude"
    ],
    "missing_before": [
        uber_df["dropoff_longitude"].isna().sum(),
        uber_df["dropoff_latitude"].isna().sum()
    ],
    "strategy": [
        "Remove affected row",
        "Remove affected row"
    ],
    "reason": [
        "Only one row is affected; coordinate imputation may create a false location",
        "Only one row is affected; coordinate imputation may create a false location"
    ],
    "missing_after": [
        uber_clean["dropoff_longitude"].isna().sum(),
        uber_clean["dropoff_latitude"].isna().sum()
    ]
})

display(missing_data_treatment)

# ===== ORIGINAL MARKDOWN CELL 24 =====
# **feature-engineering**

# ===== ORIGINAL CODE CELL 25 =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

feature_df = uber_clean.copy()

print("Initial shape:", feature_df.shape)

# ===== ORIGINAL MARKDOWN CELL 26 =====
# Parse the timestamp and convert it to local time
#
# The timestamps in the uploaded dataset are marked as UTC. Since the coordinates are mainly around New York, the code converts them to New York local time before extracting hour-based features.

# ===== ORIGINAL CODE CELL 27 =====
feature_df["pickup_datetime_utc"] = pd.to_datetime(
    feature_df["pickup_datetime"],
    errors="coerce",
    utc=True
)

invalid_datetime_count = (
    feature_df["pickup_datetime_utc"].isna().sum()
)

print("Invalid datetime values:", invalid_datetime_count)

# Convert UTC to New York local time
feature_df["pickup_datetime_local"] = (
    feature_df["pickup_datetime_utc"]
    .dt.tz_convert("America/New_York")
)

# ===== ORIGINAL MARKDOWN CELL 28 =====
# Create date and time features

# ===== ORIGINAL CODE CELL 29 =====
feature_df["pickup_year"] = (
    feature_df["pickup_datetime_local"].dt.year
)

feature_df["pickup_month"] = (
    feature_df["pickup_datetime_local"].dt.month
)

feature_df["pickup_day"] = (
    feature_df["pickup_datetime_local"].dt.day
)

# Monday = 0 and Sunday = 6
feature_df["pickup_day_of_week"] = (
    feature_df["pickup_datetime_local"].dt.dayofweek
)

feature_df["pickup_hour"] = (
    feature_df["pickup_datetime_local"].dt.hour
)

feature_df["pickup_day_name"] = (
    feature_df["pickup_datetime_local"].dt.day_name()
)

# ===== ORIGINAL MARKDOWN CELL 30 =====
# Weekend indicator

# ===== ORIGINAL CODE CELL 31 =====
feature_df["is_weekend"] = (
    feature_df["pickup_day_of_week"]
    .isin([5, 6])
    .astype("int8")
)

# ===== ORIGINAL MARKDOWN CELL 32 =====
# Create a time-of-day feature
#
# | Category  | Hours                |
# | --------- | -------------------- |
# | Night     | 12:00 a.m.–5:59 a.m. |
# | Morning   | 6:00 a.m.–11:59 a.m. |
# | Afternoon | 12:00 p.m.–4:59 p.m. |
# | Evening   | 5:00 p.m.–11:59 p.m. |

# ===== ORIGINAL CODE CELL 33 =====
feature_df["time_of_day"] = pd.cut(
    feature_df["pickup_hour"],
    bins=[-1, 5, 11, 16, 23],
    labels=[
        "Night",
        "Morning",
        "Afternoon",
        "Evening"
    ]
)

display(
    feature_df[
        [
            "pickup_datetime_local",
            "pickup_hour",
            "time_of_day"
        ]
    ].head()
)

# ===== ORIGINAL MARKDOWN CELL 34 =====
# Create a rush-hour indicator
#
#
# This example defines rush hour as:
#
# Weekday morning: 7:00 a.m.–9:59 a.m.
#
# Weekday evening: 4:00 p.m.–7:59 p.m.

# ===== ORIGINAL CODE CELL 35 =====
weekday = feature_df["pickup_day_of_week"] < 5

morning_rush = feature_df["pickup_hour"].between(7, 9)

evening_rush = feature_df["pickup_hour"].between(16, 19)

feature_df["is_rush_hour"] = (
    weekday &
    (morning_rush | evening_rush)
).astype("int8")

# ===== ORIGINAL CODE CELL 36 =====
display(
    feature_df[
        [
            "pickup_day_name",
            "pickup_hour",
            "is_weekend",
            "is_rush_hour"
        ]
    ].head(10)
)

# ===== ORIGINAL MARKDOWN CELL 37 =====
# Validate coordinates

# ===== ORIGINAL CODE CELL 38 =====
valid_global_coordinates = (
    feature_df["pickup_longitude"].between(-180, 180) &
    feature_df["dropoff_longitude"].between(-180, 180) &
    feature_df["pickup_latitude"].between(-90, 90) &
    feature_df["dropoff_latitude"].between(-90, 90)
)

zero_pickup_coordinates = (
    (feature_df["pickup_longitude"] == 0) &
    (feature_df["pickup_latitude"] == 0)
)

zero_dropoff_coordinates = (
    (feature_df["dropoff_longitude"] == 0) &
    (feature_df["dropoff_latitude"] == 0)
)

valid_coordinates = (
    valid_global_coordinates &
    ~zero_pickup_coordinates &
    ~zero_dropoff_coordinates
)

feature_df["coordinate_anomaly_flag"] = (
    ~valid_coordinates
).astype("int8")

print(
    "Records with coordinate anomalies:",
    feature_df["coordinate_anomaly_flag"].sum()
)

# ===== ORIGINAL MARKDOWN CELL 39 =====
# Calculate Haversine trip distance

# ===== ORIGINAL CODE CELL 40 =====
def calculate_haversine_distance(
    pickup_latitude,
    pickup_longitude,
    dropoff_latitude,
    dropoff_longitude
):
    """
    Calculate the Haversine distance in kilometres.

    Parameters are pandas Series containing latitude and longitude
    values in decimal degrees.
    """

    earth_radius_km = 6371.0088

    pickup_latitude = np.radians(
        pickup_latitude.astype(float)
    )
    pickup_longitude = np.radians(
        pickup_longitude.astype(float)
    )
    dropoff_latitude = np.radians(
        dropoff_latitude.astype(float)
    )
    dropoff_longitude = np.radians(
        dropoff_longitude.astype(float)
    )

    latitude_difference = (
        dropoff_latitude - pickup_latitude
    )

    longitude_difference = (
        dropoff_longitude - pickup_longitude
    )

    haversine_value = (
        np.sin(latitude_difference / 2) ** 2
        + np.cos(pickup_latitude)
        * np.cos(dropoff_latitude)
        * np.sin(longitude_difference / 2) ** 2
    )

    # Prevent floating-point values slightly above 1
    haversine_value = np.clip(
        haversine_value,
        0,
        1
    )

    distance = (
        2
        * earth_radius_km
        * np.arcsin(np.sqrt(haversine_value))
    )

    return distance

# ===== ORIGINAL CODE CELL 41 =====
#Apply the function only to records with valid coordinates:

feature_df["trip_distance_km"] = np.nan

feature_df.loc[
    valid_coordinates,
    "trip_distance_km"
] = calculate_haversine_distance(
    feature_df.loc[
        valid_coordinates,
        "pickup_latitude"
    ],
    feature_df.loc[
        valid_coordinates,
        "pickup_longitude"
    ],
    feature_df.loc[
        valid_coordinates,
        "dropoff_latitude"
    ],
    feature_df.loc[
        valid_coordinates,
        "dropoff_longitude"
    ]
)

# ===== ORIGINAL CODE CELL 42 =====
#inspect the distance

display(
    feature_df["trip_distance_km"]
    .describe(
        percentiles=[
            0.01,
            0.25,
            0.50,
            0.75,
            0.95,
            0.99
        ]
    )
)

# ===== ORIGINAL MARKDOWN CELL 43 =====
# Create distance categories
#
#
# The following initial thresholds are interpretable for urban rides:
#
# Short: up to 3 km
#
#
# Medium: more than 3 km and up to 10 km
#
#
# Long: more than 10 km
#
#

# ===== ORIGINAL CODE CELL 44 =====
feature_df["distance_category"] = pd.cut(
    feature_df["trip_distance_km"],
    bins=[
        -np.inf,
        3,
        10,
        np.inf
    ],
    labels=[
        "Short",
        "Medium",
        "Long"
    ]
)

# ===== ORIGINAL CODE CELL 45 =====
#check the categories

distance_category_summary = (
    feature_df["distance_category"]
    .value_counts(dropna=False)
    .to_frame(name="ride_count")
)

display(distance_category_summary)

# ===== ORIGINAL MARKDOWN CELL 46 =====
# Create a zero-distance indicator
#
# Trips with almost identical pickup and drop-off coordinates may represent very short rides, GPS issues, cancelled rides, or invalid records.

# ===== ORIGINAL CODE CELL 47 =====
feature_df["zero_distance_flag"] = (
    feature_df["trip_distance_km"] <= 0.05
).astype("int8")

print(
    "Trips with distance of 50 metres or less:",
    feature_df["zero_distance_flag"].sum()
)

# ===== ORIGINAL MARKDOWN CELL 48 =====
# Create cyclical time features
#
# Hours are cyclical: hour 23 is close to hour 0, even though their numeric values are far apart. Sine and cosine transformations represent this relationship more accurately, particularly for linear regression.

# ===== ORIGINAL CODE CELL 49 =====
feature_df["pickup_hour_sin"] = np.sin(
    2 * np.pi * feature_df["pickup_hour"] / 24
)

feature_df["pickup_hour_cos"] = np.cos(
    2 * np.pi * feature_df["pickup_hour"] / 24
)

feature_df["day_of_week_sin"] = np.sin(
    2 * np.pi
    * feature_df["pickup_day_of_week"]
    / 7
)

feature_df["day_of_week_cos"] = np.cos(
    2 * np.pi
    * feature_df["pickup_day_of_week"]
    / 7
)

# ===== ORIGINAL CODE CELL 50 =====
# Review the engineerd features

engineered_columns = [
    "pickup_year",
    "pickup_month",
    "pickup_day",
    "pickup_day_of_week",
    "pickup_hour",
    "pickup_day_name",
    "is_weekend",
    "time_of_day",
    "is_rush_hour",
    "trip_distance_km",
    "distance_category",
    "zero_distance_flag",
    "coordinate_anomaly_flag",
    "pickup_hour_sin",
    "pickup_hour_cos",
    "day_of_week_sin",
    "day_of_week_cos"
]

display(
    feature_df[
        ["fare_amount"] + engineered_columns
    ].head(10)
)

print("Dataset shape after feature engineering:")
print(feature_df.shape)

# ===== ORIGINAL MARKDOWN CELL 51 =====
# Examine fare patterns using the new features
#
# Fare by time of day

# ===== ORIGINAL CODE CELL 52 =====
fare_by_time = (
    feature_df
    .groupby(
        "time_of_day",
        observed=False
    )["fare_amount"]
    .agg(
        ride_count="count",
        mean_fare="mean",
        median_fare="median"
    )
    .round(2)
)

display(fare_by_time)

# ===== ORIGINAL CODE CELL 53 =====
# Fare by distance catogory

fare_by_distance = (
    feature_df
    .groupby(
        "distance_category",
        observed=False
    )["fare_amount"]
    .agg(
        ride_count="count",
        mean_fare="mean",
        median_fare="median"
    )
    .round(2)
)

display(fare_by_distance)


# ===== ORIGINAL CODE CELL 54 =====
# Fare during rush and non-rush hours

fare_by_rush_hour = (
    feature_df
    .groupby("is_rush_hour")["fare_amount"]
    .agg(
        ride_count="count",
        mean_fare="mean",
        median_fare="median"
    )
    .round(2)
)

fare_by_rush_hour.index = [
    "Non-rush hour",
    "Rush hour"
]

display(fare_by_rush_hour)

# ===== ORIGINAL MARKDOWN CELL 55 =====
# Plot fare against distance
#
# Restrict the plot to reasonable display ranges so that extreme records do not compress the visualization. This restriction is only for plotting; it does not delete data.

# ===== ORIGINAL CODE CELL 56 =====
plot_data = feature_df[
    feature_df["trip_distance_km"].between(0, 30) &
    feature_df["fare_amount"].between(0, 100)
].copy()

sample_size = min(5000, len(plot_data))

plot_sample = plot_data.sample(
    n=sample_size,
    random_state=42
)

plt.figure(figsize=(10, 6))
plt.scatter(
    plot_sample["trip_distance_km"],
    plot_sample["fare_amount"],
    alpha=0.3
)

plt.title("Fare Amount versus Trip Distance")
plt.xlabel("Trip Distance (km)")
plt.ylabel("Fare Amount")
plt.tight_layout()
plt.show()

# ===== ORIGINAL CODE CELL 57 =====
distance_fare_correlation = (
    feature_df[
        ["trip_distance_km", "fare_amount"]
    ]
    .corr()
    .loc["trip_distance_km", "fare_amount"]
)

print(
    "Correlation between distance and fare:",
    round(distance_fare_correlation, 4)
)

# ===== ORIGINAL CODE CELL 58 =====
model_features = [
    "passenger_count",
    "pickup_year",
    "pickup_month",
    "pickup_day_of_week",
    "pickup_hour",
    "is_weekend",
    "is_rush_hour",
    "trip_distance_km",
    "zero_distance_flag",
    "pickup_hour_sin",
    "pickup_hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "time_of_day",
    "distance_category"
]

model_df = feature_df[
    model_features + ["fare_amount"]
].copy()

# Remove rows where distance could not be calculated
model_df = model_df.dropna(
    subset=["trip_distance_km"]
)

# Convert categorical features to numeric dummy variables
model_df = pd.get_dummies(
    model_df,
    columns=[
        "time_of_day",
        "distance_category"
    ],
    drop_first=False,
    dtype="int8"
)

print("Model-ready shape:", model_df.shape)
display(model_df.head())

# ===== ORIGINAL MARKDOWN CELL 59 =====
# **Split the Dataset
#
# For this project, use an 80–20 split:
#
# 80% training data to train the regression models
#
# 20% testing data to evaluate performance on unseen rides **

# ===== ORIGINAL CODE CELL 60 =====
#Select the model features


import pandas as pd
import numpy as np

target_column = "fare_amount"

numeric_features = [
    "passenger_count",
    "pickup_year",
    "pickup_month",
    "pickup_day_of_week",
    "pickup_hour",
    "is_weekend",
    "is_rush_hour",
    "trip_distance_km",
    "zero_distance_flag",
    "pickup_hour_sin",
    "pickup_hour_cos",
    "day_of_week_sin",
    "day_of_week_cos"
]

categorical_features = [
    "time_of_day",
    "distance_category"
]

required_columns = (
    ["pickup_datetime_local"]
    + numeric_features
    + categorical_features
    + [target_column]
)

split_df = feature_df[required_columns].copy()

print("Initial shape:", split_df.shape)

# ===== ORIGINAL CODE CELL 61 =====
# Remove records that cannot be used for modelling

# Rows with missing target values, timestamps, or model features should not be included.

split_df = split_df.dropna(
    subset=[
        "pickup_datetime_local",
        "fare_amount",
        "trip_distance_km",
        "passenger_count"
    ]
).copy()

print("Shape after removing unusable records:", split_df.shape)

# ===== ORIGINAL CODE CELL 62 =====
#Sort records chronologically

split_df = split_df.sort_values(
    by="pickup_datetime_local"
).reset_index(drop=True)

print("Earliest ride:", split_df["pickup_datetime_local"].min())
print("Latest ride:", split_df["pickup_datetime_local"].max())

# ===== ORIGINAL CODE CELL 63 =====
#Determine the split position

train_ratio = 0.80

split_position = int(len(split_df) * train_ratio)

print("Total records:", len(split_df))
print("Split position:", split_position)

# ===== ORIGINAL MARKDOWN CELL 64 =====
# # **Create training and testing **
#

# ===== ORIGINAL CODE CELL 65 =====
train_df = split_df.iloc[:split_position].copy()
test_df = split_df.iloc[split_position:].copy()

print("Training-set shape:", train_df.shape)
print("Testing-set shape :", test_df.shape)

# ===== ORIGINAL CODE CELL 66 =====
#Verify the date ranges

print("Training period")
print("Start:", train_df["pickup_datetime_local"].min())
print("End  :", train_df["pickup_datetime_local"].max())

print("\nTesting period")
print("Start:", test_df["pickup_datetime_local"].min())
print("End  :", test_df["pickup_datetime_local"].max())

# ===== ORIGINAL CODE CELL 67 =====
assert (
    train_df["pickup_datetime_local"].max()
    <= test_df["pickup_datetime_local"].min()
)

print("Chronological split validation successful.")

# ===== ORIGINAL MARKDOWN CELL 68 =====
# # Separate predictors and target
#
#  Remove the timestamp because the meaningful components—hour, day, month and year—have already been extracted.

# ===== ORIGINAL CODE CELL 69 =====
X_train = train_df.drop(
    columns=[
        "fare_amount",
        "pickup_datetime_local"
    ]
)

y_train = train_df["fare_amount"].copy()

X_test = test_df.drop(
    columns=[
        "fare_amount",
        "pickup_datetime_local"
    ]
)

y_test = test_df["fare_amount"].copy()

# ===== ORIGINAL CODE CELL 70 =====
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("X_test shape :", X_test.shape)
print("y_test shape :", y_test.shape)

# ===== ORIGINAL CODE CELL 71 =====
assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)
assert len(X_train) + len(X_test) == len(split_df)

print("Training and testing dimensions are valid.")

# ===== ORIGINAL MARKDOWN CELL 72 =====
# # Encode categorical variables without leakage
# A better approach is to fit an encoder using only the training data.

# ===== ORIGINAL CODE CELL 73 =====
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# ===== ORIGINAL CODE CELL 74 =====
# Create preprocessing pipelines:

numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

# ===== ORIGINAL CODE CELL 75 =====
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_transformer,
            numeric_features
        ),
        (
            "categorical",
            categorical_transformer,
            categorical_features
        )
    ],
    remainder="drop"
)

# ===== ORIGINAL CODE CELL 76 =====
# Fit only on the training set:

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print(
    "Processed training shape:",
    X_train_processed.shape
)

print(
    "Processed testing shape:",
    X_test_processed.shape
)

# ===== ORIGINAL CODE CELL 77 =====
target_comparison = pd.DataFrame({
    "training_fare": y_train.describe(),
    "testing_fare": y_test.describe()
})

display(target_comparison)

# ===== ORIGINAL CODE CELL 78 =====
# plot the distributions

import matplotlib.pyplot as plt

fare_display_limit = split_df["fare_amount"].quantile(0.99)

plt.figure(figsize=(10, 5))

plt.hist(
    y_train[
        y_train.between(0, fare_display_limit)
    ],
    bins=50,
    alpha=0.6,
    label="Training fares"
)

plt.hist(
    y_test[
        y_test.between(0, fare_display_limit)
    ],
    bins=50,
    alpha=0.6,
    label="Testing fares"
)

plt.title("Training and Testing Fare Distributions")
plt.xlabel("Fare Amount")
plt.ylabel("Number of Rides")
plt.legend()
plt.tight_layout()
plt.show()

# ===== ORIGINAL MARKDOWN CELL 79 =====
# # Data Scaling/Normalization

# ===== ORIGINAL CODE CELL 80 =====
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

X_train_scaled = preprocessor.fit_transform(X_train)
X_test_scaled = preprocessor.transform(X_test)

print(X_train_scaled.shape)
print(X_test_scaled.shape)

# ===== ORIGINAL MARKDOWN CELL 81 =====
# # Correlation Analysis

# ===== ORIGINAL CODE CELL 82 =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Select numerical features for correlation analysis
# ---------------------------------------------------------

# These are the relevant numerical predictors created during
# data cleaning and feature engineering.
candidate_features = [
    "fare_amount",             # Target variable
    "passenger_count",
    "pickup_year",
    "pickup_month",
    "pickup_day_of_week",
    "pickup_hour",
    "is_weekend",
    "is_rush_hour",
    "trip_distance_km",
    "zero_distance_flag",
    "coordinate_anomaly_flag",
    "pickup_hour_sin",
    "pickup_hour_cos",
    "day_of_week_sin",
    "day_of_week_cos"
]

# Keep only columns that actually exist in feature_df.
available_features = [
    column
    for column in candidate_features
    if column in feature_df.columns
]

correlation_data = feature_df[available_features].copy()

print("Features included in correlation analysis:")
print(available_features)


# ---------------------------------------------------------
# 2. Calculate the Pearson correlation matrix
# ---------------------------------------------------------

# Pearson correlation measures the strength and direction
# of a linear relationship between two numerical variables.
pearson_correlation = correlation_data.corr(
    method="pearson"
)

display(pearson_correlation.round(3))


# ---------------------------------------------------------
# 3. Find correlations with the target variable
# ---------------------------------------------------------

# Extract correlations between each predictor and fare_amount.
fare_correlations = (
    pearson_correlation["fare_amount"]
    .drop("fare_amount")       # Remove correlation of fare with itself
    .sort_values(ascending=False)
)

fare_correlation_table = pd.DataFrame({
    "correlation_with_fare": fare_correlations,
    "absolute_correlation": fare_correlations.abs()
})

# Sort by absolute correlation to identify the strongest
# relationships regardless of positive or negative direction.
fare_correlation_table = (
    fare_correlation_table
    .sort_values(
        by="absolute_correlation",
        ascending=False
    )
)

display(fare_correlation_table.round(4))


# ---------------------------------------------------------
# 4. Plot correlations with fare amount
# ---------------------------------------------------------

plot_data = fare_correlation_table.sort_values(
    by="correlation_with_fare"
)

plt.figure(figsize=(10, 6))

plt.barh(
    plot_data.index,
    plot_data["correlation_with_fare"]
)

# Add a vertical line at zero to separate positive and
# negative correlations.
plt.axvline(
    x=0,
    linewidth=1
)

plt.title("Correlation of Features with Fare Amount")
plt.xlabel("Pearson Correlation Coefficient")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 5. Plot the complete correlation heatmap
# ---------------------------------------------------------

plt.figure(figsize=(12, 9))

heatmap = plt.imshow(
    pearson_correlation,
    aspect="auto",
    vmin=-1,
    vmax=1,
    cmap="coolwarm"
)

plt.colorbar(
    heatmap,
    label="Correlation coefficient"
)

plt.xticks(
    range(len(pearson_correlation.columns)),
    pearson_correlation.columns,
    rotation=90
)

plt.yticks(
    range(len(pearson_correlation.index)),
    pearson_correlation.index
)

# Display the correlation value inside every cell.
for row in range(len(pearson_correlation.index)):
    for column in range(len(pearson_correlation.columns)):
        plt.text(
            column,
            row,
            f"{pearson_correlation.iloc[row, column]:.2f}",
            ha="center",
            va="center",
            fontsize=7
        )

plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 6. Calculate Spearman correlation
# ---------------------------------------------------------

# Spearman correlation measures monotonic relationships and
# is less sensitive to extreme outliers than Pearson correlation.
spearman_correlation = (
    correlation_data
    .corr(method="spearman")["fare_amount"]
    .drop("fare_amount")
    .sort_values(
        key=lambda values: values.abs(),
        ascending=False
    )
)

spearman_table = pd.DataFrame({
    "spearman_correlation_with_fare": spearman_correlation,
    "absolute_correlation": spearman_correlation.abs()
})

display(spearman_table.round(4))


# ---------------------------------------------------------
# 7. Compare Pearson and Spearman results
# ---------------------------------------------------------

correlation_comparison = pd.DataFrame({
    "pearson": pearson_correlation[
        "fare_amount"
    ].drop("fare_amount"),

    "spearman": spearman_correlation
})

correlation_comparison["pearson_absolute"] = (
    correlation_comparison["pearson"].abs()
)

correlation_comparison["spearman_absolute"] = (
    correlation_comparison["spearman"].abs()
)

correlation_comparison = correlation_comparison.sort_values(
    by="pearson_absolute",
    ascending=False
)

display(correlation_comparison.round(4))

# ===== ORIGINAL MARKDOWN CELL 83 =====
# # Regretion Model

# ===== ORIGINAL CODE CELL 84 =====
# Import regression models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


# ---------------------------------------------------------
# 1. Train a Linear Regression model
# ---------------------------------------------------------

# Linear Regression provides a simple and interpretable
# benchmark for predicting fare amounts.
linear_model = LinearRegression()

# Train the model using the scaled training features
# and the corresponding fare values.
linear_model.fit(X_train_scaled, y_train)

print("Linear Regression model trained successfully.")


# ---------------------------------------------------------
# 2. Train a Random Forest Regression model
# ---------------------------------------------------------

# Random Forest is suitable for this project because fare
# amount may have nonlinear relationships with distance,
# pickup time, passenger count and other ride characteristics.
random_forest_model = RandomForestRegressor(
    n_estimators=100,       # Number of decision trees
    max_depth=20,           # Maximum depth of each tree
    min_samples_split=5,    # Minimum records required to split a node
    min_samples_leaf=2,     # Minimum records allowed in a leaf node
    random_state=42,        # Ensures reproducible results
    n_jobs=-1               # Uses all available processor cores
)

# Train the Random Forest model
random_forest_model.fit(X_train_scaled, y_train)

print("Random Forest Regression model trained successfully.")

# ===== ORIGINAL MARKDOWN CELL 85 =====
# **Evaluating Regression Model**

# ===== ORIGINAL CODE CELL 86 =====
# Import evaluation metrics
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 1. Generate predictions using the test dataset
# ---------------------------------------------------------

# Predict fare amounts using the trained Linear Regression model
linear_test_predictions = linear_model.predict(X_test_scaled)

# Predict fare amounts using the trained Random Forest model
random_forest_test_predictions = random_forest_model.predict(
    X_test_scaled
)


# ---------------------------------------------------------
# 2. Create a function to calculate evaluation metrics
# ---------------------------------------------------------

def evaluate_regression_model(y_actual, y_predicted):
    """
    Calculate common regression evaluation metrics.

    MAE:
    Average absolute difference between actual and predicted fares.

    MSE:
    Average squared difference between actual and predicted fares.

    RMSE:
    Square root of MSE. It is expressed in the same unit as fare.

    R-squared:
    Proportion of variation in fare amount explained by the model.
    """

    mae = mean_absolute_error(
        y_actual,
        y_predicted
    )

    mse = mean_squared_error(
        y_actual,
        y_predicted
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_actual,
        y_predicted
    )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R-squared": r2
    }


# ---------------------------------------------------------
# 3. Evaluate the Linear Regression model
# ---------------------------------------------------------

linear_results = evaluate_regression_model(
    y_test,
    linear_test_predictions
)


# ---------------------------------------------------------
# 4. Evaluate the Random Forest Regression model
# ---------------------------------------------------------

random_forest_results = evaluate_regression_model(
    y_test,
    random_forest_test_predictions
)


# ---------------------------------------------------------
# 5. Compare the model results
# ---------------------------------------------------------

model_comparison = pd.DataFrame(
    {
        "Linear Regression": linear_results,
        "Random Forest Regression": random_forest_results
    }
).T

# Display results with four decimal places
display(model_comparison.round(4))

# ===== ORIGINAL MARKDOWN CELL 87 =====
# **Fine Tuning the Model**

# ===== ORIGINAL CODE CELL 88 =====
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor

# Use a smaller sample only for hyperparameter search
X_tune = X_train_scaled[:50000]
y_tune = y_train.iloc[:50000]

random_forest = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)

parameter_distribution = {
    "n_estimators": [100, 200],
    "max_depth": [10, 15, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", 0.8]
}

random_search = RandomizedSearchCV(
    estimator=random_forest,
    param_distributions=parameter_distribution,
    n_iter=8,
    cv=2,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    verbose=2,
    random_state=42,
    refit=True
)

# This process takes time because it trains 16 models (8 iterations * 2 folds)
random_search.fit(X_tune, y_tune)

# Save the best model for evaluation
best_random_forest_model = random_search.best_estimator_

print("\nBest parameters:")
print(random_search.best_params_)
print(f"Best RMSE: {-random_search.best_score_:.4f}")

# ===== ORIGINAL MARKDOWN CELL 89 =====
# #MODEL EVALUATION AND INSIGHTS

# ===== ORIGINAL CODE CELL 90 =====
# Import required evaluation metrics
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 1. Generate predictions for training and testing data
# ---------------------------------------------------------

# Predictions on training data are used to check how well
# the model learned the patterns in the training set.
train_predictions = best_random_forest_model.predict(
    X_train_scaled
)

# Predictions on testing data measure performance on
# unseen ride records.
test_predictions = best_random_forest_model.predict(
    X_test_scaled
)


# ---------------------------------------------------------
# 2. Define a function to calculate regression metrics
# ---------------------------------------------------------

def calculate_regression_metrics(actual, predicted):
    """
    Calculate MAE, MSE, RMSE and R-squared.
    """

    mae = mean_absolute_error(actual, predicted)

    mse = mean_squared_error(actual, predicted)

    rmse = np.sqrt(mse)

    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R-squared": r2
    }


# ---------------------------------------------------------
# 3. Calculate training-set metrics
# ---------------------------------------------------------

training_metrics = calculate_regression_metrics(
    y_train,
    train_predictions
)


# ---------------------------------------------------------
# 4. Calculate testing-set metrics
# ---------------------------------------------------------

testing_metrics = calculate_regression_metrics(
    y_test,
    test_predictions
)


# ---------------------------------------------------------
# 5. Compare training and testing performance
# ---------------------------------------------------------

performance_comparison = pd.DataFrame({
    "Training": training_metrics,
    "Testing": testing_metrics
}).T

display(performance_comparison.round(4))

# ===== ORIGINAL CODE CELL 91 =====
# Difference between testing and training errors
performance_gap = pd.DataFrame({
    "Metric": [
        "MAE",
        "MSE",
        "RMSE",
        "R-squared"
    ],

    "Training": [
        training_metrics["MAE"],
        training_metrics["MSE"],
        training_metrics["RMSE"],
        training_metrics["R-squared"]
    ],

    "Testing": [
        testing_metrics["MAE"],
        testing_metrics["MSE"],
        testing_metrics["RMSE"],
        testing_metrics["R-squared"]
    ]
})

# For error metrics, a large positive gap may indicate overfitting.
performance_gap["Difference"] = (
    performance_gap["Testing"]
    - performance_gap["Training"]
)

display(performance_gap.round(4))

# ===== ORIGINAL CODE CELL 92 =====
# Calculate percentage increase in testing error
# compared with training error.

mae_gap_percentage = (
    (
        testing_metrics["MAE"]
        - training_metrics["MAE"]
    )
    / training_metrics["MAE"]
) * 100

rmse_gap_percentage = (
    (
        testing_metrics["RMSE"]
        - training_metrics["RMSE"]
    )
    / training_metrics["RMSE"]
) * 100

print(
    f"MAE increase from training to testing: "
    f"{mae_gap_percentage:.2f}%"
)

print(
    f"RMSE increase from training to testing: "
    f"{rmse_gap_percentage:.2f}%"
)

# ===== ORIGINAL MARKDOWN CELL 93 =====
# # Interpret Feature Importance

# ===== ORIGINAL CODE CELL 94 =====
# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# 1. Get the names of the processed features
# ---------------------------------------------------------

# The preprocessor created scaled numerical features and
# one-hot encoded categorical features.
feature_names = preprocessor.get_feature_names_out()

# Remove prefixes added by ColumnTransformer, such as
# "numeric__" and "categorical__".
feature_names = [
    name.replace("numeric__", "")
        .replace("categorical__", "")
    for name in feature_names
]


# ---------------------------------------------------------
# 2. Extract feature importance from the Random Forest
# ---------------------------------------------------------

# Random Forest assigns an importance score to every feature.
feature_importance_values = (
    best_random_forest_model.feature_importances_
)

# Ensure that each importance value has a matching feature name.
assert len(feature_names) == len(feature_importance_values), (
    "The number of feature names does not match "
    "the number of model importance values."
)


# ---------------------------------------------------------
# 3. Create a feature-importance table
# ---------------------------------------------------------

feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": feature_importance_values
})

# Sort features from most important to least important.
feature_importance_df = (
    feature_importance_df
    .sort_values(
        by="Importance",
        ascending=False
    )
    .reset_index(drop=True)
)

# Convert importance into percentage form.
feature_importance_df["Importance_Percentage"] = (
    feature_importance_df["Importance"] * 100
)

display(feature_importance_df.round(4))

# ===== ORIGINAL CODE CELL 95 =====
# Display the top 10 features
top_10_features = feature_importance_df.head(10)

display(top_10_features.round(4))

# ===== ORIGINAL CODE CELL 96 =====
# Sort the top features in ascending order so that the most
# important feature appears at the top of the horizontal chart.
plot_data = top_10_features.sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 6))

plt.barh(
    plot_data["Feature"],
    plot_data["Importance"]
)

plt.title("Top 10 Features for Uber Fare Prediction")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# ===== ORIGINAL MARKDOWN CELL 97 =====
# Combine one-hot encoded categories
#
#
#
#
# One-hot encoding creates multiple columns from a single categorical feature. For example, time_of_day may become:
#
# time_of_day_Morning
#
# time_of_day_Afternoon
#
# time_of_day_Evening
#
# time_of_day_Night

# ===== ORIGINAL CODE CELL 98 =====
# Identify the original feature associated with each
# transformed feature.
def get_original_feature(feature_name):
    for categorical_feature in categorical_features:
        if feature_name.startswith(
            categorical_feature + "_"
        ):
            return categorical_feature

    return feature_name


feature_importance_df["Original_Feature"] = (
    feature_importance_df["Feature"]
    .apply(get_original_feature)
)

# Add together the importance scores belonging to the
# same original feature.
grouped_feature_importance = (
    feature_importance_df
    .groupby(
        "Original_Feature",
        as_index=False
    )["Importance"]
    .sum()
    .sort_values(
        by="Importance",
        ascending=False
    )
    .reset_index(drop=True)
)

grouped_feature_importance["Importance_Percentage"] = (
    grouped_feature_importance["Importance"] * 100
)

display(grouped_feature_importance.round(4))

# ===== ORIGINAL MARKDOWN CELL 99 =====
# *Interpretation
# The feature with the highest importance score had the greatest influence on the Random Forest model’s fare predictions.*

# ===== ORIGINAL CODE CELL 100 =====
grouped_plot_data = (
    grouped_feature_importance
    .head(10)
    .sort_values(by="Importance")
)

plt.figure(figsize=(10, 6))

plt.barh(
    grouped_plot_data["Original_Feature"],
    grouped_plot_data["Importance"]
)

plt.title("Top Features Influencing Fare Amount")
plt.xlabel("Combined Feature Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# ===== ORIGINAL MARKDOWN CELL 101 =====
# **Make Predictions on New Ride Data**

# ===== ORIGINAL CODE CELL 102 =====
#  This assumes preprocessor and best_random_forest_model have already been trained.

import pandas as pd
import numpy as np


# ---------------------------------------------------------
# 1. Function to calculate trip distance
# ---------------------------------------------------------

def calculate_haversine_distance(
    pickup_latitude,
    pickup_longitude,
    dropoff_latitude,
    dropoff_longitude
):
    """
    Calculate straight-line distance between pickup and
    drop-off locations in kilometres.
    """

    earth_radius_km = 6371.0088

    pickup_latitude = np.radians(pickup_latitude)
    pickup_longitude = np.radians(pickup_longitude)
    dropoff_latitude = np.radians(dropoff_latitude)
    dropoff_longitude = np.radians(dropoff_longitude)

    latitude_difference = (
        dropoff_latitude - pickup_latitude
    )

    longitude_difference = (
        dropoff_longitude - pickup_longitude
    )

    haversine_value = (
        np.sin(latitude_difference / 2) ** 2
        + np.cos(pickup_latitude)
        * np.cos(dropoff_latitude)
        * np.sin(longitude_difference / 2) ** 2
    )

    haversine_value = np.clip(
        haversine_value,
        0,
        1
    )

    return (
        2
        * earth_radius_km
        * np.arcsin(np.sqrt(haversine_value))
    )


# ---------------------------------------------------------
# 2. Enter new ride information
# ---------------------------------------------------------

new_rides = pd.DataFrame({
    "pickup_datetime": [
        "2026-08-05 14:30:00+00:00"
    ],
    "pickup_longitude": [
        -73.9855
    ],
    "pickup_latitude": [
        40.7580
    ],
    "dropoff_longitude": [
        -73.9654
    ],
    "dropoff_latitude": [
        40.7829
    ],
    "passenger_count": [
        2
    ]
})


# ---------------------------------------------------------
# 3. Validate the new ride data
# ---------------------------------------------------------

valid_coordinates = (
    new_rides["pickup_longitude"].between(-180, 180)
    & new_rides["dropoff_longitude"].between(-180, 180)
    & new_rides["pickup_latitude"].between(-90, 90)
    & new_rides["dropoff_latitude"].between(-90, 90)
)

if not valid_coordinates.all():
    raise ValueError(
        "The new ride contains invalid latitude or longitude values."
    )

if (new_rides["passenger_count"] <= 0).any():
    raise ValueError(
        "Passenger count must be greater than zero."
    )


# ---------------------------------------------------------
# 4. Create time-based features
# ---------------------------------------------------------

# Convert the timestamp to datetime in UTC.
new_rides["pickup_datetime_utc"] = pd.to_datetime(
    new_rides["pickup_datetime"],
    errors="coerce",
    utc=True
)

if new_rides["pickup_datetime_utc"].isna().any():
    raise ValueError("Invalid pickup datetime.")

# Convert UTC time to New York local time.
new_rides["pickup_datetime_local"] = (
    new_rides["pickup_datetime_utc"]
    .dt.tz_convert("America/New_York")
)

new_rides["pickup_year"] = (
    new_rides["pickup_datetime_local"].dt.year
)

new_rides["pickup_month"] = (
    new_rides["pickup_datetime_local"].dt.month
)

new_rides["pickup_day_of_week"] = (
    new_rides["pickup_datetime_local"].dt.dayofweek
)

new_rides["pickup_hour"] = (
    new_rides["pickup_datetime_local"].dt.hour
)

# Weekend: Saturday or Sunday
new_rides["is_weekend"] = (
    new_rides["pickup_day_of_week"]
    .isin([5, 6])
    .astype("int8")
)


# ---------------------------------------------------------
# 5. Create rush-hour feature
# ---------------------------------------------------------

weekday = new_rides["pickup_day_of_week"] < 5

morning_rush = new_rides["pickup_hour"].between(7, 9)

evening_rush = new_rides["pickup_hour"].between(16, 19)

new_rides["is_rush_hour"] = (
    weekday
    & (morning_rush | evening_rush)
).astype("int8")


# ---------------------------------------------------------
# 6. Create time-of-day category
# ---------------------------------------------------------

new_rides["time_of_day"] = pd.cut(
    new_rides["pickup_hour"],
    bins=[-1, 5, 11, 16, 23],
    labels=[
        "Night",
        "Morning",
        "Afternoon",
        "Evening"
    ]
)


# ---------------------------------------------------------
# 7. Calculate trip distance
# ---------------------------------------------------------

new_rides["trip_distance_km"] = (
    calculate_haversine_distance(
        new_rides["pickup_latitude"],
        new_rides["pickup_longitude"],
        new_rides["dropoff_latitude"],
        new_rides["dropoff_longitude"]
    )
)


# ---------------------------------------------------------
# 8. Create distance-related features
# ---------------------------------------------------------

new_rides["distance_category"] = pd.cut(
    new_rides["trip_distance_km"],
    bins=[-np.inf, 3, 10, np.inf],
    labels=[
        "Short",
        "Medium",
        "Long"
    ]
)

new_rides["zero_distance_flag"] = (
    new_rides["trip_distance_km"] <= 0.05
).astype("int8")


# ---------------------------------------------------------
# 9. Create cyclical time features
# ---------------------------------------------------------

new_rides["pickup_hour_sin"] = np.sin(
    2 * np.pi * new_rides["pickup_hour"] / 24
)

new_rides["pickup_hour_cos"] = np.cos(
    2 * np.pi * new_rides["pickup_hour"] / 24
)

new_rides["day_of_week_sin"] = np.sin(
    2 * np.pi
    * new_rides["pickup_day_of_week"]
    / 7
)

new_rides["day_of_week_cos"] = np.cos(
    2 * np.pi
    * new_rides["pickup_day_of_week"]
    / 7
)


# ---------------------------------------------------------
# 10. Select the same features used during model training
# ---------------------------------------------------------

new_model_data = new_rides[
    numeric_features + categorical_features
].copy()


# ---------------------------------------------------------
# 11. Apply the existing preprocessing steps
# ---------------------------------------------------------

# Use transform(), not fit_transform().
# The new data must use the scaling and category rules
# learned from the training dataset.
new_rides_processed = preprocessor.transform(
    new_model_data
)


# ---------------------------------------------------------
# 12. Predict the fare amount
# ---------------------------------------------------------

predicted_fares = best_random_forest_model.predict(
    new_rides_processed
)

new_rides["predicted_fare_amount"] = predicted_fares


# ---------------------------------------------------------
# 13. Display the prediction
# ---------------------------------------------------------

prediction_result = new_rides[
    [
        "pickup_datetime_local",
        "passenger_count",
        "trip_distance_km",
        "time_of_day",
        "distance_category",
        "is_rush_hour",
        "predicted_fare_amount"
    ]
]

display(prediction_result.round(2))
