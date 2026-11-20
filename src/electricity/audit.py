import pandas as pd
import yaml

with open("params.yaml", encoding="utf-8") as file:
    config = yaml.safe_load(file)

train = pd.read_csv(config["data"]["train"])

print("Training rows and columns:", train.shape)
print("Extra duplicate rows:", train.duplicated().sum())

holdout = pd.read_csv(config["data"]["holdout"])
training_features = train.drop(columns=[config["target"]])

print("Training features missing from holdout:",
      training_features.columns.difference(holdout.columns).tolist())

later = pd.read_csv(config["data"]["later"])

for column in ["connection", "feeder"]:
    print(f"\n{column} — training labels and counts:")
    print(train[column].map(repr).value_counts().to_string())

    print("Clean labels from later.csv:")
    print(sorted(later[column].dropna().unique().tolist()))

for column in training_features.select_dtypes(include="number").columns:
    values = train[column]
    print(f"\n{column}: min={values.min()}, max={values.max()}")
    print(values.value_counts().head(5).to_string())
daily_area = train.groupby("date")["house_area_sqft"].agg(["size", "min", "max"])
only_484 = daily_area[(daily_area["min"] == 484) & (daily_area["max"] == 484)]
print("\nDates when every house area was 484 sqft:")
print(only_484.to_string())

print("\nPossible sentinel counts:")
numeric_features = training_features.select_dtypes(include="number")
for value in [-1, -999, 999, 9999]:
    counts = numeric_features.eq(value).sum()
    print(value, counts[counts > 0].to_dict())

print("\nUnit check by feeder:")
for column in numeric_features.columns:
    print(f"\n{column}")
    summary = train.groupby(config["group_column"])[column].agg(["min", "mean", "max"])
    print(summary.round(2).to_string())

target = config["target"]
sorted_usage = train[target].sort_values(ascending=False).reset_index(drop=True)

print("\nHighest monthly usage values (kWh):")
print(sorted_usage.head(20).to_string(index=False))