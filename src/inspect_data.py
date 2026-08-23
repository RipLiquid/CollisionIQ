import json
import pandas as pd


file_path = "data/raw/traffic_collisions.geojson"

with open(file_path, "r", encoding="utf-8") as file:
    data = json.load(file)

features = data["features"]

rows = []

for feature in features:
    row = feature["properties"].copy()

    coordinates = feature["geometry"]["coordinates"][0]

    row["LONGITUDE"] = coordinates[0]
    row["LATITUDE"] = coordinates[1]

    rows.append(row)

df = pd.DataFrame(rows)

print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()