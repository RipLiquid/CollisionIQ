import json
import pandas as pd


file_path = "data/raw/traffic_collisions.geojson"

with open(file_path, "r", encoding="utf-8") as file:
    data = json.load(file)

rows = []

for feature in data["features"]:
    row = feature["properties"].copy()

    coordinates = feature["geometry"]["coordinates"][0]

    row["LONGITUDE"] = coordinates[0]
    row["LATITUDE"] = coordinates[1]

    rows.append(row)

df = pd.DataFrame(rows)


print("=== DATASET SIZE ===")
print(df.shape)


print("\n=== MISSING VALUES ===")
print(df.isnull().sum())


print("\n=== DUPLICATE ROWS ===")
print(df.duplicated().sum())


print("\n=== YEARS ===")
print(df["OCC_YEAR"].value_counts().sort_index())


print("\n=== INJURY COLLISIONS ===")
print(df["INJURY_COLLISIONS"].value_counts())


print("\n=== PROPERTY DAMAGE COLLISIONS ===")
print(df["PD_COLLISIONS"].value_counts())


print("\n=== FAIL TO REMAIN COLLISIONS ===")
print(df["FTR_COLLISIONS"].value_counts())


print("\n=== PEDESTRIAN INVOLVEMENT ===")
print(df["PEDESTRIAN"].value_counts())


print("\n=== BICYCLE INVOLVEMENT ===")
print(df["BICYCLE"].value_counts())


print("\n=== MOTORCYCLE INVOLVEMENT ===")
print(df["MOTORCYCLE"].value_counts())


print("\n=== INVALID COORDINATES ===")

invalid_coordinates = df[
    (df["LONGITUDE"] == 0) |
    (df["LATITUDE"] == 0)
]

print("Invalid coordinate rows:", len(invalid_coordinates))


print("\n=== FATALITIES ===")
print(df["FATALITIES"].value_counts(dropna=False).sort_index())