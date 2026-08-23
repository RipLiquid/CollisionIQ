import json
import pandas as pd


# -----------------------------------
# 1. Load the raw GeoJSON
# -----------------------------------

file_path = "data/raw/traffic_collisions.geojson"

with open(file_path, "r", encoding="utf-8") as file:
    data = json.load(file)


# -----------------------------------
# 2. Convert GeoJSON features to rows
# -----------------------------------

rows = []

for feature in data["features"]:
    row = feature["properties"].copy()

    coordinates = feature["geometry"]["coordinates"][0]

    row["LONGITUDE"] = coordinates[0]
    row["LATITUDE"] = coordinates[1]

    rows.append(row)

df = pd.DataFrame(rows)


print("Original shape:")
print(df.shape)


# -----------------------------------
# 3. Fix fake missing values
# -----------------------------------

df = df.replace("None", pd.NA)


# -----------------------------------
# 4. Convert columns to correct types
# -----------------------------------

df["OCC_YEAR"] = pd.to_numeric(
    df["OCC_YEAR"],
    errors="coerce"
)

df["OCC_HOUR"] = pd.to_numeric(
    df["OCC_HOUR"],
    errors="coerce"
)

df["OCC_DATE"] = pd.to_datetime(
    pd.to_numeric(df["OCC_DATE"], errors="coerce"),
    unit="ms",
    errors="coerce"
)


# -----------------------------------
# 5. Clean fatalities
# -----------------------------------

df["FATALITIES"] = df["FATALITIES"].fillna(0)


# -----------------------------------
# 6. Clean invalid coordinates
# -----------------------------------

invalid_coordinates = (
    (df["LONGITUDE"] == 0) |
    (df["LATITUDE"] == 0)
)

df.loc[invalid_coordinates, "LONGITUDE"] = pd.NA
df.loc[invalid_coordinates, "LATITUDE"] = pd.NA


# -----------------------------------
# 7. Create useful new feature
# -----------------------------------

df["VALID_COORDINATES"] = (
    df["LONGITUDE"].notna() &
    df["LATITUDE"].notna()
)


# -----------------------------------
# 8. Remove unusable target rows
# -----------------------------------

df = df[
    df["INJURY_COLLISIONS"].isin(["YES", "NO"])
].copy()


# -----------------------------------
# 9. Save cleaned dataset
# -----------------------------------

output_path = "data/processed/traffic_collisions_clean.csv"

df.to_csv(
    output_path,
    index=False
)


# -----------------------------------
# 10. Verify cleaning
# -----------------------------------

print("\nCleaned shape:")
print(df.shape)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nInjury collisions:")
print(df["INJURY_COLLISIONS"].value_counts())

print("\nValid coordinates:")
print(df["VALID_COORDINATES"].value_counts())

print("\nCleaned dataset saved to:")
print(output_path)