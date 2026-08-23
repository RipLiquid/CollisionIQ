import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------------
# 1. Load cleaned data
# -----------------------------------

df = pd.read_csv(
    "data/processed/traffic_collisions_clean.csv"
)


# -----------------------------------
# 2. Keep only valid coordinates
# -----------------------------------

geo_df = df[
    df["VALID_COORDINATES"] == True
].copy()


print("=== GEOSPATIAL DATA ===")
print(f"Valid coordinate records: {len(geo_df):,}")


# -----------------------------------
# 3. Toronto coordinate sanity check
# -----------------------------------

print("\nLongitude range:")
print(
    geo_df["LONGITUDE"].min(),
    "to",
    geo_df["LONGITUDE"].max()
)

print("\nLatitude range:")
print(
    geo_df["LATITUDE"].min(),
    "to",
    geo_df["LATITUDE"].max()
)


# -----------------------------------
# 4. Collision density map
# -----------------------------------

plt.figure(figsize=(11, 9))

plt.hexbin(
    geo_df["LONGITUDE"],
    geo_df["LATITUDE"],
    gridsize=100,
    mincnt=1,
    bins="log"
)

plt.colorbar(
    label="Collision Density (log scale)"
)

plt.title("Toronto Traffic Collision Density")
plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.tight_layout()

plt.savefig(
    "images/collision_density_map.png",
    dpi=300
)

plt.show()


# -----------------------------------
# 5. Injury collision density
# -----------------------------------

injury_geo = geo_df[
    geo_df["INJURY_COLLISIONS"] == "YES"
]


plt.figure(figsize=(11, 9))

plt.hexbin(
    injury_geo["LONGITUDE"],
    injury_geo["LATITUDE"],
    gridsize=100,
    mincnt=1,
    bins="log"
)

plt.colorbar(
    label="Injury Collision Density (log scale)"
)

plt.title("Toronto Injury Collision Density")
plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.tight_layout()

plt.savefig(
    "images/injury_collision_density_map.png",
    dpi=300
)

plt.show()