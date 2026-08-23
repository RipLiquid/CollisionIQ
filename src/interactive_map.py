import pandas as pd
import folium

from folium.plugins import HeatMap


# -----------------------------------
# 1. Load cleaned dataset
# -----------------------------------

df = pd.read_csv(
    "data/processed/traffic_collisions_clean.csv"
)


# -----------------------------------
# 2. Keep valid coordinates
# -----------------------------------

geo_df = df[
    df["VALID_COORDINATES"] == True
].copy()


# -----------------------------------
# 3. Sample data for performance
# -----------------------------------

sample_size = min(50000, len(geo_df))

map_data = geo_df.sample(
    n=sample_size,
    random_state=42
)


# -----------------------------------
# 4. Create Toronto map
# -----------------------------------

collision_map = folium.Map(
    location=[43.70, -79.40],
    zoom_start=10
)


# -----------------------------------
# 5. Add collision heatmap
# -----------------------------------

heat_data = map_data[
    ["LATITUDE", "LONGITUDE"]
].values.tolist()


HeatMap(
    heat_data,
    radius=8,
    blur=12,
    min_opacity=0.3
).add_to(collision_map)


# -----------------------------------
# 6. Save map
# -----------------------------------

output_path = "images/collision_heatmap.html"

collision_map.save(output_path)

print("Interactive map saved to:")
print(output_path)