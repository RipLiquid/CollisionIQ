import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------------
# 1. Load cleaned data
# -----------------------------------

df = pd.read_csv(
    "data/processed/traffic_collisions_clean.csv"
)


# -----------------------------------
# 2. Injury rate by road user
# -----------------------------------

road_users = [
    "AUTOMOBILE",
    "MOTORCYCLE",
    "BICYCLE",
    "PEDESTRIAN"
]

road_user_rates = {}


for road_user in road_users:

    involved = df[
        df[road_user] == "YES"
    ]

    injury_rate = (
        involved["INJURY_COLLISIONS"] == "YES"
    ).mean() * 100

    road_user_rates[road_user] = injury_rate


road_user_rates = pd.Series(
    road_user_rates
).sort_values(ascending=False)


print("=== INJURY RATE BY ROAD USER ===")
print(road_user_rates)


plt.figure(figsize=(9, 6))

road_user_rates.plot(kind="bar")

plt.title("Injury Collision Rate by Road User")
plt.xlabel("Road User")
plt.ylabel("Injury Collision Rate (%)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "images/injury_rate_by_road_user.png"
)

plt.show()


# -----------------------------------
# 3. Collisions by day of week
# -----------------------------------

day_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]


collisions_by_day = (
    df["OCC_DOW"]
    .value_counts()
    .reindex(day_order)
)


print("\n=== COLLISIONS BY DAY ===")
print(collisions_by_day)


plt.figure(figsize=(10, 6))

collisions_by_day.plot(kind="bar")

plt.title("Traffic Collisions by Day of Week")
plt.xlabel("Day")
plt.ylabel("Number of Collisions")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "images/collisions_by_day.png"
)

plt.show()


# -----------------------------------
# 4. Injury rate by day of week
# -----------------------------------

injury_rate_by_day = (
    df.groupby("OCC_DOW")["INJURY_COLLISIONS"]
    .apply(
        lambda x:
        (x == "YES").mean() * 100
    )
    .reindex(day_order)
)


print("\n=== INJURY RATE BY DAY ===")
print(injury_rate_by_day)


plt.figure(figsize=(10, 6))

injury_rate_by_day.plot(kind="bar")

plt.title("Injury Collision Rate by Day of Week")
plt.xlabel("Day")
plt.ylabel("Injury Collision Rate (%)")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "images/injury_rate_by_day.png"
)

plt.show()


# -----------------------------------
# 5. Top neighbourhoods by collisions
# -----------------------------------

valid_neighbourhoods = df[
    df["NEIGHBOURHOOD_158"] != "NSA"
]


top_neighbourhoods = (
    valid_neighbourhoods["NEIGHBOURHOOD_158"]
    .value_counts()
    .head(10)
)


print("\n=== TOP 10 NEIGHBOURHOODS ===")
print(top_neighbourhoods)


plt.figure(figsize=(11, 7))

top_neighbourhoods.sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Neighbourhoods by Collision Count")
plt.xlabel("Number of Collisions")
plt.ylabel("Neighbourhood")

plt.tight_layout()

plt.savefig(
    "images/top_collision_neighbourhoods.png"
)

plt.show()