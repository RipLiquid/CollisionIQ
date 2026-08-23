import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------------
# 1. Load cleaned dataset
# -----------------------------------

file_path = "data/processed/traffic_collisions_clean.csv"

df = pd.read_csv(file_path)


# -----------------------------------
# 2. Overall summary
# -----------------------------------

total_collisions = len(df)

injury_collisions = (
    df["INJURY_COLLISIONS"] == "YES"
).sum()

injury_rate = (
    injury_collisions / total_collisions
) * 100


print("=== COLLISIONIQ SUMMARY ===")

print(f"Total collisions: {total_collisions:,}")
print(f"Injury collisions: {injury_collisions:,}")
print(f"Injury rate: {injury_rate:.2f}%")


# -----------------------------------
# 3. Collisions by year
# -----------------------------------

collisions_by_year = (
    df["OCC_YEAR"]
    .value_counts()
    .sort_index()
)

print("\n=== COLLISIONS BY YEAR ===")
print(collisions_by_year)


plt.figure(figsize=(10, 6))

collisions_by_year.plot(kind="line", marker="o")

plt.title("Traffic Collisions by Year")
plt.xlabel("Year")
plt.ylabel("Number of Collisions")
plt.grid()

plt.tight_layout()

plt.savefig(
    "images/collisions_by_year.png"
)

plt.show()


# -----------------------------------
# 4. Collisions by hour
# -----------------------------------

collisions_by_hour = (
    df["OCC_HOUR"]
    .value_counts()
    .sort_index()
)

print("\n=== COLLISIONS BY HOUR ===")
print(collisions_by_hour)


plt.figure(figsize=(10, 6))

collisions_by_hour.plot(kind="bar")

plt.title("Traffic Collisions by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Collisions")

plt.tight_layout()

plt.savefig(
    "images/collisions_by_hour.png"
)

plt.show()


# -----------------------------------
# 5. Injury rate by hour
# -----------------------------------

injury_rate_by_hour = (
    df.groupby("OCC_HOUR")["INJURY_COLLISIONS"]
    .apply(lambda x: (x == "YES").mean() * 100)
)


print("\n=== INJURY RATE BY HOUR ===")
print(injury_rate_by_hour)


plt.figure(figsize=(10, 6))

injury_rate_by_hour.plot(kind="bar")

plt.title("Injury Collision Rate by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Injury Collision Rate (%)")

plt.tight_layout()

plt.savefig(
    "images/injury_rate_by_hour.png"
)

plt.show()


# -----------------------------------
# 6. Injury rate by road user
# -----------------------------------

road_users = [
    "AUTOMOBILE",
    "MOTORCYCLE",
    "BICYCLE",
    "PEDESTRIAN"
]

print("\n=== INJURY RATE BY ROAD USER ===")

for road_user in road_users:

    involved = df[
        df[road_user] == "YES"
    ]

    injury_rate = (
        involved["INJURY_COLLISIONS"] == "YES"
    ).mean() * 100

    print(
        f"{road_user}: "
        f"{injury_rate:.2f}%"
    )