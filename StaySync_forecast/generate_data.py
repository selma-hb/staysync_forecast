
import pandas as pd
import random

random.seed(42)

dates = pd.date_range(
    start="2024-01-01",
    end="2025-12-31",
    freq="D"
)

data = []

for date in dates:
    month = date.month
    day_of_week = date.dayofweek
    weekend = int(day_of_week in [4, 5])
    special_event = random.choices(
        [0, 1], weights=[85, 15]
    )[0]

    demand = 55

    # Seasonal demand
    if month in [6, 7, 8]:
        demand += 22
    elif month in [4, 5, 9, 10]:
        demand += 12

    # Weekend demand
    if weekend:
        demand += 8

    # Local events
    if special_event:
        demand += 12

    # Reservations seven days before arrival
    advance_bookings = round(
        demand * 0.75 + random.gauss(0, 5)
    )
    advance_bookings = max(0, min(100, advance_bookings))

    # Final occupancy including later bookings
    occupancy = round(
        advance_bookings
        + demand * 0.25
        + random.gauss(0, 4)
    )
    occupancy = max(0, min(100, occupancy))

    data.append({
        "date": date.strftime("%Y-%m-%d"),
        "month": month,
        "day_of_week": day_of_week,
        "weekend": weekend,
        "special_event": special_event,
        "advance_bookings": advance_bookings,
        "occupancy_rate": occupancy
    })

df = pd.DataFrame(data)
df.to_csv("hotel_data.csv", index=False)

print("Dataset generated successfully!")
print(f"Total records: {len(df)}")
print(df.head())
