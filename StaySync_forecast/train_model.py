
import pandas as pd
import pickle

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load historical hotel data
df = pd.read_csv("hotel_data.csv")

# Sort records chronologically
df = df.sort_values("date")

# Define input features
features = [
    "month",
    "day_of_week",
    "weekend",
    "special_event",
    "advance_bookings"
]

X = df[features]
y = df["occupancy_rate"]

# Use the first 80% for training and the last 20% for testing
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Train the Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model performance
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# Save the trained model
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save evaluation metrics
with open("metrics.pkl", "wb") as file:
    pickle.dump({
        "mae": mae,
        "r2": r2,
        "training_records": len(X_train),
        "testing_records": len(X_test)
    }, file)

print("Model trained successfully!")
print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")
print(f"Mean Absolute Error: {mae:.2f} percentage points")
print(f"R2 Score: {r2:.4f}")
print("Model and evaluation metrics saved successfully!")
