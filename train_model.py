
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv(
    "processed_dataset.csv",
    low_memory=False
)

# Remove rows with missing values
df = df.dropna()

# Convert feature columns to numeric
feature_columns = [f"f{i}" for i in range(63)]

for col in feature_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove invalid feature rows
df = df.dropna(subset=feature_columns)

# Make all labels strings
df["label"] = df["label"].astype(str).str.strip()

# Remove invalid or unexpected labels
valid_labels = list("ABCDEFGHI KLMNOPQRSTUVWXY".replace(" ", ""))

df = df[df["label"].isin(valid_labels)]

# Separate features and labels
X = df[feature_columns]
y = df["label"]

print("Total samples:", len(df))
print("Classes:", sorted(y.unique()))
print("\nSamples per class:")
print(y.value_counts())

# Check that every class has at least 2 samples
if y.nunique() < 2 or y.value_counts().min() < 2:
    raise ValueError(
        "Each alphabet class needs at least 2 valid samples. "
        "Check your dataset folders."
    )

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/alphabet_model.pkl"
)

print("\nModel saved successfully!")
