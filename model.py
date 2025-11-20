import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv("Student_Career_Prediction.csv")

# Define features
X = df[["Math_Score", "Science_Score", "English_Score", "Programming", "Analytics", 
        "Creativity", "Communication", "Leadership"]]

y = df["Predicted_Career"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Train Random Forest classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Print accuracy
accuracy = model.score(X_test, y_test)
print(f"Model trained successfully! Accuracy: {accuracy:.2f}")

# Save model and encoder
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
