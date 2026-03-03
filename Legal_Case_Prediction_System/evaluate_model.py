import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer

# Load dataset
data = pd.read_csv("legal_case_dataset.csv")

X = data["case_text"]
y = data["outcome"]

# Load vectorizer and model
vectorizer = joblib.load("vectorizer.pkl")
model = joblib.load("legal_model.pkl")

# Vectorize input
X_vectorized = vectorizer.transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Detailed report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))