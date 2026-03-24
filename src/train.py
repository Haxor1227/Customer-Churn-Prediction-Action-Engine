import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from preprocess import load_and_preprocess

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data/churn.csv")

# Load data
df = load_and_preprocess(DATA_PATH)

# Selected features
features = [
    'tenure',
    'MonthlyCharges',
    'TotalCharges',
    'Contract',
    'InternetService',
    'OnlineSecurity',
    'TechSupport',
    'PaperlessBilling',
    'PaymentMethod',
    'SeniorCitizen'
]

X = df[features]
y = df['Churn']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save
MODEL_DIR = os.path.join(BASE_DIR, "models")

pickle.dump(model, open(os.path.join(MODEL_DIR, "model.pkl"), "wb"))
pickle.dump(scaler, open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb"))
pickle.dump(features, open(os.path.join(MODEL_DIR, "features.pkl"), "wb"))

print("Model trained and saved successfully!")