import pickle
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = pickle.load(open(os.path.join(BASE_DIR, "models/model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "models/scaler.pkl"), "rb"))
features = pickle.load(open(os.path.join(BASE_DIR, "models/features.pkl"), "rb"))

def predict_churn(input_dict):
    input_list = [input_dict[feature] for feature in features]

    input_array = np.array(input_list).reshape(1, -1)
    input_array = scaler.transform(input_array)

    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0][1]

    return prediction, probability