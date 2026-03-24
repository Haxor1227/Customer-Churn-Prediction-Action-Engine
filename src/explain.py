import shap
import pickle
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = pickle.load(open(os.path.join(BASE_DIR, "models/model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "models/scaler.pkl"), "rb"))
features = pickle.load(open(os.path.join(BASE_DIR, "models/features.pkl"), "rb"))

explainer = shap.Explainer(model)

def get_shap_values(input_dict):
    # Convert input_dict → ordered list
    input_list = [input_dict[feature] for feature in features]

    # Scale input
    input_array = np.array(input_list).reshape(1, -1)
    input_array = scaler.transform(input_array)

    # Get SHAP values
    shap_values = explainer(input_array)

    # ✅ Properly attach feature names
    shap_values = shap.Explanation(
        values=shap_values.values,
        base_values=shap_values.base_values,
        data=input_array,
        feature_names=features
    )

    return shap_values, input_array