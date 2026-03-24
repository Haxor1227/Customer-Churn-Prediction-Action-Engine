import shap
import pickle

# Load model
model = pickle.load(open("models/model.pkl", "rb"))

def explain_model(X_sample):
    explainer = shap.Explainer(model)
    shap_values = explainer(X_sample)

    return shap_values