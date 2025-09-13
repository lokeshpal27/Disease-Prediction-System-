import numpy as np
from preprocessing import prepare_data
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import pickle
import os

def train_and_evaluate_models():
    print("Preparing data...")
    X, y, label_encoder, scaler = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'XGBoost': XGBClassifier(random_state=42)
    }
    results = {}
    print("\nTraining and evaluating models...")
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {
            'model': model,
            'accuracy': accuracy
        }
        print(f"{name} Accuracy: {accuracy:.4f}")
    best_model_name = max(results, key=lambda x: results[x]['accuracy'])
    best_model = results[best_model_name]['model']
    print(f"\nBest Model: {best_model_name}")
    print(f"Best Accuracy: {results[best_model_name]['accuracy']:.4f}")
    model_data = {
        'model': best_model,
        'label_encoder': label_encoder,
        'scaler': scaler,
        'model_name': best_model_name,
        'accuracy': results[best_model_name]['accuracy']
    }
    with open('model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    print("\nBest model saved to 'model.pkl'")
    return best_model, label_encoder, scaler

def load_model():
    if not os.path.exists('model.pkl'):
        print("Model file not found. Training new model...")
        return train_and_evaluate_models()
    print("Loading saved model...")
    with open('model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    print(f"Loaded {model_data['model_name']} model with accuracy: {model_data['accuracy']:.4f}")
    return (model_data['model'], 
            model_data['label_encoder'], 
            model_data['scaler'])

def predict_disease(model, label_encoder, scaler, symptoms):
    symptoms_array = np.array(symptoms).reshape(1, -1)
    if scaler is not None:
        symptoms_array = scaler.transform(symptoms_array)
    prediction = model.predict(symptoms_array)
    disease = label_encoder.inverse_transform(prediction)
    return disease[0]

if __name__ == "__main__":
    model, label_encoder, scaler = train_and_evaluate_models()
    example_symptoms = [0] * 132
    example_symptoms[0] = 1
    example_symptoms[1] = 1
    predicted_disease = predict_disease(model, label_encoder, scaler, example_symptoms)
    print("\nPredicted Disease:", predicted_disease) 