from flask import Flask, render_template, request, jsonify
import numpy as np
from main import load_model, predict_disease

app = Flask(__name__)

print("Loading model...")
model, label_encoder, scaler = load_model()
print("Model loading completed!")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        symptoms = [0] * 132
        selected_symptoms = request.form.getlist('symptoms')
        for symptom in selected_symptoms:
            try:
                index = int(symptom)
                symptoms[index] = 1
            except ValueError:
                continue
        prediction = predict_disease(model, label_encoder, scaler, symptoms)
        return jsonify({
            'success': True,
            'prediction': prediction
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True) 