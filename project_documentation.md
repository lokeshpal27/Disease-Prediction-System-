# Disease Prediction System Documentation

## 1. Project Overview
The Disease Prediction System is a machine learning-based web application that predicts diseases based on user-selected symptoms. The system uses multiple machine learning models to provide accurate predictions and selects the best performing model for deployment.

## 2. Project Structure
```
disease_prediction/
├── app.py                 # Flask web application
├── main.py               # Model training and prediction logic
├── preprocessing.py      # Data preprocessing pipeline
├── model.pkl            # Trained model (generated after training)
├── Training.csv         # Dataset
└── templates/
    └── index.html       # Web interface template
```

## 3. Data Preprocessing (preprocessing.py)

### 3.1 Data Loading
- The system loads data from 'Training.csv'
- The dataset contains symptoms and corresponding diseases
- Each row represents a case with symptoms marked as 1 (present) or 0 (absent)

### 3.2 Preprocessing Steps
1. **Data Cleaning**
   - Removes unnecessary columns (e.g., 'Unnamed: 133')
   - Handles missing values using SimpleImputer with 'most_frequent' strategy
   - Why: Ensures data quality and consistency

2. **Label Encoding**
   - Uses LabelEncoder to convert disease names to numerical values
   - Why: Machine learning models require numerical input

3. **Data Balancing**
   - Implements SMOTE (Synthetic Minority Over-sampling Technique)
   - Why: Prevents bias towards majority classes
   - Ensures equal representation of all diseases

4. **Feature Scaling**
   - Uses StandardScaler to normalize features
   - Why: Improves model performance and convergence
   - Makes features comparable on the same scale

## 4. Model Training (main.py)

### 4.1 Model Selection
The system implements four different models:
1. **Random Forest**
   - Why: Good for handling non-linear relationships
   - Handles high-dimensional data well
   - Less prone to overfitting

2. **Logistic Regression**
   - Why: Simple and interpretable
   - Good baseline model
   - Fast training and prediction

3. **Support Vector Machine (SVM)**
   - Why: Effective in high-dimensional spaces
   - Good for binary classification
   - Robust against overfitting

4. **XGBoost**
   - Why: State-of-the-art performance
   - Handles complex patterns
   - Good for structured data

### 4.2 Training Process
1. **Data Splitting**
   - 80% training, 20% testing
   - Why: Standard practice for model evaluation
   - Ensures sufficient data for training

2. **Model Training**
   - Each model is trained on the training set
   - Hyperparameters are set with random_state=42 for reproducibility

3. **Model Evaluation**
   - Accuracy is calculated for each model
   - Best model is selected based on accuracy
   - Model and related objects are saved to 'model.pkl'

## 5. Web Application (app.py)

### 5.1 Flask Setup
- Creates a web server using Flask
- Loads the trained model at startup
- Why: Provides a user-friendly interface

### 5.2 Routes
1. **Home Route ('/')**
   - Serves the main web interface
   - Why: Entry point for users

2. **Prediction Route ('/predict')**
   - Handles POST requests with symptom data
   - Returns JSON response with prediction
   - Why: Enables real-time predictions

### 5.3 Error Handling
- Catches and handles exceptions
- Returns appropriate error messages
- Why: Ensures robust application behavior

## 6. User Interface (templates/index.html)

### 6.1 Features
1. **Searchable Dropdown**
   - Allows easy symptom selection
   - Why: Improves user experience
   - Reduces input errors

2. **Real-time Prediction**
   - Shows results immediately
   - Why: Provides instant feedback

3. **Responsive Design**
   - Works on both desktop and mobile
   - Why: Ensures accessibility

## 7. Usage Instructions

### 7.1 Setup
1. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### 7.2 Running the Application
1. Train the model:
```bash
python main.py
```

2. Start the web server:
```bash
python app.py
```

3. Access the application:
- Open http://localhost:5000 in your browser
- Select symptoms
- Click "Predict Disease"

## 8. Technical Decisions and Justifications

### 8.1 Data Preprocessing
- **SMOTE**: Chosen to handle class imbalance
- **StandardScaler**: Selected for feature normalization
- **LabelEncoder**: Used for categorical variable encoding

### 8.2 Model Selection
- Multiple models implemented for comparison
- Best model selected based on accuracy
- Model persistence using pickle

### 8.3 Web Framework
- Flask chosen for simplicity and flexibility
- JSON responses for API compatibility
- Error handling for robustness

## 9. Future Improvements

### 9.1 Potential Enhancements
1. **Model Improvements**
   - Add more machine learning models
   - Implement model ensemble
   - Add confidence scores

2. **Feature Additions**
   - User authentication
   - Prediction history
   - Disease information display
   - Symptom categories

3. **UI Improvements**
   - Dark mode
   - Mobile app version
   - Multi-language support

## 10. Conclusion
The Disease Prediction System demonstrates the practical application of machine learning in healthcare. It provides a user-friendly interface for disease prediction based on symptoms, using multiple models to ensure accurate predictions. The system is designed to be maintainable, scalable, and user-friendly. 