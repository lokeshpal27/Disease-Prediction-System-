import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')  # Set the backend to Agg
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

class MLModels:
    def __init__(self):
        self.models = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'gradient_boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
            'svm': SVC(probability=True, random_state=42)
        }
        self.best_model = None
        self.best_score = 0
        self.best_model_name = None
        
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train multiple models and select the best one"""
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_val)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_val, y_pred)
            results[name] = accuracy
            
            print(f"{name} Accuracy: {accuracy:.4f}")
            print("\nClassification Report:")
            print(classification_report(y_val, y_pred))
            
            # Update best model
            if accuracy > self.best_score:
                self.best_score = accuracy
                self.best_model = model
                self.best_model_name = name
                
        return results
    
    def plot_results(self, results):
        """Plot the results of different models"""
        plt.figure(figsize=(10, 6))
        models = list(results.keys())
        scores = list(results.values())
        
        plt.bar(models, scores)
        plt.title('Model Comparison')
        plt.xlabel('Models')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45)
        plt.tight_layout()
        # Save the plot instead of showing it
        plt.savefig('model_comparison.png')
        plt.close()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix for the best model"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        # Save the plot instead of showing it
        plt.savefig('confusion_matrix.png')
        plt.close()
    
    def predict(self, X):
        """Make predictions using the best model"""
        if self.best_model is None:
            raise ValueError("No model has been trained yet!")
        return self.best_model.predict(X)
    
    def predict_proba(self, X):
        """Get probability predictions using the best model"""
        if self.best_model is None:
            raise ValueError("No model has been trained yet!")
        return self.best_model.predict_proba(X)
    
    def save_best_model(self, filepath='best_model.pkl'):
        """Save the best model to a pickle file"""
        if self.best_model is None:
            raise ValueError("No model has been trained yet!")
            
        # Create a dictionary with model and metadata
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'accuracy': self.best_score
        }
        
        # Save to pickle file
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"\nBest model ({self.best_model_name}) saved to {filepath}")
        print(f"Model accuracy: {self.best_score:.4f}")
    
    @staticmethod
    def load_model(filepath='best_model.pkl'):
        """Load a model from a pickle file"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No model file found at {filepath}")
            
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
            
        print(f"\nLoaded model: {model_data['model_name']}")
        print(f"Model accuracy: {model_data['accuracy']:.4f}")
        
        return model_data['model'], model_data['label_encoder'] 