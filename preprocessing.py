import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import seaborn as sns
import matplotlib.pyplot as plt

def load_data(file_path='Training.csv'):
    return pd.read_csv(file_path)

def preprocess_data(df):
    df_processed = df.copy()
    if 'Unnamed: 133' in df_processed.columns:
        df_processed = df_processed.drop('Unnamed: 133', axis=1)
    le = LabelEncoder()
    df_processed['prognosis'] = le.fit_transform(df_processed['prognosis'])
    imputer = SimpleImputer(strategy='most_frequent')
    df_processed = pd.DataFrame(
        imputer.fit_transform(df_processed),
        columns=df_processed.columns
    )
    return df_processed, le

def balance_data(X, y):
    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X, y)
    return X_balanced, y_balanced

def scale_features(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

def prepare_data(file_path='Training.csv', balance=True, scale=True):
    df = load_data(file_path)
    df_processed, label_encoder = preprocess_data(df)
    X = df_processed.drop('prognosis', axis=1)
    y = df_processed['prognosis']
    if balance:
        X, y = balance_data(X, y)
    if scale:
        X, scaler = scale_features(X)
    else:
        scaler = None
    return X, y, label_encoder, scaler

if __name__ == "__main__":
    # Example usage
    X, y, label_encoder, scaler = prepare_data()
    print(f"Processed data shape: {X.shape}")
    print(f"Number of unique classes: {len(np.unique(y))}")
