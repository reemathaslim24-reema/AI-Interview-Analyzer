import os
import pickle
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Define file paths
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'interview_model.pkl')
DATASET_PATH = os.path.join('dataset', 'interview_dataset.csv')

def train_model():
    """
    Loads dataset, trains a RandomForestRegressor, evaluates it,
    and serializes the trained model to models/interview_model.pkl.
    """
    print("Starting ML Model Training...")
    
    # Self-healing: if dataset doesn't exist, generate it
    if not os.path.exists(DATASET_PATH):
        print("Dataset not found. Generating synthetic dataset first...")
        from dataset.generate_dataset import generate_data
        generate_data()
        
    # Read dataset
    df = pd.read_csv(DATASET_PATH)
    
    # Split into features (X) and target (y)
    X = df[['answer_length', 'keyword_count', 'relevance_score', 'communication_score']]
    y = df['overall_score']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize Random Forest Regressor
    # n_estimators=100, max_depth=8 to prevent overfitting
    model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model trained successfully!")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R-squared (R2) Score: {r2:.2f}")
    
    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
        
    print(f"Model saved to: {MODEL_PATH}")
    return model

def load_model():
    """
    Loads and returns the trained Random Forest model.
    If the model doesn't exist, it triggers the training process first.
    """
    if not os.path.exists(MODEL_PATH):
        print("Model file not found. Launching training process...")
        return train_model()
        
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        print(f"Error loading model: {e}. Retraining...")
        return train_model()

def predict_score(answer_length, keyword_count, relevance_score, communication_score):
    """
    Predicts the overall interview performance score using the trained model.
    
    Parameters:
    - answer_length: int
    - keyword_count: int
    - relevance_score: float (0.0 to 1.0)
    - communication_score: float (0.0 to 1.0)
    
    Returns:
    - predicted_score: float (0.0 to 100.0)
    """
    model = load_model()
    
    # Format input as a 2D array / DataFrame
    input_data = pd.DataFrame([{
        'answer_length': answer_length,
        'keyword_count': keyword_count,
        'relevance_score': relevance_score,
        'communication_score': communication_score
    }])
    
    # Predict and return scalar
    predicted_score = model.predict(input_data)[0]
    return float(np.round(predicted_score, 1))

if __name__ == '__main__':
    train_model()
