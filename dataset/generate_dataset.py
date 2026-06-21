import os
import pandas as pd
import numpy as np

def generate_data(num_samples=300):
    """
    Generates synthetic interview response data with standard features.
    
    Features:
    - answer_length: Number of words in the response (e.g., 10 to 350)
    - keyword_count: Number of relevant keywords found in the response (e.g., 0 to 10)
    - relevance_score: Similarity of the response to the target topic/ideal response (0.0 to 1.0)
    - communication_score: Combined measure of grammatical accuracy, filler word absence, and pacing (0.0 to 1.0)
    
    Target:
    - overall_score: Overall performance grade (0 to 100)
    """
    # Seed for reproducibility
    np.random.seed(42)
    
    # Generate random features
    answer_length = np.random.randint(15, 300, size=num_samples)
    keyword_count = np.random.randint(0, 10, size=num_samples)
    relevance_score = np.random.uniform(0.1, 1.0, size=num_samples)
    communication_score = np.random.uniform(0.2, 1.0, size=num_samples)
    
    # Heuristic formula for overall score + random noise
    # relevance: 40%, communication: 30%, keyword density: 15%, answer depth (length): 15%
    base_score = (
        (relevance_score * 40) + 
        (communication_score * 30) + 
        (np.minimum(keyword_count / 6.0, 1.0) * 15) + 
        (np.minimum(answer_length / 150.0, 1.0) * 15)
    )
    
    # Add random normal noise (std dev = 3.0)
    noise = np.random.normal(0, 3.0, size=num_samples)
    overall_score = np.clip(base_score + noise, 0, 100)
    
    # Create DataFrame
    df = pd.DataFrame({
        'answer_length': answer_length,
        'keyword_count': keyword_count,
        'relevance_score': np.round(relevance_score, 2),
        'communication_score': np.round(communication_score, 2),
        'overall_score': np.round(overall_score, 1)
    })
    
    # Ensure directory exists
    os.makedirs('dataset', exist_ok=True)
    
    # Save to CSV
    csv_path = os.path.join('dataset', 'interview_dataset.csv')
    df.to_csv(csv_path, index=False)
    print(f"Dataset generated successfully with {num_samples} samples at: {csv_path}")

if __name__ == '__main__':
    generate_data()
