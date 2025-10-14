# src/feature_eng.py
import pandas as pd

def add_features(df):
    """
    Adds derived features to the dataframe.
    - age_group from 'age'
    - symptom_cat from 'symptom_score' (fixed bug where previous code referenced symptom_severity)
    Returns modified df and list of new feature names
    """
    df = df.copy()
    df['age_group'] = pd.cut(df['age'], bins=[0, 30, 50, 70, 100], labels=['Young', 'Adult', 'Middle-aged', 'Senior'])
    
    # Ensure column exists
    if 'symptom_score' in df.columns:
        df['symptom_cat'] = pd.cut(df['symptom_score'], bins=[0,3,6,10], labels=['Mild','Moderate','Severe'])
    else:
        # create empty mild category if symptom_score missing
        df['symptom_cat'] = 'Unknown'

    new_features = ['age_group', 'symptom_cat']
    return df, new_features
