import pandas as pd

def add_features(df):
    # Example: Age group
    df['age_group'] = pd.cut(df['age'], bins=[0, 30, 50, 70, 100], labels=['Young', 'Adult', 'Middle-aged', 'Senior'])
    
    # Example: Symptom severity category
    df['symptom_cat'] = pd.cut(df['symptom_severity'], bins=[0,3,6,10], labels=['Mild','Moderate','Severe'])
    
    return df
