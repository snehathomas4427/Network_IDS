# remove duplicates, handle NaNs, handle infinite vals, handle missing vals, encode labels, standardize numerical columns

import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data_folder = Path("../data/raw/CICIDS2017")
csv_files = list(data_folder.glob("*.csv"))
#create large dataframe (df)
df = pd.concat(
    [pd.read_csv(file, low_memory=False) for file in csv_files],
    ignore_index=True
)

def clean_data(df):
    df.columns = df.columns.str.strip()
    #replace inf
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    #remove duplicate features
    df.drop(columns=[
        "Subflow Fwd Packets",
        "Subflow Bwd Packets",
        "Fwd Header Length.1",
        "CWE Flag Count",
        "SYN Flag Count"
    ], inplace=True, errors="ignore")
    print("shape after removing dup cols:", df.shape)
    
    #remove constant cols
    constant_cols = df.columns[df.nunique() == 1]
    df.drop(columns=constant_cols, inplace=True)
    print("shape after removing const cols:", df.shape)
    
    #handle missing values (which is only Flow Bytes/s)
    cols = df.select_dtypes(include=np.number).columns #numeric columns
    df[cols] = df[cols].fillna(df[cols].median())
    
    #get rid of duplicate rows
    df = df.drop_duplicates()
    print("Duplicates after removal dup rows:", df.duplicated().sum())
    print("Shape after removal dup rows:", df.shape)
    
    return df

df = clean_data(df)

# separate x and y
X = df.drop(columns="Label") #input
y = df["Label"] #target

# encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# preprocessing report!!!!!!!!!

print("\nPreprocessing Report: ")

print(f"Final dataset shape: {df.shape}")
print(f"Remaining missing values: {df.isna().sum().sum()}")

remaining_inf = np.isinf(
    df.select_dtypes(include=np.number)
).sum().sum()

print(f"Remaining infinite values: {remaining_inf}")

print(f"Remaining duplicate rows: {df.duplicated().sum()}")

print(f"Number of features: {df.shape[1] - 1}")  # subtract Label

print("\nClass distribution:")
print(df["Label"].value_counts())

# print("\nFeatures:")
# print(df.columns.tolist())

# joblib.dump(scaler, "../models/scaler.pkl")
joblib.dump(encoder, "../models/label_encoder.pkl")

# joblib.dump(df, "../data/processed/CICIDS2017_cleaned.pkl")
joblib.dump(X_train, "../data/processed/X_train.pkl")
joblib.dump(X_test, "../data/processed/X_test.pkl")
joblib.dump(y_train, "../data/processed/y_train.pkl")
joblib.dump(y_test, "../data/processed/y_test.pkl")
