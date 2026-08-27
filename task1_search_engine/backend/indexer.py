import json
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

def build_index(df):
    index = {}
    for row_number, row in df.iterrows():
        processed_title = row['processed_title']
        if not isinstance(processed_title, str) or processed_title == "":
            continue
        words = processed_title.split()
        for word in words:
            if word not in index:
                index[word] = []
            if row_number not in index[word]:
                index[word].append(row_number)
    return index

def save_index(index, path):
    with open(path, 'w') as f:
        json.dump(index, f, sort_keys=True, indent=4)

def load_index(path):
    with open(path, 'r') as f:
        return json.load(f)

def build_tfidf(df, path_prefix):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df['processed_title'].fillna(""))
    joblib.dump(vectorizer, f"{path_prefix}_vectorizer.joblib")
    joblib.dump(tfidf_matrix, f"{path_prefix}_matrix.joblib")
    return vectorizer, tfidf_matrix

def load_tfidf(path_prefix):
    vectorizer = joblib.load(f"{path_prefix}_vectorizer.joblib")
    tfidf_matrix = joblib.load(f"{path_prefix}_matrix.joblib")
    return vectorizer, tfidf_matrix

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    df = pd.read_csv(os.path.join(data_dir, 'processed_database.csv'))

    index = build_index(df)
    save_index(index, os.path.join(data_dir, 'indexes.json'))
    print(f"Index built with {len(index)} unique words across {len(df)} publications.")
    print("Sample entry — 'diabetes':", index.get('diabetes', 'not found'))

    tfidf_path_prefix = os.path.join(data_dir, 'tfidf')
    build_tfidf(df, tfidf_path_prefix)
    print("TF-IDF matrix built and saved.")