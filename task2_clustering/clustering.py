import os
import string
import joblib
import pandas as pd
import nltk

from nltk.corpus import stopwords, wordnet
from nltk import pos_tag
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# NLP setup
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
def get_wordnet_pos(word):
    tag = pos_tag([word])[0][1][0].upper()
    tag_map = {
        "J": wordnet.ADJ,
        "N": wordnet.NOUN,
        "V": wordnet.VERB,
        "R": wordnet.ADV
    }
    return tag_map.get(tag, wordnet.NOUN)
def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Remove punctuation
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )
    # Tokenize
    tokens = nltk.word_tokenize(text)
    # Stopword removal + lemmatization
    cleaned = [
        lemmatizer.lemmatize(
            token,
            get_wordnet_pos(token)
        )
        for token in tokens
        if token not in stop_words
    ]
    return " ".join(cleaned)



# Load documents
def load_documents(filepath):

    df = pd.read_excel(filepath)

    df = df.rename(
        columns={
            'category': 'true_category',
            'Category': 'true_category',
            'Text': 'text'
        }
    )

    df = df.dropna(
        subset=['text', 'true_category']
    )

    return df
# Build clustering model
def build_clustering_model(df, n_clusters=3):

    df = df.copy()
    # Preprocess text
    df['processed_text'] = df['text'].apply(
        preprocess_text
    )
    # TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=5000,
        max_df=0.5,       
        min_df=2,
        sublinear_tf=True,
        ngram_range=(1, 2)
    )
    tfidf_matrix = vectorizer.fit_transform(
        df['processed_text']
    )
    # K-Means
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )
    df['cluster'] = kmeans.fit_predict(
        tfidf_matrix
    )
    return df, vectorizer, kmeans



# Save / load model


def save_model(vectorizer, kmeans, output_dir):

    joblib.dump(
        vectorizer,
        os.path.join(
            output_dir,
            'vectorizer.joblib'
        )
    )

    joblib.dump(
        kmeans,
        os.path.join(
            output_dir,
            'kmeans_model.joblib'
        )
    )


def load_model(output_dir):

    vectorizer = joblib.load(
        os.path.join(
            output_dir,
            'vectorizer.joblib'
        )
    )

    kmeans = joblib.load(
        os.path.join(
            output_dir,
            'kmeans_model.joblib'
        )
    )

    return vectorizer, kmeans



# Predict cluster for new document


def predict_cluster(new_text, vectorizer, kmeans):

    processed = preprocess_text(new_text)

    vector = vectorizer.transform(
        [processed]
    )

    cluster = kmeans.predict(vector)[0]

    return cluster



# Evaluate clusters


def evaluate_clusters(df):

    return pd.crosstab(
        df['true_category'],
        df['cluster']
    )



# Map clusters to dominant categories


def cluster_category_mapping(df):

    mapping = {}

    for cluster in sorted(df['cluster'].unique()):

        subset = df[
            df['cluster'] == cluster
        ]

        dominant_category = (
            subset['true_category']
            .value_counts()
            .idxmax()
        )

        mapping[cluster] = dominant_category

    return mapping



# Silhouette score


def compute_silhouette(vectorizer, df):

    tfidf_matrix = vectorizer.transform(
        df['processed_text']
    )

    score = silhouette_score(
        tfidf_matrix,
        df['cluster']
    )

    return score



# Top terms for each cluster


def get_top_terms_per_cluster(
    vectorizer,
    kmeans,
    top_n=10
):

    terms = vectorizer.get_feature_names_out()

    cluster_terms = {}

    for cluster_id, centroid in enumerate(
        kmeans.cluster_centers_
    ):

        top_indices = centroid.argsort()[
            ::-1
        ][:top_n]

        top_terms = [
            terms[index]
            for index in top_indices
        ]

        cluster_terms[cluster_id] = top_terms

    return cluster_terms