import os
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from preprocess import preprocess_text
from indexer import load_index, load_tfidf

def process_query(raw_query):
    processed = preprocess_text(raw_query)
    return processed.split()

def intersection(list_of_lists):
    if not list_of_lists:
        return []
    result = set(list_of_lists[0])
    for lst in list_of_lists[1:]:
        result = result & set(lst)
    return sorted(result)

def union(list_of_lists):
    result = set()
    for lst in list_of_lists:
        result = result | set(lst)
    return sorted(result)

def get_similarity_scores(raw_query, vectorizer, tfidf_matrix):
    processed_query = preprocess_text(raw_query)
    query_vector = vectorizer.transform([processed_query])
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
    return similarities

def search(raw_query, index, df, vectorizer=None, tfidf_matrix=None):
    query_words = process_query(raw_query)

    matched_lists = []
    for word in query_words:
        if word in index:
            matched_lists.append(index[word])

    if not matched_lists:
        return pd.DataFrame()

    high_rank = intersection(matched_lists)
    all_matches = union(matched_lists)
    low_rank = [row for row in all_matches if row not in high_rank]

    scores = None
    if vectorizer is not None and tfidf_matrix is not None:
        scores = get_similarity_scores(raw_query, vectorizer, tfidf_matrix)
        high_rank = sorted(high_rank, key=lambda i: scores[i], reverse=True)
        low_rank = sorted(low_rank, key=lambda i: scores[i], reverse=True)

    ranked_row_order = high_rank + low_rank
    results = df.loc[ranked_row_order].reset_index(drop=True)

    if scores is not None:
        results['similarity_score'] = [round(scores[i], 4) for i in ranked_row_order]

    return results

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    df = pd.read_csv(os.path.join(data_dir, 'processed_database.csv'))
    index = load_index(os.path.join(data_dir, 'indexes.json'))
    vectorizer, tfidf_matrix = load_tfidf(os.path.join(data_dir, 'tfidf'))

    results = search("diabetes surgery", index, df, vectorizer, tfidf_matrix)
    print(f"Found {len(results)} results")
    print(results[['title', 'author', 'similarity_score']].head(10))