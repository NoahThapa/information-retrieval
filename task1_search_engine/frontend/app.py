import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))

import streamlit as st
import pandas as pd
from indexer import load_index, load_tfidf
from query_processor import search

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(DATA_DIR, 'processed_database.csv'))
    index = load_index(os.path.join(DATA_DIR, 'indexes.json'))
    vectorizer, tfidf_matrix = load_tfidf(os.path.join(DATA_DIR, 'tfidf'))
    return df, index, vectorizer, tfidf_matrix

st.title("Coventry Healthcare & Community Transformation — Publication Search")
st.write("Search publications by members of the Centre for Healthcare and Community Transformation.")

df, index, vectorizer, tfidf_matrix = load_data()

query = st.text_input("Enter your search query:")

if query:
    results = search(query, index, df, vectorizer, tfidf_matrix)
    st.write(f"Found {len(results)} result(s)")

    for _, row in results.iterrows():
        st.markdown(f"### [{row['title']}]({row['link']})")

        if 'similarity_score' in row:
            st.caption(f"Relevance score: {row['similarity_score']}")

        if pd.notna(row['all_authors']):
            authors_text = row['all_authors'].replace(
                row['author'], f"[{row['author']}]({row['profile_url']})"
            )
        else:
            authors_text = f"[{row['author']}]({row['profile_url']})"
        st.markdown(f"**Authors:** {authors_text} — *{row['published']}*")

        if pd.notna(row['abstract']):
            with st.expander("Abstract"):
                st.write(row['abstract'])
        st.markdown("---")