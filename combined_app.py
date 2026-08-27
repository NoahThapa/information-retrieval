import sys
import os

# PATH CONFIGURATION


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

sys.path.append(os.path.join(BASE_DIR, "task1_search_engine", "backend"))

sys.path.append(os.path.join(BASE_DIR, "task2_clustering"))


# IMPORTS


import streamlit as st
import pandas as pd

from task1_search_engine.backend.indexer import load_index, load_tfidf

from task1_search_engine.backend.query_processor import search

from task2_clustering.clustering import load_model, predict_cluster

# DIRECTORIES


TASK1_DATA_DIR = os.path.join(BASE_DIR, "task1_search_engine", "data")

TASK2_DIR = os.path.join(BASE_DIR, "task2_clustering")


# CLUSTER INFORMATION


CLUSTER_LABELS = {0: "Economics", 1: "Entertainment", 2: "Politics"}

CLUSTER_ICONS = {0: "📈", 1: "🎬", 2: "🏛️"}

CLUSTER_DESCRIPTIONS = {
    0: "Business, finance, markets and economic topics.",
    1: "Movies, celebrities, media and entertainment.",
    2: "Government, elections, policy and political affairs.",
}


# PAGE CONFIG


st.set_page_config(
    page_title="IR Assignment | ST7071CEM",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# SIDEBAR


with st.sidebar:

    st.title("Nahakul Thapa")  # student logo

    st.caption("Coventry ID :11495103")

    st.divider()

    st.subheader("Assignment")

    st.markdown("""
        **Task 1 — Publication Search**

        - Inverted Index
        - TF-IDF
        - Cosine Similarity
        - Author Search
        - Co-author Search

        **Task 2 — Document Clustering**

        - TF-IDF
        - K-Means
        - Topic Discovery
        """)

    st.divider()

    st.caption(
        "Coventry University\n" "Centre for Healthcare & Community Transformation"
    )


# MAIN TITLE


st.title("Information Retrieval -   ST7071CEM")

st.caption(
    "Search academic publications and classify news documents "
    "using information retrieval and machine learning techniques."
)


# TABS


tab1, tab2 = st.tabs(["🔍 Publication Search", "📰 Document Clustering"])


# TASK 1 — PUBLICATION SEARCH


with tab1:

    st.header("Coventry Healthcare & Community Transformation")

    st.write("Search publications by topic, title, abstract, " "author, or co-author.")

    # LOAD DATA

    @st.cache_data
    def load_task1_data():

        df = pd.read_csv(os.path.join(TASK1_DATA_DIR, "processed_database.csv"))

        index = load_index(os.path.join(TASK1_DATA_DIR, "indexes.json"))

        vectorizer, tfidf_matrix = load_tfidf(os.path.join(TASK1_DATA_DIR, "tfidf"))

        return (df, index, vectorizer, tfidf_matrix)

    try:

        df, index, vectorizer1, tfidf_matrix = load_task1_data()

    except Exception as e:

        st.error("Could not load the publication database.")

        st.exception(e)

        st.stop()

    # DATABASE STATISTICS

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric("Publications", f"{len(df):,}")

    with col2:

        st.metric("Vocabulary", f"{len(vectorizer1.vocabulary_):,}")

    with col3:

        st.metric("Retrieval Model", "TF-IDF")

    with col4:

        st.metric("Ranking", "Cosine")

    st.divider()

    # SEARCH AREA

    st.subheader("Search Publications")

    query = st.text_input(
        "Search query",
        placeholder=("Example: diabetes, mental health, " "John Smith..."),
        key="task1_query",
    )

    # Search tips
    with st.expander("💡 Search tips"):

        st.markdown("""
            You can search using:

            - **Topic:** `diabetes`
            - **Multiple terms:** `diabetes surgery`
            - **Author:** `John Smith`
            - **Co-author:** `Mary Jones`
            - **Topic + author:** `John Smith diabetes`

            Results are ranked using TF-IDF and cosine
            similarity, with author matching also considered.
            """)

    # PERFORM SEARCH

    if query.strip():

        with st.spinner("Searching publications..."):

            try:

                results = search(query, index, df, vectorizer1, tfidf_matrix)

            except Exception as e:

                st.error("An error occurred while searching.")

                st.exception(e)

                st.stop()

        # RESULTS SUMMARY

        result_col1, result_col2 = st.columns([3, 1])

        with result_col1:

            st.subheader(f"Search results for: `{query}`")

        with result_col2:

            st.metric("Results", len(results))

        # NO RESULTS

        if results.empty:

            st.warning("No publications found.")

            st.info(
                "Try a different keyword, publication topic, "
                "author name, or co-author name."
            )

        # DISPLAY RESULTS

        else:

            for result_number, (_, row) in enumerate(results.iterrows(), start=1):

                title = row.get("title", "Untitled publication")

                link = row.get("link", "")

                author = row.get("author", "")

                profile_url = row.get("profile_url", "")

                published = row.get("published", "Unknown date")

                all_authors = row.get("all_authors", "")

                abstract = row.get("abstract", "")

                # RESULT CARD

                with st.container(border=True):

                    # Result number + title
                    st.markdown(f"### {result_number}. [{title}]({link})")

                    # SCORE

                    if "similarity_score" in row and pd.notna(row["similarity_score"]):

                        st.caption(
                            f"🎯 Relevance score: " f"**{row['similarity_score']:.4f}**"
                        )

                    # AUTHORS

                    st.markdown("**👥 Authors**")

                    author = row.get("author", "")
                    profile_url = row.get("profile_url", "")
                    all_authors = row.get("all_authors", "")

                    if pd.notna(all_authors) and str(all_authors).strip():

                        authors = [
                            a.strip() for a in str(all_authors).split(";") if a.strip()
                        ]

                        author_display = []

                        for name in authors:

                            # Primary author → clickable
                            if (
                                name.strip() == str(author).strip()
                                and pd.notna(profile_url)
                                and str(profile_url).strip()
                            ):
                                author_display.append(f"[{name}]({profile_url})")

                            # Co-authors → normal text
                            else:
                                author_display.append(name)

                        st.write(" · ".join(author_display))

                    else:

                        if pd.notna(author) and str(author).strip():

                            if pd.notna(profile_url) and str(profile_url).strip():
                                st.write(f"[{author}]({profile_url})")
                            else:
                                st.write(str(author))

                        else:

                            st.write("Author information unavailable.")

                    # PUBLICATION DATE

                    st.caption(f"📅 Published: {published}")

                    # ABSTRACT

                    if pd.notna(abstract) and str(abstract).strip():

                        with st.expander("📖 View Abstract"):

                            st.write(str(abstract))


# TASK 2 — DOCUMENT CLUSTERING


with tab2:

    st.header("News Document Clustering")

    st.write(
        "Enter a news document and the trained K-Means "
        "model will assign it to one of the discovered topics."
    )

    # LOAD MODEL

    @st.cache_resource
    def get_task2_model():

        return load_model(TASK2_DIR)

    try:

        vectorizer2, kmeans = get_task2_model()

    except Exception as e:

        st.error("Could not load the clustering model.")

        st.exception(e)

        st.stop()

    # MODEL INFORMATION

    st.subheader("Model Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric("Algorithm", "K-Means")

    with col2:

        st.metric("Clusters", kmeans.n_clusters)

    with col3:

        st.metric("Features", len(vectorizer2.vocabulary_))

    st.divider()

    # CLUSTER OVERVIEW

    st.subheader("Discovered Topics")

    cluster_columns = st.columns(len(CLUSTER_LABELS))

    for cluster_id, column in enumerate(cluster_columns):

        with column:

            icon = CLUSTER_ICONS.get(cluster_id, "📄")

            label = CLUSTER_LABELS.get(cluster_id, f"Cluster {cluster_id}")

            description = CLUSTER_DESCRIPTIONS.get(
                cluster_id, "Discovered document topic."
            )

            with st.container(border=True):

                st.markdown(f"## {icon}")

                st.markdown(f"**Cluster {cluster_id} — {label}**")

                st.caption(description)

    st.divider()

    # DOCUMENT INPUT

    st.subheader("Classify a Document")

    user_text = st.text_area(
        "News document",
        placeholder=("Paste a sentence or short news article here..."),
        height=200,
        key="task2_text",
    )

    if user_text.strip():

        word_count = len(user_text.split())

        st.caption(f"📝 {word_count} words · " f"{len(user_text):,} characters")

    # CLASSIFICATION

    if st.button("🚀 Classify Document", use_container_width=True):

        if not user_text.strip():

            st.warning("Please enter some text first.")

        else:

            with st.spinner("Analysing document..."):

                try:

                    cluster = predict_cluster(user_text, vectorizer2, kmeans)

                except Exception as e:

                    st.error("Classification failed.")

                    st.exception(e)

                    st.stop()

            label = CLUSTER_LABELS.get(cluster, f"Cluster {cluster}")

            icon = CLUSTER_ICONS.get(cluster, "📄")

            description = CLUSTER_DESCRIPTIONS.get(
                cluster, "Automatically discovered topic."
            )

            # RESULT

            st.success(
                f"{icon} Document assigned to " f"**Cluster {cluster} — {label}**"
            )

            st.info(description)


# FOOTER


st.divider()

st.caption(
    "ST7071CEM · Information Retrieval Coursework "
    "· TF-IDF · Cosine Similarity · Inverted Index · K-Means"
)
