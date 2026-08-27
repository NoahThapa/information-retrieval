import os
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD

from clustering import (
    load_documents,
    build_clustering_model,
    save_model,
    load_model,
    predict_cluster,
    evaluate_clusters,
    compute_silhouette,
    cluster_category_mapping,
    get_top_terms_per_cluster
)


BASE_DIR = os.path.dirname(__file__)

DOCS_PATH = os.path.join(
    BASE_DIR,
    'documents.xlsx'
)



# Training
def train():

    df = load_documents(DOCS_PATH)

    print(f"Loaded {len(df)} documents")

    print("\nTrue category distribution:")
    print(
        df['true_category'].value_counts()
    )

    # Build model
    df, vectorizer, kmeans = (
        build_clustering_model(
            df,
            n_clusters=3
        )
    )
    # Visualise K-Means clusters

    # Create cluster -> category mapping
    mapping = cluster_category_mapping(df)
    tfidf_matrix = vectorizer.transform(
        df['processed_text']
    )

    svd = TruncatedSVD(
        n_components=2,
        random_state=42
    )

    reduced = svd.fit_transform(
        tfidf_matrix
    )

    plt.figure(figsize=(8, 6))

    for cluster in sorted(df['cluster'].unique()):
        points = reduced[df['cluster'] == cluster]
        category = mapping[cluster]

        plt.scatter(
            points[:, 0],
            points[:, 1],
            label=category,
            alpha=0.7
        )

    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.title('K-Means Clustering of News Documents')
    plt.legend()
    plt.tight_layout()
    plt.show()


    # Save model
    save_model(
        vectorizer,
        kmeans,
        BASE_DIR
    )

    # Cluster counts
    print("\nCluster assignment counts:")
    print(
        df['cluster'].value_counts()
        .sort_index()
    )

    # Cross-tabulation
    print(
        "\nCross-tabulation "
        "(true category vs. discovered cluster):"
    )

    print(
        evaluate_clusters(df)
    )

    # Cluster → category mapping
    mapping = cluster_category_mapping(df)

    print(
        "\nCluster interpretation:"
    )

    for cluster, category in mapping.items():

        print(
            f"Cluster {cluster} -> "
            f"{category}"
        )

    # Top terms
    print(
        "\nTop terms in each cluster:"
    )

    top_terms = get_top_terms_per_cluster(
        vectorizer,
        kmeans,
        top_n=10
    )

    for cluster, terms in top_terms.items():

        print(
            f"Cluster {cluster}: "
            f"{', '.join(terms)}"
        )

    # Silhouette score
    score = compute_silhouette(
        vectorizer,
        df
    )

    print(
        f"\nSilhouette score: "
        f"{score:.4f}"
    )

    return df, vectorizer, kmeans



# Classify new document


def classify_new_document(text):

    vectorizer, kmeans = load_model(
        BASE_DIR
    )

    cluster = predict_cluster(
        text,
        vectorizer,
        kmeans
    )

    # need the training dataframe to determine the dominant category.
    df = load_documents(DOCS_PATH)

    df, _, _ = build_clustering_model(
        df,
        n_clusters=3
    )

    mapping = cluster_category_mapping(df)

    predicted_category = mapping[
        cluster
    ]

    print(
        "\nNew document:"
    )

    print(text)

    print(
        f"\nAssigned to cluster: "
        f"{cluster}"
    )

    print(
        f"Predicted category: "
        f"{predicted_category}"
    )

    return cluster, predicted_category



# Main


if __name__ == "__main__":

    train()

    sample = (
        "The government announced new "
        "economic policies today affecting "
        "interest rates."
    )

    classify_new_document(sample)