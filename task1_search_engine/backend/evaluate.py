import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    accuracy_score,
    f1_score,
    classification_report
)

from indexer import load_index, load_tfidf
from query_processor import search, process_query


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

DATA_DIR = os.path.join(
    os.path.dirname(__file__),
    '..',
    'data'
)


# ---------------------------------------------------------
# Evaluate one query
# ---------------------------------------------------------

def evaluate_query(
    query,
    ground_truth_relevant_ids,
    index,
    df,
    vectorizer,
    tfidf_matrix
):

    print("\n" + "=" * 70)
    print(f"EVALUATING QUERY: '{query}'")
    print("=" * 70)

    # -----------------------------------------------------
    # Run the search engine
    # -----------------------------------------------------

    results = search(
        query,
        index,
        df,
        vectorizer,
        tfidf_matrix
    )

    # IDs of documents retrieved by the search engine
    retrieved_ids = set(
        df.loc[
            df['title'].isin(results['title'])
        ].index
    )

    # -----------------------------------------------------
    # Create ground truth and predictions
    # for ALL documents in the collection
    # -----------------------------------------------------

    all_document_ids = list(df.index)

    y_true = [
        1 if doc_id in ground_truth_relevant_ids else 0
        for doc_id in all_document_ids
    ]

    y_pred = [
        1 if doc_id in retrieved_ids else 0
        for doc_id in all_document_ids
    ]

    # -----------------------------------------------------
    # Confusion Matrix
    # -----------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[1, 0]
    )

    tp = cm[0, 0]
    fn = cm[0, 1]
    fp = cm[1, 0]
    tn = cm[1, 1]

    # -----------------------------------------------------
    # Metrics
    # -----------------------------------------------------

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    # -----------------------------------------------------
    # Print results
    # -----------------------------------------------------

    print("\nEvaluation Summary")
    print("-" * 50)

    print(f"Total documents:       {len(all_document_ids)}")
    print(f"Relevant documents:    {len(ground_truth_relevant_ids)}")
    print(f"Retrieved documents:   {len(retrieved_ids)}")

    print("\nConfusion Matrix Values")
    print("-" * 50)

    print(f"True Positive (TP):    {tp}")
    print(f"False Positive (FP):   {fp}")
    print(f"False Negative (FN):   {fn}")
    print(f"True Negative (TN):    {tn}")

    print("\nPerformance Metrics")
    print("-" * 50)

    print(f"Precision:  {precision:.4f}")
    print(f"Recall:     {recall:.4f}")
    print(f"Accuracy:   {accuracy:.4f}")
    print(f"F1 Score:   {f1:.4f}")

    # -----------------------------------------------------
    # Classification report
    # -----------------------------------------------------

    print("\nClassification Report")
    print("-" * 50)

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[
                "Not Relevant",
                "Relevant"
            ],
            zero_division=0
        )
    )

    # -----------------------------------------------------
    # Print retrieved documents
    # -----------------------------------------------------

    print("\nRetrieved Documents")
    print("-" * 70)

    for rank, (_, row) in enumerate(
        results.iterrows(),
        start=1
    ):
        print(
            f"{rank:3}. {row['title']}"
        )

    # -----------------------------------------------------
    # Print manually judged relevant documents
    # -----------------------------------------------------

    print("\nManually Judged Relevant Documents")
    print("-" * 70)

    for doc_id in sorted(ground_truth_relevant_ids):

        if doc_id in df.index:

            print(
                f"[{doc_id}] "
                f"{df.loc[doc_id, 'title']}"
            )

    # -----------------------------------------------------
    # Visualise Confusion Matrix
    # -----------------------------------------------------

    plt.figure(figsize=(7, 6))

    plt.imshow(cm)

    plt.title(
        f'Confusion Matrix: "{query}"',
        fontsize=14
    )

    plt.xlabel(
        'Predicted',
        fontsize=12
    )

    plt.ylabel(
        'Actual',
        fontsize=12
    )

    plt.xticks(
        [0, 1],
        [
            'Relevant',
            'Not Relevant'
        ]
    )

    plt.yticks(
        [0, 1],
        [
            'Relevant',
            'Not Relevant'
        ]
    )

    # Add values inside the matrix
    for i in range(2):
        for j in range(2):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha='center',
                va='center',
                fontsize=16
            )

    plt.colorbar(
        label='Number of Documents'
    )

    plt.tight_layout()

    plt.show()

    # -----------------------------------------------------
    # Return metrics
    # -----------------------------------------------------

    return {
        "query": query,
        "total_documents": len(all_document_ids),
        "retrieved": len(retrieved_ids),
        "relevant": len(ground_truth_relevant_ids),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "f1": f1
    }


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------

    df = pd.read_csv(
        os.path.join(
            DATA_DIR,
            'processed_database.csv'
        )
    )

    print(
        f"Loaded {len(df)} documents."
    )

    # -----------------------------------------------------
    # Load inverted index
    # -----------------------------------------------------

    index = load_index(
        os.path.join(
            DATA_DIR,
            'indexes.json'
        )
    )

    # -----------------------------------------------------
    # Load TF-IDF model
    # -----------------------------------------------------

    vectorizer, tfidf_matrix = load_tfidf(
        os.path.join(
            DATA_DIR,
            'tfidf'
        )
    )

    # -----------------------------------------------------
    # Query
    # -----------------------------------------------------

    QUERY = "diabetes surgery"

    # -----------------------------------------------------
    # MANUAL RELEVANCE JUDGEMENTS
    #
    # These are the documents YOU judged to be relevant.
    #
    # From your previous judgement:
    #
    # [1]  International expert consensus on surgery
    #      for type 2 diabetes mellitus
    #
    # [25] Risk of Harm ... in patients Pre/Post
    #      Bariatric Surgery
    #
    # [35] Bariatric surgery among older adults ...
    #      HbA1c / Type 2 diabetes
    #
    # [39] Preoperative weight loss ... bariatric
    #      surgery in patients with type 2 diabetes
    #
    # [43] Response to GLP-1 ... pre-bariatric surgery
    #      in patients with Type 2 diabetes
    #
    # -----------------------------------------------------

    GROUND_TRUTH_RELEVANT_IDS = {
        1,
        25,
        35,
        39,
        43
    }

    # -----------------------------------------------------
    # Evaluate
    # -----------------------------------------------------

    evaluation = evaluate_query(
        QUERY,
        GROUND_TRUTH_RELEVANT_IDS,
        index,
        df,
        vectorizer,
        tfidf_matrix
    )

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 70)

    print(
        f"Query:       {evaluation['query']}"
    )

    print(
        f"Documents:   {evaluation['total_documents']}"
    )

    print(
        f"Retrieved:   {evaluation['retrieved']}"
    )

    print(
        f"Relevant:    {evaluation['relevant']}"
    )

    print(
        f"TP: {evaluation['tp']} | "
        f"FP: {evaluation['fp']} | "
        f"FN: {evaluation['fn']} | "
        f"TN: {evaluation['tn']}"
    )

    print(
        f"\nPrecision: {evaluation['precision']:.4f}"
    )

    print(
        f"Recall:    {evaluation['recall']:.4f}"
    )

    print(
        f"Accuracy:  {evaluation['accuracy']:.4f}"
    )

    print(
        f"F1 Score:  {evaluation['f1']:.4f}"
    )