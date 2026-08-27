# Information Retrieval Project

## How to Run the Program

### 1. Clone the Repository

```bash
git clone https://github.com/NoahThapa/information-retrieval.git
cd information-retrieval
```

### 2. Create and Activate Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Required Dependencies

```bash
pip install pandas numpy scikit-learn nltk streamlit requests beautifulsoup4 pymongo joblib openpyxl
```

### 4. Run Task 1 – Search Engine

```bash
cd task1_search_engine
python backend/crawler.py
python backend/indexer.py
```

The search engine will open in a web browser through Streamlit.

### 5. Run Task 2 – Document Clustering

Open a new terminal and activate the virtual environment:

```bash
venv\Scripts\activate
```

Then run:

```bash
cd task2_clustering
python main.py
```

 To open dashboard
 go to assignment and run 
 ```bash
 streamlit run combined_app.py
```


The program performs TF-IDF vectorisation and K-Means clustering on the document collection.

## Requirements

* Python 3.x
