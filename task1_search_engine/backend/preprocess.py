import string
import nltk
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
import os
import pandas as pd

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(word):
    """Maps NLTK's POS tag to the format WordNetLemmatizer expects."""
    tag = pos_tag([word])[0][1][0].upper()
    tag_map = {"J": wordnet.ADJ, "N": wordnet.NOUN, "V": wordnet.VERB, "R": wordnet.ADV}
    return tag_map.get(tag, wordnet.NOUN)

def preprocess_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = nltk.word_tokenize(text)

    cleaned_tokens = []
    for token in tokens:
        if token not in stop_words:
            lemma = lemmatizer.lemmatize(token, get_wordnet_pos(token))
            cleaned_tokens.append(lemma)

    return " ".join(cleaned_tokens)

def preprocess_database():
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    input_path = os.path.join(data_dir, 'database.csv')
    output_path = os.path.join(data_dir, 'processed_database.csv')

    df = pd.read_csv(input_path)
    df['processed_title'] = df['title'].apply(preprocess_text)
    df.to_csv(output_path, index=False)

    print(f"Preprocessed {len(df)} rows. Saved to {output_path}")
    return df

if __name__ == "__main__":
    preprocess_database()