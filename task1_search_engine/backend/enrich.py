import os
import pandas as pd
from crawler import polite_get_soup, driver

def get_publication_details(pub_url):
    soup = polite_get_soup(pub_url, wait_for_class="introduction")
    if soup is None:
        return {'all_authors': None, 'abstract': None}

    authors_container = soup.find('ul', class_='relations persons')
    all_authors = None
    if authors_container:
        names = [li.get_text(strip=True).lstrip(', ') for li in authors_container.find_all('li')]
        all_authors = "; ".join(names)

    abstract_tag = soup.find('div', class_='textblock')
    abstract = abstract_tag.get_text(strip=True) if abstract_tag else None

    return {'all_authors': all_authors, 'abstract': abstract}

def enrich_database():
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    input_path = os.path.join(data_dir, 'database.csv')
    df = pd.read_csv(input_path)

    if 'all_authors' not in df.columns:
        df['all_authors'] = None
    if 'abstract' not in df.columns:
        df['abstract'] = None

    for i, row in df.iterrows():
        if pd.notna(row['all_authors']):
            continue  # already enriched, resume-friendly
        if pd.isna(row['link']):
            continue  # no publication link to visit
        print(f"[{i+1}/{len(df)}] Enriching: {row['title'][:60]}...")
        details = get_publication_details(row['link'])
        df.at[i, 'all_authors'] = details['all_authors']
        df.at[i, 'abstract'] = details['abstract']
        df.to_csv(input_path, index=False)  # save progress every row

    print("Enrichment complete.")

if __name__ == "__main__":
    enrich_database()
    driver.quit()