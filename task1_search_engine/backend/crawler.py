import time
import requests
from urllib.robotparser import RobotFileParser
from bs4 import BeautifulSoup
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import pandas as pd
import os


SEED_URL = "https://pureportal.coventry.ac.uk/en/organisations/centre-for-healthcare-and-community-transformation/persons/"
ROBOTS_URL = "https://pureportal.coventry.ac.uk/robots.txt"
HEADERS = {"User-Agent": "IRCourseworkBot/1.0 (Coventry ST7071CEM student project)"}

def load_robots_parser():
    rp = RobotFileParser()
    response = requests.get(ROBOTS_URL, headers=HEADERS)
    rp.parse(response.text.splitlines())
    return rp

rp = load_robots_parser()
CRAWL_DELAY = rp.crawl_delay("*") or 2

def create_driver(retries=2):
    options = uc.ChromeOptions()
    options.add_argument(f"user-agent={HEADERS['User-Agent']}")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    for attempt in range(retries + 1):
        try:
            driver = uc.Chrome(options=options, version_main=151)
            time.sleep(2)
            driver.get("about:blank")
            return driver
        except Exception as e:
            print(f"Driver creation failed (attempt {attempt + 1}): {e}")
            time.sleep(3)
    raise RuntimeError("Could not start Chrome after multiple attempts")

driver = create_driver()

def restart_driver():
    global driver
    try:
        driver.quit()
    except Exception:
        pass
    driver = create_driver()

def polite_get_soup(url, wait_for_class="grid-results", timeout=20, retries=2):
    global driver
    if not rp.can_fetch("*", url):
        print(f"Blocked by robots.txt: {url}")
        return None

    for attempt in range(retries + 1):
        try:
            driver.get(url)
            try:
                WebDriverWait(driver, timeout).until(
                    EC.presence_of_element_located((By.CLASS_NAME, wait_for_class))
                )
            except Exception:
                pass  
            time.sleep(CRAWL_DELAY)
            return BeautifulSoup(driver.page_source, 'html.parser')
        except Exception as e:
            print(f"Navigation failed (attempt {attempt + 1}) for {url}: {type(e).__name__}")
            if "invalid session" in str(e).lower() or "disconnected" in str(e).lower():
                print("Browser session died — restarting driver...")
                restart_driver()
            time.sleep(3)

    print(f"Giving up on {url} after {retries + 1} attempts")
    return None

def get_maximum_page():
    soup = polite_get_soup(SEED_URL)
    if soup is None:
        return 0
    page_links = soup.find_all('a', class_='step')
    if not page_links:
        return 0
    last_href = page_links[-1]['href']
    return int(last_href.split('=')[-1])

def get_all_people(max_page):
    people = []
    for page_num in range(max_page + 1):
        url = SEED_URL if page_num == 0 else f"{SEED_URL}?page={page_num}"
        soup = polite_get_soup(url)
        if soup is None:
            continue
        person_blocks = soup.find_all('div', class_='rendering_person_short')
        for block in person_blocks:
            name_tag = block.find('a', rel='Person')
            if name_tag is None:
                continue
            name = name_tag.get_text(strip=True)
            profile_url = name_tag['href']
            org_tags = block.find_all('a', rel='Organisation')
            is_centre_member = any(
                'centre-for-healthcare-and-community-transformation' in org['href']
                for org in org_tags
            )
            if is_centre_member:
                people.append({'name': name, 'profile_url': profile_url})
    return people

def get_person_publications(person_name, profile_url):
    pubs_url = profile_url.rstrip('/') + '/publications/'
    soup = polite_get_soup(pubs_url, wait_for_class="list-result-item")
    if soup is None:
        return []
    publications = []
    pub_items = soup.find_all('li', class_='list-result-item')
    for item in pub_items:
        title_tag = item.find('h3', class_='title')
        if title_tag is None:
            continue
        title = title_tag.get_text(strip=True)
        pub_link_tag = title_tag.find('a', href=True)
        pub_link = pub_link_tag['href'] if pub_link_tag else None
        date_tag = item.find('span', class_='date')
        date = date_tag.get_text(strip=True) if date_tag else None
        publications.append({
            'title': title, 'author': person_name, 'published': date,
            'link': pub_link, 'profile_url': profile_url
        })
    return publications

import os

def scrape_all():
    max_page = get_maximum_page()
    print("Max page number:", max_page)
    people = get_all_people(max_page)
    print(f"Found {len(people)} Centre members")

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'database.csv')

    # Resume: skip people already scraped in a previous run
    already_scraped_names = set()
    all_publications = []
    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        all_publications = existing_df.to_dict('records')
        already_scraped_names = set(existing_df['author'].unique())
        print(f"Resuming — {len(already_scraped_names)} people already scraped")

    for i, person in enumerate(people, start=1):
        if person['name'] in already_scraped_names:
            continue
        print(f"[{i}/{len(people)}] Scraping publications for {person['name']}...")
        pubs = get_person_publications(person['name'], person['profile_url'])
        all_publications.extend(pubs)
        pd.DataFrame(all_publications).to_csv(output_path, index=False)

    print(f"Done. {len(all_publications)} total publications saved.")
    return all_publications

if __name__ == "__main__":
    scrape_all()
    driver.quit()