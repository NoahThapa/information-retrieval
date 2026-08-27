import requests
from crawler import SEED_URL, HEADERS, polite_get
from bs4 import BeautifulSoup

response = polite_get(SEED_URL)
print("Status code:", response.status_code)
print("Response length:", len(response.text))
print("Contains 'grid-results':", "grid-results" in response.text)
print("Count of class=\"step\":", response.text.count('class="step"'))