from crawler import driver, polite_get_soup, SEED_URL

soup = polite_get_soup(SEED_URL)
print("Page title:", soup.title.string if soup.title else "No title found")
print("Page length:", len(str(soup)))
print("Contains 'grid-results':", "grid-results" in str(soup))
print(str(soup)[:1500])
driver.quit()