import schedule
import time
from crawler import scrape_all, driver
from preprocess import preprocess_database
from indexer import build_index, save_index, build_tfidf
import os
import pandas as pd

def full_pipeline_run():
    """One complete cycle: crawl -> enrich (optional) -> preprocess -> rebuild index."""
    print(f"\n{'='*60}")
    print("Starting scheduled crawl and re-index...")
    print(f"{'='*60}\n")

    scrape_all()

    df = preprocess_database()

    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    index = build_index(df)
    save_index(index, os.path.join(data_dir, 'indexes.json'))
    build_tfidf(df, os.path.join(data_dir, 'tfidf'))

    print(f"\n{'='*60}")
    print("Scheduled run complete. Index and TF-IDF matrix refreshed.")
    print(f"{'='*60}\n")

def run_scheduler(demo_mode=True):
    """
                demo_mode=True  -> runs every 60 seconds, for demonstration purposes only
                                    (proves the scheduling mechanism works without waiting days)
                demo_mode=False -> runs weekly, as specified in the coursework brief
            """
   
    if demo_mode:
        schedule.every(60).seconds.do(full_pipeline_run)
        print("Scheduler started in DEMO mode: running every 60 seconds.")
    else:
        schedule.every().monday.at("02:00").do(full_pipeline_run)
        print("Scheduler started in PRODUCTION mode: running weekly, Monday 02:00.")

    while True:
        schedule.run_pending()
        time.sleep(1)

if __name__ == "__main__":
    try:
        run_scheduler(demo_mode=True)
    except KeyboardInterrupt:
        print("\nScheduler stopped by user.")
        driver.quit()

        