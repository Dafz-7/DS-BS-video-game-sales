import os
import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup

os.makedirs("data/raw", exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

def get_steam_tag_map():
    """Fetch Steam's tag ID -> genre/tag name dictionary."""
    url = "https://store.steampowered.com/tagdata/populartags/english"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return {str(item["tagid"]): item["name"] for item in resp.json()}

def scrape_steam(target_count=15000, step=50):
    print("Fetching Steam tag map...")
    tag_map = get_steam_tag_map()
    records = []

    for start in range(0, target_count, step):
        url = (
            f"https://store.steampowered.com/search/results/"
            f"?query&start={start}&count={step}&category1=998&infinite=1"
        )
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            data = resp.json()
            soup = BeautifulSoup(data.get("results_html", ""), "html.parser")
            rows = soup.select("a.search_result_row")

            if not rows:
                print(f"No more games found at start={start}. Stopping.")
                break

            for row in rows:
                title_el = row.select_one("span.title")
                title = title_el.get_text(strip=True) if title_el else None

                # Extract initial price and current (discounted) price
                orig_el = row.select_one("div.discount_original_price")
                final_el = row.select_one("div.discount_final_price")
                if orig_el and final_el:
                    initial_price_raw = orig_el.get_text(strip=True)
                    current_price_raw = final_el.get_text(strip=True)
                elif final_el:
                    initial_price_raw = final_el.get_text(strip=True)
                    current_price_raw = initial_price_raw
                else:
                    initial_price_raw = None
                    current_price_raw = None

                # Extract positive review % and total review count from tooltip
                review_el = row.select_one("span.search_review_summary")
                tooltip = (
                    review_el["data-tooltip-html"]
                    if review_el and review_el.has_attr("data-tooltip-html")
                    else ""
                )
                pct_match = re.search(r"(\d+)%\s+of\s+the\s+([\d,]+)", tooltip)
                pos_review_pct = int(pct_match.group(1)) if pct_match else None
                review_count = (
                    int(pct_match.group(2).replace(",", "")) if pct_match else None
                )

                # Convert tag IDs into readable genre names (top 5 tags)
                tag_ids_raw = row.get("data-ds-tagids", "[]")
                tag_ids = re.findall(r"\d+", tag_ids_raw)
                genres = [tag_map[tid] for tid in tag_ids if tid in tag_map][:5]

                records.append({
                    "steam_title": title,
                    "initial_price_raw": initial_price_raw,
                    "current_price_raw": current_price_raw,
                    "positive_review_pct": pos_review_pct,
                    "review_count": review_count,
                    "genres": ", ".join(genres),
                })

            print(f"Scraped {len(records)} / {target_count} Steam games...")
            time.sleep(1.0)  # Polite pause so Steam doesn't block your IP

        except Exception as e:
            print(f"Error at start={start}: {e}")
            time.sleep(3.0)

    df = pd.DataFrame(records).drop_duplicates(subset=["steam_title"])
    output_path = "data/raw/steam_raw_rof.csv"
    df.to_csv(output_path, index=False)
    print(f"\nDONE! Saved {len(df)} unique games to {output_path}")

if __name__ == "__main__":
    # TIP: Change 15000 to 200 first to test in 5 seconds, then change back to 15000!
    scrape_steam(target_count=15000)