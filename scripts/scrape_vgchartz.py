import os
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
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

def scrape_vgchartz(max_pages=75, results_per_page=200):
    records = []

    for page in range(1, max_pages + 1):
        url = (
            f"https://www.vgchartz.com/games/games.php?page={page}"
            f"&results={results_per_page}&order=Sales&ownership=Both&direction=DESC"
            f"&showtotalsales=1&showpublisher=1&showreleasedate=1&showcriticscore=1"
        )
        try:
            resp = requests.get(url, headers=HEADERS, timeout=25)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")

            # Find game links directly so we skip the top search-filter table
            game_links = soup.select('div#generalBody a[href*="/game/"]')
            seen_trs = set()
            page_count = 0

            for link in game_links:
                tr = link.find_parent("tr")
                if not tr or id(tr) in seen_trs:
                    continue
                seen_trs.add(id(tr))

                tds = tr.find_all("td", recursive=False)
                if len(tds) < 7:
                    continue

                title = link.get_text(strip=True)
                if not title:
                    continue

                # Platform is stored in the console icon's alt attribute
                img = tr.select_one("img[alt]")
                platform = img["alt"].strip() if img else ""

                # Extract remaining text cells after title & console
                cell_texts = [td.get_text(strip=True) for td in tds]
                # Typical column layout with our query flags:
                # [0]=Pos, [1]=BoxArt, [2]=Game, [3]=Console, [4]=Publisher,
                # [5]=Critic Score, [6]=Total Sales, [7]=Release Date
                publisher = cell_texts[4] if len(cell_texts) > 4 else ""
                critic_score_raw = cell_texts[5] if len(cell_texts) > 5 else ""
                global_sales_raw = cell_texts[6] if len(cell_texts) > 6 else ""
                release_date_raw = cell_texts[7] if len(cell_texts) > 7 else ""

                records.append({
                    "vg_title": title,
                    "platform": platform,
                    "publisher": publisher,
                    "critic_score_raw": critic_score_raw,
                    "global_sales_raw": global_sales_raw,
                    "release_date_raw": release_date_raw,
                })
                page_count += 1

            print(f"Page {page}/{max_pages}: scraped {page_count} rows (Total: {len(records)})")
            if page_count == 0:
                print("No game rows found. Stopping.")
                break

            time.sleep(1.2)

        except Exception as e:
            print(f"Error on page {page}: {e}")
            time.sleep(3.0)

    df = pd.DataFrame(records)
    output_path = "data/raw/vgchartz_raw_ren.csv"
    df.to_csv(output_path, index=False)
    print(f"\nDONE! Saved {len(df)} VGChartz records to {output_path}")

if __name__ == "__main__":
    scrape_vgchartz(max_pages=75, results_per_page=200)