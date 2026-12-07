import os  # for filesystem and directory operations
import time  # for rate limiting
import requests  # for making web requests
import pandas as pd  # for data analysis and CSV export
from bs4 import BeautifulSoup  # HTML parser for extracting data from the website

# Create the output directory "data/raw" if it does not already exist
os.makedirs("data/raw", exist_ok=True)

# make our own HEADERS so that the website will see the requests as a normal user
HEADERS = {
    # User-Agent string identifying the client as Chrome 122 on Windows 10/11
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    # Tell VGChartz to return an HTML page (with XML at priority 0.9, or anything else at 0.8).
    # VGChartz serves full HTML web pages, whereas scrape_steam.py calls JSON endpoints so Steam didn't need this.
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    # request English (US) language with priority 1.0, otherwise English (generic) with priority 0.9
    "Accept-Language": "en-US,en;q=0.9",
}

def scrape_vgchartz(max_pages=75, results_per_page=200):
    """Scrape game sales, publisher, release date, and critic score from VGChartz and save to CSV."""
    # Initialize an empty list to store each scraped game's dictionary
    records = []

    # Loop through page numbers 1, 2, 3, ... up to max_pages (+1 because range stops before the end)
    for page in range(1, max_pages + 1):
        # Build the VGChartz database URL with query parameters:
        # - page={page}: current page number
        # - results={results_per_page}: 200 games per page (VGChartz defaults to 50, but supports up to 200)
        # - order=Sales&direction=DESC: sort by total sales from highest to lowest
        # - ownership=Both: include both physical and digital sales
        # - showtotalsales=1&showpublisher=1&showreleasedate=1&showcriticscore=1: display those columns in the table
        url = (
            f"https://www.vgchartz.com/games/games.php?page={page}"
            f"&results={results_per_page}&order=Sales&ownership=Both&direction=DESC"
            f"&showtotalsales=1&showpublisher=1&showreleasedate=1&showcriticscore=1"
        )
        # Wrap the page request and parsing in try/except so one failed page doesn't crash the whole scrape
        try:
            # Send GET request to VGChartz with custom headers and a 25-second timeout
            resp = requests.get(url, headers=HEADERS, timeout=25)
            # Fail fast if VGChartz returns an HTTP error status code (4xx (client error) or 5xx (server error))
            resp.raise_for_status()
            # Parse the full HTML webpage text (uses resp.text, unlike steam's resp.json() since VGChartz returns HTML)
            soup = BeautifulSoup(resp.text, "html.parser")

            # Find game links directly so we skip the top search-filter table
            # returns a list containing game links (one game at a time)
            game_links = soup.select('div#generalBody a[href*="/game/"]')
            # Track already-processed <tr> rows so we don't scrape the same game twice
            # (a single row can have multiple /game/ links, e.g. thumbnail + title)
            seen_trs = set() # trs literally means many tr (table rows), with suffix s -> tr(s) -> trs
            # Count how many unique games were scraped on this page
            page_count = 0

            # Loop through each <a href=".../game/..."> link found on this page (one game at a time)
            # link example: "https://www.vgchartz.com/game/226237/tetris/?region=All"
            for link in game_links:
                # Climb up the HTML tree from the <a> link to its parent <tr> (table row)
                tr = link.find_parent("tr")
                # id(tr) gives the <tr> object a unique integer ID (needed because BeautifulSoup Tags can't be added to a Python set directly). Skip if no <tr> or already processed.
                if not tr or id(tr) in seen_trs:
                    continue
                # Mark this <tr>'s unique ID as seen so we don't scrape the same row twice
                seen_trs.add(id(tr))

                # Grab all direct child <td> cells of this <tr> row (recursive=False ignores any nested sub-tables)
                tds = tr.find_all("td", recursive=False)
                # Skip malformed/ad/divider rows with fewer than 7 columns to avoid IndexError, because if it will throw IndexError if we don't skip it. 
                if len(tds) < 7:
                    continue

                # Extract the visible game title text from the <a> tag and trim spaces (e.g. "Tetris " -> "Tetris")
                title = link.get_text(strip=True)
                # Skip this row if the title is empty (e.g. if the link wrapped an image instead of text)
                if not title:
                    continue

                # Platform is stored in the console icon's alt attribute inside column 3 (tds[3]),
                # avoiding the box-art <img> in tds[1] which can say "Boxart Missing".
                img = tds[3].select_one("img[alt]")
                # Read the "alt" attribute like a dictionary key and trim spaces, or fall back to ""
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

                # Store the extracted game data as a dictionary (one row in the final CSV)
                records.append({
                    "vg_title": title,  
                    "platform": platform,  
                    "publisher": publisher,  
                    "critic_score_raw": critic_score_raw,  
                    "global_sales_raw": global_sales_raw,  
                    "release_date_raw": release_date_raw,  
                })
                # Increment the count of games scraped on this page
                page_count += 1

            # Print progress for this page and total games collected so far
            print(f"Page {page}/{max_pages}: scraped {page_count} rows (Total: {len(records)})")
            # Stop early if no game rows were found on this page
            if page_count == 0:
                print("No game rows found. Stopping.")
                break

            # Polite 3.0-second pause between requests so VGChartz doesn't block your IP
            time.sleep(3.0)

        # Catch any error (timeout, HTTP error, parse error) for this page
        except Exception as e:
            # Log the failing page number and error message
            print(f"Error on page {page}: {e}")
            # Back off for 3 seconds before continuing to the next page
            time.sleep(3.0)

    # Convert the list of game dictionaries into a pandas DataFrame (table)
    df = pd.DataFrame(records)
    # Define the output CSV file path (overwrites any existing file at this path)
    output_path = "data/raw/vgchartz_raw.csv"
    # Save the DataFrame to CSV without writing row index numbers (0, 1, 2, ...)
    df.to_csv(output_path, index=False)
    # Print a completion summary showing how many rows were saved
    print(f"\nDONE! Saved {len(df)} VGChartz records to {output_path}")

# Only run the scraper when this script is executed directly (not when imported)
if __name__ == "__main__":
    # Scrape up to 75 pages × 200 games/page = 15,000 games
    scrape_vgchartz(max_pages=75, results_per_page=200)