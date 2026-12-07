import sqlite3
import requests
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

DB_PATH = "../domains.db"
TIMEOUT = 20
MAX_WORKERS = 10

# get the onion address of the url
def get_onion_info(domain, url):
    try:
        resp = requests.get(url, timeout=TIMEOUT, allow_redirects=False)
        onion_url = None
        source = None

        # Check Onion-Location header
        onion_location = resp.headers.get("Onion-Location")
        if onion_location and ".onion" in onion_location:
            onion_url = onion_location.strip()
            source = "Onion-Location"

        # Check Alt-Svc header with improved regex parsing
        if not onion_url:  # Only check Alt-Svc if Onion-Location not found
            alt_svc = resp.headers.get("Alt-Svc")
            if alt_svc and ".onion" in alt_svc:
                # Regex to match onion addresses with optional quotes
                matches = re.findall(r'["\']?([a-zA-Z0-9]{16,56}\.onion:\d+)["\']?', alt_svc)
                if matches:
                    onion_url = matches[0].strip()
                    source = "Alt-Svc"

        if onion_url:
            return (domain, onion_url, source)
    except Exception as e:
        print(f"⚠️  Could not check {url}: {e}")
    return None

def main():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Create table for onion addresses if it doesn't exist
    cur.execute('''
        CREATE TABLE IF NOT EXISTS onion_addresses (
            domain TEXT PRIMARY KEY,
            onion_url TEXT,
            FOREIGN KEY(domain) REFERENCES valid_urls(domain)
        )
    ''')
    conn.commit()

    # Read valid URLs from DB
    cur.execute("SELECT domain, url FROM valid_urls")
    rows = cur.fetchall()

    print(f"[*] Checking {len(rows)} valid URLs for Onion-Location and Alt-Svc headers using {MAX_WORKERS} threads...")

    found_onions = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_domain = {executor.submit(get_onion_info, domain, url): domain for domain, url in rows}
        for i, future in enumerate(as_completed(future_to_domain), 1):
            result = future.result()
            if result:
                domain, onion_url, source = result
                print(f"🧅 Found onion for {domain}: {onion_url} (via {source})")
                found_onions.append((domain, onion_url))
            if i % 50 == 0:
                print(f"[+] Processed {i} URLs...")

    # Insert found onion addresses
    cur.executemany(
        "INSERT OR REPLACE INTO onion_addresses (domain, onion_url) VALUES (?, ?)",
        found_onions
    )
    conn.commit()
    conn.close()

    print(f"[✔] Done checking for onion addresses. {len(found_onions)} onion addresses found.")

if __name__ == "__main__":
    main()
