import sqlite3
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

DB_PATH = "../domains.db"
TOR_PROXY = {
    'http': 'socks5h://127.0.0.1:9050',
    'https': 'socks5h://127.0.0.1:9050'
}
TIMEOUT = 10
MAX_WORKERS = 10

# checks whether the url is valid by accessing it via TOR
def is_valid_tor_url(url):
    session = requests.Session()
    session.proxies = TOR_PROXY
    try:
        # response is only considered if all conditions are met
        resp = session.get(url, timeout=TIMEOUT, allow_redirects=False)
        if (
                resp.status_code in [200, 203, 206]
                and "captcha" not in resp.text.lower()
                and "<html" in resp.text.lower()
                and len(resp.text.strip()) >= 1000
        ):
            return True, resp.status_code
    except Exception as e:
        print(f"❌ Failed: {url} – {e}")
    return False, None

# checks whether the domain can be accessed by http or https.
def check_domain(domain):
    for proto in ["http", "https"]:
        url = f"{proto}://{domain}"
        valid, status = is_valid_tor_url(url)
        if valid:
            return (domain, url, proto, status)
    return None


def main():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute('''
        CREATE TABLE IF NOT EXISTS valid_urls (
            domain TEXT PRIMARY KEY,
            url TEXT,
            protocol TEXT,
            status_code INTEGER
        )
    ''')
    conn.commit()

    cur.execute("SELECT domain FROM domains")
    domains = [row[0] for row in cur.fetchall()]
    conn.close()

    print(f"[*] Testing {len(domains)} domains over Tor with {MAX_WORKERS} threads...")

    results = []
    #
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_domain = {executor.submit(check_domain, domain): domain for domain in domains}
        for i, future in enumerate(as_completed(future_to_domain), 1):
            result = future.result()
            if result:
                print(f"✅ {result[1]} is valid")
                results.append(result)
            if i % 50 == 0:
                print(f"[+] Processed {i} domains...")

    # Write valid results to DB
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executemany(
        "INSERT OR IGNORE INTO valid_urls (domain, url, protocol, status_code) VALUES (?, ?, ?, ?)",
        results
    )
    conn.commit()
    conn.close()

    print(f"[✔] URL validation complete. {len(results)} valid URLs found.")


if __name__ == "__main__":
    main()
