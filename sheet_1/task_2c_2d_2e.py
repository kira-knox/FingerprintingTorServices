import sqlite3
import requests
import socket
from bs4 import BeautifulSoup
from urllib.parse import urlparse, urljoin
from concurrent.futures import ThreadPoolExecutor, as_completed

DB_PATH = "../domains.db"
MAX_WORKERS = 10

def extract_domain(url):
    try:
        return urlparse(url).hostname
    except:
        return None

# gets both valid and onion urls
def get_target_urls():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT v.domain, v.url, o.onion_url
        FROM valid_urls v
        LEFT JOIN onion_addresses o ON v.domain = o.domain
    """)
    results = cur.fetchall()
    conn.close()
    return results

# inserts all the information obtained into the database
def store_resource_info(page_url, resource_domain, is_onion, ips, supports_http, supports_https):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
        CREATE TABLE IF NOT EXISTS resource_analysis (
            page_url TEXT,
            resource_domain TEXT,
            is_onion INTEGER,
            ip_1 TEXT,
            ip_2 TEXT,
            ip_3 TEXT,
            supports_http INTEGER,
            supports_https INTEGER
        )
    ''')
    cur.execute(
        "INSERT INTO resource_analysis (page_url, resource_domain, is_onion, ip_1, ip_2, ip_3, supports_http, supports_https) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (page_url, resource_domain, is_onion, *ips, supports_http, supports_https)
    )
    conn.commit()
    conn.close()

# tries to check whether a particular domain resides on multiple IP addresses
def resolve_ips(domain, attempts=3):
    ips = []
    for _ in range(attempts):
        try:
            ip = socket.gethostbyname(domain)
        except:
            ip = None
        ips.append(ip)
    return ips

# checks if the web resources support http/https
def check_protocol_support(domain):
    http_ok = False
    https_ok = False
    try:
        r = requests.get(f"http://{domain}", timeout=5)
        if r.status_code < 400:
            http_ok = True
    except:
        pass
    try:
        r = requests.get(f"https://{domain}", timeout=5)
        if r.status_code < 400:
            https_ok = True
    except:
        pass
    return int(http_ok), int(https_ok)

def get_resource_domains(url, is_onion, page_domain):
    # If url is onion then tries to connect via onion proxy otherwise normal connection
    try:
        session = requests.Session()
        if is_onion:
            session.proxies = {
                "http": "socks5h://127.0.0.1:9050",
                "https": "socks5h://127.0.0.1:9050"
            }

        resp = session.get(url, timeout=10)
        # parses html content as a beautiful soup object for extraction
        soup = BeautifulSoup(resp.text, "html.parser")

        domains = {page_domain}  # Use known domain from DB

        tags = soup.find_all(["img", "script", "link", "iframe", "video", "audio", "source"])
        for tag in tags:
            attr = tag.get("src") or tag.get("href")
            if attr:
                full_url = urljoin(url, attr)
                domain = extract_domain(full_url)
                if domain:
                    domains.add(domain)

        return list(domains)
    except Exception as e:
        print(f"⚠️ {url} failed: {e}")
        return []

def process_url(domain, url, is_onion):
    if url:
        print(f"{'🧅' if is_onion else '🌐'} {url}")
        # get the domains of web resources used by a particular url
        resource_domains = get_resource_domains(url, is_onion, domain)
        for res_dom in resource_domains:
            ips = resolve_ips(res_dom)
            http_ok, https_ok = check_protocol_support(res_dom)
            store_resource_info(url, res_dom, is_onion, ips, http_ok, https_ok)

def main():
    urls = get_target_urls()
    tasks = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for domain, clearnet_url, onion_url in urls:
            for url, is_onion in [(clearnet_url, 0), (onion_url, 1)]:
                if url:
                    tasks.append(executor.submit(process_url, domain, url, is_onion))

        for i, future in enumerate(as_completed(tasks), 1):
            try:
                future.result()
            except Exception as e:
                print(f"⚠️ Task failed: {e}")
            if i % 10 == 0:
                print(f"[+] Processed {i} URLs...")

    print("[✔] Done collecting resource domains, IPs, and protocol support.")

if __name__ == "__main__":
    main()
