import sqlite3
from collections import Counter

DB_PATH = "../domains.db"

def count_valid_urls(cur):
    cur.execute("SELECT COUNT(*) FROM valid_urls")
    total = cur.fetchone()[0]
    return total

def count_onion_addresses(cur):
    cur.execute("SELECT COUNT(*) FROM onion_addresses")
    total = cur.fetchone()[0]
    return total

def resource_stats(cur):
    cur.execute("SELECT COUNT(DISTINCT page_url) FROM resource_analysis")
    unique_pages = cur.fetchone()[0]

    # average resources used per page
    cur.execute("SELECT page_url, COUNT(resource_domain) FROM resource_analysis GROUP BY page_url")
    counts = [row[1] for row in cur.fetchall()]
    avg_resources = sum(counts) / len(counts) if counts else 0

    cur.execute("SELECT resource_domain FROM resource_analysis")
    domain_counts = Counter([row[0] for row in cur.fetchall()])
    top_domains = domain_counts.most_common(5)

    return unique_pages, avg_resources, top_domains

def protocol_support(cur):
    cur.execute("SELECT supports_http, supports_https FROM resource_analysis")
    http_only = 0
    https_only = 0
    both = 0
    neither = 0

    for http, https in cur.fetchall():
        if http and https:
            both += 1
        elif http:
            http_only += 1
        elif https:
            https_only += 1
        else:
            neither += 1
    return http_only, https_only, both, neither

def main():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    print("📊 Task 2f: Terminal Summary Report")
    print("────────────────────────────────────\n")

    valid_count = count_valid_urls(cur)
    onion_count = count_onion_addresses(cur)

    print(f"🔗 Total valid URLs: {valid_count}")
    print(f"🧅 URLs with onion mirrors: {onion_count}\n")

    pages, avg_res, top_domains = resource_stats(cur)
    print(f"📄 Unique pages processed: {pages}")
    print(f"🔍 Average resources per page: {avg_res:.2f}")
    print("🌐 Top 5 most common resource domains:")
    for domain, count in top_domains:
        print(f"   • {domain} ({count} uses)")
    print()

    http_only, https_only, both, neither = protocol_support(cur)
    print("🔐 Protocol Support:")
    print(f"   • HTTP only: {http_only}")
    print(f"   • HTTPS only: {https_only}")
    print(f"   • Both: {both}")
    print(f"   • Neither: {neither}")

    conn.close()

if __name__ == "__main__":
    main()
