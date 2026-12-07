import os
import sqlite3
import requests
import time
from datetime import datetime, timezone
from stem.control import Controller
from stem.process import launch_tor_with_config
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# === Config ===
DB_PATH = "domains.db"
SOCKS_PORT = 9050
CONTROL_PORT = 9051
TOR_DATA_DIR = "tor_data"
REPEAT = 10
TIMEOUT = 30

TOR_PROXY = {
    "http": f"socks5h://127.0.0.1:{SOCKS_PORT}",
    "https": f"socks5h://127.0.0.1:{SOCKS_PORT}"
}

def launch_tor_instance():
    tor_path = "/usr/bin/tor"
    if not tor_path:
        raise RuntimeError("❌ 'tor' not found in PATH. Please install Tor.")

    os.makedirs(TOR_DATA_DIR, exist_ok=True)
    print("🚀 Launching Tor...")
    tor_process = launch_tor_with_config(
        config={
            "SocksPort": str(SOCKS_PORT),
            "ControlPort": str(CONTROL_PORT),
            "DataDirectory": TOR_DATA_DIR,
            "Log": ["NOTICE stdout"],
        },
        init_msg_handler=lambda line: print("🗞 TOR LOG:", line),
        tor_cmd=tor_path
    )
    print("✅ Tor bootstrapped.")
    return tor_process

def measure_latency(url):
    try:
        session = requests.Session()
        session.proxies = TOR_PROXY
        start = time.time()
        resp = session.get(url, timeout=TIMEOUT, stream=True)
        ttfb = resp.elapsed.total_seconds()
        _ = resp.content
        ttlb = time.time() - start
        return ttfb, ttlb
    except Exception as e:
        print(f"⚠️  Failed to fetch {url}: {e}")
        return None, None

def get_target_urls():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT v.domain, v.url AS public_url, o.onion_url
        FROM onion_addresses o
        JOIN valid_urls v ON o.domain = v.domain
    """)
    rows = cur.fetchall()
    conn.close()
    return rows

def create_table_if_not_exists(conn):
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS tor_latency_measurements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            domain TEXT,
            url TEXT,
            is_onion INTEGER,
            load_number INTEGER,
            ttfb REAL,
            ttlb REAL,
            timestamp TEXT,
            entry_fingerprint TEXT,
            entry_ip TEXT,
            entry_bandwidth INTEGER,
            middle_fingerprint TEXT,
            middle_ip TEXT,
            middle_bandwidth INTEGER,
            exit_fingerprint TEXT,
            exit_ip TEXT,
            exit_bandwidth INTEGER
        )
    """)
    conn.commit()

def get_latest_circuit_info():
    try:
        with Controller.from_port(port=CONTROL_PORT) as controller:
            controller.authenticate()
            for circ in reversed(controller.get_circuits()):
                if circ.status == 'BUILT':
                    path = circ.path
                    if len(path) < 2:
                        return (None,) * 9
                    entry = controller.get_network_status(path[0][0])
                    middle = controller.get_network_status(path[1][0])
                    exit_node = controller.get_network_status(path[2][0]) if len(path) > 2 else None
                    return (
                        entry.fingerprint, entry.address, entry.bandwidth or 0,
                        middle.fingerprint, middle.address, middle.bandwidth or 0,
                        (exit_node.fingerprint if exit_node else None),
                        (exit_node.address if exit_node else None),
                        (exit_node.bandwidth if exit_node else 0)
                    )
    except Exception as e:
        print(f"⚠️  Failed to fetch circuit info: {e}")
    return (None,) * 9

def store_result(conn, data):
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO tor_latency_measurements (
            domain, url, is_onion, load_number, ttfb, ttlb, timestamp,
            entry_fingerprint, entry_ip, entry_bandwidth,
            middle_fingerprint, middle_ip, middle_bandwidth,
            exit_fingerprint, exit_ip, exit_bandwidth
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, data)
    conn.commit()

def compute_ccdf(data):
    sorted_data = np.sort(data)
    ccdf = 1.0 - np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    return sorted_data, ccdf

def plot_ttlb_ccdf():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT is_onion, ttlb FROM tor_latency_measurements WHERE ttlb IS NOT NULL", conn)
    conn.close()

    ttlb_public = df[df['is_onion'] == 0]['ttlb'].values
    ttlb_onion = df[df['is_onion'] == 1]['ttlb'].values

    x_pub, y_pub = compute_ccdf(ttlb_public)
    x_onion, y_onion = compute_ccdf(ttlb_onion)

    plt.figure(figsize=(10, 6))
    plt.step(x_pub, y_pub, where='post', label='Public URLs', linewidth=2)
    plt.step(x_onion, y_onion, where='post', label='Onion URLs', linewidth=2)
    plt.xlabel('Time to Last Byte (TTLB) ')
    plt.ylabel('Fraction of Samples with TTLB')
    plt.title('CCDF of TTLB for Public vs Onion URLs')
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("ccdf_ttlb_plot.png")
    print("📊 CCDF plot saved as ccdf_ttlb_plot.png")

def main():
    tor_proc = launch_tor_instance()
    try:
        targets = get_target_urls()
        conn = sqlite3.connect(DB_PATH)
        create_table_if_not_exists(conn)

        for domain, pub_url, onion_url in targets:
            for is_onion, url in [(0, pub_url), (1, onion_url)]:
                if not url:
                    continue
                print(f"⏱ Visiting {url} ({'onion' if is_onion else 'public'})")
                for i in range(1, REPEAT + 1):
                    ttfb, ttlb = measure_latency(url)
                    if ttfb is None or ttlb is None:
                        continue

                    circuit = get_latest_circuit_info()
                    timestamp = datetime.now(timezone.utc).isoformat()

                    row = (
                        domain, url, is_onion, i, ttfb, ttlb, timestamp,
                        *circuit
                    )
                    store_result(conn, row)
                    print(f"   ✔ Run {i}: TTFB={ttfb:.2f}s, TTLB={ttlb:.2f}s")
        conn.close()
        print("✅ Done measuring latency for all URLs.")
        plot_ttlb_ccdf()
    finally:
        tor_proc.terminate()
        print("🛑 Tor instance terminated.")

if __name__ == "__main__":
    main()
