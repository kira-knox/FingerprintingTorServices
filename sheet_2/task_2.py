import argparse
import subprocess
import time
import os
import tempfile
import sqlite3
import csv
from datetime import datetime, timezone
from stem.control import Controller
import asyncio
from scapy.utils import rdpcap
from scapy.layers.inet import IP, TCP
from collections import Counter
from playwright.async_api import async_playwright
import socket

CSV_FILE = "visit_logs.csv"
TOR_BINARY = "/usr/bin/tor"
SOCKS_PORT = 9050
CONTROL_PORT = 9051
INTERFACE = "eth0"
DB_PATH = "domains.db"

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except:
        return "127.0.0.1"
    finally:
        s.close()

def is_valid_html_file(filepath):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            html = f.read().lower()
            return len(html.strip()) >= 1000 and "<html" in html and "captcha" not in html
    except Exception:
        return False

def write_visit_log(row_dict, log_file=CSV_FILE):
    write_header = not os.path.exists(log_file)
    with open(log_file, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row_dict.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row_dict)

def wait_for_tor_bootstrap(port=CONTROL_PORT, timeout=90):
    start = time.time()
    while True:
        try:
            with Controller.from_port(port=port) as controller:
                controller.authenticate()
                status = controller.get_info("status/bootstrap-phase")
                if "TAG=done" in status:
                    return
        except Exception:
            pass
        if time.time() - start > timeout:
            raise TimeoutError("Tor bootstrap timeout")
        time.sleep(1)

def launch_tor_instance():
    while True:
        tmp_dir = tempfile.mkdtemp()
        torrc_path = os.path.join(tmp_dir, "torrc")
        data_dir = os.path.join(tmp_dir, "data")
        os.makedirs(data_dir, exist_ok=True)

        with open(torrc_path, "w") as f:
            f.write(f"""
SocksPort {SOCKS_PORT}
ControlPort {CONTROL_PORT}
DataDirectory {data_dir}
UseEntryGuards 0
StrictNodes 0
NewCircuitPeriod 10
MaxCircuitDirtiness 10
""")

        tor_proc = subprocess.Popen([TOR_BINARY, "-f", torrc_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_for_tor_bootstrap()
            return tor_proc
        except TimeoutError:
            print("❌ Tor bootstrap timeout. Retrying...")
            tor_proc.terminate()
            tor_proc.wait()
            time.sleep(5)

def stop_tor(proc):
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except:
        subprocess.run(["pkill", "-f", TOR_BINARY], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def get_tcpdump_command(pcap_file):
    return ["tcpdump", "-i", INTERFACE, "-w", pcap_file, "-n", "-U"]

def run_wget(url, use_tor, timeout, output_file):
    cmd = ["torsocks", "wget2", "--quiet", "-O", output_file, url] if use_tor else ["wget2", "--quiet", "-O", output_file, url]
    try:
        subprocess.run(cmd, timeout=timeout, check=False)
        return "success"
    except Exception as e:
        print(f"⚠️ wget error: {e}")
        return "error"

async def run_browser(url, use_tor, timeout, output_file):
    proxy = {"server": "socks5://127.0.0.1:9050"} if use_tor else None
    async with async_playwright() as p:
        browser = await p.firefox.launch(headless=True)
        context = await browser.new_context(proxy=proxy)
        page = await context.new_page()
        try:
            await page.goto(url, timeout=timeout * 1000)
            await page.wait_for_load_state("networkidle", timeout=timeout * 1000)
            await page.wait_for_timeout(3000)
            html = await page.content()
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(html)
            return "success"
        except Exception as e:
            print(f"⚠️ Browser error: {e}")
            return "error"
        finally:
            await browser.close()

def is_valid_trace(trace_file):
    try:
        with open(trace_file, "r") as f:
            lines = f.readlines()[1:]  # skip header
            incoming = sum(1 for line in lines if ":−:" in line or ":-:" in line)
            outgoing = sum(1 for line in lines if ":+:" in line or ":+:" in line)
            return incoming >= 2 and outgoing >= 2
    except Exception as e:
        print(f"⚠️ Error validating trace {trace_file}: {e}")
        return False

def get_top_external_ips(pcap_path, local_prefixes=("127.", "10.", "192.168.", "172."), top_n=3):
    try:
        packets = rdpcap(pcap_path)
        ip_counter = Counter()

        for pkt in packets:
            if IP in pkt and TCP in pkt:
                ip = pkt[IP]
                src, dst = ip.src, ip.dst
                if any(src.startswith(p) for p in local_prefixes) and any(dst.startswith(p) for p in local_prefixes):
                    continue
                if not any(dst.startswith(p) for p in local_prefixes):
                    ip_counter[dst] += 1
                elif not any(src.startswith(p) for p in local_prefixes):
                    ip_counter[src] += 1

        return [ip for ip, _ in ip_counter.most_common(top_n)]

    except Exception as e:
        print(f"⚠️ Error analyzing pcap: {e}")
        return []

def extract_payload_packets_only(pcap_path, trace_path, start_time, end_time, relevant_ips, url):
    try:
        packets = rdpcap(pcap_path)
        matched = 0
        tor_cell_size = 512  # assumed tor cell size

        with open(trace_path, "w") as f:
            f.write(f"{url} {start_time:.2f} {len(relevant_ips)}\n")

            for pkt in packets:
                if not pkt.haslayer(IP) or not pkt.haslayer(TCP):
                    continue

                ts = pkt.time
                ip_layer = pkt[IP]
                tcp_layer = pkt[TCP]
                payload_len = len(tcp_layer.payload)

                if ts < start_time - 10 or ts > end_time + 10:
                    continue

                if payload_len < tor_cell_size:
                    continue  # ignore fragments smaller than 1 full cell

                if ip_layer.src in relevant_ips:
                    direction = "+"
                    node_ip = ip_layer.src
                elif ip_layer.dst in relevant_ips:
                    direction = "-"
                    node_ip = ip_layer.dst
                else:
                    continue

                cell_count = payload_len // tor_cell_size  # drop any remainder
                for _ in range(cell_count):
                    f.write(f"{ts:.2f}:{node_ip}:{direction}:{tor_cell_size}\n")
                    matched += 1

        print(f"✅ Refined Tor trace written to {trace_path} ({matched} simulated Tor cells)")
    except Exception as e:
        print(f"⚠️ Failed to extract payload packets: {e}")

def merge_trace_files(trace_paths, base_dir, url):
    merged_dir = os.path.join(base_dir, "merged_traces")
    os.makedirs(merged_dir, exist_ok=True)
    sanitized = url.replace("://", "_").replace("/", "_")
    output_path = os.path.join(merged_dir, f"{sanitized}.merged")
    written = 0
    with open(output_path, "w") as out_f:
        for path in trace_paths:
            with open(path, "r") as f:
                lines = f.readlines()
                if len(lines) > 1:
                    out_f.writelines(lines)
                    written += 1
    if written:
        print(f"🗂 Merged {written} traces for {url} → {output_path}")
    else:
        os.remove(output_path)
        print(f"⚠️ No valid traces to merge for {url}.")

def visit_url(url, mode, timeout, visit_id, label):
    use_tor = mode in [1, 3]
    tor_proc = None
    base_dir = f"mode_{mode}"
    os.makedirs(os.path.join(base_dir, "pcaps"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "html"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "traces"), exist_ok=True)

    fname_base = f"{label}_{url.replace('://', '_').replace('/', '_')}_mode{mode}_visit{visit_id}"
    pcap_file = os.path.join(base_dir, "pcaps", f"{fname_base}.pcap")
    html_file = os.path.join(base_dir, "html", f"{fname_base}.html")
    trace_file = os.path.join(base_dir, "traces", f"{fname_base}.trace")

    try:
        if use_tor:
            tor_proc = launch_tor_instance()
        tcp_proc = subprocess.Popen(get_tcpdump_command(pcap_file), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
        start = time.time()

        if mode in [1, 2]:
            status = run_wget(url, use_tor, timeout, html_file)
        else:
            status = asyncio.run(run_browser(url, use_tor, timeout, html_file))

        end = time.time()
        time.sleep(3)
        tcp_proc.terminate()
        tcp_proc.wait()

        if status == "success" and not is_valid_html_file(html_file):
            print(f"⚠️ Invalid content in {html_file}. Deleting...")
            status = "invalid"
            for f in [html_file, pcap_file]:
                if os.path.exists(f):
                    os.remove(f)

        if use_tor:
            top_ips = get_top_external_ips(pcap_file, top_n=3)
            print(f"🔍 Top IPs for {url}: {top_ips}")
            extract_payload_packets_only(pcap_file, trace_file, start, end, top_ips, url)

        timestamp = datetime.now(timezone.utc).isoformat()
        visit_id_str = f"{label}_{mode}_{visit_id}_{int(start)}"
        duration = end - start

        write_visit_log({
            "visit_id": visit_id_str,
            "timestamp": timestamp,
            "label": label,
            "url": url,
            "mode": mode,
            "visit_number": visit_id,
            "start_time": start,
            "end_time": end,
            "duration": duration,
            "status": "success",
            "html_file": html_file,
            "pcap_file": pcap_file,
            "client_ip": get_local_ip()
        })

        return {"trace_file": trace_file, "url": url}

    finally:
        if tor_proc:
            stop_tor(tor_proc)

def is_already_merged(base_dir, url):
    sanitized = url.replace("://", "_").replace("/", "_")
    merged_file = os.path.join(base_dir, "merged_traces", f"{sanitized}.merged")
    return os.path.exists(merged_file)

def fetch_urls_from_db(limit=None, allow_onion=True):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        SELECT o.onion_url, v.url
        FROM onion_addresses o
        INNER JOIN valid_urls v ON o.domain = v.domain
        WHERE o.onion_url IS NOT NULL
    """)

    rows = cur.fetchall()
    conn.close()

    urls = []
    for onion_url, clearnet_url in rows:
        if allow_onion and onion_url:
            urls.append(("onion", onion_url))
        if clearnet_url:
            urls.append(("clearnet", clearnet_url))

    if limit:
        urls = urls[:limit]

    return urls


def is_valid_trace(trace_file):
    try:
        with open(trace_file, "r") as f:
            lines = f.readlines()[1:]  # skip header line
            incoming = sum(1 for line in lines if ":-:" in line or ":-" in line or ":-:" in line)
            outgoing = sum(1 for line in lines if ":+:" in line or ":+-" in line or ":+:" in line)
            return incoming >= 2 and outgoing >= 2
    except Exception as e:
        print(f"⚠️ Error validating trace {trace_file}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=int, required=True, choices=[1, 2, 3, 4])
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--visits", type=int, default=1)
    parser.add_argument("--max-retries", type=int, default=5, help="Maximum retries per visit")
    args = parser.parse_args()

    allow_onion = args.mode in [1, 3]
    urls = fetch_urls_from_db(limit=args.limit, allow_onion=allow_onion)
    base_dir = f"mode_{args.mode}"
    os.makedirs(os.path.join(base_dir, "merged_traces"), exist_ok=True)

    for label, url in urls:
        if is_already_merged(base_dir, url):
            print(f"⏭️  Skipping already-merged URL: {url}")
            continue

        print(f"▶️  Processing: {url}")
        trace_files = []
        visit_id = 1

        while len(trace_files) < args.visits:
            retries = 0
            while retries < args.max_retries:
                result = visit_url(url, args.mode, args.timeout, visit_id=visit_id, label=label)
                if result and os.path.exists(result["trace_file"]):
                    trace_path = result["trace_file"]
                    if is_valid_trace(trace_path):
                        trace_files.append(trace_path)
                        visit_id += 1
                        break  # valid trace added
                    else:
                        print(f"❌ Trace {trace_path} doesn't meet min packet requirement. Deleting.")
                        os.remove(trace_path)
                else:
                    retries += 1
                    print(f"🔁 Visit {visit_id} failed (retry {retries}/{args.max_retries})")

            if retries == args.max_retries:
                print(f"❌ Giving up on visit {visit_id} after {args.max_retries} retries.")
                break

        if args.mode in [1, 3] and trace_files:
            merge_trace_files(trace_files, base_dir, url)

if __name__ == "__main__":
    main()
