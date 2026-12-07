import os
import csv
import numpy as np

# === CONFIGURATION ===
MERGED_DIRS = {
    1: "../mode_1/merged_traces",
    3: "../mode_3/merged_traces"
}
OUTPUT_CSV = "features_task2a_to_2i.csv"

# === Helper Functions ===

# detects if a line is a header, indicating a new trace
def is_trace_header(line):
    parts = line.strip().split()
    return len(parts) == 3 and parts[1].replace('.', '', 1).isdigit()

# separates incoming and outgoing packets and computes mean and standard deviation
def parse_packet_sizes(packets):
    incoming_sizes = [int(p.split(":")[3]) for p in packets if p.split(":")[2] == "+"]
    outgoing_sizes = [int(p.split(":")[3]) for p in packets if p.split(":")[2] == "-"]
    def stats(arr):
        return (round(np.mean(arr), 2), round(np.std(arr), 2)) if arr else (0.0, 0.0)
    return *stats(incoming_sizes), *stats(outgoing_sizes)

# Split each trace into chunks of 15, then calculate mean, median, standard deviation and max of the sequence of
def compute_chunked_incoming_stats(packets, chunk_size=15):
    chunks = [packets[i:i + chunk_size] for i in range(0, len(packets), chunk_size)]
    incoming_counts = [
        sum(1 for pkt in chunk if pkt.split(":")[2] == "+")
        for chunk in chunks
    ]
    arr = np.array(incoming_counts)
    return (
        round(arr.mean(), 2) if len(arr) else 0.0,
        round(arr.std(), 2) if len(arr) else 0.0,
        round(np.median(arr), 2) if len(arr) else 0.0,
        int(arr.max()) if len(arr) else 0,
        incoming_counts
    )

def count_first_last_15(packets):
    first15 = packets[:15]
    last15 = packets[-15:]
    return (
        sum(1 for pkt in first15 if pkt.split(":")[2] == "+"),
        sum(1 for pkt in first15 if pkt.split(":")[2] == "-"),
        sum(1 for pkt in last15 if pkt.split(":")[2] == "+"),
        sum(1 for pkt in last15 if pkt.split(":")[2] == "-")
    )

def extract_initial_packet_sizes(packets, count=15):
    signed_sizes = []
    for pkt in packets[:count]:
        direction = pkt.split(":")[2]
        size = int(pkt.split(":")[3])
        signed_sizes.append(size if direction == "+" else -size)
    while len(signed_sizes) < count:
        signed_sizes.append(0)
    return signed_sizes

def compute_interarrival_stats(packets):
    incoming_ts = sorted(float(pkt.split(":")[0]) for pkt in packets if pkt.split(":")[2] == "+")
    outgoing_ts = sorted(float(pkt.split(":")[0]) for pkt in packets if pkt.split(":")[2] == "-")
    iat_in = np.diff(incoming_ts)
    iat_out = np.diff(outgoing_ts)
    def stats(arr):
        if len(arr) == 0:
            return 0.0, 0.0, 0.0, 0.0
        return (
            round(np.max(arr), 6),
            round(np.mean(arr), 6),
            round(np.std(arr), 6),
            round(np.percentile(arr, 75), 6)
        )
    return (
        *stats(iat_in),
        *stats(iat_out),
        iat_in.tolist(),
        iat_out.tolist()
    )

def get_transmission_quartiles(ts_list):
    if len(ts_list) < 2:
        return 0.0, 0.0, 0.0, 0.0
    ts_array = np.array(ts_list)
    base = ts_array[0]
    q1 = round(np.percentile(ts_array, 25) - base, 6)
    q2 = round(np.percentile(ts_array, 50) - base, 6)
    q3 = round(np.percentile(ts_array, 75) - base, 6)
    total = round(ts_array[-1] - base, 6)
    return q1, q2, q3, total

def compute_transmission_time_stats(packets):
    incoming_ts = sorted(float(pkt.split(":")[0]) for pkt in packets if pkt.split(":")[2] == "+")
    outgoing_ts = sorted(float(pkt.split(":")[0]) for pkt in packets if pkt.split(":")[2] == "-")
    return get_transmission_quartiles(incoming_ts) + get_transmission_quartiles(outgoing_ts)

def compute_incoming_burst_features(packets):
    bursts = []
    current_burst = 0
    for pkt in packets:
        direction = pkt.split(":")[2]
        if direction == "+":
            current_burst += 1
        elif direction == "-":
            if current_burst > 0:
                bursts.append(current_burst)
                current_burst = 0
    if current_burst > 0:
        bursts.append(current_burst)
    if not bursts:
        return 0, 0, 0.0
    return len(bursts), max(bursts), round(np.mean(bursts), 2)

def compute_direction_changes(packets):
    if not packets:
        return 0
    count = 0
    last_direction = packets[0].split(":")[2]
    for pkt in packets[1:]:
        direction = pkt.split(":")[2]
        if direction != last_direction:
            count += 1
            last_direction = direction
    return count

def compute_max_total_interarrival_gap(packets):
    if len(packets) < 2:
        return 0.0
    timestamps = [float(pkt.split(":")[0]) for pkt in packets]
    gaps = np.diff(sorted(timestamps))
    return round(np.max(gaps), 6) if len(gaps) > 0 else 0.0

def compute_idle_period_count(packets, threshold=1.0):
    if len(packets) < 2:
        return 0
    timestamps = [float(pkt.split(":")[0]) for pkt in packets]
    gaps = np.diff(sorted(timestamps))
    return int(np.sum(gaps > threshold))

def compute_first_direction_streak(packets):
    if not packets:
        return 0
    first_direction = packets[0].split(":")[2]
    count = 1
    for pkt in packets[1:]:
        if pkt.split(":")[2] == first_direction:
            count += 1
        else:
            break
    return count

def process_trace(url, trace_id, packets, mode):
    total = len(packets)
    incoming = sum(1 for pkt in packets if pkt.split(":")[2] == "+")
    outgoing = total - incoming
    in_frac = round(incoming / total, 4) if total else 0.0
    out_frac = round(outgoing / total, 4) if total else 0.0
    in_avg, in_std, out_avg, out_std = parse_packet_sizes(packets)
    chunk_mean, chunk_std, chunk_median, chunk_max, chunk_counts = compute_chunked_incoming_stats(packets)
    first15_in, first15_out, last15_in, last15_out = count_first_last_15(packets)
    initial_sizes = extract_initial_packet_sizes(packets)
    (
        iat_in_max, iat_in_mean, iat_in_std, iat_in_q3,
        iat_out_max, iat_out_mean, iat_out_std, iat_out_q3,
        iat_in_list, iat_out_list
    ) = compute_interarrival_stats(packets)
    (
        inc_q1, inc_q2, inc_q3, inc_total,
        out_q1, out_q2, out_q3, out_total
    ) = compute_transmission_time_stats(packets)
    burst_count, max_burst_len, mean_burst_len = compute_incoming_burst_features(packets)
    direction_changes = compute_direction_changes(packets)
    ratio_in_out = round(incoming / (outgoing + 1e-6), 4)
    # Compute duration of trace in seconds
    if packets:
        start_ts = float(packets[0].split(":")[0])
        end_ts = float(packets[-1].split(":")[0])
        duration = end_ts - start_ts
    else:
        duration = 0.0

    # Custom feature: incoming packet rate (packets per second)
    incoming_rate = round(incoming / (duration + 1e-6), 4)
    max_total_interarrival_gap = compute_max_total_interarrival_gap(packets)
    first_direction_streak = compute_first_direction_streak(packets)
    idle_period_count = compute_idle_period_count(packets)

    feature_dict = {
        "url_label": url,
        "trace_id": trace_id,
        "mode": mode,
        "total_packet_count": total,
        "incoming_packet_count": incoming,
        "outgoing_packet_count": outgoing,
        "incoming_fraction": in_frac,
        "outgoing_fraction": out_frac,
        "avg_incoming_packet_size": in_avg,
        "stddev_incoming_packet_size": in_std,
        "avg_outgoing_packet_size": out_avg,
        "stddev_outgoing_packet_size": out_std,
        "chunk_incoming_mean": chunk_mean,
        "chunk_incoming_stddev": chunk_std,
        "chunk_incoming_median": chunk_median,
        "chunk_incoming_max": chunk_max,
        "chunk_incoming_counts": str(chunk_counts),
        "first15_incoming_count": first15_in,
        "first15_outgoing_count": first15_out,
        "last15_incoming_count": last15_in,
        "last15_outgoing_count": last15_out,
        "max_incoming_iat": iat_in_max,
        "mean_incoming_iat": iat_in_mean,
        "stddev_incoming_iat": iat_in_std,
        "q3_incoming_iat": iat_in_q3,
        "max_outgoing_iat": iat_out_max,
        "mean_outgoing_iat": iat_out_mean,
        "stddev_outgoing_iat": iat_out_std,
        "q3_outgoing_iat": iat_out_q3,
        "incoming_iat_list": str(iat_in_list),
        "outgoing_iat_list": str(iat_out_list),
        "incoming_transmission_q1": inc_q1,
        "incoming_transmission_q2": inc_q2,
        "incoming_transmission_q3": inc_q3,
        "incoming_transmission_total": inc_total,
        "outgoing_transmission_q1": out_q1,
        "outgoing_transmission_q2": out_q2,
        "outgoing_transmission_q3": out_q3,
        "outgoing_transmission_total": out_total,
        "incoming_burst_count": burst_count,
        "max_incoming_burst_len": max_burst_len,
        "mean_incoming_burst_len": mean_burst_len,
        "incoming_outgoing_ratio": ratio_in_out,
        "direction_change_count": direction_changes,
        "incoming_rate": incoming_rate,
        "max_total_interarrival_gap": max_total_interarrival_gap,
        "first_direction_streak": first_direction_streak,
        "idle_period_count": idle_period_count
    }

    for i in range(15):
        feature_dict[f"signed_pkt_{i + 1}"] = initial_sizes[i]

    return feature_dict

def extract_features_from_file(filepath, mode):
    with open(filepath, "r") as f:
        lines = f.readlines()
    results = []
    current_trace = []
    current_url = None
    trace_id = 1
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if is_trace_header(line):
            if current_trace:
                results.append(process_trace(current_url, trace_id, current_trace, mode))
                trace_id += 1
            current_url = line.split()[0]
            current_trace = []
        else:
            current_trace.append(line)
    if current_trace:
        results.append(process_trace(current_url, trace_id, current_trace, mode))
    return results

def main():
    all_rows = []
    for mode, merged_dir in MERGED_DIRS.items():
        if not os.path.exists(merged_dir):
            print(f"⚠️ Skipping missing directory: {merged_dir}")
            continue
        for fname in os.listdir(merged_dir):
            if fname.endswith(".merged"):
                path = os.path.join(merged_dir, fname)
                print(f"📂 Processing (mode {mode}): {fname}")
                all_rows.extend(extract_features_from_file(path, mode))
    if not all_rows:
        print("⚠️ No data extracted.")
        return
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"✅ Done. Output written to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
