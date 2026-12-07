import pandas as pd
import numpy as np
import random
import tldextract
import sqlite3
import requests
from requests.auth import HTTPBasicAuth
from io import StringIO
from pathlib import Path  # ✅ pathlib import

# Tranco credentials
EMAIL = "srushtithale1999@gmail.com"  # Replace with your Tranco email
API_TOKEN = "1bd4761966ab4f889aad3b35d00a4b9b"  # Replace with your API token
LIST_ID = "24GJ9"

DOWNLOAD_URL = f"https://tranco-list.eu/download/{LIST_ID}"
AUTH = HTTPBasicAuth(EMAIL, API_TOKEN)

# ✅ Use pathlib to resolve DB path inside the project folder (safe for WSL)
DB_PATH = str(Path(__file__).resolve().parent / "domains.db")

TARGET = 30000
CHUNK_SIZE = 150
GROUP_COUNT = 5
WEIGHTS = [0.42, 0.255, 0.18, 0.1075, 0.0375]

def download_tranco_list():
    print(f"[*] Downloading from: {DOWNLOAD_URL}")
    resp = requests.get(DOWNLOAD_URL, auth=AUTH)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text), header=None, names=['rank', 'domain'], dtype={'domain': str})
    print(f"Total rows in original Tranco file: {len(df)}")
    return df

def extract_registered_domain(full_domain):
    ext = tldextract.extract(full_domain)
    if not ext.suffix or ext.suffix.endswith('arpa'):
        return None
    return f"{ext.domain}.{ext.suffix}"

def prepare_domains(df):
    df = df.head(1_000_000).copy()
    df['registered'] = df['domain'].apply(extract_registered_domain)
    df = df.dropna(subset=['registered'])
    pairs = list(df[['registered', 'rank']].itertuples(index=False, name=None))
    print(f"Total registered domains after extraction: {len(pairs)}")
    return pairs

def build_chunks(pairs):
    chunks = [pairs[i:i + CHUNK_SIZE] for i in range(0, len(pairs), CHUNK_SIZE)]
    chunk_map = {cid + 1: chunk for cid, chunk in enumerate(chunks)}
    print(f"Total chunk count: {len(chunk_map)}")
    return chunk_map

def assign_groups(chunk_map):
    chunk_ids = sorted(chunk_map)
    groups = [list(map(int, g)) for g in np.array_split(chunk_ids, GROUP_COUNT)]
    chunk_to_group = {}
    for gid, grp in enumerate(groups, start=1):
        for cid in grp:
            chunk_to_group[cid] = gid
    return groups, chunk_to_group

def setup_database():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript('''
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id INTEGER,
        domain   TEXT
    );
    CREATE TABLE IF NOT EXISTS groups (
        group_id INTEGER,
        chunk_id INTEGER
    );
    CREATE TABLE IF NOT EXISTS domains (
        domain TEXT PRIMARY KEY,
        rank INTEGER,
        group_id INTEGER,
        chunk_index_in_group INTEGER,
        chunk_id INTEGER,
        domain_index_in_chunk INTEGER
    );
    ''')
    conn.commit()
    return conn, cur

def populate_chunks_table(cur, chunk_map):
    cur.execute('DELETE FROM chunks;')
    for cid, domlist in chunk_map.items():
        cur.executemany(
            'INSERT INTO chunks(chunk_id, domain) VALUES (?, ?)',
            [(cid, dom) for dom, _ in domlist]
        )

def populate_groups_table(cur, chunk_to_group):
    cur.execute('DELETE FROM groups;')
    cur.executemany(
        'INSERT INTO groups(group_id, chunk_id) VALUES (?, ?)',
        [(group_id, chunk_id) for chunk_id, group_id in chunk_to_group.items()]
    )

def sample_and_insert_domains(conn, cur, chunk_map, groups):
    cur.execute('SELECT domain FROM domains')
    existing_domains = {row[0] for row in cur.fetchall()}

    insert_stmt = '''
    INSERT INTO domains
    (domain, rank, group_id, chunk_index_in_group, chunk_id, domain_index_in_chunk)
    VALUES (?, ?, ?, ?, ?, ?)
    '''

    while len(existing_domains) < TARGET:
        gi = random.choices(range(GROUP_COUNT), weights=WEIGHTS, k=1)[0]
        grp = groups[gi]
        group_id = gi + 1

        cid = random.choice(grp)
        chunk_index = grp.index(cid) + 1

        dom_list = chunk_map[cid]
        idx = random.randint(0, len(dom_list) - 1)
        domain, rank = dom_list[idx]
        domain_index = idx + 1

        if domain not in existing_domains:
            cur.execute(insert_stmt,
                        (domain, rank, group_id, chunk_index, cid, domain_index))
            existing_domains.add(domain)

        if len(existing_domains) % 1000 == 0:
            conn.commit()

    conn.commit()

def main():
    df = download_tranco_list()
    pairs = prepare_domains(df)
    chunk_map = build_chunks(pairs)
    groups, chunk_to_group = assign_groups(chunk_map)

    conn, cur = setup_database()

    populate_chunks_table(cur, chunk_map)
    populate_groups_table(cur, chunk_to_group)

    sample_and_insert_domains(conn, cur, chunk_map, groups)

    conn.close()

    print(f"✅ Database '{DB_PATH}' now has:")
    print(f"   • {len(chunk_map)} chunks in table 'chunks'")
    print(f"   • {len(chunk_to_group)} mappings in 'groups'")
    print(f"   • {TARGET} unique domains in 'domains'")

if __name__ == "__main__":
    main()
