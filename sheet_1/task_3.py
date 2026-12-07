#!/usr/bin/env python3
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
from urllib.parse import urlparse

# Default path to the database containing resource_analysis
DB_PATH = '../domains.db'


def load_data(db_path):
    """
    Load the combined resource_analysis table from the SQLite database.
    """
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM resource_analysis", conn)
    conn.close()
    return df

def load_onion_addresses(db_path):
    """
    Load the onion_addresses table, which contains (domain, onion_url).
    """
    conn = sqlite3.connect(db_path)
    onion_df = pd.read_sql("SELECT DISTINCT domain FROM onion_addresses", conn)
    conn.close()
    return onion_df

def compute_task3a(df, onion_df):
    """
    Task 3a stats:
      1. URLs with onion addresses
      2. URLs on a single IP
      3. URLs on multiple IPs
      4. URLs sharing any IP with another URL
    """
    # Count of unique URLs with known onion addresses
    onion_count = onion_df['domain'].nunique()

    # extract page domain from page url, filter out where resource domain matches page and remove duplicate IP entries
    df['page_domain'] = df['page_url'].apply(lambda u: urlparse(u).netloc.lower())
    primary = df[df['resource_domain'].str.lower() == df['page_domain']]
    primary = primary.drop_duplicates(subset=['page_url', 'ip_1', 'ip_2', 'ip_3'])

    # counts unique ips into a set and get how many IPs each URL is hosted on
    primary['ip_set'] = primary.apply(lambda r: {r['ip_1'], r['ip_2'], r['ip_3']}, axis=1)
    ip_sets = primary[['page_url', 'ip_set']].copy()
    ip_sets['n_ips'] = ip_sets['ip_set'].apply(len)

    # get urls on single and multiple IPs
    single_ip = (ip_sets['n_ips'] == 1).sum()
    multi_ip = (ip_sets['n_ips'] > 1).sum()

    # Check if any IP is shared with another URL
    exploded = ip_sets.explode('ip_set').rename(columns={'ip_set': 'ip_address'})
    ip_counts = exploded.groupby('ip_address')['page_url'].nunique()
    shared_ips = ip_counts[ip_counts > 1].index
    shared_urls = exploded[exploded['ip_address'].isin(shared_ips)]['page_url'].unique()
    shared_count = len(shared_urls)

    return onion_count, single_ip, multi_ip, shared_count


def compute_task3b(df):
    """
    Task 3b: CDF of resource commonality fraction across URLs.
    """
    res_urls = df[['page_url', 'resource_domain']].drop_duplicates()
    usage = res_urls.groupby('resource_domain')['page_url'].nunique().rename('count')
    merged = res_urls.merge(usage, left_on='resource_domain', right_index=True)
    merged['is_common'] = merged['count'] >= 2

    summary = merged.groupby('page_url').agg(
        total=('resource_domain', 'size'),
        common=('is_common', 'sum')
    )
    summary['fraction'] = summary['common'] / summary['total']

    sorted_frac = summary['fraction'].sort_values()
    cdf = sorted_frac.rank(method='first') / len(sorted_frac)
    return sorted_frac.values, cdf.values


def compute_task3c(df):
    """
    Task 3c: CCDF of secure-support fraction across URLs.
    """
    df_unique = df[['page_url', 'resource_domain', 'supports_http', 'supports_https']].drop_duplicates()
    df_unique['both'] = (df_unique['supports_http'] == 1) & (df_unique['supports_https'] == 1)

    summary = df_unique.groupby('page_url').agg(
        total=('resource_domain', 'size'),
        both=('both', 'sum')
    )
    summary['fraction'] = summary['both'] / summary['total']

    sorted_frac = summary['fraction'].sort_values()
    cdf = sorted_frac.rank(method='first') / len(sorted_frac)
    ccdf = 1 - cdf
    return sorted_frac.values, ccdf.values


def plot_step(x, y, xlabel, ylabel, title):
    plt.figure()
    plt.step(x, y, where='post')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def main():
    # Use default DB_PATH
    db_path = DB_PATH
    print(f"Loading database from: {db_path}")
    df = load_data(db_path)
    onion_df = load_onion_addresses(DB_PATH)

    # Task 3a
    onion_count, single_ip, multi_ip, shared_count = compute_task3a(df, onion_df)
    print(f"URLs with onion addresses: {onion_count}")
    print(f"URLs on single IP:        {single_ip}")
    print(f"URLs on multiple IPs:     {multi_ip}")
    print(f"URLs sharing IPs:         {shared_count}")

    # Task 3b - CDF
    x_cdf, y_cdf = compute_task3b(df)
    plot_step(
        x_cdf, y_cdf,
        xlabel='Fraction of commonly used web resources per valid URL',
        ylabel='Cumulative Distribution Function (CDF)',
        title='CDF for the fraction of web resources commonly used per valid URL'
    )

    # Task 3c - CCDF
    x_ccdf, y_ccdf = compute_task3c(df)
    plot_step(
        x_ccdf, y_ccdf,
        xlabel='Fraction of web resources per valid URL supporting both HTTP and HTTPS',
        ylabel='Complementary Cumulative Distribution Function (CCDF)',
        title='Distribution of Web Resources Supporting Both HTTP and HTTPS'
    )

if __name__ == '__main__':
    main()
