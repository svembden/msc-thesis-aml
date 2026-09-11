# calculate_stats.py

"""
Calculates extensive summary statistics for the entities, accounts, and transactions tables.
Includes counts, unique values, averages, medians, standard deviations, skewness, and kurtosis where applicable. 
Also computes cross-table stats like average accounts per entity and transactions per bank.

CLI:
    python -m utility.calculate_stats
    python -m utility.calculate_stats --cutoff "2022-09-11 00:00:00"



# Most vital:
Entities
num_entities

Accounts
num_accounts
unique_bank_ids
avg_accounts_per_entity
median_accounts_per_entity

Transactions (volume + time)
num_transactions
total_days
avg_tx_per_day

Transactions (amounts)
avg_transaction_amount_usd
median_transaction_amount_usd

Risk / labels
num_laundering_transactions
laundering_ratio
"""

from collections import defaultdict
from datetime import datetime
from statistics import mean, median
import math
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from scipy.stats import skew, kurtosis
import numpy as np
import matplotlib.pyplot as plt
import psycopg

from . import DB_CONFIG, EXCHANGE_RATES
from .logger import get_logger

logger = get_logger(__name__)

# =========================================================
# WORKER FUNCTIONS
# =========================================================

def _fetch_and_process_entities(cutoff=None):
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
            if cutoff:
                cur.execute("""
                    SELECT DISTINCT e.entity_id, e.entity_name
                    FROM entities e
                    JOIN accounts a ON e.entity_id = a.entity_id
                    JOIN transactions t ON (a.account_number = t.from_account_number OR a.account_number = t.to_account_number)
                    WHERE t.transaction_timestamp < %s
                """, (cutoff,))
            else:
                cur.execute("""
                    SELECT entity_id, entity_name
                    FROM entities
                """)
            entities = cur.fetchall()

    entity_ids = [r["entity_id"] for r in entities]
    entity_name_lengths = [len(r["entity_name"]) if r["entity_name"] else 0 for r in entities]

    stats = {
        "num_entities": len(entity_ids),
        "unique_entity_ids": len(set(entity_ids)),
    }
    return {"stats": stats, "entity_ids": entity_ids}

def _fetch_and_process_accounts(cutoff=None):
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
            if cutoff:
                cur.execute("""
                    SELECT DISTINCT a.account_number, a.bank_id, a.bank_name, a.entity_id
                    FROM accounts a
                    JOIN transactions t ON (a.account_number = t.from_account_number OR a.account_number = t.to_account_number)
                    WHERE t.transaction_timestamp < %s
                """, (cutoff,))
            else:
                cur.execute("""
                    SELECT account_number, bank_id, bank_name, entity_id
                    FROM accounts
                """)
            accounts = cur.fetchall()

    account_numbers = [r["account_number"] for r in accounts]
    bank_ids = [r["bank_id"] for r in accounts]
    entity_refs = [r["entity_id"] for r in accounts]

    accounts_per_entity = defaultdict(int)
    accounts_per_bank = defaultdict(int)
    for row in accounts:
        accounts_per_entity[row["entity_id"]] += 1
        accounts_per_bank[row["bank_id"]] += 1

    accounts_per_entity_values = list(accounts_per_entity.values())
    accounts_per_bank_values = list(accounts_per_bank.values())

    stats = {
        "num_accounts": len(accounts),
        "unique_account_numbers": len(set(account_numbers)),
        "unique_bank_ids": len(set(bank_ids)),
        "unique_entities_referenced": len(set(entity_refs)),
        "avg_accounts_per_entity": mean(accounts_per_entity_values),
        "median_accounts_per_entity": median(accounts_per_entity_values),
        "max_accounts_per_entity": max(accounts_per_entity_values, default=0),
        "std_accounts_per_entity": np.std(accounts_per_entity_values),
        "skewness_accounts_per_entity": skew(accounts_per_entity_values),
        "avg_accounts_per_bank": np.mean(accounts_per_bank_values),
        "median_accounts_per_bank": np.median(accounts_per_bank_values),
        "max_accounts_per_bank": max(accounts_per_bank_values, default=0),
        "std_accounts_per_bank": np.std(accounts_per_bank_values),
    }
    return {"stats": stats, "account_numbers": account_numbers, "entity_refs": entity_refs}

def _fetch_and_process_transactions(cutoff=None):
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
            if cutoff:
                cur.execute("""
                    SELECT
                        transaction_id, transaction_timestamp,
                        from_bank_id, from_account_number,
                        to_bank_id, to_account_number,
                        amount_received, receiving_currency,
                        amount_paid, payment_currency,
                        payment_format, is_laundering
                    FROM transactions
                    WHERE transaction_timestamp < %s
                """, (cutoff,))
            else:
                cur.execute("""
                    SELECT
                        transaction_id, transaction_timestamp,
                        from_bank_id, from_account_number,
                        to_bank_id, to_account_number,
                        amount_received, receiving_currency,
                        amount_paid, payment_currency,
                        payment_format, is_laundering
                    FROM transactions
                """)
            txs = cur.fetchall()

    amount_received = [float(r["amount_received"]) for r in txs if r["amount_received"] is not None]
    amount_paid = [float(r["amount_paid"]) for r in txs if r["amount_paid"] is not None]
    laundering_flags = [bool(r["is_laundering"]) for r in txs]

    # Convert paid amounts to USD using EXCHANGE_RATES (rates expressed as units per 1 USD)
    transaction_amount_usd = []
    log_transactions = []
    update_batch = []
    
    for r in txs:
        amt = r["amount_paid"]
        currency = r["payment_currency"]
        tx_id = r["transaction_id"]
        
        if amt is None or currency is None:
            continue
            
        rate = EXCHANGE_RATES.get(currency)
        if rate is None or rate == 0:
            continue
            
        amt_usd = float(amt) / rate
        log_amt_usd = math.log(amt_usd) if amt_usd > 0 else None
        
        transaction_amount_usd.append(amt_usd)
        if log_amt_usd is not None:
            log_transactions.append(log_amt_usd)
            
        update_batch.append((amt_usd, log_amt_usd, tx_id))

    log_transaction_amount_usd = log_transactions

    # Update database with calculated USD and log values
    if update_batch:
        with psycopg.connect(**DB_CONFIG) as conn:
            with conn.cursor() as cur:
                # Ensure columns exist before updating
                cur.execute("""
                    ALTER TABLE transactions 
                    ADD COLUMN IF NOT EXISTS transaction_amount_usd DOUBLE PRECISION,
                    ADD COLUMN IF NOT EXISTS log_transaction_amount_usd DOUBLE PRECISION;
                """)
                
                cur.executemany("""
                    UPDATE transactions 
                    SET transaction_amount_usd = %s,
                        log_transaction_amount_usd = %s
                    WHERE transaction_id = %s
                """, update_batch)
                conn.commit()
                logger.info("Updated %d transactions with USD and Log USD values.", len(update_batch))

    tx_per_day = defaultdict(int)
    tx_per_bank = defaultdict(int)
    self_transactions = 0
    cross_bank_transactions = 0

    from_accounts = []
    to_accounts = []

    for row in txs:
        from_acc = row["from_account_number"]
        to_acc = row["to_account_number"]
        from_accounts.append(from_acc)
        to_accounts.append(to_acc)

        tx_per_bank[row["from_bank_id"]] += 1
        tx_per_bank[row["to_bank_id"]] += 1
        if from_acc == to_acc:
            self_transactions += 1
        if row["from_bank_id"] != row["to_bank_id"]:
            cross_bank_transactions += 1
        
        ts = row["transaction_timestamp"]
        if ts:
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts)
            tx_per_day[ts.date().isoformat()] += 1

    tx_bank_values = list(tx_per_bank.values())
    tx_day_values = list(tx_per_day.values())
    laundering_count = sum(laundering_flags)

    stats = {
        "num_transactions": len(txs),
        "num_laundering_transactions": laundering_count,
        "laundering_ratio": laundering_count / len(txs) if txs else 0.0,
        "total_days": len(tx_per_day),
        "avg_amount_received": np.mean(amount_received),
        "median_amount_received": np.median(amount_received),
        "min_amount_received": min(amount_received, default=0.0),
        "max_amount_received": max(amount_received, default=0.0),
        "std_amount_received": np.std(amount_received),
        "skewness_amount_received": skew(amount_received),
        "kurtosis_amount_received": kurtosis(amount_received),
        "avg_amount_paid": np.mean(amount_paid),
        "median_amount_paid": np.median(amount_paid),
        "min_amount_paid": min(amount_paid, default=0.0),
        "max_amount_paid": max(amount_paid, default=0.0),
        "std_amount_paid": np.std(amount_paid),
        "skewness_amount_paid": skew(amount_paid),
        "kurtosis_amount_paid": kurtosis(amount_paid),
        "avg_transaction_amount_usd": np.mean(transaction_amount_usd),
        "median_transaction_amount_usd": np.median(transaction_amount_usd),
        "min_transaction_amount_usd": min(transaction_amount_usd, default=0.0),
        "max_transaction_amount_usd": max(transaction_amount_usd, default=0.0),
        "std_transaction_amount_usd": np.std(transaction_amount_usd),
        "skewness_transaction_amount_usd": skew(transaction_amount_usd),
        "kurtosis_transaction_amount_usd": kurtosis(transaction_amount_usd),
        "avg_log_transaction_amount_usd": np.mean(log_transaction_amount_usd),
        "median_log_transaction_amount_usd": np.median(log_transaction_amount_usd),
        "min_log_transaction_amount_usd": min(log_transaction_amount_usd, default=0.0),
        "max_log_transaction_amount_usd": max(log_transaction_amount_usd, default=0.0),
        "std_log_transaction_amount_usd": np.std(log_transaction_amount_usd),
        "skewness_log_transaction_amount_usd": skew(log_transaction_amount_usd),
        "kurtosis_log_transaction_amount_usd": kurtosis(log_transaction_amount_usd),
        "self_transactions": self_transactions,
        "cross_bank_transactions": cross_bank_transactions,
        "avg_tx_per_bank": np.mean(tx_bank_values),
        "median_tx_per_bank": np.median(tx_bank_values),
        "max_tx_per_bank": max(tx_bank_values, default=0),
        "std_tx_per_bank": np.std(tx_bank_values),
        "skewness_tx_per_bank": skew(tx_bank_values),
        "avg_tx_per_day": np.mean(tx_day_values),
        "median_tx_per_day": np.median(tx_day_values),
        "max_tx_per_day": max(tx_day_values, default=0),
        "std_tx_per_day": np.std(tx_day_values),
        "skewness_tx_per_day": skew(tx_day_values),
    }

    # Only returning necessary structures for cross-table stats to save memory
    return {"stats": stats, "from_accounts": from_accounts, "to_accounts": to_accounts}


# =========================================================
# MAIN STATS FUNCTION
# =========================================================

def calculate_summary_statistics(cutoff=None):
    """
    Calculates extensive hard-feature summary statistics using parallel threads.

    Returns
    -------
    dict
    """
    start_time = time.perf_counter()
    if cutoff:
        logger.info(f"Starting summary statistics calculation (cutoff: {cutoff})...")
    else:
        logger.info("Starting summary statistics calculation...")

    stats = {
        "entities": {},
        "accounts": {},
        "transactions": {},
        "cross_table": {},
    }

    # Run queries and processing in parallel
    with ThreadPoolExecutor(max_workers=3) as executor:
        f_entities = executor.submit(_fetch_and_process_entities, cutoff)
        f_accounts = executor.submit(_fetch_and_process_accounts, cutoff)
        f_txs = executor.submit(_fetch_and_process_transactions, cutoff)
        
        entities_data = f_entities.result()
        logger.info("Entities loaded and processed. (Elapsed: %.2fs)", time.perf_counter() - start_time)

        accounts_data = f_accounts.result()
        logger.info("Accounts loaded and processed. (Elapsed: %.2fs)", time.perf_counter() - start_time)

        transactions_data = f_txs.result()
        logger.info("Transactions loaded and processed. (Elapsed: %.2fs)", time.perf_counter() - start_time)

    stats["entities"] = entities_data["stats"]
    stats["accounts"] = accounts_data["stats"]
    stats["transactions"] = transactions_data["stats"]

    elapsed = time.perf_counter() - start_time
    logger.info("Finished calculating summary statistics in %.2f seconds.", elapsed)

    return stats


# =========================================================
# FLATTEN STATS
# =========================================================

def flatten_stats(stats):
    """
    Convert nested stats dictionary to flat rows.
    """

    rows = []

    for section, section_values in stats.items():

        for metric_name, value in section_values.items():

            rows.append({
                "section": section,
                "metric": metric_name,
                "value": value,
            })

    return rows


# =========================================================
# EXPORT TABLE TO CSV
# =========================================================

def export_stats_to_csv(stats, output_path="summary_statistics.csv"):
    """
    Export stats table to CSV.
    """

    rows = flatten_stats(stats)

    df = pd.DataFrame(rows)

    df.to_csv(output_path, index=False)

    logger.info("Stats exported to: %s", output_path)

    return df


# =========================================================
# UPLOAD STATS TO DB
# =========================================================

def upload_stats_to_db(stats, table_name="stats"):
    """
    Upload flattened stats to the database table.
    Ensures the table exists before inserting.
    """
    rows = flatten_stats(stats)
    
    start_time = time.perf_counter()
    logger.info("Uploading statistics to table '%s'...", table_name)

    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            # Create table if it doesn't exist
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id SERIAL PRIMARY KEY,
                    run_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    section VARCHAR(255) NOT NULL,
                    metric VARCHAR(255) NOT NULL,
                    value DOUBLE PRECISION
                )
            """)
            
            # Insert records
            insert_query = f"""
                INSERT INTO {table_name} (section, metric, value)
                VALUES (%s, %s, %s)
            """
            
            # Use executemany for batch insert performance
            cur.executemany(
                insert_query, 
                [(row["section"], row["metric"], float(row["value"])) for row in rows]
            )
            
        conn.commit()

    elapsed = time.perf_counter() - start_time
    logger.info("Uploaded %d stat records into '%s' in %.2f seconds.", len(rows), table_name, elapsed)


# =========================================================
# VISUALIZATIONS
# =========================================================

def generate_visualizations(stats, output_dir="plots"):
    """
    Generate useful statistical plots.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # =====================================================
    # 1. TABLE COUNTS
    # =====================================================

    table_counts = {
        "entities": stats["entities"]["num_entities"],
        "accounts": stats["accounts"]["num_accounts"],
        "transactions": stats["transactions"]["num_transactions"],
    }

    plt.figure(figsize=(8, 5))
    plt.bar(table_counts.keys(), table_counts.values())
    plt.title("Table Sizes")
    plt.ylabel("Count")

    path = output_dir / "table_sizes.png"

    plt.savefig(path, bbox_inches="tight")
    plt.close()

    # =====================================================
    # 2. LAUNDERING RATIO
    # =====================================================

    laundering = stats["transactions"]["num_laundering_transactions"]
    clean = (
        stats["transactions"]["num_transactions"] -
        laundering
    )

    plt.figure(figsize=(6, 6))

    plt.pie(
        [clean, laundering],
        labels=["Clean", "Laundering"],
        autopct="%1.2f%%"
    )

    plt.title("Laundering Ratio")

    path = output_dir / "laundering_ratio.png"

    plt.savefig(path, bbox_inches="tight")
    plt.close()

    # =====================================================
    # 3. AMOUNT DISTRIBUTION SUMMARY
    # =====================================================

    amount_metrics = {
        "avg_received":
            stats["transactions"]["avg_amount_received"],

        "median_received":
            stats["transactions"]["median_amount_received"],

        "max_received":
            stats["transactions"]["max_amount_received"],
    }

    plt.figure(figsize=(10, 5))

    plt.bar(
        amount_metrics.keys(),
        amount_metrics.values()
    )

    plt.title("Transaction Amount Statistics")
    plt.ylabel("Amount")

    path = output_dir / "amount_statistics.png"

    plt.savefig(path, bbox_inches="tight")
    plt.close()

    # =====================================================
    # 4. SKEWNESS COMPARISON
    # =====================================================

    skewness_metrics = {
        "amount_received":
            stats["transactions"]["skewness_amount_received"],

        "amount_paid":
            stats["transactions"]["skewness_amount_paid"],

        "transaction_amount_usd":
            stats["transactions"]["skewness_transaction_amount_usd"],

        "log_transaction_amount_usd":
            stats["transactions"]["skewness_log_transaction_amount_usd"],

        "accounts_per_entity":
            stats["accounts"]["skewness_accounts_per_entity"],
    }

    plt.figure(figsize=(10, 5))

    plt.bar(
        skewness_metrics.keys(),
        skewness_metrics.values()
    )

    plt.title("Distribution Skewness")
    plt.ylabel("Skewness")

    path = output_dir / "skewness_comparison.png"

    plt.savefig(path, bbox_inches="tight")
    plt.close()
    
    # =====================================================
    # 5. AMOUNT RECEIVED GRAPH
    # =====================================================
    
    # Fetch raw amounts for histogram
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT amount_received
                FROM transactions
                WHERE amount_received IS NOT NULL
            """)
            amounts = [float(r[0]) for r in cur.fetchall()]
            
    plt.figure(figsize=(10, 5))
    plt.hist(amounts, bins=50, log=True)
    plt.title("Distribution of Amount Received")
    plt.xlabel("Amount Received")
    plt.ylabel("Frequency")
    
    path = output_dir / "amount_received_distribution.png"
    
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    
    # =====================================================
    # 6. LOG AMOUNT RECEIVED GRAPH
    # =====================================================
    
    log_amounts = [math.log(a) for a in amounts if a > 0]
    plt.figure(figsize=(10, 5))
    plt.hist(log_amounts, bins=50, log=True)
    plt.title("Distribution of Log Amount Received")
    plt.xlabel("Log Amount Received")
    plt.ylabel("Frequency")
    
    path = output_dir / "log_amount_received_distribution.png"
    
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    
    # =====================================================
    # 7. TRANSACTIONS PER DAY w/ LAUNDERING RATIO OVER TIME
    # =====================================================

    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    DATE(transaction_timestamp) AS day,
                    COUNT(*) AS total_transactions,
                    SUM(CASE WHEN is_laundering THEN 1 ELSE 0 END) AS laundering_transactions,
                    AVG(CASE WHEN is_laundering THEN 1.0 ELSE 0.0 END) AS laundering_ratio
                FROM transactions
                GROUP BY day
                ORDER BY day
            """)
            
            tx_per_day = cur.fetchall()
            
    days = [r[0] for r in tx_per_day]
    total_tx = [r[1] for r in tx_per_day]
    laundering_tx = [r[2] for r in tx_per_day]
    laundering_ratio = [r[3] for r in tx_per_day]
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.bar(days, total_tx, color="blue", alpha=0.6, label="Total Transactions")
    ax1.set_xlabel("Day")
    ax1.set_ylabel("Total Transactions", color="blue")
    ax1.tick_params(axis="y", labelcolor="blue")
    ax2 = ax1.twinx()
    ax2.plot(days, laundering_ratio, color="red", marker="o", label="Laundering Ratio")
    ax2.set_ylabel("Laundering Ratio", color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    plt.title("Transactions Per Day with Laundering Ratio Over Time")
    fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.9))
    
    path = output_dir / "transactions_per_day_laundering_ratio.png"
    
    plt.savefig(path, bbox_inches="tight")
    plt.close()

    logger.info("Visualizations saved to: %s", output_dir)


# =========================================================
# PRETTY PRINT TABLE
# =========================================================

def print_stats_table(stats):
    """
    Print formatted statistics table.
    """

    rows = flatten_stats(stats)

    df = pd.DataFrame(rows)

    divider = "=" * 80
    logger.info("\n%s\nSUMMARY STATISTICS\n%s\n%s\n%s", divider, divider, df.to_string(index=False), divider)

    return df


# =========================================================
# FULL PIPELINE
# =========================================================

def run_full_statistics_pipeline(
    csv_path="data/out/hi_small/analysis/summary_statistics.csv",
    plot_dir="data/out/hi_small/analysis/plots",
    cutoff=None
):
    """
    Full workflow:
        1. Calculate stats
        2. Print table
        3. Export CSV
        4. Generate plots
        5. Upload DB
    """

    stats = calculate_summary_statistics(cutoff)

    print_stats_table(stats)

    if cutoff:
        # Use different name when cutoff is specified
        csv_path = str(csv_path).replace(".csv", "_cutoff.csv")
    export_stats_to_csv(stats, csv_path)

    generate_visualizations(stats, plot_dir)

    table_name = "stats_cutoff" if cutoff else "stats"
    upload_stats_to_db(stats, table_name=table_name)

    return stats


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Calculate summary statistics")
    parser.add_argument("--cutoff", type=str, help="Timestamp cutoff (e.g. '2022-09-11 00:00:00')", default=None)
    args = parser.parse_args()
    
    run_full_statistics_pipeline(cutoff=args.cutoff)