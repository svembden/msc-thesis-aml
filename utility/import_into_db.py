# import_into_db.py

import csv
import math
from pathlib import Path
from decimal import Decimal, InvalidOperation
from datetime import datetime
import psycopg

from . import DB_CONFIG, EXCHANGE_RATES
from .logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ACCOUNTS_CSV = PROJECT_ROOT / "data" / "raw" / "hi_small" / "HI-Small_accounts.csv"
TRANSACTIONS_CSV = PROJECT_ROOT / "data" / "raw" / "hi_small" / "HI-Small_Trans.csv"

CREATE_SCHEMA_SQL = """
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS accounts;
DROP TABLE IF EXISTS entities;

CREATE TABLE entities (
    entity_id TEXT PRIMARY KEY,
    entity_name TEXT NOT NULL
);

CREATE TABLE accounts (
    account_number TEXT PRIMARY KEY,
    bank_id TEXT NOT NULL,
    bank_name TEXT NOT NULL,
    entity_id TEXT NOT NULL REFERENCES entities(entity_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT
);

CREATE TABLE transactions (
    transaction_id BIGSERIAL PRIMARY KEY,
    transaction_timestamp TIMESTAMP NOT NULL,
    from_bank_id TEXT NOT NULL,
    from_account_number TEXT NOT NULL REFERENCES accounts(account_number)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    to_bank_id TEXT NOT NULL,
    to_account_number TEXT NOT NULL REFERENCES accounts(account_number)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    amount_received NUMERIC(18, 2) NOT NULL,
    receiving_currency TEXT NOT NULL,
    amount_paid NUMERIC(18, 2) NOT NULL,
    payment_currency TEXT NOT NULL,
    payment_format TEXT NOT NULL,
    is_laundering BOOLEAN NOT NULL,
    transaction_amount_usd DOUBLE PRECISION,
    log_transaction_amount_usd DOUBLE PRECISION
);

CREATE INDEX idx_accounts_entity_id
    ON accounts(entity_id);

CREATE INDEX idx_transactions_timestamp
    ON transactions(transaction_timestamp);

CREATE INDEX idx_transactions_from_account
    ON transactions(from_account_number);

CREATE INDEX idx_transactions_to_account
    ON transactions(to_account_number);
"""


def normalize_text(value):
    if value is None:
        return ""
    return str(value).strip()


def normalize_bool(value):
    value = normalize_text(value).lower()
    return value in ("1", "true", "t", "yes", "y")


def parse_decimal(value):
    text = normalize_text(value)
    if not text:
        raise ValueError("Missing decimal value")
    try:
        return Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal value: {text}") from exc


def parse_timestamp(value):
    text = normalize_text(value)
    if not text:
        raise ValueError("Missing timestamp")
    try:
        return datetime.strptime(text, "%Y/%m/%d %H:%M")
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp: {text}") from exc


def create_schema(conn):
    with conn.cursor() as cur:
        cur.execute(CREATE_SCHEMA_SQL)
    conn.commit()


def import_entities_and_accounts(conn, accounts_csv):
    entities_seen = set()
    account_seen = set()
    entity_rows = []
    account_rows = []

    with accounts_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = [normalize_text(name) for name in (reader.fieldnames or [])]
        reader.fieldnames = fieldnames

        required_columns = {
            "Bank Name", "Bank ID", "Account Number", "Entity ID", "Entity Name"
        }
        missing = required_columns - set(fieldnames)
        if missing:
            raise ValueError(f"Missing columns in accounts CSV: {sorted(missing)}")

        for line_no, row in enumerate(reader, start=2):
            row = {normalize_text(k): normalize_text(v) for k, v in row.items()}

            bank_name = row["Bank Name"]
            bank_id = row["Bank ID"]
            account_number = row["Account Number"]
            entity_id = row["Entity ID"]
            entity_name = row["Entity Name"]

            if not bank_id or not account_number or not entity_id:
                continue

            if entity_id not in entities_seen:
                entities_seen.add(entity_id)
                entity_rows.append((entity_id, entity_name))

            if account_number not in account_seen:
                account_seen.add(account_number)
                account_rows.append((account_number, bank_id, bank_name, entity_id))

    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO entities (entity_id, entity_name)
            VALUES (%s, %s)
            """,
            entity_rows,
        )

        cur.executemany(
            """
            INSERT INTO accounts (account_number, bank_id, bank_name, entity_id)
            VALUES (%s, %s, %s, %s)
            """,
            account_rows,
        )

    conn.commit()


def get_existing_accounts(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT account_number FROM accounts")
        return {row[0] for row in cur.fetchall()}


def import_transactions(conn, transactions_csv):
    existing_accounts = get_existing_accounts(conn)
    insert_rows = []
    skipped_rows = []

    with transactions_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = [normalize_text(name) for name in (reader.fieldnames or [])]
        reader.fieldnames = fieldnames

        required_columns = {
            "Timestamp", "From Bank", "From Account", "To Bank", "To Account",
            "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
            "Payment Format", "Is Laundering"
        }
        missing = required_columns - set(fieldnames)
        if missing:
            raise ValueError(f"Missing columns in transactions CSV: {sorted(missing)}")

        for row in reader:
            row = {normalize_text(k): normalize_text(v) for k, v in row.items()}
            raw_values = [
                row.get("Timestamp", ""),
                row.get("From Bank", ""),
                row.get("From Account", ""),
                row.get("To Bank", ""),
                row.get("To Account", ""),
                row.get("Amount Received", ""),
                row.get("Receiving Currency", ""),
                row.get("Amount Paid", ""),
                row.get("Payment Currency", ""),
                row.get("Payment Format", ""),
                row.get("Is Laundering", ""),
            ]

            try:
                timestamp = parse_timestamp(row["Timestamp"])
                from_bank_id = row["From Bank"]
                from_account_number = row["From Account"]
                to_bank_id = row["To Bank"]
                to_account_number = row["To Account"]
                amount_received = parse_decimal(row["Amount Received"])
                receiving_currency = row["Receiving Currency"]
                amount_paid = parse_decimal(row["Amount Paid"])
                payment_currency = row["Payment Currency"]
                payment_format = row["Payment Format"]
                is_laundering = normalize_bool(row["Is Laundering"])

                if not from_account_number or not to_account_number:
                    raise ValueError("Missing from/to account number")

                missing_accounts = []
                if from_account_number not in existing_accounts:
                    missing_accounts.append(from_account_number)
                if to_account_number not in existing_accounts:
                    missing_accounts.append(to_account_number)

                if missing_accounts:
                    skipped_rows.append(raw_values + ["missing_accounts", ";".join(missing_accounts)])
                    continue

                rate = EXCHANGE_RATES.get(payment_currency)
                if rate and rate != 0:
                    amount_usd = float(amount_paid) / rate
                    log_amount_usd = math.log(amount_usd) if amount_usd > 0 else None
                else:
                    amount_usd = None
                    log_amount_usd = None

                insert_rows.append((
                    timestamp,
                    from_bank_id,
                    from_account_number,
                    to_bank_id,
                    to_account_number,
                    amount_received,
                    receiving_currency,
                    amount_paid,
                    payment_currency,
                    payment_format,
                    is_laundering,
                    amount_usd,
                    log_amount_usd,
                ))
            except ValueError as exc:
                skipped_rows.append(raw_values + ["parse_error", str(exc)])

    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO transactions (
                transaction_timestamp,
                from_bank_id,
                from_account_number,
                to_bank_id,
                to_account_number,
                amount_received,
                receiving_currency,
                amount_paid,
                payment_currency,
                payment_format,
                is_laundering,
                transaction_amount_usd,
                log_transaction_amount_usd
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            insert_rows,
        )

    conn.commit()

    return len(insert_rows), len(skipped_rows)


def print_counts(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM entities")
        entities_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM accounts")
        accounts_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM transactions")
        transactions_count = cur.fetchone()[0]

    logger.info("Entities:     %d", entities_count)
    logger.info("Accounts:     %d", accounts_count)
    logger.info("Transactions: %d", transactions_count)


def main():
    with psycopg.connect(**DB_CONFIG) as conn:
        create_schema(conn)
        import_entities_and_accounts(conn, ACCOUNTS_CSV)
        inserted_count, skipped_count = import_transactions(
            conn,
            TRANSACTIONS_CSV,
        )
        print_counts(conn)

    logger.info("Import complete.")
    logger.info("Inserted transactions: %d", inserted_count)
    logger.info("Skipped transactions:  %d", skipped_count)


if __name__ == "__main__":
    main()
