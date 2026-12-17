"""Store application fields in two related tables"""

import sqlite3
from pathlib import Path

import pandas as pd
from src.features import RAW_COLUMNS


def build_database(filename, path="database/lendingclub.sqlite"):
    """Read the selected CSV columns and return joined records and status counts"""
    try:
        raw = pd.read_csv(filename, usecols=RAW_COLUMNS, low_memory=False)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Missing CSV: {filename}") from error
    if raw.empty:
        raise ValueError("The CSV has no rows")
    for key in ["id", "member_id"]:
        if raw[key].isna().any() or raw[key].duplicated().any():
            raise ValueError(f"Expected one row per {key} in this file")

    fields = ["addr_state", "annual_inc", "emp_length", "home_ownership"]
    borrowers = raw[["member_id"] + fields]
    loans = raw.drop(columns=fields)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("DROP TABLE IF EXISTS loans")
        con.execute("DROP TABLE IF EXISTS borrowers")
        con.execute("""CREATE TABLE borrowers (
            member_id INTEGER PRIMARY KEY, addr_state TEXT, annual_inc REAL,
            emp_length TEXT, home_ownership TEXT)""")
        con.execute("""CREATE TABLE loans (
            id INTEGER PRIMARY KEY, member_id INTEGER NOT NULL REFERENCES borrowers(member_id),
            loan_status TEXT, loan_amnt REAL, funded_amnt REAL, funded_amnt_inv REAL,
            term TEXT, int_rate REAL, installment REAL, grade TEXT, verification_status TEXT,
            issue_d TEXT, purpose TEXT, dti REAL, delinq_2yrs REAL, earliest_cr_line TEXT,
            inq_last_6mths REAL, open_acc REAL, pub_rec REAL, revol_bal REAL, revol_util REAL,
            total_acc REAL, initial_list_status TEXT)""")
        borrowers.to_sql("borrowers", con, if_exists="append", index=False)
        loans.to_sql("loans", con, if_exists="append", index=False)
        counts = pd.read_sql_query("""
            SELECT l.loan_status, COUNT(*) AS loans, ROUND(AVG(b.annual_inc)) AS mean_income
            FROM loans l JOIN borrowers b ON l.member_id = b.member_id
            WHERE l.loan_status IS NOT NULL
            GROUP BY l.loan_status ORDER BY loans DESC
        """, con)
        joined = pd.read_sql_query("""
            SELECT l.*, b.addr_state, b.annual_inc, b.emp_length, b.home_ownership
            FROM loans l JOIN borrowers b ON l.member_id = b.member_id
            ORDER BY l.id
        """, con)
        assert len(joined) == len(raw), "The join lost loans"
        return joined, counts
    finally:
        con.close()
