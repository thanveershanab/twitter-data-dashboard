# modules/data_collection.py
import sqlite3
import pandas as pd
import re
from typing import List, Dict, Optional

def fetch_tweets_snscrape(query: str = "python", limit: int = 50) -> pd.DataFrame:
    """
    Fetch tweets using snscrape's Python API (no subprocess).
    Requires: pip install snscrape
    """
    try:
        import snscrape.modules.twitter as sntwitter
    except Exception as e:
        raise RuntimeError("snscrape module import failed. Install snscrape in the same venv: pip install snscrape") from e

    rows = []
    for i, tweet in enumerate(sntwitter.TwitterSearchScraper(query).get_items()):
        if i >= limit:
            break
        rows.append({
            "id": getattr(tweet, "id", None),
            "username": getattr(tweet.user, "username", None) if getattr(tweet, "user", None) else None,
            "date": getattr(tweet, "date", None).isoformat() if getattr(tweet, "date", None) else None,
            "content": getattr(tweet, "content", None),
            "replyCount": getattr(tweet, "replyCount", None),
            "retweetCount": getattr(tweet, "retweetCount", None),
            "likeCount": getattr(tweet, "likeCount", None),
            "lang": getattr(tweet, "lang", None)
        })
    df = pd.DataFrame(rows)
    return df

# ---------- Safe SQLite writer ----------
def sanitize_column_names(cols):
    new = []
    for i, c in enumerate(cols):
        if not c or str(c).strip() == "":
            new.append(f"col_{i}")
            continue
        s = re.sub(r"[^\w]", "_", str(c)).strip("_")
        if s == "":
            s = f"col_{i}"
        new.append(s)
    # ensure uniqueness
    seen = {}
    for i, name in enumerate(new):
        base = name
        j = 1
        while name in seen:
            name = f"{base}_{j}"
            j += 1
        seen[name] = True
        new[i] = name
    return new

def save_df_to_sqlite(df: pd.DataFrame, dbpath: str = "data/tweets.db", table: str = "tweets"):
    # sanitize columns
    df = df.copy()
    df.columns = sanitize_column_names(df.columns)
    # drop columns with non-serializable objects
    for col in df.columns:
        # convert lists/dicts to strings
        if df[col].apply(lambda x: isinstance(x, (list, dict))).any():
            df[col] = df[col].astype(str)
    # fill NaNs (optional)
    df = df.where(pd.notnull(df), None)

    # ensure sqlite db directory exists
    import os
    os.makedirs(os.path.dirname(dbpath), exist_ok=True)

    conn = sqlite3.connect(dbpath)
    try:
        df.to_sql(table, conn, if_exists="append", index=False)
    except Exception as e:
        conn.close()
        raise
    conn.close()
    print(f"Saved {len(df)} rows to {dbpath} (table: {table})")
