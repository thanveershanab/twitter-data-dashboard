# src/app.py
import os
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import sqlite3
import joblib
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO

# NLP
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

# ML
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Ensure NLTK data (if not already downloaded, the user should run nltk.download as described)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

STOP = set(stopwords.words('english'))
vader = SentimentIntensityAnalyzer()

st.set_page_config(layout="wide", page_title="Twitter/X Dashboard (Live/Search)")

st.title("Twitter/X Search → Visualization & Regression Dashboard")
st.write("Enter a keyword or hashtag, fetch recent tweets (via Twitter API if configured), explore visualizations, and run a simple regression forecast for next-day tweet volume.")

# ----------------------
# Utilities: fetch (Tweepy recent search)
# ----------------------
def fetch_recent_tweets_tweepy(query, max_results=100):
    """Fetch recent tweets using Twitter API v2 via Tweepy Client.
    Returns pandas DataFrame or raises exception on failure.
    """
    import tweepy
    BEARER = os.getenv("TWITTER_BEARER_TOKEN")
    if not BEARER:
        raise RuntimeError("Bearer token not set in environment (TWITTER_BEARER_TOKEN).")
    client = tweepy.Client(bearer_token=BEARER, wait_on_rate_limit=True)
    tweets = []
    # max_results per page must be between 10 and 100. We'll use paginator to collect up to max_results.
    paginator = tweepy.Paginator(
        client.search_recent_tweets,
        query=query,
        tweet_fields=["created_at","public_metrics","lang","source","text"],
        max_results=100
    )
    for page in paginator:
        if page.data is None:
            continue
        for t in page.data:
            pm = t.public_metrics if hasattr(t, "public_metrics") and t.public_metrics else {}
            tweets.append({
                "id": str(t.id),
                "date": t.created_at.isoformat() if t.created_at else None,
                "content": t.text,
                "retweetCount": pm.get("retweet_count", 0),
                "replyCount": pm.get("reply_count", 0),
                "likeCount": pm.get("like_count", 0),
                "quoteCount": pm.get("quote_count", 0),
                "lang": getattr(t, "lang", None)
            })
            if len(tweets) >= max_results:
                break
        if len(tweets) >= max_results:
            break
    return pd.DataFrame(tweets)

# ----------------------
# Fallback: load sample data (if no token or API blocked)
# ----------------------
@st.cache_data
def load_sample_data(path="data/sample_tweets.csv"):
    if os.path.exists(path):
        return pd.read_csv(path)
    # create tiny synthetic sample if file missing
    now = datetime.now()
    rows = []
    texts = [
        "I love Python and data science!",
        "Working on my Streamlit dashboard today.",
        "Machine learning is fun.",
        "Debugging API issues.",
        "Deploying our app to Streamlit Cloud."
    ]
    for i in range(200):
        rows.append({
            "id": i+1,
            "date": (now - pd.Timedelta(days=np.random.randint(0,10), minutes=np.random.randint(0,1440))).isoformat(),
            "content": np.random.choice(texts),
            "retweetCount": int(np.random.poisson(2)),
            "likeCount": int(np.random.poisson(5)),
            "replyCount": int(np.random.poisson(1))
        })
    return pd.DataFrame(rows)

# ----------------------
# Preprocessing & features
# ----------------------
def clean_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize(text):
    toks = [t for t in word_tokenize(text.lower()) if t.isalpha() and t not in STOP]
    return toks

def extract_features(df, text_col="content"):
    df = df.copy()
    df['clean'] = df[text_col].apply(clean_text)
    df['tokens'] = df['clean'].apply(tokenize)
    df['word_count'] = df['tokens'].apply(len)
    df['vader'] = df['clean'].apply(lambda x: vader.polarity_scores(x)['compound'])
    df['textblob'] = df['clean'].apply(lambda x: TextBlob(x).sentiment.polarity)
    df['sentiment'] = df[['vader','textblob']].mean(axis=1)
    df['date'] = pd.to_datetime(df['date'])
    df['date_only'] = df['date'].dt.date
    return df

# ----------------------
# Aggregation + regression
# ----------------------
def aggregate_daily(df):
    daily = df.groupby('date_only').agg({
        'id': 'count',
        'sentiment': 'mean',
        'word_count': 'mean',
        'likeCount': 'sum',
        'retweetCount': 'sum'
    }).rename(columns={'id': 'tweet_count'})
    daily.index = pd.to_datetime(daily.index)
    daily = daily.sort_index()
    return daily

def create_lag_features(daily, lags=3):
    d = daily.copy()
    for lag in range(1, lags+1):
        d[f'tweet_count_lag_{lag}'] = d['tweet_count'].shift(lag)
    return d.dropna()

def train_model_and_predict(daily, lags=3):
    df_feat = create_lag_features(daily, lags=lags)
    X = df_feat.drop(columns=['tweet_count'])
    y = df_feat['tweet_count']
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = {
        "rmse": float(mean_squared_error(y_test, preds, squared=False)),
        "mae": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds))
    }
    # predict next day using last available row
    last_row = X.iloc[[-1]]
    next_pred = model.predict(last_row)[0]
    return model, metrics, next_pred

# ----------------------
# Wordcloud helper
# ----------------------
def make_wordcloud(tokens_series, max_words=100):
    text = " ".join([" ".join(t) for t in tokens_series])
    if not text.strip():
        return None
    wc = WordCloud(width=600, height=300, background_color="white", max_words=max_words).generate(text)
    buf = BytesIO()
    plt.figure(figsize=(8,4))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(buf, format='png')
    plt.close()
    buf.seek(0)
    return buf

# ----------------------
# UI: sidebar controls
# ----------------------
st.sidebar.header("Search / Data")
keyword = st.sidebar.text_input("Keyword or hashtag (e.g. python or #python)", value="python")
max_results = st.sidebar.slider("Max tweets to fetch (live)", 10, 500, 100, step=10)
use_live = st.sidebar.checkbox("Use live Twitter API (requires TWITTER_BEARER_TOKEN env var)", value=True)
fetch_button = st.sidebar.button("Fetch tweets now")

# ----------------------
# Main: fetch or load
# ----------------------
df_raw = None
if fetch_button:
    q = keyword.strip()
    if q == "":
        st.sidebar.error("Enter a keyword or hashtag.")
    else:
        st.sidebar.info("Attempting to fetch live tweets..." if use_live else "Using sample data (API disabled).")
        if use_live:
            try:
                df_raw = fetch_recent_tweets_tweepy(q + " -is:retweet lang:en", max_results=max_results)
                st.sidebar.success(f"Fetched {len(df_raw)} tweets (live).")
            except Exception as e:
                st.sidebar.error(f"Live fetch failed: {e}")
                st.sidebar.info("Falling back to sample data.")
                df_raw = load_sample_data()
        else:
            df_raw = load_sample_data()
else:
    # default: show sample so app loads quickly
    df_raw = load_sample_data()

# ----------------------
# Process & show
# ----------------------
df = extract_features(df_raw)

st.subheader("Raw / Processed Tweets (latest)")
st.dataframe(df.sort_values("date", ascending=False)[["date","clean","sentiment","likeCount","retweetCount"]].head(200), height=300)

# plots: daily tweet count and sentiment
daily = aggregate_daily(df)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Daily Tweet Count")
    if not daily.empty:
        fig = px.line(daily, x=daily.index, y="tweet_count", markers=True)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough data for daily tweet counts.")

with col2:
    st.subheader("Daily Average Sentiment")
    if not daily.empty:
        fig2 = px.line(daily, x=daily.index, y="sentiment", markers=True)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Not enough data for daily sentiment.")

# Wordcloud & top words
st.subheader("Wordcloud & Top Words")
wc_buf = make_wordcloud(df['tokens'])
if wc_buf:
    st.image(wc_buf)
else:
    st.info("No tokens to generate wordcloud.")

# Top words table
all_tokens = [t for sub in df['tokens'] for t in sub]
if all_tokens:
    top = pd.Series(all_tokens).value_counts().head(20).reset_index()
    top.columns = ["word","count"]
    st.table(top)
else:
    st.info("No token data available.")

# ----------------------
# Regression model / prediction
# ----------------------
st.subheader("Regression: Predict next-day tweet count")
if len(daily) < 6:
    st.info("Not enough days to train a forecast model (min ~6 days). Collect more tweets or use a larger time window.")
else:
    model, metrics, next_pred = train_model_and_predict(daily, lags=3)
    st.metric("Predicted next-day tweet count", f"{next_pred:.0f}")
    st.write("Model metrics on test split:", metrics)
    # show feature importances if RandomForest
    try:
        fi = model.feature_importances_
        features = create_lag_features(daily, lags=3).drop(columns=["tweet_count"]).columns
        fi_df = pd.DataFrame({"feature": features, "importance": fi}).sort_values("importance", ascending=False)
        st.subheader("Feature importances")
        st.bar_chart(fi_df.set_index("feature")["importance"])
    except Exception:
        pass

# ----------------------
# Save results to sqlite (optional)
# ----------------------
if st.button("Save processed tweets to SQLite (data/tweets_live.db)"):
    Path = os.path
    dbp = "data/tweets_live.db"
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(dbp)
    # select columns to store
    store_df = df[["id","date","clean","sentiment","likeCount","retweetCount","replyCount"]].copy()
    store_df.to_sql("tweets", conn, if_exists="append", index=False)
    conn.close()
    st.success(f"Saved {len(store_df)} rows into {dbp}")

st.caption("Tips: use streaming for continuous collection and a higher-tier developer plan for larger volumes. For reproducible experiments, save to SQLite and reuse.")
