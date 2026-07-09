# app.py

import os
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from io import BytesIO
import matplotlib.pyplot as plt
import plotly.express as px
from wordcloud import WordCloud
import re
import random
import traceback

# NLP & Sentiment
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

# Machine Learning
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# -------------------------------------------------------------------
# Safe NLTK setup (download quietly, but don't crash if filesystem is readonly)
# -------------------------------------------------------------------
def _ensure_nltk_data():
    try:
        nltk.data.find("tokenizers/punkt")
    except Exception:
        try:
            nltk.download("punkt", quiet=True)
        except Exception:
            pass
    try:
        nltk.data.find("corpora/stopwords")
    except Exception:
        try:
            nltk.download("stopwords", quiet=True)
        except Exception:
            pass

_ensure_nltk_data()

try:
    STOP = set(stopwords.words("english"))
except Exception:
    # fallback minimal stop set
    STOP = set(["the", "and", "is", "in", "to", "of", "a", "for", "on", "with"])

vader = SentimentIntensityAnalyzer()

st.set_page_config(page_title="Twitter/X Live Dashboard ", layout="wide")

# -------------------------------------------------------------------
# Tweepy Live fetch (robust)
# -------------------------------------------------------------------
def _get_secret_token():

    token = os.getenv("TWITTER_BEARER_TOKEN")
    if token:
        return token
    # st.secrets behaves like a dict-like object in deployed Streamlit; handle missing gracefully
    try:
        if hasattr(st, "secrets") and st.secrets and "TWITTER_BEARER_TOKEN" in st.secrets:
            return st.secrets["TWITTER_BEARER_TOKEN"]
    except Exception:
        pass
    return None

def fetch_tweets_tweepy_live(query, max_results=100):

    try:
        import tweepy
    except Exception as e:
        raise RuntimeError("tweepy is not installed. Install with `pip install tweepy>=4.0`.") from e

    token = _get_secret_token()
    if not token:
        raise RuntimeError("Bearer token not found. Set TWITTER_BEARER_TOKEN environment variable or add to .streamlit/secrets.toml")

    st.info("Twitter bearer token detected by app. Attempting API fetch...")

    # Set wait_on_rate_limit=False so the app doesn't sleep for many minutes inside the process.
    client = tweepy.Client(bearer_token=token, wait_on_rate_limit=False)

    tweets = []
    per_page = 100 if max_results >= 100 else max(10, max_results)

    try:
        paginator = tweepy.Paginator(
            client.search_recent_tweets,
            query=query,
            tweet_fields=["created_at", "public_metrics", "lang", "text"],
            max_results=per_page
        )
        for page in paginator:
            if page is None or page.data is None:
                continue
            for t in page.data:
                pm = getattr(t, "public_metrics", {}) or {}
                tweets.append({
                    "id": str(t.id),
                    "date": t.created_at.isoformat() if getattr(t, "created_at", None) else None,
                    "content": t.text,
                    "likeCount": pm.get("like_count", 0),
                    "retweetCount": pm.get("retweet_count", 0),
                    "replyCount": pm.get("reply_count", 0),
                    "lang": getattr(t, "lang", None)
                })
                if len(tweets) >= max_results:
                    break
            if len(tweets) >= max_results:
                break

    except Exception as te:
        # Try to detect rate-limit vs auth vs other errors
        err_text = str(te)
        if "429" in err_text or "Too Many Requests" in err_text or "rate limit" in err_text.lower():
            raise RuntimeError("Twitter API rate limit exceeded. Try again later or reduce max_results.") from te
        if "401" in err_text or "403" in err_text or "Unauthorized" in err_text:
            raise RuntimeError("Twitter API authorization failed (401/403). Check your bearer token and app permissions.") from te
        # generic
        raise RuntimeError(f"Twitter API error: {err_text}") from te

    df = pd.DataFrame(tweets)
    return df

# -------------------------------------------------------------------
# Synthetic sample generator
# -------------------------------------------------------------------
def _random_time_between_days(days_back_min=0, days_back_max=30):
    now = datetime.now()
    days = random.randint(days_back_min, days_back_max)
    hours = random.randint(0, 23)
    minutes = random.randint(0, 59)
    seconds = random.randint(0, 59)
    return (now - pd.Timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)).isoformat()

def _sample_tweet_text(topic):
    positive = [
        f"Love working with {topic}! 🚀 #DataScience #{topic}",
        f"{topic} keeps getting better — great tools and community 👏",
        f"Just finished a project using {topic}, amazing results 😍"
    ]
    neutral = [
        f"Exploring {topic} use-cases today. #research",
        f"Reading about {topic} — lots to learn.",
        f"{topic} benchmark results posted by a colleague."
    ]
    negative = [
        f"Frustrated with {topic} bugs today 😓",
        f"{topic} docs are confusing, need better examples.",
        f"Spent hours debugging {topic} — not happy."
    ]
    choice = random.choices(
        population=[positive, neutral, negative],
        weights=[0.35, 0.45, 0.20],
        k=1
    )[0]
    text = random.choice(choice)

    if random.random() < 0.25:
        text += " via @" + random.choice(["openai", "pydata", "kaggle", "nytimes", "github"])
    if random.random() < 0.20:
        text += " https://t.co/" + "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=8))
    if random.random() < 0.3:
        text += " #" + random.choice(["AI", "ML", "100DaysOfCode", "BigData", "NLP"])
    return text

def load_sample_data(n=800, seed=42, save_to_csv=False, path="data/sample_tweets.csv"):
    random.seed(seed)
    np.random.seed(seed)

    topics = ["python", "openai", "datascience", "machinelearning", "nlp", "streamlit", "x", "ai"]
    users = [
        {"username": "data_guru", "followers": 12000},
        {"username": "ml_student", "followers": 520},
        {"username": "ai_research", "followers": 34000},
        {"username": "ds_engineer", "followers": 2400},
        {"username": "dev_ops", "followers": 780},
        {"username": "news_bot", "followers": 15000},
        {"username": "startup_ceo", "followers": 8200},
        {"username": "junior_dev", "followers": 120}
    ]

    rows = []
    for i in range(n):
        topic = random.choice(topics)
        text = _sample_tweet_text(topic)
        user = random.choice(users)
        date_iso = _random_time_between_days(days_back_min=0, days_back_max=30)

        base = max(1, int(user["followers"] ** 0.5 / 5))
        likeCount = int(np.random.poisson(lam=base))
        retweetCount = int(np.random.binomial(n=max(1, likeCount), p=0.15)) if likeCount > 0 else int(np.random.poisson(lam=1))
        replyCount = int(np.random.poisson(lam=max(1, base * 0.1)))

        if random.random() < 0.08:
            text = "RT " + text
        if random.random() < 0.05:
            text = "Replying to @" + random.choice([u["username"] for u in users]) + ": " + text

        rows.append({
            "id": f"synthetic_{i+1}",
            "date": date_iso,
            "content": text,
            "user": user["username"],
            "followers": user["followers"],
            "likeCount": likeCount,
            "retweetCount": retweetCount,
            "replyCount": replyCount,
            "lang": "en"
        })

    df = pd.DataFrame(rows).sort_values("date", ascending=False).reset_index(drop=True)

    if save_to_csv:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        print(f"Saved synthetic sample to {path}")

    return df


def _pick_column(df, aliases):
    normalized = {str(c).strip().lower(): c for c in df.columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


def normalize_xquik_csv(df):
    """Map a Xquik CSV export into the dashboard tweet schema."""
    if df.empty:
        raise ValueError("CSV has no rows.")

    content_col = _pick_column(df, ["content", "text", "tweet_text", "full_text"])
    date_col = _pick_column(df, ["date", "created_at", "createdat", "timestamp", "time"])
    if content_col is None:
        raise ValueError("CSV needs a content, text, tweet_text, or full_text column.")
    if date_col is None:
        raise ValueError("CSV needs a date, created_at, timestamp, or time column.")

    id_col = _pick_column(df, ["id", "tweet_id", "tweetid"])
    user_col = _pick_column(df, ["user", "username", "author", "screen_name"])
    followers_col = _pick_column(df, ["followers", "followers_count", "follower_count"])
    like_col = _pick_column(df, ["likecount", "like_count", "likes", "favorite_count"])
    retweet_col = _pick_column(df, ["retweetcount", "retweet_count", "retweets"])
    reply_col = _pick_column(df, ["replycount", "reply_count", "replies"])
    lang_col = _pick_column(df, ["lang", "language"])

    out = pd.DataFrame({
        "id": df[id_col].astype(str) if id_col else [f"xquik_{i + 1}" for i in range(len(df))],
        "date": pd.to_datetime(df[date_col], errors="coerce"),
        "content": df[content_col].fillna("").astype(str),
        "user": df[user_col].fillna("xquik_export").astype(str) if user_col else "xquik_export",
        "followers": pd.to_numeric(df[followers_col], errors="coerce").fillna(0).astype(int) if followers_col else 0,
        "likeCount": pd.to_numeric(df[like_col], errors="coerce").fillna(0).astype(int) if like_col else 0,
        "retweetCount": pd.to_numeric(df[retweet_col], errors="coerce").fillna(0).astype(int) if retweet_col else 0,
        "replyCount": pd.to_numeric(df[reply_col], errors="coerce").fillna(0).astype(int) if reply_col else 0,
        "lang": df[lang_col].fillna("en").astype(str) if lang_col else "en",
    })
    out = out[out["content"].str.strip().astype(bool)]
    out = out.dropna(subset=["date"]).reset_index(drop=True)
    if out.empty:
        raise ValueError("CSV has no rows with text and parseable dates.")
    out["date"] = out["date"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return out

# -------------------------------------------------------------------
# Text Cleaning & Feature Extraction
# -------------------------------------------------------------------
def clean_text(text):
    text = re.sub(r"http\S+", "", str(text))
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_features(df):
    df = df.copy()
    df["clean"] = df["content"].apply(clean_text)
    def _tokens(text):
        try:
            toks = [t for t in word_tokenize(str(text).lower()) if t.isalpha() and t not in STOP]
        except Exception:
            toks = re.findall(r"\b[a-zA-Z]+\b", str(text).lower())
            toks = [t for t in toks if t not in STOP]
        return toks
    df["tokens"] = df["clean"].apply(_tokens)
    df["word_count"] = df["tokens"].apply(len)
    # safe sentiment scoring
    try:
        df["vader"] = df["clean"].apply(lambda x: vader.polarity_scores(x)["compound"])
    except Exception:
        df["vader"] = 0.0
    try:
        df["textblob"] = df["clean"].apply(lambda x: TextBlob(x).sentiment.polarity)
    except Exception:
        df["textblob"] = 0.0
    df["sentiment"] = df[["vader", "textblob"]].mean(axis=1)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["date_only"] = df["date"].dt.date
    return df

def aggregate_daily(df):
    daily = df.groupby("date_only").agg({
        "id": "count",
        "sentiment": "mean",
        "likeCount": "sum",
        "retweetCount": "sum"
    }).rename(columns={"id": "tweet_count"}).sort_index()
    return daily

# -------------------------------------------------------------------
# Regression Model
# -------------------------------------------------------------------
def create_lag_features(daily, lags=3):
    d = daily.copy()
    for lag in range(1, lags + 1):
        d[f"tweet_count_lag_{lag}"] = d["tweet_count"].shift(lag)
    return d.dropna()

def train_and_predict(daily, lags=3):
    df_feat = create_lag_features(daily, lags)
    if df_feat.empty or len(df_feat) < 5:
        return None, None, None
    X = df_feat.drop(columns=["tweet_count"])
    y = df_feat["tweet_count"]
    split = int(0.8 * len(X))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))
    metrics = {"rmse": rmse, "mae": mae, "r2": r2}
    try:
        next_pred = float(model.predict(X.iloc[[-1]])[0])
    except Exception:
        next_pred = float(y.iloc[-1])
    return model, metrics, next_pred

# -------------------------------------------------------------------
# Wordcloud
# -------------------------------------------------------------------
def make_wordcloud(tokens_series, max_words=100):
    text = " ".join([" ".join(t) for t in tokens_series if isinstance(t, list)])
    if not text.strip():
        return None
    wc = WordCloud(width=800, height=300, background_color="white", max_words=max_words).generate(text)
    buf = BytesIO()
    plt.figure(figsize=(10,3))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return buf

# -------------------------------------------------------------------
# Streamlit UI
# -------------------------------------------------------------------
st.title("📊 Twitter/X Live Dashboard ")


page = st.sidebar.radio("Navigate to:", ["Data", "Graphs", "Regression"])

# ---------------- DATA PAGE ----------------
if page == "Data":
    st.header("Fetch Tweets")
    keyword = st.text_input("Enter a single keyword (e.g., python)", value="python")
    max_results = st.slider("Max tweets to fetch (live)", min_value=10, max_value=500, value=100, step=10)

    col1, col2, col3 = st.columns([1,1,1])
    with col1:
        if st.button("🔍 Fetch Live Tweets"):
            if not keyword or keyword.strip() == "":
                st.warning("Please enter a keyword first.")
            else:
                q = f"{keyword.strip()} -is:retweet lang:en"
                try:
                    with st.spinner("Fetching live tweets..."):
                        df_raw = fetch_tweets_tweepy_live(q, max_results=max_results)
                    if df_raw.empty:
                        st.error("No tweets returned. Possible reasons: no recent tweets for that query, token lacks Recent Search permission, or rate limiting.")
                        st.info("As a fallback you can load the synthetic sample dataset (right).")
                    else:
                        st.success(f"Fetched {len(df_raw)} tweets (live).")
                        df_processed = extract_features(df_raw)
                        st.session_state["df_raw"] = df_raw
                        st.session_state["df"] = df_processed
                        st.session_state["daily"] = aggregate_daily(df_processed)
                        st.subheader("Raw tweets (latest)")
                        st.dataframe(df_raw.head(200))
                        st.subheader("Processed tweets (latest)")
                        st.dataframe(df_processed[["date","clean","sentiment","likeCount","retweetCount"]].sort_values("date", ascending=False).head(200))
                except Exception as e:
                    st.error(f"Live fetch failed: {e}")
                    st.exception(e)
                    st.info("Loading synthetic sample automatically as fallback...")
                    df_raw = load_sample_data(n=800, seed=42)
                    df_processed = extract_features(df_raw)
                    st.session_state["df_raw"] = df_raw
                    st.session_state["df"] = df_processed
                    st.session_state["daily"] = aggregate_daily(df_processed)
                    st.success("Loaded synthetic sample data (fallback).")
                    st.dataframe(df_processed[["date","clean","sentiment","likeCount","retweetCount"]].head(200))

    with col2:
        if st.button("📁 Load synthetic Sample Data"):
            df_raw = load_sample_data(n=800, seed=42)
            df_processed = extract_features(df_raw)
            st.session_state["df_raw"] = df_raw
            st.session_state["df"] = df_processed
            st.session_state["daily"] = aggregate_daily(df_processed)
            st.success("Loaded synthetic sample data.")
            st.subheader("Sample tweets (latest)")
            st.dataframe(df_processed[["date","clean","sentiment","likeCount","retweetCount"]].head(200))

    with col3:
        uploaded = st.file_uploader("Upload Xquik CSV export", type=["csv"])
        if uploaded is not None:
            try:
                df_raw = normalize_xquik_csv(pd.read_csv(uploaded))
                df_processed = extract_features(df_raw)
                st.session_state["df_raw"] = df_raw
                st.session_state["df"] = df_processed
                st.session_state["daily"] = aggregate_daily(df_processed)
                st.success(f"Loaded {len(df_raw)} Xquik CSV rows.")
                st.subheader("Xquik CSV sample")
                st.dataframe(df_processed[["date","clean","sentiment","likeCount","retweetCount"]].head(200))
            except Exception as e:
                st.error(f"Failed to load Xquik CSV: {e}")

        # optional: try to load a CSV if present (common locations)
        csv_paths = ["data/sample_tweets.csv", "/mnt/data/sample data.csv"]
        available = [p for p in csv_paths if os.path.exists(p)]
        if available:
            chosen = available[0]
            if st.button(f"📥 Load CSV sample ({os.path.basename(chosen)})"):
                try:
                    df_raw = pd.read_csv(chosen)
                    df_processed = extract_features(df_raw)
                    st.session_state["df_raw"] = df_raw
                    st.session_state["df"] = df_processed
                    st.session_state["daily"] = aggregate_daily(df_processed)
                    st.success(f"Loaded CSV sample: {chosen}")
                    st.subheader("CSV sample (latest)")
                    st.dataframe(df_processed[["date","clean","sentiment","likeCount","retweetCount"]].head(200))
                except Exception as e:
                    st.error(f"Failed to load CSV sample: {e}")
        else:
            st.caption("Place sample CSV as data/sample_tweets.csv to enable CSV load here.")
        # debug block (fixed — no invalid print params)
        if st.checkbox("Show debug info (env)"):
            token_present = bool(_get_secret_token())
            st.write({"TWITTER_BEARER_TOKEN_present": token_present})
            try:
                import tweepy
                st.write({"tweepy_installed": True, "tweepy_version": getattr(tweepy, "__version__", "unknown")})
            except Exception as e:
                st.write({"tweepy_installed": False, "error": str(e)})

# ---------------- GRAPHS PAGE ----------------
elif page == "Graphs":
    st.header("📊 Visualizations")
    if "df" not in st.session_state or st.session_state["df"] is None:
        st.warning("No data available. Go to the Data page and fetch or load tweets first.")
    else:
        df = st.session_state["df"]
        daily = st.session_state.get("daily", None)

        st.subheader("📈 Daily Tweet Count")
        if daily is not None and not daily.empty:
            st.plotly_chart(px.line(daily, y="tweet_count", title="Tweet Count Over Time"), use_container_width=True)
        else:
            st.info("Not enough daily data to plot tweet counts.")

        st.subheader("😊 Average Sentiment Trend")
        if daily is not None and not daily.empty:
            st.plotly_chart(px.line(daily, y="sentiment", title="Average Sentiment Over Time"), use_container_width=True)
        else:
            st.info("Not enough daily data to plot sentiment.")

        st.subheader("☁️ Word Cloud")
        wc_buf = make_wordcloud(df["tokens"])
        if wc_buf:
            st.image(wc_buf)
        else:
            st.info("No tokens available for wordcloud.")

        st.subheader("🔠 Top 20 Most Frequent Words")
        all_tokens = [word for tokens in df["tokens"] for word in tokens if isinstance(tokens, list)]
        if len(all_tokens) == 0:
            st.info("No tokens available to display.")
        else:
            freq = pd.Series(all_tokens).value_counts().reset_index()
            freq.columns = ["Word", "Frequency"]
            top20 = freq.head(20)
            st.plotly_chart(px.bar(top20, x="Word", y="Frequency", title="Top 20 Frequent Words", text="Frequency"), use_container_width=True)
            st.dataframe(top20)

# ---------------- REGRESSION PAGE ----------------
elif page == "Regression":
    st.header("📉 Regression & Forecasting")
    if "daily" not in st.session_state or st.session_state["daily"] is None:
        st.warning("No aggregated daily data. Fetch or load tweets first.")
    else:
        daily = st.session_state["daily"]
        if st.button("Train Model & Predict"):
            model, metrics, pred = train_and_predict(daily)
            if model is None:
                st.error("Not enough data to train (need several days). Try synthetic data or gather more live data.")
            else:
                st.success("Model trained successfully.")
                st.metric("Predicted next-day tweet count", f"{pred:.0f}")
                st.write("Model metrics:", metrics)
                try:
                    fi = model.feature_importances_
                    features = create_lag_features(daily).drop(columns=["tweet_count"]).columns
                    fi_df = pd.DataFrame({"feature": features, "importance": fi}).sort_values("importance", ascending=False)
                    st.subheader("Feature Importances")
                    st.bar_chart(fi_df.set_index("feature")["importance"])
                except Exception:
                    st.info("Couldn't compute feature importances (model issue).")

