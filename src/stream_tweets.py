# src/stream_tweets.py
import os, json, sqlite3
from pathlib import Path
from datetime import datetime
import tweepy

# Sentiment
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
analyzer = SentimentIntensityAnalyzer()

BEARER = os.getenv("TWITTER_BEARER_TOKEN")
if not BEARER:
    raise SystemExit("Set TWITTER_BEARER_TOKEN env var before running stream_tweets.py")

class MyStream(tweepy.StreamingClient):
    def __init__(self, bearer_token, db_path="data/live_stream.db"):
        super().__init__(bearer_token, wait_on_rate_limit=True)
        self.db_path = db_path
        Path("data").mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tweets (
                id TEXT PRIMARY KEY,
                created_at TEXT,
                text TEXT,
                author_id TEXT,
                vader REAL,
                textblob REAL,
                sentiment REAL,
                raw_json TEXT
            )
        """)
        conn.commit()
        conn.close()

    def on_connect(self):
        print("Connected to stream.")

    def on_tweet(self, tweet):
        text = tweet.text or ""
        vader_score = analyzer.polarity_scores(text)['compound']
        tb = TextBlob(text).sentiment.polarity
        sentiment = (vader_score + tb) / 2.0
        self.save_tweet(tweet, vader_score, tb, sentiment)

    def save_tweet(self, tweet, vader_score, tb_score, sentiment):
        try:
            conn = sqlite3.connect(self.db_path)
            conn.execute(
                "INSERT OR IGNORE INTO tweets (id, created_at, text, author_id, vader, textblob, sentiment, raw_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (str(tweet.id), getattr(tweet, "created_at", ""), tweet.text, getattr(tweet, "author_id",""),
                 vader_score, tb_score, sentiment, json.dumps(tweet.data))
            )
            conn.commit()
        except Exception as e:
            print("DB error:", e)
        finally:
            conn.close()

    def on_errors(self, errors):
        print("Stream error:", errors)

    def on_connection_error(self):
        print("Connection error — disconnecting.")
        self.disconnect()

if __name__ == "__main__":
    stream = MyStream(BEARER)
    # remove existing rules (optional)
    existing = stream.get_rules().data
    if existing:
        stream.delete_rules([r.id for r in existing])
    # add a rule; change keyword as needed
    rule = "python lang:en -is:retweet"
    stream.add_rules(tweepy.StreamRule(rule))
    print("Streaming for rule:", rule)
    stream.filter(tweet_fields=["created_at","lang","public_metrics"], expansions=["author_id"])
