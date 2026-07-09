# twitter-data-dashboard
Streamlit Dashboard for Effective Twitter Data Extraction

## Data Sources

- Live Twitter/X search with `TWITTER_BEARER_TOKEN`
- Synthetic sample data for demos and offline testing
- Local CSV samples at `data/sample_tweets.csv`
- Xquik CSV exports with `content` or `text`, `created_at` or `date`, and
  optional engagement columns such as `like_count`, `retweet_count`, and
  `reply_count`

## Run

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

Use the Data page to upload a Xquik CSV export. The dashboard normalizes common
Xquik column names into the existing `content`, `date`, `likeCount`,
`retweetCount`, and `replyCount` fields before running sentiment, charts, and
regression.
