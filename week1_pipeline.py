"""
Week 1 milestone: data pipeline + topic model for 2 sample brands.

Sources (public, no API key needed):
  1. Hacker News Algolia API  - comments + story titles mentioning the brand
  2. Google News RSS          - news headlines mentioning the brand

Setup (works in Google Colab too):
  pip install bertopic sentence-transformers requests pandas

Run:
  python week1_pipeline.py

Outputs:
  data/raw_<brand>.csv           cleaned collected documents
  outputs/topics_<brand>.csv     top 5 topics per brand
  outputs/docs_<brand>.csv       every document with its assigned topic
  outputs/barchart_<brand>.html  topic word-score chart
  outputs/topics_summary.md      readable summary for your milestone report
"""
import html
import pathlib
import re
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

# ---------------------------------------------------------------- config
BRANDS = ["Tesla", "Spotify"]   # change to your 2 sample brands
HN_PAGES = 5                    # 100 hits per page, per type (comment/story)
MIN_CHARS = 30                  # drop very short documents
MIN_CLUSTER_SIZE = 15           # lower (e.g. 8-10) if you get < 5 topics
HEADERS = {"User-Agent": "brand-topic-research/0.1"}

DATA_DIR = pathlib.Path("data")
OUT_DIR = pathlib.Path("outputs")
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------- collection
def fetch_hn(brand, pages=HN_PAGES):
    """Hacker News comments and stories that mention the brand."""
    rows = []
    for tag in ("comment", "story"):
        for page in range(pages):
            r = requests.get(
                "https://hn.algolia.com/api/v1/search",
                params={"query": brand, "tags": tag,
                        "hitsPerPage": 100, "page": page},
                headers=HEADERS, timeout=30,
            )
            r.raise_for_status()
            hits = r.json().get("hits", [])
            if not hits:
                break
            for h in hits:
                rows.append({
                    "brand": brand,
                    "source": f"hackernews_{tag}",
                    "id": h.get("objectID"),
                    "created": h.get("created_at"),
                    "text": h.get("comment_text") or h.get("title") or "",
                })
            time.sleep(0.5)  # be polite to the API
    return rows


def fetch_gnews(brand):
    """Google News RSS headlines that mention the brand."""
    r = requests.get(
        "https://news.google.com/rss/search",
        params={"q": brand, "hl": "en-US", "gl": "US", "ceid": "US:en"},
        headers=HEADERS, timeout=30,
    )
    r.raise_for_status()
    root = ET.fromstring(r.content)
    return [{
        "brand": brand,
        "source": "google_news",
        "id": it.findtext("guid"),
        "created": it.findtext("pubDate"),
        "text": it.findtext("title") or "",
    } for it in root.iter("item")]


# ------------------------------------------------------------ cleaning
def clean(text):
    text = re.sub(r"<[^>]+>", " ", text)       # strip HTML tags
    text = html.unescape(text)                  # &#x27; -> '
    text = re.sub(r"https?://\S+", " ", text)   # strip URLs
    return re.sub(r"\s+", " ", text).strip()


def collect(brand):
    df = pd.DataFrame(fetch_hn(brand) + fetch_gnews(brand))
    df["text"] = df["text"].map(clean)
    df = df[df["text"].str.len() >= MIN_CHARS]
    df = df.drop_duplicates("text").reset_index(drop=True)
    df.to_csv(DATA_DIR / f"raw_{brand.lower()}.csv", index=False)
    print(f"[{brand}] collected {len(df)} documents:\n"
          f"{df['source'].value_counts().to_string()}\n")
    return df


# --------------------------------------------------------- topic model
def run_bertopic(df, brand):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import (ENGLISH_STOP_WORDS,
                                                 CountVectorizer)
    from umap import UMAP

    docs = df["text"].tolist()
    # Remove the brand name itself so it doesn't dominate every topic
    stops = list(ENGLISH_STOP_WORDS | {brand.lower(), brand.lower() + "s"})

    model = BERTopic(
        embedding_model=SentenceTransformer("all-MiniLM-L6-v2"),
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                        metric="cosine", random_state=42),
        hdbscan_model=HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE,
                              min_samples=5, prediction_data=True),
        vectorizer_model=CountVectorizer(stop_words=stops,
                                         ngram_range=(1, 2), min_df=2),
        top_n_words=8,
        verbose=True,
    )
    topics, _ = model.fit_transform(docs)
    df = df.assign(topic=topics)

    info = model.get_topic_info()
    info = info[info["Topic"] != -1].sort_values("Count", ascending=False)
    if len(info) < 5:
        print(f"[{brand}] WARNING: only {len(info)} topics found. "
              f"Lower MIN_CLUSTER_SIZE or collect more data.")
    top5 = info.head(5)

    rows = []
    for _, row in top5.iterrows():
        tid = int(row["Topic"])
        words = ", ".join(w for w, _ in model.get_topic(tid)[:8])
        rep = model.get_representative_docs(tid)[:2]
        rows.append({
            "brand": brand, "topic_id": tid, "doc_count": int(row["Count"]),
            "share_pct": round(100 * row["Count"] / len(docs), 1),
            "top_words": words,
            "example_1": rep[0][:200] if len(rep) > 0 else "",
            "example_2": rep[1][:200] if len(rep) > 1 else "",
        })
    top5_df = pd.DataFrame(rows)

    top5_df.to_csv(OUT_DIR / f"topics_{brand.lower()}.csv", index=False)
    df.to_csv(OUT_DIR / f"docs_{brand.lower()}.csv", index=False)
    try:
        model.visualize_barchart(top_n_topics=5).write_html(
            str(OUT_DIR / f"barchart_{brand.lower()}.html"))
    except Exception as e:
        print(f"[{brand}] chart skipped: {e}")

    outliers = int((df["topic"] == -1).sum())
    print(f"[{brand}] {len(info)} topics, {outliers} outlier docs "
          f"({100 * outliers / len(docs):.0f}%)")
    return top5_df


# ---------------------------------------------------------------- main
def main():
    results = [run_bertopic(collect(b), b) for b in BRANDS]

    lines = ["# Week 1: Top 5 topics per brand\n"]
    for b, res in zip(BRANDS, results):
        lines.append(f"## {b}\n")
        for i, r in enumerate(res.itertuples(), 1):
            lines.append(f"{i}. **{r.top_words}** "
                         f"({r.doc_count} docs, {r.share_pct}%)")
            lines.append(f"   - e.g. \"{r.example_1}\"")
        lines.append("")
    (OUT_DIR / "topics_summary.md").write_text("\n".join(lines),
                                               encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
