#!/usr/bin/env python3
"""export-training-data.py — Export analyzed articles to CSV for SetFit training.

Exports every analyzed article with its AI-assigned categories, moods, and
sentiment so you can hand-craft a labeled training set.

Usage (inside the rss-api container):
    docker compose exec rss-api python /app/scripts/export-training-data.py

With a custom DB / output path:
    python export-training-data.py --db /path/to/oasis.db --out training.csv

Options:
    --db       Path to SQLite database  (default: /app/data/oasis.db)
    --out      Output CSV file          (default: training_data.csv)
    --all      Include un-analyzed articles as well (no AI labels)
    --lang     Filter by language code, e.g. --lang en
    --min-len  Minimum combined title+summary character length (default: 30)
"""

import argparse
import csv
import json
import logging
import sqlite3
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("export-training")


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def parse_scored_list(raw: str | None) -> tuple[str, float | None]:
    """Return (top_name, top_score) from a JSON list of {name, score} dicts."""
    if not raw:
        return "", None
    try:
        items = json.loads(raw)
        if items:
            top = items[0]
            return top.get("name", ""), top.get("score")
    except (json.JSONDecodeError, IndexError, KeyError):
        pass
    return "", None


def scored_list_to_str(raw: str | None) -> str:
    """Return a pipe-separated 'name:score' string from a JSON scored list."""
    if not raw:
        return ""
    try:
        items = json.loads(raw)
        if not isinstance(items, list):
            return ""
        return "|".join(
            f"{item.get('name', '')}:{item.get('score', '')}" for item in items
        )
    except (json.JSONDecodeError, TypeError):
        return ""


def categories_to_str(raw: str | None) -> tuple[str, str, str]:
    """Parse the categories blob {primaries:[...], secondaries:[...]}.
    Returns (all_primaries_str, all_secondaries_str, combined_str).
    """
    if not raw:
        return "", "", ""
    try:
        obj = json.loads(raw)
        primaries   = obj.get("primaries", [])   if isinstance(obj, dict) else []
        secondaries = obj.get("secondaries", []) if isinstance(obj, dict) else []
        pri_str = "|".join(f"{i.get('name','')}:{i.get('score','')}" for i in primaries)
        sec_str = "|".join(f"{i.get('name','')}:{i.get('score','')}" for i in secondaries)
        combined = (pri_str + "|" + sec_str).strip("|")
        return pri_str, sec_str, combined
    except (json.JSONDecodeError, TypeError, AttributeError):
        return "", "", ""


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Export articles to CSV for SetFit training.")
    parser.add_argument("--db",       default="/app/data/oasis.db", help="Path to oasis.db")
    parser.add_argument("--out",      default="training_data.csv",  help="Output CSV file path")
    parser.add_argument("--all",      action="store_true",          help="Include un-analyzed articles")
    parser.add_argument("--lang",     default=None,                 help="Filter by language (e.g. en, tr)")
    parser.add_argument("--min-len",  type=int, default=30,         help="Min combined title+summary length")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        log.error("Database not found: %s", db_path)
        raise SystemExit(1)

    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row

    # Build query ------------------------------------------------------------ #
    conditions = []
    params: list = []

    if not args.all:
        conditions.append("a.analyzed = 1")

    if args.lang:
        conditions.append("a.language = ?")
        params.append(args.lang)

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    query = f"""
        SELECT
            a.id,
            a.feed_id,
            f.name        AS feed_name,
            f.url         AS feed_url,
            a.url,
            a.title,
            a.summary,
            a.author,
            a.published_at,
            a.language,
            a.sentiment_label,
            a.sentiment_score,
            a.sentiment_confidence,
            a.primary_category,
            a.secondary_category,
            a.categories,
            a.primary_mood,
            a.moods,
            a.analyzed,
            a.created_at
        FROM articles a
        JOIN feeds f ON f.id = a.feed_id
        {where}
        ORDER BY a.published_at DESC
    """

    rows = con.execute(query, params).fetchall()
    con.close()
    log.info("Fetched %d articles from database.", len(rows))

    # Filter by minimum text length ----------------------------------------- #
    fieldnames = [
        # ----- identifiers -----
        "id",
        "feed_id",
        "feed_name",
        "feed_url",
        "url",
        "author",
        "published_at",
        "language",
        "created_at",
        "analyzed",
        # ----- text (key inputs for SetFit) -----
        "title",
        "summary",
        "text",                   # title + " " + summary combined — use this as SetFit input
        # ----- AI labels (what you'll verify / correct) -----
        "primary_category",       # top-1 category label  ← main SetFit target
        "secondary_category",     # top-2 category label
        "top_primaries",          # pipe-separated name:score for all primary candidates
        "top_secondaries",        # pipe-separated name:score for all secondary candidates
        "primary_mood",
        "all_moods",              # pipe-separated name:score pairs
        "sentiment_label",
        "sentiment_score",
        "sentiment_confidence",
        # ----- corrected label column (fill this in by hand) -----
        "corrected_category",     # leave blank; fill in during labeling
    ]

    out_path = Path(args.out)
    written = 0
    skipped = 0

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            title   = (row["title"]   or "").strip()
            summary = (row["summary"] or "").strip()
            combined = f"{title} {summary}".strip()

            if len(combined) < args.min_len:
                skipped += 1
                continue

            pri_str, sec_str, _ = categories_to_str(row["categories"])

            writer.writerow({
                "id":                  row["id"],
                "feed_id":             row["feed_id"],
                "feed_name":           row["feed_name"],
                "feed_url":            row["feed_url"],
                "url":                 row["url"],
                "author":              row["author"] or "",
                "published_at":        row["published_at"] or "",
                "language":            row["language"],
                "created_at":          row["created_at"],
                "analyzed":            row["analyzed"],
                "title":               title,
                "summary":             summary,
                "text":                combined,
                "primary_category":    row["primary_category"] or "",
                "secondary_category":  row["secondary_category"] or "",
                "top_primaries":       pri_str,
                "top_secondaries":     sec_str,
                "primary_mood":        row["primary_mood"] or "",
                "all_moods":           scored_list_to_str(row["moods"]),
                "sentiment_label":     row["sentiment_label"] or "",
                "sentiment_score":     row["sentiment_score"] or "",
                "sentiment_confidence": row["sentiment_confidence"] or "",
                "corrected_category":  "",   # fill in by hand
            })
            written += 1

    log.info("Written : %d rows  →  %s", written, out_path.resolve())
    if skipped:
        log.info("Skipped : %d rows (text too short)", skipped)


if __name__ == "__main__":
    main()
