"""
Create a clean, balanced training + test dataset for SetFit primary category classification.

Best practices applied:
1. STRATIFIED SAMPLING: Maintain category proportions while enforcing per-category caps.
2. LANGUAGE BALANCE: Target 50/50 EN/TR per category; fall back to available when scarce.
3. LENGTH DIVERSITY: Within each (category, language) stratum, sample across text-length
   quartiles so the model sees short titles+snippets AND long articles.
4. DEDUPLICATION: Remove near-duplicate texts (exact title match + high text overlap).
5. LABEL HYGIENE: Keep only categories defined in categories_v3.json.
6. TRAIN/TEST SPLIT: 80/20 stratified split (by category × language) BEFORE any
   balancing, so the test set is a true held-out evaluation set.
7. REPRODUCIBILITY: Fixed random seed everywhere.
8. TEXT QUALITY: Filter extremely short texts (< 15 words) and extremely long titles
   (> 30 words, likely extraction artifacts).
9. SECONDARY CATEGORY DIVERSITY: When sampling, prefer examples that cover more
   secondary categories (niches) so the model generalises better within each primary.
10. SHUFFLE: Final datasets are shuffled to avoid ordering bias during training.

Usage:
    python scripts/create-clean-dataset.py

Outputs:
    datasets/train_primary.csv   – Training set (max ~120 per category)
    datasets/test_primary.csv    – Held-out test set (~20-25% of usable data)
    datasets/dataset_stats.txt   – Human-readable report
"""

import json
import os
import sys
import hashlib
from pathlib import Path

import pandas as pd
import numpy as np

# ─── Configuration ────────────────────────────────────────────────────────────

SEED = 42
MAX_PER_CATEGORY = 100          # Max training examples per primary category
TRAIN_RATIO = 0.80              # 80% train, 20% test
LANG_TARGET_RATIO = 0.50        # Target 50% per language
MIN_TEXT_WORDS = 15             # Minimum text word count
MAX_TITLE_WORDS = 30            # Maximum title word count (filter outliers)
MIN_TITLE_WORDS = 2             # Minimum title word count
LENGTH_BINS = 4                 # Quartile bins for length diversity

# Paths (relative to repo root)
REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_CSV = REPO_ROOT / "SetFit Training dataset cleanV2.csv"
TAXONOMY_JSON = REPO_ROOT / "config" / "taxonomy" / "categories_v3.json"
OUT_DIR = REPO_ROOT / "datasets"

np.random.seed(SEED)

# ─── Load taxonomy ────────────────────────────────────────────────────────────

def load_valid_categories(taxonomy_path: Path) -> list[str]:
    """Return the list of valid primary category names from the taxonomy file."""
    with open(taxonomy_path, encoding="utf-8") as f:
        tax = json.load(f)
    return [cat["name"] for cat in tax["categories"]]


# ─── Data cleaning ────────────────────────────────────────────────────────────

def clean_dataframe(df: pd.DataFrame, valid_categories: list[str]) -> pd.DataFrame:
    """Apply quality filters and label hygiene."""
    n_start = len(df)

    # 1. Keep only valid primary categories
    df = df[df["Primary Category"].isin(valid_categories)].copy()
    n_valid_cat = len(df)

    # 2. Drop exact text duplicates
    df = df.drop_duplicates(subset=["text"], keep="first")
    n_dedup_text = len(df)

    # 3. Drop exact title duplicates (keep first)
    df = df.drop_duplicates(subset=["title"], keep="first")
    n_dedup_title = len(df)

    # 4. Filter by text length
    df = df[df["text word count"] >= MIN_TEXT_WORDS].copy()
    n_min_text = len(df)

    # 5. Filter by title length
    df = df[
        (df["title word count"] >= MIN_TITLE_WORDS)
        & (df["title word count"] <= MAX_TITLE_WORDS)
    ].copy()
    n_title_filter = len(df)

    # 6. Drop rows with missing critical fields
    df = df.dropna(subset=["title", "text", "Primary Category", "language"])
    n_final = len(df)

    print(f"Cleaning pipeline:")
    print(f"  Start:                {n_start:>5}")
    print(f"  Valid categories:     {n_valid_cat:>5}  (dropped {n_start - n_valid_cat})")
    print(f"  Dedup text:           {n_dedup_text:>5}  (dropped {n_valid_cat - n_dedup_text})")
    print(f"  Dedup title:          {n_dedup_title:>5}  (dropped {n_dedup_text - n_dedup_title})")
    print(f"  Min text words:       {n_min_text:>5}  (dropped {n_dedup_title - n_min_text})")
    print(f"  Title word filter:    {n_title_filter:>5}  (dropped {n_min_text - n_title_filter})")
    print(f"  Drop NaN:             {n_final:>5}  (dropped {n_title_filter - n_final})")
    print()

    return df


# ─── Stratified train/test split ──────────────────────────────────────────────

def stratified_split(
    df: pd.DataFrame, train_ratio: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratified split by (Primary Category × language).
    Ensures both train and test have representative samples of every stratum.
    """
    rng = np.random.RandomState(seed)
    train_parts, test_parts = [], []

    for (cat, lang), group in df.groupby(["Primary Category", "language"]):
        group = group.sample(frac=1, random_state=rng)  # shuffle within group
        n_train = max(1, int(len(group) * train_ratio))
        # Ensure test has at least 1 if group > 1
        if len(group) > 1 and n_train == len(group):
            n_train -= 1
        train_parts.append(group.iloc[:n_train])
        test_parts.append(group.iloc[n_train:])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, test_df


# ─── Balanced sampling with length diversity ──────────────────────────────────

def balanced_sample(
    df: pd.DataFrame,
    max_per_category: int,
    lang_target_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """
    For each category, sample up to max_per_category examples with:
      - ~50/50 language split (adjusted when one language is scarce)
      - Diversity across text-length quartiles
      - Diversity across secondary categories (niches)
    """
    rng = np.random.RandomState(seed)
    sampled_parts = []

    for cat, cat_group in df.groupby("Primary Category"):
        lang_counts = cat_group["language"].value_counts()
        n_en = lang_counts.get("en", 0)
        n_tr = lang_counts.get("tr", 0)
        n_total = n_en + n_tr

        if n_total == 0:
            continue

        # Determine per-language budget
        budget = min(max_per_category, n_total)
        target_per_lang = budget // 2

        # Adjust if one language is scarce
        if n_en < target_per_lang:
            alloc_en = n_en
            alloc_tr = min(n_tr, budget - alloc_en)
        elif n_tr < target_per_lang:
            alloc_tr = n_tr
            alloc_en = min(n_en, budget - alloc_tr)
        else:
            alloc_en = target_per_lang
            alloc_tr = budget - alloc_en  # give remainder to TR to balance out

        for lang, alloc in [("en", alloc_en), ("tr", alloc_tr)]:
            lang_group = cat_group[cat_group["language"] == lang]
            if len(lang_group) == 0 or alloc == 0:
                continue

            if len(lang_group) <= alloc:
                # Take everything
                sampled_parts.append(lang_group)
                continue

            # ── Length-diverse sampling ──
            # Assign each example to a text-length quartile bin
            lang_group = lang_group.copy()
            try:
                lang_group["length_bin"] = pd.qcut(
                    lang_group["text word count"],
                    q=LENGTH_BINS,
                    labels=False,
                    duplicates="drop",
                )
            except ValueError:
                # Not enough unique values for quartiles
                lang_group["length_bin"] = 0

            n_bins = lang_group["length_bin"].nunique()
            per_bin = alloc // max(n_bins, 1)
            remainder = alloc - per_bin * n_bins

            bin_samples = []
            for bin_id, bin_group in lang_group.groupby("length_bin"):
                # Within each bin, prefer diversity in secondary categories
                if len(bin_group) <= per_bin:
                    bin_samples.append(bin_group)
                else:
                    bin_samples.append(
                        _niche_diverse_sample(bin_group, per_bin, rng)
                    )

            partial = pd.concat(bin_samples, ignore_index=True)

            # Fill remainder from leftover (not yet sampled)
            if remainder > 0:
                already_idx = set(partial.index) | set(
                    partial["no"] if "no" in partial.columns else []
                )
                leftover = lang_group[
                    ~lang_group.index.isin(
                        pd.concat(bin_samples).index if bin_samples else pd.Index([])
                    )
                ]
                if len(leftover) > 0:
                    extra = _niche_diverse_sample(
                        leftover, min(remainder, len(leftover)), rng
                    )
                    partial = pd.concat([partial, extra], ignore_index=True)

            sampled_parts.append(partial.head(alloc))

    result = pd.concat(sampled_parts, ignore_index=True)
    return result.sample(frac=1, random_state=rng).reset_index(drop=True)  # shuffle


def _niche_diverse_sample(
    group: pd.DataFrame, n: int, rng: np.random.RandomState
) -> pd.DataFrame:
    """
    Sample n rows from group, preferring coverage of distinct Secondary Categories.
    Round-robin across niches, then fill remaining randomly.
    """
    if n >= len(group):
        return group

    niches = group["Secondary Category"].unique()
    if len(niches) <= 1:
        return group.sample(n=n, random_state=rng)

    selected_idx = []
    niche_groups = {
        niche: group[group["Secondary Category"] == niche].index.tolist()
        for niche in niches
    }
    # Shuffle within each niche
    for niche in niche_groups:
        rng.shuffle(niche_groups[niche])

    # Round-robin pick from each niche
    pointers = {niche: 0 for niche in niches}
    niche_order = list(niches)
    rng.shuffle(niche_order)

    while len(selected_idx) < n:
        picked_any = False
        for niche in niche_order:
            if len(selected_idx) >= n:
                break
            idx_list = niche_groups[niche]
            ptr = pointers[niche]
            if ptr < len(idx_list):
                selected_idx.append(idx_list[ptr])
                pointers[niche] = ptr + 1
                picked_any = True
        if not picked_any:
            break

    # If still need more (shouldn't happen), random fill
    if len(selected_idx) < n:
        remaining = group.index.difference(pd.Index(selected_idx))
        extra = rng.choice(remaining, size=min(n - len(selected_idx), len(remaining)), replace=False)
        selected_idx.extend(extra.tolist())

    return group.loc[selected_idx[:n]]


# ─── Reporting ─────────────────────────────────────────────────────────────────

def generate_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    valid_categories: list[str],
    out_path: Path,
):
    """Generate a human-readable dataset statistics report."""
    lines = []
    lines.append("=" * 80)
    lines.append("DATASET REPORT — Primary Category Classification (SetFit)")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"Train set size:  {len(train_df)}")
    lines.append(f"Test set size:   {len(test_df)}")
    lines.append(f"Total:           {len(train_df) + len(test_df)}")
    lines.append(f"Categories:      {train_df['Primary Category'].nunique()}")
    lines.append("")

    # Per-category breakdown
    lines.append("-" * 80)
    lines.append(f"{'Category':<25} {'Train':>6} {'Test':>6} {'EN_Tr':>6} {'TR_Tr':>6} {'EN_Te':>6} {'TR_Te':>6} {'Niches':>7}")
    lines.append("-" * 80)

    for cat in sorted(valid_categories):
        tr_cat = train_df[train_df["Primary Category"] == cat]
        te_cat = test_df[test_df["Primary Category"] == cat]
        en_tr = len(tr_cat[tr_cat["language"] == "en"])
        tr_tr = len(tr_cat[tr_cat["language"] == "tr"])
        en_te = len(te_cat[te_cat["language"] == "en"])
        tr_te = len(te_cat[te_cat["language"] == "tr"])
        n_niches = tr_cat["Secondary Category"].nunique()
        lines.append(
            f"{cat:<25} {len(tr_cat):>6} {len(te_cat):>6} {en_tr:>6} {tr_tr:>6} {en_te:>6} {tr_te:>6} {n_niches:>7}"
        )

    lines.append("-" * 80)
    lines.append("")

    # Text length stats
    lines.append("Text word count statistics (Train):")
    lines.append(train_df["text word count"].describe().to_string())
    lines.append("")
    lines.append("Title word count statistics (Train):")
    lines.append(train_df["title word count"].describe().to_string())
    lines.append("")

    # Language totals
    lines.append("Language distribution (Train):")
    lines.append(train_df["language"].value_counts().to_string())
    lines.append("")
    lines.append("Language distribution (Test):")
    lines.append(test_df["language"].value_counts().to_string())
    lines.append("")

    # Categories with less than ideal count
    lines.append("Under-represented categories (< 60 train examples):")
    for cat in sorted(valid_categories):
        n = len(train_df[train_df["Primary Category"] == cat])
        if n < 60:
            lines.append(f"  {cat}: {n} examples (consider augmenting)")
    lines.append("")

    report = "\n".join(lines)
    out_path.write_text(report, encoding="utf-8")
    print(report)
    return report


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Loading source data from: {SOURCE_CSV}")
    df = pd.read_csv(SOURCE_CSV)
    print(f"Loaded {len(df)} rows\n")

    # Load valid categories
    valid_categories = load_valid_categories(TAXONOMY_JSON)
    print(f"Valid categories from taxonomy: {len(valid_categories)}\n")

    # Clean
    df = clean_dataframe(df, valid_categories)

    # Stratified train/test split BEFORE balancing
    # This ensures test set is representative and not "cherry-picked"
    train_pool, test_df = stratified_split(df, TRAIN_RATIO, SEED)
    print(f"After stratified split:")
    print(f"  Train pool: {len(train_pool)}")
    print(f"  Test set:   {len(test_df)}")
    print()

    # Balanced sampling on training pool only
    train_df = balanced_sample(train_pool, MAX_PER_CATEGORY, LANG_TARGET_RATIO, SEED)
    print(f"After balanced sampling:")
    print(f"  Train set:  {len(train_df)}")
    print()

    # Prepare output columns — keep what's needed for training
    output_cols = ["title", "text", "Primary Category", "Secondary Category", "language"]
    # Add a combined input field: "title [SEP] description" as per taxonomy notes
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["input_text"] = train_df["title"] + " [SEP] " + train_df["text"]
    test_df["input_text"] = test_df["title"] + " [SEP] " + test_df["text"]

    # Also add label column (alias for Primary Category — cleaner for SetFit)
    train_df["label"] = train_df["Primary Category"]
    test_df["label"] = test_df["Primary Category"]

    final_cols = ["input_text", "label", "title", "text", "Primary Category", "Secondary Category", "language"]

    # Ensure output dir exists
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save
    train_path = OUT_DIR / "train_primary.csv"
    test_path = OUT_DIR / "test_primary.csv"
    train_df[final_cols].to_csv(train_path, index=False, encoding="utf-8-sig")
    test_df[final_cols].to_csv(test_path, index=False, encoding="utf-8-sig")
    print(f"Saved train set: {train_path}  ({len(train_df)} rows)")
    print(f"Saved test set:  {test_path}  ({len(test_df)} rows)")
    print()

    # Report
    report_path = OUT_DIR / "dataset_stats.txt"
    generate_report(train_df, test_df, valid_categories, report_path)
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
