#!/usr/bin/env python3

import argparse
import csv
import os
from typing import Dict, List, Set

import arxiv
from arxiv import UnexpectedEmptyPageError
from tqdm import tqdm


DEFAULT_CATEGORIES: List[str] = [
    # Computer Science
    "cs.CV", "cs.LG", "cs.AI", "cs.CL",
    # Statistics
    "stat.ML",
    # Mathematics
    "math.PR", "math.OC", "math.NT",
    # Physics
    "quant-ph", "physics.optics", "astro-ph.CO", "astro-ph.IM", "physics.comp-ph",
    # Quantitative Biology
    "q-bio.BM", "q-bio.GN", "q-bio.NC", "q-bio.QM", "q-bio.PE",
]


def load_existing(output_path: str) -> tuple[Set[str], Dict[str, int]]:
    seen_titles: Set[str] = set()
    counts: Dict[str, int] = {}
    if not os.path.exists(output_path):
        return seen_titles, counts
    with open(output_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        # Expect headers: terms, titles, abstracts, primary_category
        for row in reader:
            title = (row.get("titles") or "").strip()
            pc = (row.get("primary_category") or "").strip()
            if title:
                seen_titles.add(title)
            if pc:
                counts[pc] = counts.get(pc, 0) + 1
    return seen_titles, counts


def ensure_header(output_path: str) -> None:
    if os.path.exists(output_path):
        return
    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["terms", "titles", "abstracts", "primary_category"])


def write_batch(output_path: str, batch_rows: List[List[str]]) -> None:
    if not batch_rows:
        return
    with open(output_path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerows(batch_rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resumable arXiv extractor by primary categories, with checkpointing.")
    p.add_argument("--output", default="arxiv_diverse_balanced.csv", help="Output CSV path")
    p.add_argument("--per-category-limit", type=int, default=50, help="Target samples per primary category")
    p.add_argument("--categories", help="Comma-separated list of primary categories (default: diverse preset)")
    p.add_argument("--page-size", type=int, default=200, help="arXiv client page size")
    p.add_argument("--num-retries", type=int, default=30, help="arXiv client retries for empty pages, etc.")
    p.add_argument("--max-results", type=int, default=5000, help="Max results per category query")
    p.add_argument("--checkpoint-interval", type=int, default=100, help="Write to CSV every N collected items")
    p.add_argument("--since", help="Optional submitted date lower bound (YYYYMMDD0000) e.g., 202101010000", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    categories: List[str]
    if args.categories:
        categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    else:
        categories = list(DEFAULT_CATEGORIES)

    client = arxiv.Client(num_retries=args.num_retries, page_size=args.page_size)

    ensure_header(args.output)
    seen_titles, counts = load_existing(args.output)

    # Initialize counts for all categories
    for pc in categories:
        counts.setdefault(pc, 0)

    print(f"Resuming at: {args.output}")
    print("Current counts:")
    print({pc: counts.get(pc, 0) for pc in categories})

    to_collect: Dict[str, int] = {pc: max(0, args["per_category_limit"] if isinstance(args, dict) else args.per_category_limit) - counts.get(pc, 0) for pc in categories}
    # Simple access without args as dict
    to_collect = {pc: max(0, args.per_category_limit - counts.get(pc, 0)) for pc in categories}

    total_before = sum(counts.get(pc, 0) for pc in categories)
    batch: List[List[str]] = []
    added_since_flush = 0

    for pc in sorted(categories):
        remaining_for_pc = to_collect.get(pc, 0)
        if remaining_for_pc <= 0:
            continue

        # Build category-only query, optionally with date filter
        q = f"cat:{pc}"
        if args.since:
            q = f"({q}) AND submittedDate:[{args.since} TO 209912312359]"

        search = arxiv.Search(query=q, max_results=args.max_results, sort_by=arxiv.SortCriterion.LastUpdatedDate)

        try:
            for res in tqdm(client.results(search), desc=f"{pc}"):
                if to_collect[pc] <= 0:
                    break
                if res.primary_category != pc:
                    continue
                title = (res.title or "").strip()
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                abstract = (res.summary or "").strip()
                terms = str(list(res.categories))
                batch.append([terms, title, abstract, pc])
                counts[pc] = counts.get(pc, 0) + 1
                to_collect[pc] = max(0, to_collect[pc] - 1)
                added_since_flush += 1

                if added_since_flush >= args.checkpoint_interval:
                    write_batch(args.output, batch)
                    total_now = sum(counts.get(c, 0) for c in categories)
                    remaining = {c: to_collect.get(c, 0) for c in categories}
                    tqdm.write(f"Checkpoint: wrote {added_since_flush} | total {total_now} | per-cat { {c: counts[c] for c in categories} } | remaining {remaining}")
                    batch.clear()
                    added_since_flush = 0

        except UnexpectedEmptyPageError as e:
            tqdm.write(f"Skipped empty page for {pc}: {e}")

        # Flush at category boundary as well
        if batch:
            write_batch(args.output, batch)
            total_now = sum(counts.get(c, 0) for c in categories)
            remaining = {c: to_collect.get(c, 0) for c in categories}
            tqdm.write(f"Flush: wrote {len(batch)} | total {total_now} | per-cat { {c: counts[c] for c in categories} } | remaining {remaining}")
            batch.clear()
            added_since_flush = 0

    total_after = sum(counts.get(pc, 0) for pc in categories)
    print("Done.")
    print({pc: counts.get(pc, 0) for pc in categories})
    print(f"Added {total_after - total_before} new rows → {args.output}")


if __name__ == "__main__":
    main()


