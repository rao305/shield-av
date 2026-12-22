#!/usr/bin/env python
"""Download the protocol train, dev, and test subsets of Argoverse 2 Motion Forecasting.

Scenarios are listed from the public bucket anonymously, ranked by the deterministic split
rule in docs/protocol.md, and downloaded with a thread pool. Each scenario directory holds
``scenario_<id>.parquet`` and ``log_map_archive_<id>.json``. Files that already exist are
skipped, so an interrupted download can be resumed.

Example:
    python scripts/download_av2_splits.py --out data/av2 --splits train dev test --threads 32
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shield_plan.data.splits import build_splits  # noqa: E402

BUCKET = "https://argoverse.s3.amazonaws.com"
PREFIX = "datasets/av2/motion-forecasting"
NS = "{http://s3.amazonaws.com/doc/2006-03-01}"

# split name -> (official source split, split sizes consumed up to and including it)
SPLIT_PLAN = {
    "train": ("train", {"train": 20000}),
    "dev": ("val", {"dev": 1000}),
    "test": ("val", {"dev": 1000, "test": 2000}),
}


def list_scenarios(split: str) -> list[str]:
    ids: set[str] = set()
    token = None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={PREFIX}/{split}/&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        with urllib.request.urlopen(url, timeout=60) as resp:
            text = resp.read().decode("utf-8")
        for key in re.findall(r"<Key>([^<]+)</Key>", text):
            parts = key.split("/")
            if len(parts) > 4:
                ids.add(parts[4])
        match = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if match is None:
            break
        token = match.group(1)
    return sorted(ids)


def ids_from_cache(entries: list) -> list[str]:
    """Accept cached scenario ids or cached ``[key, size]`` bucket listing entries."""
    ids: set[str] = set()
    for entry in entries:
        key = entry[0] if isinstance(entry, list) else entry
        parts = str(key).split("/")
        ids.add(parts[4] if len(parts) > 4 else str(key))
    return sorted(ids)


def select_split(name: str, ids: list[str]) -> list[str]:
    return build_splits(ids, SPLIT_PLAN[name][1])[name]


def download_file(url: str, dst: Path, retries: int = 4) -> int:
    if dst.is_file() and dst.stat().st_size > 0:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            tmp = dst.with_suffix(dst.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return len(data)
        except Exception as exc:  # noqa: BLE001 - retry transient network errors
            last_error = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"failed to download {url}: {last_error}")


def sha256_ids(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/av2"))
    parser.add_argument(
        "--splits", nargs="+", default=["train", "dev", "test"], choices=sorted(SPLIT_PLAN)
    )
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument(
        "--listing-cache",
        type=Path,
        default=None,
        help="optional JSON file caching the scenario id lists per official split",
    )
    parser.add_argument(
        "--list-only", action="store_true", help="write split ids without downloading"
    )
    args = parser.parse_args()

    cache: dict[str, list[str]] = {}
    if args.listing_cache and args.listing_cache.is_file():
        cache = json.loads(args.listing_cache.read_text())

    ids_by_source: dict[str, list[str]] = {}
    for name in args.splits:
        source = SPLIT_PLAN[name][0]
        if source not in ids_by_source:
            if source in cache:
                ids_by_source[source] = ids_from_cache(cache[source])
            else:
                t = time.time()
                ids_by_source[source] = list_scenarios(source)
                print(
                    f"listed {source}: {len(ids_by_source[source])} scenarios"
                    f" in {time.time() - t:.1f} s"
                )
    if args.listing_cache:
        cache.update(ids_by_source)
        args.listing_cache.parent.mkdir(parents=True, exist_ok=True)
        args.listing_cache.write_text(json.dumps(cache))

    split_dir = args.out / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in args.splits:
        source = SPLIT_PLAN[name][0]
        ids = select_split(name, ids_by_source[source])
        (split_dir / f"{name}_ids.txt").write_text("\n".join(ids) + "\n")
        print(f"{name}: {len(ids)} scenarios from official {source}, sha256 {sha256_ids(ids)}")
        if args.list_only:
            continue

        jobs = []
        for sid in ids:
            base = f"{BUCKET}/{PREFIX}/{source}/{sid}"
            dst = args.out / name / sid
            jobs.append((f"{base}/scenario_{sid}.parquet", dst / f"scenario_{sid}.parquet"))
            jobs.append((f"{base}/log_map_archive_{sid}.json", dst / f"log_map_archive_{sid}.json"))
        t = time.time()
        with ThreadPoolExecutor(args.threads) as pool:
            sizes = list(pool.map(lambda job: download_file(*job), jobs))
        dt = time.time() - t
        print(f"{name}: {len(jobs)} files, {sum(sizes) / 1e6:.1f} MB downloaded in {dt:.1f} s")


if __name__ == "__main__":
    main()
