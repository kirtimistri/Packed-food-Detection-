"""Collect candidate images for annotating the 3 detection classes.

Classes (see data/dataset.yaml):
  0: hand_holding_packed_food
  1: hand_holding_food_tray
  2: packed_food

Downloads CC-licensed images from Wikimedia Commons and Openverse (both free,
no API key) into data_collection/<class>/ so you can review and annotate them
(in Roboflow or labelImg) before splitting into data/.

Usage:
    python collect_dataset.py                          # all classes, default limits
    python collect_dataset.py --class hand_holding_food_tray
    python collect_dataset.py --limit 50 --sources wikimedia
    python collect_dataset.py --dry-run                # show what would be fetched
"""

import argparse
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "food-tray-dataset-collector/1.0 (local ML dataset annotation)"
MIN_WIDTH = 400
MIN_HEIGHT = 300
REQUEST_TIMEOUT = 20
DOWNLOAD_DELAY = 0.5  # seconds between downloads (be polite)
SEARCH_DELAY = 3.0   # seconds between API search calls (respect rate limits)

CLASS_QUERIES = {
    "hand_holding_packed_food": [
        "hand holding packet",
        "hand holding snack",
        "hand holding chips",
        "hand holding food package",
        "person holding shopping bag",
        "hand holding grocery bag",
    ],
    "hand_holding_food_tray": [
        "cafeteria tray",
        "holding food tray",
        "lunch tray",
        "person holding tray",
        "school cafeteria tray",
        "food court tray",
    ],
    "packed_food": [
        "packaged food products",
        "snack packets",
        "supermarket snacks",
        "chips packets",
        "packed snacks",
    ],
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--class",
        dest="cls",
        choices=["all", *CLASS_QUERIES],
        default="all",
        help="Which class to collect (default: all)",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["wikimedia", "openverse"],
        default=["wikimedia"],
        help="Image sources to use (openverse needs the OPENVERSE_TOKEN env var)",
    )
    parser.add_argument("--limit", type=int, default=25, help="Max images per query per source")
    parser.add_argument("--out", default="data_collection", help="Output folder")
    parser.add_argument("--dry-run", action="store_true", help="Only show what would be fetched")
    return parser.parse_args()


def fetch_json(url, retries=3):
    """Fetch JSON, retrying with backoff on 429/5xx rate limits."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503) and attempt < retries - 1:
                wait = 5 * (attempt + 1)
                print(f"  [warn] rate limited ({exc.code}), retrying in {wait}s...")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("retries exhausted")


def wikimedia_images(query, limit):
    """Search Wikimedia Commons for bitmap images matching a query."""
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": min(limit * 2, 50),
        "prop": "imageinfo",
        "iiprop": "url|size|mime",
        "iiurlwidth": 800,
        "format": "json",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    try:
        data = fetch_json(url)
    except Exception as exc:
        print(f"  [warn] wikimedia query failed: {exc}")
        return []
    pages = (data.get("query") or {}).get("pages") or {}
    out = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        if info.get("mime") not in ("image/jpeg", "image/png"):
            continue
        if info.get("width", 0) < MIN_WIDTH or info.get("height", 0) < MIN_HEIGHT:
            continue
        out.append({
            "url": info.get("thumburl") or info.get("url"),
            "source": "wikimedia",
        })
        if len(out) >= limit:
            break
    return out


def openverse_images(query, limit):
    """Search Openverse (aggregates Flickr, Wikimedia, etc.) for images."""
    params = {
        "q": query,
        "page_size": min(limit, 50),
        "license_type": "commercial",
        "mature": "false",
    }
    token = os.environ.get("OPENVERSE_TOKEN")
    if not token:
        print("  [warn] openverse skipped (set OPENVERSE_TOKEN to enable)")
        return []
    url = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Authorization": f"Token {token}"})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:
        print(f"  [warn] openverse query failed: {exc}")
        return []
    out = []
    for r in data.get("results") or []:
        if (r.get("width") or 0) < MIN_WIDTH or (r.get("height") or 0) < MIN_HEIGHT:
            continue
        out.append({
            "url": r.get("url") or r.get("thumbnail"),
            "source": "openverse",
        })
    return out[:limit]


def download(url, dest):
    """Download to dest. Returns True on success, False on failure/duplicate."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            data = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 429:  # polite retry for per-file rate limiting
            time.sleep(5)
            try:
                with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                    data = resp.read()
            except Exception:
                return False
        else:
            return False
    except Exception:
        return False
    if len(data) < 10_000:  # too small to be useful
        return False
    if data[:3] == b"\xff\xd8\xff":
        ext = ".jpg"
    elif data[:8] == b"\x89PNG\r\n\x1a\n":
        ext = ".png"
    else:
        return False
    dest.write_bytes(data)
    return True


def collect_class(cls, queries, sources, limit, out_root, dry_run):
    cls_dir = out_root / cls
    if not dry_run:
        cls_dir.mkdir(parents=True, exist_ok=True)

    seen = set()
    total = 0
    for query in queries:
        for source in sources:
            if source == "wikimedia":
                candidates = wikimedia_images(query, limit)
            else:
                candidates = openverse_images(query, limit)
            time.sleep(SEARCH_DELAY)

            if dry_run:
                print(f"  {cls:28s} | {source:10s} | '{query}': ~{len(candidates)} candidates")
                continue

            for cand in candidates:
                slug = query.replace(" ", "_")
                filename = f"{slug}_{total:04d}"
                dest = cls_dir / filename
                if download(cand["url"], dest):
                    h = hashlib.sha1(dest.read_bytes()).hexdigest()
                    if h in seen:
                        dest.unlink()  # duplicate, remove
                        continue
                    seen.add(h)
                    total += 1
                    dest.rename(cls_dir / f"{filename}{dest.suffix}")
                time.sleep(DOWNLOAD_DELAY)

    if not dry_run:
        print(f"{cls}: {total} images -> {cls_dir}")
    return total


def main():
    args = parse_args()
    out_root = Path(args.out)
    classes = CLASS_QUERIES if args.cls == "all" else {args.cls: CLASS_QUERIES[args.cls]}

    if args.dry_run:
        print("Dry run - queries per class/source:")
    for cls, queries in classes.items():
        collect_class(cls, queries, args.sources, args.limit, out_root, args.dry_run)

    if not args.dry_run:
        print("Done. Review the images, annotate the 3 classes, then split into data/ "
              "(see README Step 1).")


if __name__ == "__main__":
    main()
