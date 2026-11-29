"""Step 0.2: Idempotent downloader & integrity validator for Amazon Reviews 2023."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DEFAULT_CATEGORY = "Appliances"
CHUNK_SIZE = 1024 * 1024  # 1 MB
REQUEST_TIMEOUT = (15, 60)  # (connect, read) seconds

REQUIRED_KEYS: dict[str, set[str]] = {
    "reviews": {
        "rating",
        "title",
        "text",
        "asin",
        "parent_asin",
        "user_id",
        "timestamp",
        "verified_purchase",
        "helpful_vote",
    },
    "meta": {
        "main_category",
        "title",
        "average_rating",
        "rating_number",
        "parent_asin",
        "price",
        "store",
        "categories",
        "details",
    },
}


def build_sources(category: str) -> dict[str, list[dict[str, Any]]]:
    """Return ordered download candidates (primary UCSD gzip, fallback HuggingFace raw)."""
    return {
        "reviews": [
            {
                "source": "ucsd",
                "url": f"https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/{category}.jsonl.gz",
                "is_gzipped": True,
            },
            {
                "source": "huggingface",
                "url": f"https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/{category}.jsonl",
                "is_gzipped": False,
            },
        ],
        "meta": [
            {
                "source": "ucsd",
                "url": f"https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_{category}.jsonl.gz",
                "is_gzipped": True,
            },
            {
                "source": "huggingface",
                "url": f"https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_{category}.jsonl",
                "is_gzipped": False,
            },
        ],
    }


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum in streaming chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_jsonl_gz(
    file_path: Path,
    required_keys: set[str],
    sample_lines: int = 500,
) -> int:
    """Validate gzip integrity, UTF-8 JSON parsing, and required schema keys."""
    checked = 0
    with gzip.open(file_path, "rt", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_no} in {file_path.name}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_no} in {file_path.name} is not a JSON object"
                )

            missing = required_keys - record.keys()
            if missing:
                raise ValueError(
                    f"Line {line_no} in {file_path.name} missing keys: {sorted(missing)}"
                )

            checked += 1
            if checked >= sample_lines:
                break

    if checked == 0:
        raise ValueError(f"File {file_path.name} contains no valid JSONL records")
    return checked


def stream_download_to_gz(
    url: str,
    dest_path: Path,
    is_gzipped: bool,
    desc: str,
) -> None:
    """Download URL atomically into a .jsonl.gz file using a temporary .part file."""
    tmp_path = dest_path.with_name(dest_path.name + ".part")
    try:
        with requests.get(url, stream=True, timeout=REQUEST_TIMEOUT) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("Content-Length", 0))

            with tqdm(
                total=total_bytes if total_bytes > 0 else None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=desc,
            ) as pbar:
                if is_gzipped:
                    with tmp_path.open("wb") as out_fh:
                        for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                            if chunk:
                                out_fh.write(chunk)
                                pbar.update(len(chunk))
                else:
                    with gzip.open(tmp_path, "wb", compresslevel=6) as out_fh:
                        for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                            if chunk:
                                out_fh.write(chunk)
                                pbar.update(len(chunk))

        tmp_path.replace(dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def load_existing_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load existing manifest if present and valid JSON."""
    if not manifest_path.exists():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def download_category(
    category: str,
    output_dir: Path = RAW_DATA_DIR,
    force: bool = False,
    sample_lines: int = 500,
) -> dict[str, Any]:
    """Download reviews + metadata for a category and write a verified manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / f"{category}_manifest.json"
    existing_manifest = load_existing_manifest(manifest_path)

    sources = build_sources(category)
    target_files = {
        "reviews": output_dir / f"{category}.jsonl.gz",
        "meta": output_dir / f"meta_{category}.jsonl.gz",
    }

    manifest_files: dict[str, Any] = {}

    for kind, dest_path in target_files.items():
        required_keys = REQUIRED_KEYS[kind]
        reused = False
        used_source = "local_existing"
        used_url = ""
        checked_lines = 0

        if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
            try:
                checked_lines = validate_jsonl_gz(
                    dest_path, required_keys, sample_lines=sample_lines
                )
                prev_entry = existing_manifest.get("files", {}).get(kind, {})
                used_source = prev_entry.get("source", "local_existing")
                used_url = prev_entry.get("url", "")
                reused = True
                print(f"[SKIP] {dest_path.name} already exists and passed validation.")
            except Exception as exc:
                print(
                    f"[WARN] Existing {dest_path.name} failed validation ({exc}); re-downloading."
                )

        if not reused:
            last_error: Exception | None = None
            for candidate in sources[kind]:
                print(
                    f"[INFO] Downloading {kind} ({category}) from {candidate['source']}..."
                )
                try:
                    stream_download_to_gz(
                        url=candidate["url"],
                        dest_path=dest_path,
                        is_gzipped=candidate["is_gzipped"],
                        desc=f"{dest_path.name} ({candidate['source']})",
                    )
                    checked_lines = validate_jsonl_gz(
                        dest_path, required_keys, sample_lines=sample_lines
                    )
                    used_source = candidate["source"]
                    used_url = candidate["url"]
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    print(
                        f"[WARN] Source '{candidate['source']}' failed for {kind}: {exc}"
                    )
                    if dest_path.exists():
                        dest_path.unlink()

            if last_error is not None:
                raise RuntimeError(
                    f"All sources failed for {category} ({kind})"
                ) from last_error

        size_bytes = dest_path.stat().st_size
        sha256 = compute_sha256(dest_path)
        size_mb = size_bytes / (1024 * 1024)
        print(
            f"[OK] {dest_path.name} | {size_mb:.2f} MB | sha256={sha256[:12]}... | sample={checked_lines} lines"
        )

        manifest_files[kind] = {
            "filename": dest_path.name,
            "source": used_source,
            "url": used_url,
            "size_bytes": size_bytes,
            "sha256": sha256,
            "sample_lines_checked": checked_lines,
        }

    manifest = {
        "category": category,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": manifest_files,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] Manifest saved to {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Amazon Reviews 2023 raw reviews & metadata."
    )
    parser.add_argument(
        "--category",
        default=DEFAULT_CATEGORY,
        help=f"Amazon Reviews 2023 category name (default: {DEFAULT_CATEGORY})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if valid local copies already exist.",
    )
    parser.add_argument(
        "--sample-lines",
        type=int,
        default=500,
        help="Number of JSONL lines to validate per file (default: 500).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    download_category(
        category=args.category,
        force=args.force,
        sample_lines=args.sample_lines,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())