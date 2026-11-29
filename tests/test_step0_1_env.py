from pathlib import Path
import importlib
import shutil
import subprocess
import sys

import duckdb
import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_python_version() -> None:
    assert sys.version_info >= (3, 10), f"Python 3.10+ required, got {sys.version}"
    print(f"\n[OK] Python version: {sys.version.split()[0]}")


def test_running_inside_virtualenv() -> None:
    in_venv = sys.prefix != sys.base_prefix
    assert in_venv, f"Not running inside .venv! Executable: {sys.executable}"
    print(f"[OK] Active Python executable: {sys.executable}")


def test_project_structure() -> None:
    required_paths = [
        PROJECT_ROOT / "data" / "raw",
        PROJECT_ROOT / "data" / "processed",
        PROJECT_ROOT / "data" / "raw" / ".gitkeep",
        PROJECT_ROOT / "data" / "processed" / ".gitkeep",
        PROJECT_ROOT / "src" / "__init__.py",
        PROJECT_ROOT / "src" / "phase0" / "__init__.py",
        PROJECT_ROOT / "tests",
        PROJECT_ROOT / ".gitignore",
        PROJECT_ROOT / "requirements.txt",
    ]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required_paths if not p.exists()]
    assert not missing, f"Missing required files/folders: {missing}"
    print("[OK] All required directories and files exist.")


def test_required_packages_and_duckdb_engine() -> None:
    packages = ["duckdb", "pandas", "pyarrow", "numpy", "requests", "tqdm", "pytest"]
    versions = {}
    for pkg in packages:
        mod = importlib.import_module(pkg)
        versions[pkg] = getattr(mod, "__version__", "unknown")

    result = duckdb.sql("SELECT 40 + 2 AS answer").limit(1).fetchall()[0][0]
    assert result == 42, "DuckDB basic query failed."
    print(f"[OK] Packages loaded: {versions}")


def test_git_initialized_and_ignores_venv() -> None:
    assert (PROJECT_ROOT / ".git").exists(), "Git repository not initialized (run `git init`)."
    proc = subprocess.run(
        ["git", "check-ignore", ".venv"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, ".venv is NOT ignored by .gitignore!"
    print("[OK] Git initialized and .venv is properly ignored.")


def test_sufficient_disk_space() -> None:
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / (1024 ** 3)
    assert free_gb >= 3.0, f"Need at least 3 GB free disk space, found {free_gb:.2f} GB."
    print(f"[OK] Free disk space: {free_gb:.1f} GB")


def test_data_endpoints_reachable() -> None:
    urls = {
        "UCSD": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Appliances.jsonl.gz",
        "HuggingFace": "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_Appliances.jsonl",
    }
    reachable = {}
    for name, url in urls.items():
        try:
            resp = requests.head(url, allow_redirects=True, timeout=15)
            reachable[name] = resp.status_code
        except requests.RequestException as exc:
            reachable[name] = f"ERR: {exc}"

    ok_sources = [k for k, v in reachable.items() if v == 200]
    assert ok_sources, f"Neither UCSD nor HuggingFace is reachable: {reachable}"
    print(f"[OK] Data sources status: {reachable}")

