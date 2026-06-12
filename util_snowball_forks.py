# -*- coding: utf-8 -*-

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
import re
import time
from pathlib import Path
import pandas as pd
import requests
from github import Auth, Github
from github.GithubException import GithubException, RateLimitExceededException


GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

INPUT_CSV = "github_repo_search_results.csv"
DOWNLOAD_DIR = "downloaded_repos_zip"
DOWNLOAD_README_DIR = "readme_files"

# Maximum forks to inspect for each target repository. None means unlimited.
MAX_FORKS_PER_REPO = None

# Changes to these files are treated as non-meaningful and will not trigger fork download.
IGNORED_FILE_BASENAMES = {
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
    ".dockerignore",
    "license",
    "license.md",
    "license.txt",
    "copying",
    "notice",
    "notice.txt",
    "changelog",
    "changelog.md",
    "changelog.txt",
    "codeowners",
}
IGNORED_FILE_EXTENSIONS = {
    ".md",
    ".markdown",
    ".rst",
    ".adoc",
    ".txt",
}
IGNORED_FILE_PREFIXES = (
    ".github/",
    "docs/",
    "doc/",
)

# Seconds to wait before retrying after an API exception.
RETRY_SECONDS = 15
REQUEST_TIMEOUT = 120
SKIP_IF_SAME_FILENAME_EXISTS = True
REQUIRED_WIN_VS_AND = None



CONFIG_KEYS = [
    "GITHUB_TOKEN",
    "INPUT_CSV",
    "DOWNLOAD_DIR",
    "DOWNLOAD_README_DIR",
    "MAX_FORKS_PER_REPO",
    "RETRY_SECONDS",
    "REQUEST_TIMEOUT",
    "SKIP_IF_SAME_FILENAME_EXISTS",
    "REQUIRED_WIN_VS_AND",
]


@contextmanager
def temporary_config(overrides):
    old_values = {key: globals()[key] for key in CONFIG_KEYS}
    try:
        for key, value in overrides.items():
            if key in CONFIG_KEYS and value is not None:
                globals()[key] = value
        yield
    finally:
        for key, value in old_values.items():
            globals()[key] = value


def create_github_client():
    token = (GITHUB_TOKEN or "").strip()
    if token:
        auth = Auth.Token(token)
        return Github(auth=auth)
    return Github()


def normalize_url(url: str) -> str:
    # Trim surrounding whitespace, remove the trailing slash, and lowercase the URL.
    return str(url or "").strip().rstrip("/").lower()


def is_blank(value) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip() == ""


def is_truthy_readme_status(value) -> bool:
    return str(value or "").strip().lower() == "true"


def find_readme_files(readme_dir: Path, source_folder_name: str) -> list[Path]:
    if not source_folder_name or not readme_dir.exists():
        return []

    matches = []
    for path in readme_dir.iterdir():
        if path.is_file() and path.stem == source_folder_name:
            matches.append(path)
    return matches


def find_zip_file(download_dir: Path, source_folder_name: str) -> Path | None:
    if not source_folder_name or not download_dir.exists():
        return None

    for path in download_dir.iterdir():
        if path.is_file() and path.suffix.lower() == ".zip" and path.stem == source_folder_name:
            return path
    return None


def parse_github_repo_from_url(url):
    # Extract (owner, repo) from a GitHub repository URL.
    # https://github.com/owner/repo
    # https://github.com/owner/repo/
    # https://github.com/owner/repo.git
    if not url or not isinstance(url, str):
        return None

    url = url.strip()
    pattern = r"^https?://github\.com/([^/]+)/([^/]+?)(?:\.git)?/?(?:$|[?#])"
    match_flag = re.match(pattern, url)
    if not match_flag:
        return None

    owner = match_flag.group(1).strip()
    repo = match_flag.group(2).strip()
    if not owner or not repo:
        return None

    return owner, repo


def sanitize_filename(name: str) -> str:
    name = re.sub(r'[\\/:*?"<>|]+', "_", name)
    name = re.sub(r"\s+", "_", name.strip())
    return name[:200] if name else "unknown"


def guess_filename_from_response(resp, repo) -> str:
    cd = resp.headers.get("Content-Disposition", "")
    if "filename=" in cd:
        filename = cd.split("filename=", 1)[1].strip().strip('"').strip("'")
        if filename:
            return sanitize_filename(filename)

    final_url_name = Path(resp.url).name
    if final_url_name:
        if not final_url_name.lower().endswith(".zip"):
            final_url_name = f"{final_url_name}.zip"
        return sanitize_filename(final_url_name)

    repo_name = getattr(repo, "name", "archive") or "archive"
    return sanitize_filename(f"{repo_name}.zip")


def compute_file_md5(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"file does not exist; cannot calculate MD5: {file_path}")

    md5 = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)
    return md5.hexdigest()


def download_repo_zipfile(repo, download_dir):
    download_dir.mkdir(parents=True, exist_ok=True)
    archive_url = repo.get_archive_link("zipball")

    headers = {}
    token = (GITHUB_TOKEN or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["Accept"] = "application/vnd.github+json"

    with requests.get(
            archive_url,
            headers=headers,
            stream=True,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
    ) as resp:
        resp.raise_for_status()
        zip_filename = guess_filename_from_response(resp, repo)
        zip_path = download_dir / zip_filename

        if SKIP_IF_SAME_FILENAME_EXISTS and zip_path.exists():
            md5_value = compute_file_md5(zip_path)
            print(f"[SKIP DOWNLOAD] Already exists: {zip_path}")
            return zip_path, md5_value

        temp_path = download_dir / f".tmp_{int(time.time() * 1000)}_{zip_filename}"
        with temp_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

        temp_path.replace(zip_path)

    md5_value = compute_file_md5(zip_path)
    print(f"[ZIP OK] {getattr(repo, 'full_name', '')} -> {zip_path} | md5={md5_value}")
    return zip_path, md5_value


def get_source_folder_name_from_zip_path(zip_path, repo):
    if zip_path is not None:
        return zip_path.stem

    repo_name = getattr(repo, "name", "") or "unknown_repo"
    owner_login = getattr(getattr(repo, "owner", None), "login", "") or "unknown_owner"
    return f"{repo_name}_{owner_login}"


def save_repo_readme(repo, source_folder_name, readme_dir):
    readme_dir.mkdir(parents=True, exist_ok=True)
    readme_obj = repo.get_readme()
    raw_name = getattr(readme_obj, "name", "README.md")
    suffix = Path(raw_name).suffix or ".md"
    readme_filename = f"{source_folder_name}{suffix}"
    readme_path = readme_dir / readme_filename

    content_bytes = readme_obj.decoded_content
    with readme_path.open("wb") as f:
        f.write(content_bytes)

    print(f"[README OK] {getattr(repo, 'full_name', '')} -> {readme_path}")
    return True, str(readme_path)


def safe_compare(parent_repo, base: str, head: str):
    while True:
        try:
            return parent_repo.compare(base=base, head=head)
        except RateLimitExceededException as e:
            time.sleep(RETRY_SECONDS)
            print(f"API exception or rate limit hit; retrying after {RETRY_SECONDS} seconds: {e}")
        except GithubException as e:
            raise e


def is_meaningless_file(filename):
    # Return True if the file change is considered non-meaningful.
    normalized = str(filename or "").strip().lower().replace("\\", "/")
    if not normalized:
        return True

    basename = Path(normalized).name
    if basename.startswith("readme"):
        return True
    if basename in IGNORED_FILE_BASENAMES:
        return True

    for prefix in IGNORED_FILE_PREFIXES:
        if normalized.startswith(prefix):
            return True

    suffix = Path(normalized).suffix.lower()
    if suffix in IGNORED_FILE_EXTENSIONS:
        return True

    return False


def fork_has_meaningful_updates(parent_repo, fork_repo):
    # Decide whether the fork has new changes beyond the parent repository using compare.ahead_by.
    # Only ahead_by > 0 is treated as updated; all other cases are treated as unchanged.
    parent_default_branch = (getattr(parent_repo, "default_branch", "") or "").strip()
    fork_owner = getattr(getattr(fork_repo, "owner", None), "login", "") or ""
    fork_default_branch = (getattr(fork_repo, "default_branch", "") or "").strip()

    if not parent_default_branch or not fork_owner:
        return False, "no_parent_to_compare"

    head_branch = fork_default_branch or parent_default_branch
    head = f"{fork_owner}:{head_branch}"
    try:
        comparison = safe_compare(parent_repo, base=parent_default_branch, head=head)
        ahead_by = int(getattr(comparison, "ahead_by", 0) or 0)
        status = str(getattr(comparison, "status", "") or "")
        if ahead_by <= 0:
            return False, f"compare={status}, ahead_by={ahead_by}"

        changed_files = list(getattr(comparison, "files", []) or [])
        if not changed_files:
            return False, f"compare={status}, ahead_by={ahead_by}, files=0"

        meaningful_files = []
        ignored_files_count = 0
        for f in changed_files:
            name = str(getattr(f, "filename", "") or "")
            if not name:
                continue
            if is_meaningless_file(name):
                ignored_files_count += 1
                continue
            meaningful_files.append(name)

        if meaningful_files:
            return (True,
                    f"compare={status}, ahead_by={ahead_by}, meaningful_files={len(meaningful_files)}, ignored_files={ignored_files_count}")
        else:
            return (False, f"compare={status}, ahead_by={ahead_by}, only_meaningless_files={ignored_files_count}")

    except Exception as e:
        raise RuntimeError(
            f"compare_failed: {getattr(fork_repo, 'full_name', '')} | {str(e)[:200]}"
        ) from e


def _run_impl():
    download_dir = Path(DOWNLOAD_DIR)
    readme_dir = Path(DOWNLOAD_README_DIR)
    gh = create_github_client()

    # Check required columns.
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    required_columns = ["MD5",
                        "project name",
                        "source folder name",
                        "url",
                        "last push date",
                        "create date",
                        "clue",
                        "delete",
                        "check author",
                        "check fork",
                        "download readme",
                        "mal_vs_ben",
                        "win_vs_and"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"CSV is missing required column: {col}")
    for col in ["mal_vs_ben_confidence", "win_vs_and_confidence"]:
        if col not in df.columns:
            df[col] = ""

    # Find all rows that still need fork checking and are already labeled malicious.
    total_rows = len(df)
    target_indices = [
        idx
        for idx in df.index
        if is_blank(df.at[idx, "check fork"]) and str(df.at[idx, "mal_vs_ben"]).strip() == "malicious"
        and (
            REQUIRED_WIN_VS_AND is None
            or str(df.at[idx, "win_vs_and"]).strip() == REQUIRED_WIN_VS_AND
        )
        and is_blank(df.at[idx, "delete"])
        and is_truthy_readme_status(df.at[idx, "download readme"])
        and find_zip_file(download_dir, str(df.at[idx, "source folder name"]).strip()) is not None
        and len(find_readme_files(readme_dir, str(df.at[idx, "source folder name"]).strip())) > 0
    ]
    print(f"Rows to process (check fork is empty and mal_vs_ben=malicious): {len(target_indices)}")
    stats = {
        "total_rows": total_rows,
        "target_rows": len(target_indices),
        "invalid_url": 0,
        "repo_error": 0,
        "forks_error": 0,
        "compare_failed": 0,
        "added_records": 0,
        "rows_marked_done": 0,
        "rows_marked_partial": 0,
    }

    # Avoid duplicate lookups when the same url+clue pair already exists.
    existing_row_keys = set()
    for _, existing_row in df.iterrows():
        existing_url = normalize_url(existing_row.get("url", ""))
        existing_clue = str(existing_row.get("clue", "")).strip()
        if existing_url:
            existing_row_keys.add((existing_url, existing_clue))

    # Process each pending row one by one.
    for idx in target_indices:
        row = df.loc[idx]
        url = row.get("url", "")
        parsed_url = parse_github_repo_from_url(url)  # Returns [owner, repo] or None.

        # Skip rows with unparseable URLs.
        if not parsed_url:
            df.at[idx, "check fork"] = "invalid url"
            df.to_csv(INPUT_CSV, index=False, encoding="utf-8-sig")
            print(f"Row {idx} URL could not be parsed; skipping: {url}")
            stats["invalid_url"] += 1
            continue

        # Parsed successfully.
        owner_name, repo_name = parsed_url
        full_name = f"{owner_name}/{repo_name}"

        # Fetch the GitHub repository.
        while True:
            try:
                source_repo = gh.get_repo(full_name)
                break
            except RateLimitExceededException as e:
                time.sleep(RETRY_SECONDS)
                print(f"API exception or rate limit hit; retrying after {RETRY_SECONDS} seconds: {e}")
            except GithubException as e:
                df.at[idx, "check fork"] = "repo error"
                df.to_csv(INPUT_CSV, index=False, encoding="utf-8-sig")
                print(f"Failed to fetch repository: {full_name}, error={e}")
                source_repo = None
                stats["repo_error"] += 1
                break
        if source_repo is None:
            continue

        # Fetch forks from the repository.
        while True:
            try:
                forks = source_repo.get_forks()
                break
            except RateLimitExceededException as e:
                time.sleep(RETRY_SECONDS)
                print(f"Rate limit hit while fetching forks: {e}")
                print(f"Retrying after {RETRY_SECONDS} seconds...")
            except GithubException as e:
                print(f"[ERROR] Failed to fetch forks: {full_name}, error={e}")
                df.at[idx, "check fork"] = "forks error"
                df.to_csv(INPUT_CSV, index=False, encoding="utf-8-sig")
                forks = None
                stats["forks_error"] += 1
                break
        if forks is None:
            continue

        # Scan forks.
        scanned_forks = 0
        added_count = 0
        compare_failed_count = 0
        iterate_failed = False

        iterator = iter(forks)
        while True:
            try:
                fork_repo = next(iterator)
            except StopIteration:
                break
            except RateLimitExceededException as e:
                time.sleep(RETRY_SECONDS)
                print(f"Rate limit hit while paging forks: {e}")
                continue
            except GithubException as e:
                iterate_failed = True
                print(f"Fork iteration failed: {full_name} | {e}")
                break

            if MAX_FORKS_PER_REPO is not None and scanned_forks >= MAX_FORKS_PER_REPO:
                break
            scanned_forks += 1

            # Skip invalid or duplicate entries.
            fork_url = getattr(fork_repo, "html_url", "")
            dedup_key = (normalize_url(fork_url), "fork")
            if not dedup_key[0] or dedup_key in existing_row_keys:
                continue

            # Keep only forks with meaningful updates.
            try:
                has_updates, reason = fork_has_meaningful_updates(source_repo, fork_repo)
            except Exception as e:
                compare_failed_count += 1
                stats["compare_failed"] += 1
                print(f"Fork change check failed: {getattr(fork_repo, 'full_name', '')} | {str(e)[:200]}")
                continue
            if not has_updates:
                continue

            # Download the repository ZIP archive.
            zip_path = None
            md5_value = "none"
            try:
                zip_path, md5_value = download_repo_zipfile(fork_repo, download_dir=download_dir)
            except Exception as e:
                err_msg = str(e)[:100]
                md5_value = f"error: {err_msg}"
                print(f"ZIP download failed: {getattr(fork_repo, 'full_name', '')} | {err_msg}")

            # Download the matching README.
            download_readme_value = "false"
            source_folder_name = get_source_folder_name_from_zip_path(zip_path, fork_repo)
            try:
                readme_ok, _ = save_repo_readme(repo=fork_repo, source_folder_name=source_folder_name,
                                                readme_dir=readme_dir)
                download_readme_value = "True" if readme_ok else "false"
            except Exception as e:
                err_msg = str(e)[:100]
                download_readme_value = f"error: {err_msg}"
                print(f"README download failed: {getattr(fork_repo, 'full_name', '')} | {err_msg}")

            record = {
                "MD5": md5_value,
                "project name": getattr(fork_repo, "name", "") or "",
                "source folder name": source_folder_name,
                "url": fork_url,
                "last push date": fork_repo.pushed_at.date().isoformat() if fork_repo.pushed_at else "",
                "create date": fork_repo.created_at.date().isoformat() if fork_repo.created_at else "",
                "clue": "fork",
                "delete": "",
                "check author": "",
                "check fork": "",
                "download readme": download_readme_value,
                "mal_vs_ben": "",
                "mal_vs_ben_confidence": "",
                "win_vs_and": "",
                "win_vs_and_confidence": "",
            }
            df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
            df.to_csv(INPUT_CSV, index=False, encoding="utf-8-sig")
            added_count += 1
            stats["added_records"] += 1
            existing_row_keys.add(dedup_key)

        if iterate_failed or compare_failed_count > 0:
            df.at[idx, "check fork"] = f"partial(compare_failed={compare_failed_count})"
            stats["rows_marked_partial"] += 1
        else:
            df.at[idx, "check fork"] = "done"
            stats["rows_marked_done"] += 1

        if added_count > 0:
            print(f"Row {idx} scanned forks={scanned_forks}, added records={added_count}")
        df.to_csv(INPUT_CSV, index=False, encoding="utf-8-sig")

    stats["output_csv"] = INPUT_CSV
    return stats


def run(
    input_csv=None,
    download_dir=None,
    readme_dir=None,
    github_token=None,
    required_win_vs_and=None,
    max_forks_per_repo=None,
    retry_seconds=None,
    request_timeout=None,
    skip_if_same_filename_exists=None,
):
    overrides = {
        "INPUT_CSV": input_csv,
        "DOWNLOAD_DIR": download_dir,
        "DOWNLOAD_README_DIR": readme_dir,
        "GITHUB_TOKEN": github_token,
        "REQUIRED_WIN_VS_AND": required_win_vs_and,
        "MAX_FORKS_PER_REPO": max_forks_per_repo,
        "RETRY_SECONDS": retry_seconds,
        "REQUEST_TIMEOUT": request_timeout,
        "SKIP_IF_SAME_FILENAME_EXISTS": skip_if_same_filename_exists,
    }
    with temporary_config(overrides):
        return _run_impl()


def main():
    run()


if __name__ == "__main__":
    main()
