# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
from contextlib import contextmanager
import hashlib
import os
import re
import time
from pathlib import Path
import random
import requests
from github import Github, Auth


GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
KEYWORD_FILE_PATH = "./keyword.txt"


LANGUAGE = "Java"
START_DATE = "2016-09-05"
END_DATE = "2016-09-15"

SORT = "updated"  # stars / forks / updated
ORDER = "desc"  # asc or desc
SLEEP_SECONDS = random.uniform(2, 5)
MAX_REPOS_PER_KEYWORD = None
VERBOSE = True

# Download zip
DOWNLOAD_REPOS = True
DOWNLOAD_DIR = "./downloaded_repos_zip"
SKIP_IF_SAME_FILENAME_EXISTS = True
REQUEST_TIMEOUT = 120

# Download README
DOWNLOAD_README = True
DOWNLOAD_README_DIR = "./readme_files"

# Output
CSV_PATH = "github_repo_search_results.csv"


CONFIG_KEYS = [
    "GITHUB_TOKEN",
    "KEYWORD_FILE_PATH",
    "LANGUAGE",
    "START_DATE",
    "END_DATE",
    "SORT",
    "ORDER",
    "SLEEP_SECONDS",
    "MAX_REPOS_PER_KEYWORD",
    "DOWNLOAD_REPOS",
    "DOWNLOAD_DIR",
    "SKIP_IF_SAME_FILENAME_EXISTS",
    "REQUEST_TIMEOUT",
    "DOWNLOAD_README",
    "DOWNLOAD_README_DIR",
    "CSV_PATH",
    "VERBOSE",
]


def _log(message):
    if VERBOSE:
        print(message)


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


def create_github_client(github_token):
    if not github_token:
        # raise ValueError("GITHUB_TOKEN is empty. Please set the GITHUB_TOKEN first.")
        return Github()

    auth = Auth.Token(github_token)
    gh = Github(auth=auth)
    return gh


# Example: malware in:name,description,readme language:Java pushed:2025-01-01..2025-01-31
def build_search_query(keyword, language=None, start_date=None, end_date=None):
    parts = []

    keyword = str(keyword).strip()
    language = LANGUAGE if language is None else language
    start_date = START_DATE if start_date is None else start_date
    end_date = END_DATE if end_date is None else end_date
    language = str(language).strip()
    start_date = str(start_date).strip()
    end_date = str(end_date).strip()

    if keyword:
        escaped = keyword.replace('"', '\\"')
        # Search for keywords in the project name, description, and README
        parts.append(f'"{escaped}" in:name,description,readme')

    if language:
        parts.append(f"language:{language}")

    if start_date and end_date:
        parts.append(f"pushed:{start_date}..{end_date}")
    elif start_date:
        parts.append(f"pushed:>={start_date}")
    elif end_date:
        parts.append(f"pushed:<={end_date}")

    return " ".join(parts).strip()


def compute_file_md5(file_path):
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"file does not exist; MD5 cannot be calculated: {file_path}")

    md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)

    return md5.hexdigest()


def sanitize_filename(name):
    name = str(name)
    name = re.sub(r'[\\/:*?"<>|]+', "_", name)
    name = re.sub(r"\s+", "_", name).strip("_")
    return name or "unnamed"


def guess_filename_from_response(resp, repo):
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


def download_repo_zipfile(repo):
    download_dir = Path(DOWNLOAD_DIR)
    download_dir.mkdir(parents=True, exist_ok=True)

    archive_url = repo.get_archive_link("zipball")

    headers = {}
    token = (GITHUB_TOKEN or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["Accept"] = "application/vnd.github+json"

    with requests.get(archive_url, headers=headers, stream=True, timeout=REQUEST_TIMEOUT, allow_redirects=True) as resp:
        resp.raise_for_status()
        zip_filename = guess_filename_from_response(resp, repo)
        zip_path = download_dir / zip_filename

        if SKIP_IF_SAME_FILENAME_EXISTS and zip_path.exists():
            md5_value = compute_file_md5(zip_path)
            _log(f"[SKIP DOWNLOAD] Already exists: {zip_path}")
            return zip_path, md5_value

        temp_path = download_dir / f".tmp_{int(time.time() * 1000)}_{zip_filename}"
        with open(temp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

        temp_path.replace(zip_path)
        md5_value = compute_file_md5(zip_path)
        return zip_path, md5_value


# Read keywords from txt file, one per line.
# Remove blank lines and remove duplicate keywords.
def load_keywords_from_txt(txt_path):
    txt_path = Path(txt_path)
    if not txt_path.exists():
        raise FileNotFoundError(f"keyword file does not exist: {txt_path}")

    seen = set()
    keywords = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            kw = line.strip()
            if not kw:  # skip empty line
                continue
            if kw not in seen:  # de-dupliacate
                seen.add(kw)
                keywords.append(kw)

    return keywords

def get_csv_columns():
    return [
        "MD5",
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
        "mal_vs_ben_confidence",
        "win_vs_and",
        "win_vs_and_confidence",
    ]


def init_csv(path):
    columns = get_csv_columns()
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()


def append_record_to_csv(record, path):
    columns = get_csv_columns()
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writerow({
            "MD5": record["md5"],
            "project name": record["project_name"],
            "source folder name": record["source_folder_name"],
            "url": record["url"],
            "last push date": record["last_push_date"],
            "create date": record["create_date"],
            "clue": record["clue"],
            "delete": record["delete"],
            "check author": record["check_author"],
            "check fork": record["check_fork"],
            "download readme": record["download_readme"],
            "mal_vs_ben": record["mal_vs_ben"],
            "mal_vs_ben_confidence": record["mal_vs_ben_confidence"],
            "win_vs_and": record["win_vs_and"],
            "win_vs_and_confidence": record["win_vs_and_confidence"],
        })

def get_source_folder_name_from_zip_path(zip_path, repo):
    if zip_path is not None:
        return zip_path.stem

    # prevent empty info in CSV when download failed
    repo_name = getattr(repo, "name", "") or "unknown_repo"
    owner_login = getattr(getattr(repo, "owner", None), "login", "") or "unknown_owner"
    return f"{repo_name}_{owner_login}"


def save_repo_readme(repo, source_folder_name):
    readme_dir = Path(DOWNLOAD_README_DIR)
    readme_dir.mkdir(parents=True, exist_ok=True)
    readme_obj = repo.get_readme()

    raw_name = getattr(readme_obj, "name", "README.md")
    suffix = Path(raw_name).suffix or ".md"
    readme_filename = f"{source_folder_name}{suffix}"
    readme_path = readme_dir / readme_filename

    content_bytes = readme_obj.decoded_content
    with open(readme_path, "wb") as f:
        f.write(content_bytes)
    return True, str(readme_path)


def search_repositories_by_keyword_language_time(keyword):
    # create GitHub client and search
    gh = create_github_client(GITHUB_TOKEN)
    query = build_search_query(
        keyword=keyword,
        language=LANGUAGE,
        start_date=START_DATE,
        end_date=END_DATE,
    )

    # print current search
    _log(
        f"query={query}, sort={SORT}, order={ORDER}, "
        f"download_repos={DOWNLOAD_REPOS}, download_dir={DOWNLOAD_DIR}, "
        f"download_readme={DOWNLOAD_README}, readme_dir={DOWNLOAD_README_DIR}"
    )

    # Search and Error Handling
    try:
        results = gh.search_repositories(query=query, sort=SORT, order=ORDER)
    except Exception as e:
        err_msg = e.data if hasattr(e, "data") else str(e)
        _log(f"[ERROR] GitHub search failed | keyword={keyword} | query={query} | error={err_msg}")
        return [{
            "md5": "error",
            "project_name": "error",
            "source_folder_name": "error",
            "url": "error",
            "last_push_date": "error",
            "create_date": "error",
            "clue": f"keyword={keyword}",
            "delete": "error",
            "check_author": "error",
            "check_fork": "error",
            "download_readme": "error",
            "mal_vs_ben": "",
            "mal_vs_ben_confidence": "",
            "win_vs_and": "",
            "win_vs_and_confidence": "",
        }]

    total_count = getattr(results, "totalCount", None)
    _log(f"GitHub reported totalCount = {total_count}")

    # for the repos we find, download zip file and readme file
    all_records = []
    for idx, repo in enumerate(results, start=1):
        if MAX_REPOS_PER_KEYWORD is not None and idx > MAX_REPOS_PER_KEYWORD:
            break

        zip_path = None
        md5_value = "none"
        download_readme_value = "false"
        source_folder_name = ""

        # download zip file
        if DOWNLOAD_REPOS:
            try:
                zip_path, md5_value = download_repo_zipfile(repo=repo)
            except Exception as e:
                err_msg = str(e)
                _log(f"[ERROR] download zip failed | repo={repo.full_name} | error={err_msg}")
                zip_path = None
                md5_value = f"error: {err_msg}"

        # parse zip file name
        try:
            source_folder_name = get_source_folder_name_from_zip_path(zip_path, repo)
        except Exception as e:
            err_msg = str(e)[:200]
            _log(f"[ERROR] parse source folder name, failed | repo={repo.full_name} | error={err_msg}")
            source_folder_name = f"error_{repo.name}"

        # download readme file
        if DOWNLOAD_README:
            try:
                readme_ok, _ = save_repo_readme(repo=repo, source_folder_name=source_folder_name)
                download_readme_value = "true" if readme_ok else "false"
            except Exception as e:
                err_msg = str(e)[:200]
                _log(f"[ERROR] download README, failed | repo={repo.full_name} | error={err_msg}")
                download_readme_value = f"error: {err_msg}"

        # write back to the CSV
        record = {
            "md5": md5_value,
            "project_name": getattr(repo, "name", ""),
            "source_folder_name": source_folder_name,
            "url": getattr(repo, "html_url", ""),
            "last_push_date": repo.pushed_at.date().isoformat() if repo.pushed_at else None,
            "create_date": repo.created_at.date().isoformat() if repo.created_at else None,
            "clue": f"keyword={keyword}",
            "delete": "",
            "check_author": "",
            "check_fork": "",
            "download_readme": download_readme_value,
            "mal_vs_ben": "",
            "mal_vs_ben_confidence": "",
            "win_vs_and": "",
            "win_vs_and_confidence": "",
        }
        append_record_to_csv(record, CSV_PATH)
        all_records.append(record)
        _log(f"[{idx}] finished processing: {repo.name} | MD5: {md5_value} | README: {download_readme_value}")
        time.sleep(SLEEP_SECONDS)

    return all_records


def search_repositories_for_keywords(
    keywords=None,
    keyword_file_path=None,
    language=None,
    start_date=None,
    end_date=None,
    github_token=None,
    sort=None,
    order=None,
    max_repos_per_keyword=None,
    sleep_seconds=None,
    verbose=None,
    download_repos=None,
    download_dir=None,
    skip_if_same_filename_exists=None,
    request_timeout=None,
    download_readme=None,
    readme_dir=None,
    csv_path=None,
    init_csv_file=True,
):
    overrides = {
        "KEYWORD_FILE_PATH": keyword_file_path,
        "LANGUAGE": language,
        "START_DATE": start_date,
        "END_DATE": end_date,
        "GITHUB_TOKEN": github_token,
        "SORT": sort,
        "ORDER": order,
        "MAX_REPOS_PER_KEYWORD": max_repos_per_keyword,
        "SLEEP_SECONDS": sleep_seconds,
        "VERBOSE": verbose,
        "DOWNLOAD_REPOS": download_repos,
        "DOWNLOAD_DIR": download_dir,
        "SKIP_IF_SAME_FILENAME_EXISTS": skip_if_same_filename_exists,
        "REQUEST_TIMEOUT": request_timeout,
        "DOWNLOAD_README": download_readme,
        "DOWNLOAD_README_DIR": readme_dir,
        "CSV_PATH": csv_path,
    }

    with temporary_config(overrides):
        if keywords is None:
            keywords = load_keywords_from_txt(KEYWORD_FILE_PATH)
        elif isinstance(keywords, str):
            keywords = [keywords]
        else:
            keywords = [str(keyword).strip() for keyword in keywords if str(keyword).strip()]

        if init_csv_file:
            init_csv(CSV_PATH)

        all_records = []
        for idx, kw in enumerate(keywords, start=1):
            _log("\n" + "#" * 80)
            _log(f"[KEYWORD {idx}/{len(keywords)}] {kw}")
            all_records.extend(search_repositories_by_keyword_language_time(keyword=kw))

        return all_records


def run(**kwargs):
    return search_repositories_for_keywords(**kwargs)


def main():
    run(keyword_file_path=KEYWORD_FILE_PATH, init_csv_file=True)


if __name__ == "__main__":
    main()
