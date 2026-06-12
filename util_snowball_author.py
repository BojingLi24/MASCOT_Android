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

# max contributors for every repo, None stands for unlimited
MAX_CONTRIBUTORS_PER_REPO = None

# max original repo for everyone in the author list, None stands for unlimited
MAX_SOURCE_REPOS_PER_USER = None

# Number of seconds to wait before retrying when an API exception occurs
RETRY_SECONDS = 15
REQUEST_TIMEOUT = 120
SKIP_IF_SAME_FILENAME_EXISTS = True
REQUIRED_WIN_VS_AND = None


CONFIG_KEYS = [
    "GITHUB_TOKEN",
    "INPUT_CSV",
    "DOWNLOAD_DIR",
    "DOWNLOAD_README_DIR",
    "MAX_CONTRIBUTORS_PER_REPO",
    "MAX_SOURCE_REPOS_PER_USER",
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
        raise FileNotFoundError(f"file does not exist; MD5 cannot be calculated: {file_path}")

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
            print(f"Already downloaded, skip now: {zip_path}")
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


def get_source_repos_for_user(user):
    # get all the original repos of a user(Type=Sources)
    results = []

    # get original repos
    while True:
        try:
            repos = user.get_repos(type="owner", sort="updated", direction="desc")
            break
        except RateLimitExceededException as e:
            time.sleep(RETRY_SECONDS)
            print(f"API rate limit, retry after sleeping {RETRY_SECONDS} seconds")
            continue

        except GithubException as e:
            raise e

    count = 0
    for repo in repos:
        if repo.fork:
            continue

        results.append(repo)
        count += 1

        if MAX_SOURCE_REPOS_PER_USER is not None and count >= MAX_SOURCE_REPOS_PER_USER:
            break

    return results

def parse_github_repo_from_url(url):
    # extract owner and repo name from a GitHub URL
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

def collect_contributors_and_owner(repo):
    # return a deduplicated list: owner + contributors
    owners_contributors = []
    seen = set()

    # owner
    try:
        owner = repo.owner
        if owner and owner.login not in seen:
            owners_contributors.append(owner)
            seen.add(owner.login)
    except Exception:
        pass

    # contributors
    count = 0
    while True:
        try:  # get contributors and add to the list
            contributors = repo.get_contributors()
            for person in contributors:
                login = getattr(person, "login", None)
                if login and login not in seen:
                    owners_contributors.append(person)
                    seen.add(person.login)

                count += 1
                if MAX_CONTRIBUTORS_PER_REPO is not None and count >= MAX_CONTRIBUTORS_PER_REPO:
                    break
            break  # Once the iteration is complete, exit the while loop

        except RateLimitExceededException:  # API error, retry
            time.sleep(RETRY_SECONDS)
            print(f"API rate limit, retry after sleeping {RETRY_SECONDS} seconds")

        except Exception as e:  # other errors
            raise RuntimeError(
                f"collect_contributors_and_owner failed for "
                f"{getattr(repo, 'full_name', 'unknown repo')}: {e}"
            ) from e


    return owners_contributors

def normalize_url(url: str) -> str:
    # Strip surrounding whitespace, drop the trailing slash/, and lowercase the string
    return str(url or "").strip().rstrip("/").lower()


def _run_impl():
    download_dir = Path(DOWNLOAD_DIR)
    readme_dir = Path(DOWNLOAD_README_DIR)
    gh = create_github_client()

    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    required_columns = ["MD5", "project name", "source folder name", "url", "last push date", "create date", "clue",
                        "delete", "check author", "check fork", "download readme", "mal_vs_ben", "win_vs_and"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"missing required columns in CSV:{col}")
    for col in ["mal_vs_ben_confidence", "win_vs_and_confidence"]:
        if col not in df.columns:
            df[col] = ""

    # Identify all rows that need to be processed:
    # "check author" should be empty
    # "mal_vs_ben" should be "malicious"
    total_rows = len(df)
    target_indices = [
        idx
        for idx in df.index
        if is_blank(df.at[idx, "check author"]) and str(df.at[idx, "mal_vs_ben"]).strip() == "malicious"
        and (
            REQUIRED_WIN_VS_AND is None
            or str(df.at[idx, "win_vs_and"]).strip() == REQUIRED_WIN_VS_AND
        )
        and is_blank(df.at[idx, "delete"])
        and is_truthy_readme_status(df.at[idx, "download readme"])
        and find_zip_file(download_dir, str(df.at[idx, "source folder name"]).strip()) is not None
        and len(find_readme_files(readme_dir, str(df.at[idx, "source folder name"]).strip())) > 0
    ]
    print(f"rows that need to be processed(check author=empty and mal_vs_ben=malicious): {len(target_indices)}")
    stats = {
        "total_rows": total_rows,
        "target_rows": len(target_indices),
        "invalid_url": 0,
        "repo_error": 0,
        "contributors_error": 0,
        "added_records": 0,
        "rows_marked_done": 0,
    }

    # to avoid repeat search, if a combinaton of url and clue already exists, no more searching
    existing_row_keys = set()
    for _, existing_row in df.iterrows():
        existing_url = normalize_url(existing_row.get("url", ""))
        existing_clue = str(existing_row.get("clue", "")).strip()
        if existing_url:
            existing_row_keys.add((existing_url, existing_clue))

    # for every row that needs to be processed
    for idx in target_indices:
        row = df.loc[idx]
        url = row.get("url", "")
        parsed_url = parse_github_repo_from_url(url)  # return[owner,repo] or None

        # if URL parsing failed
        if not parsed_url:
            df.at[idx, "check author"] = "invalid url"
            df.to_csv(INPUT_CSV, index=False, encoding="utf-8-sig")
            print(f"cannot parse row {idx}, skip: {url}")
            stats["invalid_url"] += 1
            continue

        # parse
        owner_name, repo_name = parsed_url
        full_name = f"{owner_name}/{repo_name}"

        # find GitHub repos according to project name and author
        repo = None
        while True:
            try:
                repo = gh.get_repo(full_name)
                break  # Once the iteration is complete, exit the while loop

            except RateLimitExceededException:
                time.sleep(RETRY_SECONDS)
                print(f"API rate limit, retry after sleeping {RETRY_SECONDS} seconds")

            except Exception as e:
                df.at[idx, "check author"] = f"repo error"
                df.to_csv(INPUT_CSV, index=False, encoding="utf-8-sig")
                print(f"failed to get repo: {full_name}, error={e}")
                stats["repo_error"] += 1
                break  # skip if any other errors to avoid infinite loop
        if repo is None:
            continue


        # get authors and contributors according to a repo
        try:
            owners_contributors = collect_contributors_and_owner(repo)
        except Exception as e:
            df.at[idx, "check author"] = f"contributors error"
            df.to_csv(INPUT_CSV, index=False, encoding="utf-8-sig")
            print(f"failed to get contributors: {full_name}, error={e}")
            stats["contributors_error"] += 1
            continue

        # for every contributor, find his original repos
        added_count = 0
        for person in owners_contributors:
            login = getattr(person, "login", None)
            if not login:  # skip if there is no login name
                continue

            # get the original repos
            try:
                source_repos = get_source_repos_for_user(person)
                print(f"get {login}: {len(source_repos)} source repos")
            except GithubException as e:
                print(f"failed to get repos of user {login}, error={e}")
                continue

            # for every original repo of this user, download and write back to the CSV file
            for source_repo in source_repos:
                repo_url = getattr(source_repo, "html_url", "")
                clue_value = f"author={login}"
                dedup_key = (normalize_url(repo_url), clue_value)

                # Skip entries that do not conform to the format or are duplicates
                if not dedup_key[0] or dedup_key in existing_row_keys:
                    continue

                # download zip file
                zip_path = None
                md5_value = "none"
                try:
                    zip_path, md5_value = download_repo_zipfile(source_repo, download_dir=download_dir)
                except Exception as e:
                    err_msg = str(e)[:100]
                    md5_value = f"error: {err_msg}"
                    print(f"failed to download repo zip: {getattr(source_repo, 'full_name', '')} | {err_msg}")

                # download readme
                download_readme_value = "False"
                source_folder_name = get_source_folder_name_from_zip_path(zip_path, source_repo)
                try:
                    readme_ok, _ = save_repo_readme(repo=source_repo, source_folder_name=source_folder_name,
                                                    readme_dir=readme_dir)
                    download_readme_value = "True" if readme_ok else "false"
                except Exception as e:
                    err_msg = str(e)[:100]
                    download_readme_value = f"error: {err_msg}"
                    print(f"failed to download README: {getattr(source_repo, 'full_name', '')} | {err_msg}")

                record = {"MD5": md5_value,
                          "project name": getattr(source_repo, "name", "") or "",
                          "source folder name": source_folder_name,
                          "url": repo_url,
                          "last push date": source_repo.pushed_at.date().isoformat() if source_repo.pushed_at else "",
                          "create date": source_repo.created_at.date().isoformat() if source_repo.created_at else "",
                          "clue": clue_value,
                          "delete": "",
                          "check author": "done",
                          "check fork": "",
                          "download readme": download_readme_value,
                          "mal_vs_ben": "",
                          "mal_vs_ben_confidence": "",
                          "win_vs_and": "",
                          "win_vs_and_confidence": ""}
                df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
                added_count += 1
                stats["added_records"] += 1
                existing_row_keys.add(dedup_key)

        df.at[idx, "check author"] = "done"
        stats["rows_marked_done"] += 1
        if added_count > 0:
            print(f"Added {added_count} new source repository records for row {idx}")
        df.to_csv(INPUT_CSV, index=False, encoding="utf-8-sig")

    # Every line has been processed
    df.to_csv(INPUT_CSV, index=False, encoding="utf-8-sig")
    print("Every row has been processed")
    stats["output_csv"] = INPUT_CSV
    return stats


def run(
    input_csv=None,
    download_dir=None,
    readme_dir=None,
    github_token=None,
    required_win_vs_and=None,
    max_contributors_per_repo=None,
    max_source_repos_per_user=None,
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
        "MAX_CONTRIBUTORS_PER_REPO": max_contributors_per_repo,
        "MAX_SOURCE_REPOS_PER_USER": max_source_repos_per_user,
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
