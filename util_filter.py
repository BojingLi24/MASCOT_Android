# -*- coding: utf-8 -*-

from __future__ import annotations
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CSV_PATH = "github_repo_search_results.csv"
DOWNLOAD_DIR = "./downloaded_repos_zip"
README_DIR = "./readme_files"
DRY_RUN = False


def load_csv_rows(csv_path):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return rows, fieldnames


def normalize_col_name(name):
    return re.sub(r"[\s_]+", "", (name or "").strip().lower())


def find_column(fieldnames, aliases):
    alias_set = {normalize_col_name(a) for a in aliases}
    for col in fieldnames:
        if normalize_col_name(col) in alias_set:
            return col
    return None


def write_csv_rows(csv_path, rows, fieldnames):
    try:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except Exception as e:
        print(f"[ERROR] Failed to write CSV: {csv_path} | {e}")
        raise


def normalize_md5(md5_value):
    return (md5_value or "").strip().lower()


def is_truthy_readme_status(value):
    v = (value or "").strip().lower()
    if v == "true" or v == "True":
        return True
    if v == "false" or v == "False":
        return False
    if v == "error" or v.startswith("error:"):
        return False
    return False


def find_readme_files(readme_dir, source_folder_name):
    if not source_folder_name or not readme_dir.exists():
        return []
    files: List[Path] = []
    for p in readme_dir.iterdir():
        if p.is_file() and p.stem == source_folder_name:
            files.append(p)
    return files


def find_zip_file(download_dir, source_folder_name):
    if not source_folder_name or not download_dir.exists():
        return None
    for p in download_dir.iterdir():
        if p.is_file() and p.suffix.lower() == ".zip" and p.stem == source_folder_name:
            return p
    return None


def is_deleted_marker(value):
    return str(value or "").strip().lower().startswith("deleted")


def has_earlier_kept_reference(rows, source_col, delete_col, current_index, source_folder_name):
    if not source_folder_name:
        return False

    for row in rows[:current_index]:
        if (row.get(source_col) or "").strip() != source_folder_name:
            continue
        if not is_deleted_marker(row.get(delete_col, "")):
            return True
    return False


def delete_file(path, dry_run, verbose=True):
    try:
        if not path.exists():
            if verbose:
                print(f"[SKIP] File does not exist: {path}")
            return False

        if dry_run:
            if verbose:
                print(f"[DRY-RUN] delete: {path}")
            return True

        path.unlink()
        if verbose:
            print(f"[DELETED] {path}")
        return True

    except Exception as e:
        if verbose:
            print(f"[ERROR] Failed to delete: {path} | {e}")
        return False


def filter_samples(
    csv_path=CSV_PATH,
    download_dir=DOWNLOAD_DIR,
    readme_dir=README_DIR,
    verbose=True,
    dry_run=DRY_RUN,
    write_back_every_row=True,
    reset_delete_column=False,
):
    csv_path_obj = Path(csv_path)
    readme_dir_obj = Path(readme_dir)
    download_dir_obj = Path(download_dir)
    if not csv_path_obj.exists():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path_obj}")

    rows, fieldnames = load_csv_rows(csv_path_obj)
    md5_col = find_column(fieldnames, ["MD5"])
    source_col = find_column(fieldnames, ["source folder name", "source_folder_name"])
    delete_col = find_column(fieldnames, ["delete"])
    download_readme_col = find_column(fieldnames, ["download readme", "download_readme"])

    if md5_col is None:
        raise ValueError("CSV is missing the MD5 column")
    if source_col is None:
        raise ValueError("CSV is missing the source folder name column")
    if delete_col is None:
        delete_col = "delete"
        fieldnames.append(delete_col)
    elif reset_delete_column:
        for row in rows:
            row[delete_col] = ""

    stats = {"total_rows": len(rows),
             "deleted_same_md5": 0,
             "deleted_no_readme": 0,
             "zip_removed": 0,
             "readme_removed": 0,
             "shared_artifacts_preserved": 0}

    seen_md5 = set()
    using_download_readme_col = True if download_readme_col else False
    if using_download_readme_col:
        if verbose:
            print(f"[INFO] Using CSV column '{download_readme_col}' to detect no readme")
    else:
        if verbose:
            print("[WARN] CSV does not contain 'download readme'; falling back to README file existence")

    for idx, row in enumerate(rows, start=1):
        source_folder_name = (row.get(source_col) or "").strip()
        md5_value = normalize_md5(row.get(md5_col) or "")
        reason = ""
        shared_artifacts_in_use = has_earlier_kept_reference(
            rows=rows,
            source_col=source_col,
            delete_col=delete_col,
            current_index=idx - 1,
            source_folder_name=source_folder_name,
        )

        if md5_value and md5_value in seen_md5:
            reason = "deleted, same MD5"
            if shared_artifacts_in_use:
                stats["shared_artifacts_preserved"] += 1
                if verbose:
                    print(f"[KEEP FILES] Shared artifacts still referenced by an earlier kept row: {source_folder_name}")
            else:
                readme_files = find_readme_files(readme_dir_obj, source_folder_name)
                for readme_file in readme_files:
                    if delete_file(readme_file, dry_run=dry_run, verbose=verbose):
                        stats["readme_removed"] += 1

                zip_file = find_zip_file(download_dir_obj, source_folder_name)
                if zip_file and delete_file(zip_file, dry_run=dry_run, verbose=verbose):
                    stats["zip_removed"] += 1

            stats["deleted_same_md5"] += 1

        else:
            if md5_value:
                seen_md5.add(md5_value)

            no_readme = False
            if using_download_readme_col:
                status_value = row.get(download_readme_col) or ""
                no_readme = not is_truthy_readme_status(status_value)
            else:
                readme_files = find_readme_files(readme_dir_obj, source_folder_name)
                no_readme = len(readme_files) == 0

            if no_readme:
                reason = "deleted, no readme"
                if shared_artifacts_in_use:
                    stats["shared_artifacts_preserved"] += 1
                    if verbose:
                        print(f"[KEEP FILES] Shared artifacts still referenced by an earlier kept row: {source_folder_name}")
                else:
                    zip_file = find_zip_file(download_dir_obj, source_folder_name)
                    if zip_file and delete_file(zip_file, dry_run=dry_run, verbose=verbose):
                        stats["zip_removed"] += 1
                stats["deleted_no_readme"] += 1

        if reason:
            row[delete_col] = reason
            if verbose:
                print(f"[ROW {idx}] {source_folder_name} -> {reason}")

        if write_back_every_row and not dry_run:
            try:
                write_csv_rows(csv_path_obj, rows, fieldnames)
                if verbose:
                    print(f"[INFO] CSV written back: {csv_path_obj}")
            except Exception as e:
                if verbose:
                    print(f"[ERROR] Failed to write CSV back: {csv_path_obj} | {e}")

    if not write_back_every_row and not dry_run:
        write_csv_rows(csv_path_obj, rows, fieldnames)
        if verbose:
            print(f"[INFO] CSV written back: {csv_path_obj}")

    stats["csv_path"] = str(csv_path_obj)
    stats["dry_run"] = bool(dry_run)
    stats["reset_delete_column"] = bool(reset_delete_column)

    if verbose:
        print("=" * 72)
        print("Filtering complete")
        print(f"total_rows       = {stats['total_rows']}")
        print(f"deleted_same_md5 = {stats['deleted_same_md5']}")
        print(f"deleted_no_readme= {stats['deleted_no_readme']}")
        print(f"zip_removed      = {stats['zip_removed']}")
        print(f"readme_removed   = {stats['readme_removed']}")
        print(f"shared_kept      = {stats['shared_artifacts_preserved']}")
        print("=" * 72)

    return stats


def filter_samples_with_config(config):
    config = config or {}
    return filter_samples(
        csv_path=config.get("CSV_PATH", CSV_PATH),
        download_dir=config.get("DOWNLOAD_DIR", DOWNLOAD_DIR),
        readme_dir=config.get("README_DIR", README_DIR),
        verbose=config.get("VERBOSE", True),
        dry_run=config.get("DRY_RUN", DRY_RUN),
        write_back_every_row=config.get("WRITE_BACK_EVERY_ROW", True),
        reset_delete_column=config.get("RESET_DELETE_COLUMN", False),
    )


def run(**kwargs):
    return filter_samples(**kwargs)


def main():
    filter_samples(
        csv_path=CSV_PATH,
        download_dir=DOWNLOAD_DIR,
        readme_dir=README_DIR,
        verbose=True,
        dry_run=DRY_RUN,
        write_back_every_row=True,
        reset_delete_column=True,
    )

if __name__ == "__main__":
    main()
