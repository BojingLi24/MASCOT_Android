from __future__ import annotations

import csv
from contextlib import contextmanager
import os
import pickle
import re
from pathlib import Path


MODEL_PATH = Path(os.environ.get("WIN_VS_AND_MODEL_PATH", "model_win_vs_and.pkl"))
CSV_PATH = Path(os.environ.get("WIN_VS_AND_CSV_PATH", "github_repo_search_results.csv"))
README_DIR = Path(os.environ.get("WIN_VS_AND_README_DIR", "readme_files"))
DOWNLOAD_DIR = Path(os.environ.get("WIN_VS_AND_DOWNLOAD_DIR", "downloaded_repos_zip"))
WRITE_BACK_EVERY_ROW = True


CONFIG_KEYS = [
    "MODEL_PATH",
    "CSV_PATH",
    "README_DIR",
    "DOWNLOAD_DIR",
    "WRITE_BACK_EVERY_ROW",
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


TARGET_COLUMN = "win_vs_and"
CONFIDENCE_COLUMN = "win_vs_and_confidence"
UPSTREAM_COLUMN = "mal_vs_ben"
UPSTREAM_REQUIRED_VALUE = "malicious"
LABEL_TEXT = {0: "windows", 1: "android",}
REJECT_TEXT = "rejected"
MISSING_TEXT = "missing file"


def load_model(model_path: Path):
    with open(model_path, "rb") as f:
        payload = pickle.load(f)

    clf = payload["clf"]
    vectorizer = payload["vectorizer"]
    config = payload.get("config", {})
    confidence_threshold = float(config.get("CONFIDENCE_THRESHOLD", 0.0))
    return clf, vectorizer, confidence_threshold, payload


def load_csv_rows(csv_path: Path):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return rows, fieldnames


def write_csv_rows(csv_path: Path, rows, fieldnames):
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_col_name(name: str) -> str:
    return re.sub(r"[\s_]+", "", (name or "").strip().lower())


def find_column(fieldnames, aliases):
    alias_set = {normalize_col_name(alias) for alias in aliases}
    for col in fieldnames:
        if normalize_col_name(col) in alias_set:
            return col
    return None


def is_blank(value) -> bool:
    return str(value or "").strip() == ""


def is_deleted_marker(value) -> bool:
    return str(value or "").strip().lower().startswith("deleted")


def is_truthy_readme_status(value) -> bool:
    v = str(value or "").strip().lower()
    return v == "true"


def find_readme_files(readme_dir: Path, source_folder_name: str) -> list[Path]:
    if not source_folder_name or not readme_dir.exists():
        return []

    files = []
    for path in readme_dir.iterdir():
        if path.is_file() and path.stem == source_folder_name:
            files.append(path)
    return sorted(files)


def find_zip_file(download_dir: Path, source_folder_name: str) -> Path | None:
    if not source_folder_name or not download_dir.exists():
        return None

    for path in download_dir.iterdir():
        if path.is_file() and path.suffix.lower() == ".zip" and path.stem == source_folder_name:
            return path
    return None


def resolve_readme_path(readme_dir: Path, source_folder_name: str) -> Path | None:
    matches = find_readme_files(readme_dir, source_folder_name)
    if not matches:
        return None

    if len(matches) > 1:
        print(f"[WARN] Multiple README files matched; using the first one: {source_folder_name} -> {matches[0]}")

    return matches[0]


def read_text_file(path: Path) -> str:
    # Read the original README directly as text without creating a temporary txt file.
    return path.read_text(encoding="utf-8", errors="ignore")


def label_to_text(label: int) -> str:
    return LABEL_TEXT[int(label)]


def extract_first_float(value) -> float:
    if hasattr(value, "tolist"):
        value = value.tolist()

    while isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("decision_scores is empty; cannot extract a score.")
        value = value[0]

    return float(value)


def predict_one_text(clf, vectorizer, text: str, confidence_threshold: float):
    X = vectorizer.transform([text])

    y_pred = int(clf.predict(X)[0])
    decision_scores = clf.decision_function(X)
    score = extract_first_float(decision_scores)

    if abs(score) < confidence_threshold:
        return REJECT_TEXT, score, True

    return label_to_text(y_pred), score, False


def ensure_column(rows, fieldnames, column_name: str):
    if column_name not in fieldnames:
        fieldnames.append(column_name)
        for row in rows:
            row[column_name] = ""
    return column_name


def delete_file(path: Path) -> bool:
    try:
        if not path.exists():
            print(f"[SKIP] File does not exist: {path}")
            return False

        path.unlink()
        print(f"[DELETED] {path}")
        return True

    except Exception as e:
        print(f"[ERROR] Failed to delete: {path} | {e}")
        return False


def cleanup_artifacts(result_text: str, source_folder_name: str):
    zip_removed_count = 0
    readme_removed_count = 0
    should_mark_deleted = False

    if result_text in {MISSING_TEXT, "windows", REJECT_TEXT}:
        zip_file = find_zip_file(DOWNLOAD_DIR, source_folder_name)
        if zip_file is not None and delete_file(zip_file):
            zip_removed_count += 1
        zip_cleared = find_zip_file(DOWNLOAD_DIR, source_folder_name) is None
    else:
        zip_cleared = False

    if result_text == "windows":
        readme_files = find_readme_files(README_DIR, source_folder_name)
        for readme_file in readme_files:
            if delete_file(readme_file):
                readme_removed_count += 1
        readme_cleared = len(find_readme_files(README_DIR, source_folder_name)) == 0
        should_mark_deleted = zip_cleared and readme_cleared
    elif result_text in {MISSING_TEXT, REJECT_TEXT}:
        should_mark_deleted = zip_cleared

    return zip_removed_count, readme_removed_count, should_mark_deleted


def _run_impl():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file does not exist: {MODEL_PATH}")
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {CSV_PATH}")

    clf, vectorizer, confidence_threshold, payload = load_model(MODEL_PATH)
    print(f"Model path: {MODEL_PATH}")
    print(f"CSV path: {CSV_PATH}")
    print(f"README directory: {README_DIR}")
    print(f"ZIP directory: {DOWNLOAD_DIR}")
    print(f"CONFIDENCE_THRESHOLD in model = {confidence_threshold}")

    best_seed = payload.get("best_seed")
    if best_seed is not None:
        print(f"best_seed = {best_seed}")

    rows, fieldnames = load_csv_rows(CSV_PATH)
    target_col = ensure_column(rows, fieldnames, TARGET_COLUMN)
    confidence_col = ensure_column(rows, fieldnames, CONFIDENCE_COLUMN)
    delete_col = ensure_column(rows, fieldnames, "delete")
    source_col = find_column(fieldnames, ["source folder name", "source_folder_name"])
    download_readme_col = find_column(fieldnames, ["download readme", "download_readme"])
    upstream_col = find_column(fieldnames, [UPSTREAM_COLUMN])

    if source_col is None:
        raise ValueError("CSV is missing the source folder name column")
    if upstream_col is None:
        raise ValueError(f"CSV is missing the {UPSTREAM_COLUMN} column")

    pending_indices = [
        idx
        for idx, row in enumerate(rows)
        if is_blank(row.get(target_col, ""))
        and not is_deleted_marker(row.get(delete_col, ""))
        and str(row.get(upstream_col, "") or "").strip().lower() == UPSTREAM_REQUIRED_VALUE
    ]
    skipped_non_target = sum(
        1
        for row in rows
        if is_blank(row.get(target_col, ""))
        and not is_deleted_marker(row.get(delete_col, ""))
        and str(row.get(upstream_col, "") or "").strip().lower() != UPSTREAM_REQUIRED_VALUE
    )
    skipped_deleted = sum(
        1
        for row in rows
        if is_blank(row.get(target_col, ""))
        and is_deleted_marker(row.get(delete_col, ""))
    )

    print(f"Pending rows = {len(pending_indices)}")
    print(f"Blank rows skipped because {UPSTREAM_COLUMN}!={UPSTREAM_REQUIRED_VALUE} = {skipped_non_target}")
    print(f"Blank rows skipped because delete is marked = {skipped_deleted}")

    if not pending_indices:
        print(f"There are no blank {TARGET_COLUMN} rows to fill for {UPSTREAM_REQUIRED_VALUE} samples.")
        return {
            "pending": 0,
            "missing": 0,
            "windows": 0,
            "android": 0,
            "rejected": 0,
            "zip_removed": 0,
            "readme_removed": 0,
            "delete_marked": 0,
            "skipped_non_target": skipped_non_target,
            "skipped_deleted": skipped_deleted,
            "csv_path": str(CSV_PATH),
        }

    stats = {
        "pending": len(pending_indices),
        "missing": 0,
        "windows": 0,
        "android": 0,
        "rejected": 0,
        "zip_removed": 0,
        "readme_removed": 0,
        "delete_marked": 0,
        "skipped_deleted": skipped_deleted,
    }

    for row_idx in pending_indices:
        row = rows[row_idx]
        source_folder_name = str(row.get(source_col, "") or "").strip()
        download_readme_status = row.get(download_readme_col, "") if download_readme_col else ""
        result_text = ""
        confidence_text = ""

        if download_readme_col and not is_truthy_readme_status(download_readme_status):
            result_text = MISSING_TEXT
        else:
            readme_path = resolve_readme_path(README_DIR, source_folder_name)
            if readme_path is None:
                result_text = MISSING_TEXT
            else:
                try:
                    text = read_text_file(readme_path)
                    result_text, score, _rejected = predict_one_text(
                        clf=clf,
                        vectorizer=vectorizer,
                        text=text,
                        confidence_threshold=confidence_threshold,
                    )
                    confidence_text = f"{abs(score):.6f}"
                except Exception as e:
                    result_text = MISSING_TEXT
                    print(f"[ERROR] Failed to read README or run prediction: {readme_path} | {e}")

        row[target_col] = result_text
        row[confidence_col] = confidence_text
        zip_removed_count, readme_removed_count, should_mark_deleted = cleanup_artifacts(
            result_text=result_text,
            source_folder_name=source_folder_name,
        )

        stats["zip_removed"] += zip_removed_count
        stats["readme_removed"] += readme_removed_count
        if should_mark_deleted:
            row[delete_col] = "deleted"
            stats["delete_marked"] += 1

        if result_text == MISSING_TEXT:
            stats["missing"] += 1
        elif result_text == "windows":
            stats["windows"] += 1
        elif result_text == "android":
            stats["android"] += 1
        elif result_text == REJECT_TEXT:
            stats["rejected"] += 1

        if WRITE_BACK_EVERY_ROW:
            write_csv_rows(CSV_PATH, rows, fieldnames)

        repo_url = str(row.get("url", "") or "").strip()
        if confidence_text:
            print(
                f"[ROW {row_idx + 1}] {source_folder_name} | {repo_url} | "
                f"prediction={result_text} | confidence={confidence_text}"
            )
        else:
            print(f"[ROW {row_idx + 1}] {source_folder_name} | {repo_url} | prediction={result_text}")

    if not WRITE_BACK_EVERY_ROW:
        write_csv_rows(CSV_PATH, rows, fieldnames)

    print("-" * 60)
    print(f"Pending total = {stats['pending']}")
    print(f"Missing       = {stats['missing']}")
    print(f"Windows       = {stats['windows']}")
    print(f"Android       = {stats['android']}")
    print(f"Rejected      = {stats['rejected']}")
    print(f"Deleted zip   = {stats['zip_removed']}")
    print(f"Deleted readme= {stats['readme_removed']}")
    print(f"Marked deleted= {stats['delete_marked']}")
    print(f"Skipped delete= {stats['skipped_deleted']}")
    print(f"Results written back to: {CSV_PATH}")
    stats["skipped_non_target"] = skipped_non_target
    stats["csv_path"] = str(CSV_PATH)
    return stats


def predict_csv(
    model_path=None,
    csv_path=None,
    readme_dir=None,
    download_dir=None,
    write_back_every_row=None,
):
    overrides = {
        "MODEL_PATH": Path(model_path) if model_path is not None else None,
        "CSV_PATH": Path(csv_path) if csv_path is not None else None,
        "README_DIR": Path(readme_dir) if readme_dir is not None else None,
        "DOWNLOAD_DIR": Path(download_dir) if download_dir is not None else None,
        "WRITE_BACK_EVERY_ROW": write_back_every_row,
    }
    with temporary_config(overrides):
        return _run_impl()


def run(**kwargs):
    return predict_csv(**kwargs)


def main():
    predict_csv()


if __name__ == "__main__":
    main()
