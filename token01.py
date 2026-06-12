from __future__ import annotations

import csv
from pathlib import Path

from model_predict_mal_vs_ben import predict_csv as predict_mal_vs_ben
from model_predict_win_vs_and import predict_csv as predict_win_vs_and
from util_filter import filter_samples
from util_keyword_search import search_repositories_for_keywords
from util_snowball_author import run as snowball_author
from util_snowball_forks import run as snowball_forks


PROJECT_ROOT = Path(__file__).resolve().parent

# TODO: ONE WEEK ONLY! 
# TODO: If you need more than one week, prepare about 3 GitHub tokens and run them one by one.
START_DATE = "2025-04-13"
END_DATE = "2025-04-19"

COLLECTION_DIR = PROJECT_ROOT / "collection_runs" / f"android_malware_{START_DATE}_to_{END_DATE}"
COLLECT_MALICIOUS_PROJECTS = True


#   "android_only"  -> keep only malicious Android projects
#   "all_malicious" -> keep all malicious projects
COLLECTION_MODE = "android_only"


TARGET_LANGUAGE = "Java"
GITHUB_TOKEN = ""
KEYWORD_FILE_PATH = PROJECT_ROOT / "keyword.txt"
ENABLE_SNOWBALL_EXPANSION = True
MAX_SNOWBALL_ROUNDS = 3
MAX_REPOS_PER_KEYWORD = None
SLEEP_SECONDS = 2.0
REQUEST_TIMEOUT = 120
SKIP_IF_SAME_FILENAME_EXISTS = True

MAL_VS_BEN_MODEL_PATH = PROJECT_ROOT / "model_mal_vs_ben.pkl"
WIN_VS_AND_MODEL_PATH = PROJECT_ROOT / "model_win_vs_and.pkl"



def ensure_collection_layout(base_dir: Path) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)

    csv_path = base_dir / "github_repo_search_results.csv"
    download_dir = base_dir / "downloaded_repos_zip"
    readme_dir = base_dir / "readme_files"

    download_dir.mkdir(parents=True, exist_ok=True)
    readme_dir.mkdir(parents=True, exist_ok=True)

    return {
        "base_dir": base_dir,
        "csv_path": csv_path,
        "download_dir": download_dir,
        "readme_dir": readme_dir,
    }


def validate_config():
    if not COLLECT_MALICIOUS_PROJECTS:
        raise ValueError("COLLECT_MALICIOUS_PROJECTS must be True for this pipeline.")

    if COLLECTION_MODE not in {"android_only", "all_malicious"}:
        raise ValueError("COLLECTION_MODE must be 'android_only' or 'all_malicious'.")

    if not KEYWORD_FILE_PATH.is_file():
        raise FileNotFoundError(f"Keyword file does not exist: {KEYWORD_FILE_PATH}")

    if not MAL_VS_BEN_MODEL_PATH.is_file():
        raise FileNotFoundError(f"mal_vs_ben model does not exist: {MAL_VS_BEN_MODEL_PATH}")

    if COLLECTION_MODE == "android_only" and not WIN_VS_AND_MODEL_PATH.is_file():
        raise FileNotFoundError(f"win_vs_and model does not exist: {WIN_VS_AND_MODEL_PATH}")


def summarize_csv(csv_path: Path) -> dict[str, int]:
    summary = {
        "total_rows": 0,
        "active_rows": 0,
        "deleted_rows": 0,
        "malicious_rows": 0,
        "benign_rows": 0,
        "android_rows": 0,
        "windows_rows": 0,
        "blank_mal_vs_ben": 0,
        "blank_win_vs_and": 0,
    }

    if not csv_path.is_file():
        return summary

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            summary["total_rows"] += 1

            delete_value = str(row.get("delete", "") or "").strip().lower()
            if delete_value.startswith("deleted"):
                summary["deleted_rows"] += 1
            else:
                summary["active_rows"] += 1

            mal_value = str(row.get("mal_vs_ben", "") or "").strip().lower()
            if mal_value == "malicious":
                summary["malicious_rows"] += 1
            elif mal_value == "benign":
                summary["benign_rows"] += 1
            elif mal_value == "":
                summary["blank_mal_vs_ben"] += 1

            platform_value = str(row.get("win_vs_and", "") or "").strip().lower()
            if platform_value == "android":
                summary["android_rows"] += 1
            elif platform_value == "windows":
                summary["windows_rows"] += 1
            elif platform_value == "":
                summary["blank_win_vs_and"] += 1

    return summary


def count_csv_rows(csv_path: Path) -> int:
    if not csv_path.is_file():
        return 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return sum(1 for _ in reader)


def print_summary(title: str, summary: dict[str, int]):
    print("\n" + "=" * 72)
    print(title)
    for key, value in summary.items():
        print(f"{key:20} = {value}")
    print("=" * 72)


def run_filter_and_prediction(paths: dict[str, Path]) -> dict[str, object]:
    filter_stats = filter_samples(
        csv_path=str(paths["csv_path"]),
        download_dir=str(paths["download_dir"]),
        readme_dir=str(paths["readme_dir"]),
        verbose=True,
        dry_run=False,
        write_back_every_row=True,
        reset_delete_column=False,
    )

    mal_stats = None
    if COLLECT_MALICIOUS_PROJECTS:
        mal_stats = predict_mal_vs_ben(
            model_path=str(MAL_VS_BEN_MODEL_PATH),
            csv_path=str(paths["csv_path"]),
            readme_dir=str(paths["readme_dir"]),
            download_dir=str(paths["download_dir"]),
            write_back_every_row=True,
        )

    platform_stats = None
    if COLLECTION_MODE == "android_only":
        platform_stats = predict_win_vs_and(
            model_path=str(WIN_VS_AND_MODEL_PATH),
            csv_path=str(paths["csv_path"]),
            readme_dir=str(paths["readme_dir"]),
            download_dir=str(paths["download_dir"]),
            write_back_every_row=True,
        )

    return {
        "filter": filter_stats,
        "mal_vs_ben": mal_stats,
        "win_vs_and": platform_stats,
    }


def run_snowball_round(round_index: int, paths: dict[str, Path]) -> dict[str, object]:
    print("\n" + "#" * 80)
    print(f"[SNOWBALL ROUND {round_index}] Start")

    required_platform = "android" if COLLECTION_MODE == "android_only" else None

    fork_stats = snowball_forks(
        input_csv=str(paths["csv_path"]),
        download_dir=str(paths["download_dir"]),
        readme_dir=str(paths["readme_dir"]),
        github_token=GITHUB_TOKEN,
        required_win_vs_and=required_platform,
        request_timeout=REQUEST_TIMEOUT,
        skip_if_same_filename_exists=SKIP_IF_SAME_FILENAME_EXISTS,
    )

    author_stats = snowball_author(
        input_csv=str(paths["csv_path"]),
        download_dir=str(paths["download_dir"]),
        readme_dir=str(paths["readme_dir"]),
        github_token=GITHUB_TOKEN,
        required_win_vs_and=required_platform,
        request_timeout=REQUEST_TIMEOUT,
        skip_if_same_filename_exists=SKIP_IF_SAME_FILENAME_EXISTS,
    )

    added_records = int(author_stats.get("added_records", 0)) + int(fork_stats.get("added_records", 0))
    print(f"[SNOWBALL ROUND {round_index}] added_records = {added_records}")

    return {
        "author": author_stats,
        "fork": fork_stats,
        "added_records": added_records,
    }


def main():
    validate_config()
    paths = ensure_collection_layout(COLLECTION_DIR)

    print("=" * 72)
    print("GitHub Malicious Project Collection")
    print(f"START_DATE              = {START_DATE}")
    print(f"END_DATE                = {END_DATE}")
    print(f"COLLECTION_DIR          = {paths['base_dir']}")
    print(f"COLLECT_MALICIOUS_ONLY  = {COLLECT_MALICIOUS_PROJECTS}")
    print(f"COLLECTION_MODE         = {COLLECTION_MODE}")
    print(f"TARGET_LANGUAGE         = {TARGET_LANGUAGE}")
    print(f"KEYWORD_FILE_PATH       = {KEYWORD_FILE_PATH}")
    print(f"HAS_GITHUB_TOKEN        = {'yes' if GITHUB_TOKEN.strip() else 'no'}")
    print(f"ENABLE_SNOWBALL         = {ENABLE_SNOWBALL_EXPANSION}")
    print(f"MAX_SNOWBALL_ROUNDS     = {MAX_SNOWBALL_ROUNDS}")
    print("=" * 72)

    print("\n" + "#" * 80)
    print("[INITIAL SEARCH] Start")
    search_records = search_repositories_for_keywords(
        keywords=None,
        keyword_file_path=str(KEYWORD_FILE_PATH),
        language="" if TARGET_LANGUAGE is None else TARGET_LANGUAGE,
        start_date=START_DATE,
        end_date=END_DATE,
        github_token=GITHUB_TOKEN,
        sort="updated",
        order="desc",
        max_repos_per_keyword=MAX_REPOS_PER_KEYWORD,
        sleep_seconds=SLEEP_SECONDS,
        verbose=True,
        download_repos=True,
        download_dir=str(paths["download_dir"]),
        skip_if_same_filename_exists=SKIP_IF_SAME_FILENAME_EXISTS,
        request_timeout=REQUEST_TIMEOUT,
        download_readme=True,
        readme_dir=str(paths["readme_dir"]),
        csv_path=str(paths["csv_path"]),
        init_csv_file=True,
    )
    print(f"[INITIAL SEARCH] records_written = {len(search_records)}")

    loop_rounds = []
    max_rounds = MAX_SNOWBALL_ROUNDS if ENABLE_SNOWBALL_EXPANSION else 1
    for round_index in range(1, max_rounds + 1):
        rows_before_round = count_csv_rows(paths["csv_path"])

        print("\n" + "#" * 80)
        print(f"[ROUND {round_index}] Step 2 + Step 3")
        step23_stats = run_filter_and_prediction(paths)

        print("\n" + "#" * 80)
        print(f"[ROUND {round_index}] Step 4 + Step 5")
        if ENABLE_SNOWBALL_EXPANSION:
            snowball_stats = run_snowball_round(round_index, paths)
        else:
            snowball_stats = {
                "fork": None,
                "author": None,
                "added_records": 0,
            }

        rows_after_round = count_csv_rows(paths["csv_path"])
        new_rows_this_round = rows_after_round - rows_before_round

        round_stats = {
            "round_index": round_index,
            "rows_before_round": rows_before_round,
            "rows_after_round": rows_after_round,
            "new_rows_this_round": new_rows_this_round,
            "step23": step23_stats,
            "snowball": snowball_stats,
        }
        loop_rounds.append(round_stats)

        print_summary(
            f"Summary After Round {round_index}",
            summarize_csv(paths["csv_path"]),
        )
        print(f"[ROUND {round_index}] new_rows_this_round = {new_rows_this_round}")

        if new_rows_this_round <= 0:
            print(f"[ROUND {round_index}] No new projects collected in this round; stop.")
            break

    final_summary = summarize_csv(paths["csv_path"])
    print_summary("Final Collection Summary", final_summary)

    print("\nCollection complete.")
    print(f"CSV: {paths['csv_path']}")
    print(f"ZIP directory: {paths['download_dir']}")
    print(f"README directory: {paths['readme_dir']}")

    return {
        "paths": {key: str(value) for key, value in paths.items()},
        "search_records": len(search_records),
        "rounds": loop_rounds,
        "final_summary": final_summary,
    }


if __name__ == "__main__":
    main()
