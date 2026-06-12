import time
import csv
from contextlib import contextmanager
import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC



#TODO: Please unzip this txt folder before using it
BASE_DIR = Path(__file__).resolve().parent
TXT_DIR = BASE_DIR / "model_dataset" / "win_vs_and"
LABEL_CSV = BASE_DIR / "model_dataset" / "labels_win_vs_and.csv"

NGRAM_MIN = 2
NGRAM_MAX = 10
MIN_DF = 2
MAX_DF = 0.95
MAX_FEATURES = None
TEST_SIZE = 0.2
SEED_START = 1
SEED_END = 10
PRINT_CONFUSION = False
CONFIDENCE_THRESHOLD = 0.0


PREDICTION_CSV_DIR = BASE_DIR
CONTENT_PREVIEW_CHARS = 200

# Save the best model chosen by ACC
# If a threshold is applied, count rejected samples as errors.
SAVE_MODEL = True
BEST_MODEL_PATH = PREDICTION_CSV_DIR / "model_win_vs_and.pkl"



CONFIG_KEYS = [
    "TXT_DIR",
    "LABEL_CSV",
    "NGRAM_MIN",
    "NGRAM_MAX",
    "MIN_DF",
    "MAX_DF",
    "MAX_FEATURES",
    "TEST_SIZE",
    "SEED_START",
    "SEED_END",
    "PRINT_CONFUSION",
    "CONFIDENCE_THRESHOLD",
    "PREDICTION_CSV_DIR",
    "CONTENT_PREVIEW_CHARS",
    "SAVE_MODEL",
    "BEST_MODEL_PATH",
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


LABEL_TEXT = {
    0: "windows",
    1: "android",
}
REJECT_TEXT = "rejected"


def make_visible(s: str) -> str:
    """
    Replace invisible characters with readable markers:
      ' '  -> (sp)
      '\t' -> (tab)
      '\n' -> \\n
      '\r' -> \\r
      other control characters -> \\xHH
    """
    out = []
    for ch in s:
        o = ord(ch)
        if ch == " ":
            out.append("(sp)")
        elif ch == "\t":
            out.append("(tab)")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif 0 <= o < 32 or o == 127:
            out.append(f"\\x{o:02x}")
        else:
            out.append(ch)
    return "".join(out)


def top_pos_neg_features_binary(clf: LinearSVC, vec: TfidfVectorizer, top_k: int = 20):
    """
    Only applies to binary LinearSVC (coef_ shape = (1, n_features)).
    Returns:
      pos: list[(feature, weight)] with the largest weights (leans toward class=1=android)
      neg: list[(feature, weight)] with the smallest weights (leans toward class=0=windows)
    """
    coef = clf.coef_
    if coef.shape[0] != 1:
        raise ValueError(f"Expected binary LinearSVC with coef_.shape[0]==1, got {coef.shape}")

    feat_names = vec.get_feature_names_out()
    w = coef[0]

    pos_idx = np.argsort(w)[::-1][:top_k]
    pos = [(feat_names[i], float(w[i])) for i in pos_idx]

    neg_idx = np.argsort(w)[:top_k]
    neg = [(feat_names[i], float(w[i])) for i in neg_idx]

    return pos, neg


def print_pos_neg_features(pos, neg, top_k: int = 20, prefix: str = ""):
    p = (prefix + " ") if prefix else ""

    print(f"{p}Top-{top_k} POS features (push to 1=android)")
    for rank, (feat, w) in enumerate(pos, 1):
        vis = make_visible(feat)
        print(f"{p}  +#{rank:02d}  {feat!r}  ({vis})  w={w:+.6f}")
    print()

    print(f"{p}Top-{top_k} NEG features (push to 0=windows)")
    for rank, (feat, w) in enumerate(neg, 1):
        vis = make_visible(feat)
        print(f"{p}  -#{rank:02d}  {feat!r}  ({vis})  w={w:+.6f}")
    print()


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0



def f1_from_pr(precision: float, recall: float) -> float:
    return safe_div(2.0 * precision * recall, precision + recall)



def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, rejected_mask: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    rejected_mask = np.asarray(rejected_mask, dtype=bool)

    accepted_mask = ~rejected_mask

    tn = int(np.sum((y_true == 0) & accepted_mask & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & accepted_mask & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & accepted_mask & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & accepted_mask & (y_pred == 1)))

    rejected_benign = int(np.sum((y_true == 0) & rejected_mask))
    rejected_malicious = int(np.sum((y_true == 1) & rejected_mask))
    rejected_total = int(np.sum(rejected_mask))

    n_total = int(len(y_true))
    n_accepted = int(np.sum(accepted_mask))

    accuracy = safe_div(tp + tn, n_total)
    accepted_accuracy = safe_div(tp + tn, n_accepted)
    coverage = safe_div(n_accepted, n_total)

    precision_1 = safe_div(tp, tp + fp)
    recall_1 = safe_div(tp, tp + fn + rejected_malicious)
    f1_1 = f1_from_pr(precision_1, recall_1)

    precision_0 = safe_div(tn, tn + fn)
    recall_0 = safe_div(tn, tn + fp + rejected_benign)
    f1_0 = f1_from_pr(precision_0, recall_0)

    precision_macro = (precision_0 + precision_1) / 2.0
    recall_macro = (recall_0 + recall_1) / 2.0
    f1_macro = (f1_0 + f1_1) / 2.0

    fpr = safe_div(fp, tn + fp + rejected_benign)

    out = {
        "accuracy": float(accuracy),
        "accepted_accuracy": float(accepted_accuracy),
        "coverage": float(coverage),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "fpr": float(fpr),
        "labels_order_for_cm": [0, 1],
        "accepted_confusion_matrix": [[tn, fp], [fn, tp]],
        "rejected_total": rejected_total,
        "rejected_benign": rejected_benign,
        "rejected_malicious": rejected_malicious,
    }
    return out



def print_metrics(m: dict, prefix: str = ""):
    p = (prefix + " ") if prefix else ""
    print(f"{p}Accuracy (reject=wrong) = {m['accuracy']:.4f}")
    print(f"{p}Accepted Accuracy       = {m['accepted_accuracy']:.4f}")
    print(f"{p}Coverage                = {m['coverage']:.4f}")
    print(f"{p}Precision (macro)       = {m['precision_macro']:.4f}")
    print(f"{p}Recall (macro)          = {m['recall_macro']:.4f}")
    print(f"{p}F1 (macro)              = {m['f1_macro']:.4f}")
    print(f"{p}FPR                     = {m['fpr']:.4f}")
    print(f"{p}Rejected total          = {m['rejected_total']}")
    print(f"{p}Rejected windows        = {m['rejected_benign']}")
    print(f"{p}Rejected android        = {m['rejected_malicious']}")

    print(f"{p}Labels (accepted CM order) = {m['labels_order_for_cm']}")
    print(f"{p}Accepted Confusion Matrix  =")
    for row in m["accepted_confusion_matrix"]:
        print(f"{p}  {row}")



def read_labels(csv_path: Path):
    rows = []
    with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            s = (r["sample"] or "").strip()
            y = (r["label"] or "").strip()
            if s == "":
                raise ValueError("Empty sample name in CSV.")
            rows.append((s, int(y)))
    return rows



def resolve_txt_path(txt_dir: Path, sample: str) -> Path:
    sample = sample.strip()
    if sample == "":
        raise ValueError("Empty sample name in CSV.")
    txt_path = txt_dir / f"{sample}.txt"
    if not txt_path.is_file():
        raise FileNotFoundError(f"Missing txt file: {txt_path}")
    return txt_path



def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")



def load_dataset(txt_dir: Path, label_csv: Path):
    items = read_labels(label_csv)

    sample_names = []
    y = []
    texts = []

    for sample, label in items:
        txt_path = resolve_txt_path(txt_dir, sample)
        text = load_text(txt_path)
        sample_names.append(txt_path.name)  # e.g. m001.txt
        y.append(label)
        texts.append(text)

    return sample_names, np.asarray(y, dtype=np.int64), texts



def label_to_text(label: int) -> str:
    return LABEL_TEXT[int(label)]



def sanitize_preview(text: str, max_chars: int) -> str:
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + " ..."



def save_prediction_csv(
    csv_path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    decision_scores: np.ndarray,
    rejected_mask: np.ndarray,
    texts: list[str],
):
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "true_label",
            "predicted_label",
            "confidence_score",
            "is_correct",
            "content",
        ])

        for true_label, pred_label, score, rejected, text in zip(
            y_true, y_pred, decision_scores, rejected_mask, texts
        ):
            if rejected:
                pred_text = REJECT_TEXT
                is_correct = False
            else:
                pred_text = label_to_text(pred_label)
                is_correct = bool(pred_label == true_label)

            writer.writerow([
                label_to_text(true_label),
                pred_text,
                float(score),
                is_correct,
                sanitize_preview(text, CONTENT_PREVIEW_CHARS),
            ])



def run_one_seed(seed: int, sample_names: list[str], y: np.ndarray, texts: list[str]):
    idx = np.arange(len(texts))

    idx_train, idx_test = train_test_split(
        idx,
        test_size=TEST_SIZE,
        random_state=seed,
        stratify=y,
    )

    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(NGRAM_MIN, NGRAM_MAX),
        lowercase=False,
        min_df=MIN_DF,
        max_df=MAX_DF,
        max_features=MAX_FEATURES,
        dtype=np.float32,
        norm="l2",
    )

    X_train = vec.fit_transform([texts[i] for i in idx_train])
    X_test = vec.transform([texts[i] for i in idx_test])

    y_train = y[idx_train]
    y_test = y[idx_test]

    clf = LinearSVC(random_state=seed)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    decision_scores = clf.decision_function(X_test)
    decision_scores = np.asarray(decision_scores, dtype=np.float64).reshape(-1)

    # Use abs(score) to detect low-confidence predictions.
    rejected_mask = np.abs(decision_scores) < CONFIDENCE_THRESHOLD

    test_texts = [texts[i] for i in idx_test]
    test_sample_names = [sample_names[i] for i in idx_test]

    csv_path = PREDICTION_CSV_DIR / f"seed_{seed:03d}_predictions.csv"
    save_prediction_csv(
        csv_path=csv_path,
        y_true=y_test,
        y_pred=y_pred,
        decision_scores=decision_scores,
        rejected_mask=rejected_mask,
        texts=test_texts,
    )

    metrics = compute_metrics(y_test, y_pred, rejected_mask)
    top_pos, top_neg = top_pos_neg_features_binary(clf, vec, top_k=20)

    return {
        "metrics": metrics,
        "vocab_size": X_train.shape[1],
        "top_pos": top_pos,
        "top_neg": top_neg,
        "clf": clf,
        "vec": vec,
        "prediction_csv": csv_path,
        "test_size": len(idx_test),
        "accepted_size": int(np.sum(~rejected_mask)),
        "rejected_size": int(np.sum(rejected_mask)),
        "test_sample_names": test_sample_names,
    }



def save_best_model(save_path: Path, clf: LinearSVC, vec: TfidfVectorizer, seed: int, metrics: dict):
    save_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "clf": clf,
        "vectorizer": vec,
        "best_seed": seed,
        "best_metrics": metrics,
        "config": {
            "NGRAM_MIN": NGRAM_MIN,
            "NGRAM_MAX": NGRAM_MAX,
            "MIN_DF": MIN_DF,
            "MAX_DF": MAX_DF,
            "MAX_FEATURES": MAX_FEATURES,
            "TEST_SIZE": TEST_SIZE,
            "SEED_START": SEED_START,
            "SEED_END": SEED_END,
            "analyzer": "char",
            "CONFIDENCE_THRESHOLD": CONFIDENCE_THRESHOLD,
            "CONTENT_PREVIEW_CHARS": CONTENT_PREVIEW_CHARS,
            "SAVE_MODEL": SAVE_MODEL,
        },
    }

    with open(save_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"Saved best-ACC model to: {save_path.resolve()}")



def _run_impl():
    t0 = time.perf_counter()

    sample_names, y, texts = load_dataset(TXT_DIR, LABEL_CSV)
    n_samples = len(texts)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    print(f"Loaded samples = {n_samples} (pos={n_pos}, neg={n_neg})")
    print(
        f"TF-IDF char ngram = [{NGRAM_MIN}, {NGRAM_MAX}], "
        f"min_df={MIN_DF}, max_df={MAX_DF}, max_features={MAX_FEATURES}"
    )
    print(f"Test size = {TEST_SIZE}")
    print(f"Confidence threshold(abs(score)) = {CONFIDENCE_THRESHOLD}")
    print(f"Prediction CSV dir = {PREDICTION_CSV_DIR}")
    print(f"Save model = {SAVE_MODEL}")
    print("-" * 60)

    results = []  

    best_acc = -1.0
    best_seed = None
    best_metrics = None
    best_clf = None
    best_vec = None
    best_vocab_size = None

    for seed in range(SEED_START, SEED_END + 1):
        start = time.perf_counter()
        out = run_one_seed(seed, sample_names, y, texts)
        metrics = out["metrics"]
        vocab_size = out["vocab_size"]
        top_pos = out["top_pos"]
        top_neg = out["top_neg"]
        clf = out["clf"]
        vec = out["vec"]
        dt = time.perf_counter() - start

        print(
            f"[seed={seed:3d}] "
            f"acc={metrics['accuracy']:.4f} "
            f"accepted_acc={metrics['accepted_accuracy']:.4f} "
            f"coverage={metrics['coverage']:.4f} "
            f"f1_macro={metrics['f1_macro']:.4f} "
            f"p_macro={metrics['precision_macro']:.4f} "
            f"r_macro={metrics['recall_macro']:.4f} "
            f"fpr={metrics['fpr']:.4f} "
            f"| rejected={metrics['rejected_total']} "
            f"| vocab={vocab_size} | time={dt:.2f}s"
        )
        print(f"[seed={seed:3d}] prediction_csv={out['prediction_csv']}")
        print_pos_neg_features(top_pos, top_neg, top_k=20, prefix=f"[seed={seed:3d}]")

        if PRINT_CONFUSION:
            print_metrics(metrics, prefix="[Test]")

        results.append({
            "seed": seed,
            "metrics": metrics,
            "vocab_size": vocab_size,
            "prediction_csv": out["prediction_csv"],
        })

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_seed = seed
            best_metrics = metrics
            best_clf = clf
            best_vec = vec
            best_vocab_size = vocab_size

    accs = np.array([r["metrics"]["accuracy"] for r in results], dtype=np.float64)
    accepted_accs = np.array([r["metrics"]["accepted_accuracy"] for r in results], dtype=np.float64)
    coverages = np.array([r["metrics"]["coverage"] for r in results], dtype=np.float64)
    f1s = np.array([r["metrics"]["f1_macro"] for r in results], dtype=np.float64)
    fprs = np.array([r["metrics"]["fpr"] for r in results], dtype=np.float64)
    rejected_counts = np.array([r["metrics"]["rejected_total"] for r in results], dtype=np.int64)

    best_acc_i = int(np.argmax(accs))
    worst_acc_i = int(np.argmin(accs))
    best_f1_i = int(np.argmax(f1s))
    worst_f1_i = int(np.argmin(f1s))

    print("-" * 60)
    print(f"Seeds: {SEED_START}..{SEED_END} (N={len(results)})")

    print(
        f"Accuracy(reject=wrong): mean={accs.mean():.4f}, std={accs.std(ddof=1):.4f}, "
        f"min={accs.min():.4f}, max={accs.max():.4f}"
    )
    print(
        f"Accepted Accuracy: mean={accepted_accs.mean():.4f}, std={accepted_accs.std(ddof=1):.4f}, "
        f"min={accepted_accs.min():.4f}, max={accepted_accs.max():.4f}"
    )
    print(
        f"Coverage: mean={coverages.mean():.4f}, std={coverages.std(ddof=1):.4f}, "
        f"min={coverages.min():.4f}, max={coverages.max():.4f}"
    )
    print(
        f"F1_macro: mean={f1s.mean():.4f}, std={f1s.std(ddof=1):.4f}, "
        f"min={f1s.min():.4f}, max={f1s.max():.4f}"
    )
    print(
        f"FPR: mean={fprs.mean():.4f}, std={fprs.std(ddof=1):.4f}, "
        f"min={fprs.min():.4f}, max={fprs.max():.4f}"
    )
    print(
        f"Rejected count: mean={rejected_counts.mean():.1f}, std={rejected_counts.std(ddof=1):.1f}, "
        f"min={rejected_counts.min()}, max={rejected_counts.max()}"
    )

    vocab_sizes = np.array([r["vocab_size"] for r in results], dtype=np.int64)
    print(
        f"Vocab size: mean={vocab_sizes.mean():.1f}, std={vocab_sizes.std(ddof=1):.1f}, "
        f"min={vocab_sizes.min()}, max={vocab_sizes.max()}"
    )
    print(
        f"Best(acc): seed={results[best_acc_i]['seed']}, "
        f"acc={results[best_acc_i]['metrics']['accuracy']:.4f}, "
        f"accepted_acc={results[best_acc_i]['metrics']['accepted_accuracy']:.4f}, "
        f"coverage={results[best_acc_i]['metrics']['coverage']:.4f}, "
        f"f1={results[best_acc_i]['metrics']['f1_macro']:.4f}, "
        f"fpr={results[best_acc_i]['metrics']['fpr']:.4f}, "
        f"rejected={results[best_acc_i]['metrics']['rejected_total']}, "
        f"vocab={results[best_acc_i]['vocab_size']}"
    )
    print(
        f"Worst(acc): seed={results[worst_acc_i]['seed']}, "
        f"acc={results[worst_acc_i]['metrics']['accuracy']:.4f}, "
        f"accepted_acc={results[worst_acc_i]['metrics']['accepted_accuracy']:.4f}, "
        f"coverage={results[worst_acc_i]['metrics']['coverage']:.4f}, "
        f"f1={results[worst_acc_i]['metrics']['f1_macro']:.4f}, "
        f"fpr={results[worst_acc_i]['metrics']['fpr']:.4f}, "
        f"rejected={results[worst_acc_i]['metrics']['rejected_total']}, "
        f"vocab={results[worst_acc_i]['vocab_size']}"
    )

    print(
        f"Best(f1): seed={results[best_f1_i]['seed']}, "
        f"acc={results[best_f1_i]['metrics']['accuracy']:.4f}, "
        f"accepted_acc={results[best_f1_i]['metrics']['accepted_accuracy']:.4f}, "
        f"coverage={results[best_f1_i]['metrics']['coverage']:.4f}, "
        f"f1={results[best_f1_i]['metrics']['f1_macro']:.4f}, "
        f"fpr={results[best_f1_i]['metrics']['fpr']:.4f}, "
        f"rejected={results[best_f1_i]['metrics']['rejected_total']}, "
        f"vocab={results[best_f1_i]['vocab_size']}"
    )
    print(
        f"Worst(f1): seed={results[worst_f1_i]['seed']}, "
        f"acc={results[worst_f1_i]['metrics']['accuracy']:.4f}, "
        f"accepted_acc={results[worst_f1_i]['metrics']['accepted_accuracy']:.4f}, "
        f"coverage={results[worst_f1_i]['metrics']['coverage']:.4f}, "
        f"f1={results[worst_f1_i]['metrics']['f1_macro']:.4f}, "
        f"fpr={results[worst_f1_i]['metrics']['fpr']:.4f}, "
        f"rejected={results[worst_f1_i]['metrics']['rejected_total']}, "
        f"vocab={results[worst_f1_i]['vocab_size']}"
    )

    if SAVE_MODEL:
        save_best_model(
            BEST_MODEL_PATH,
            clf=best_clf,
            vec=best_vec,
            seed=best_seed,
            metrics=best_metrics,
        )

        print(
            f"Chosen best model by ACC: "
            f"seed={best_seed}, acc={best_metrics['accuracy']:.4f}, "
            f"accepted_acc={best_metrics['accepted_accuracy']:.4f}, "
            f"coverage={best_metrics['coverage']:.4f}, "
            f"f1={best_metrics['f1_macro']:.4f}, fpr={best_metrics['fpr']:.4f}, "
            f"vocab={best_vocab_size}"
        )
    else:
        print("SAVE_MODEL=False, skip saving best model.")

    total_time = time.perf_counter() - t0
    print(f"TOTAL TIME: {total_time:.2f} seconds")
    return {
        "n_samples": n_samples,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "best_seed": best_seed,
        "best_metrics": best_metrics,
        "best_vocab_size": best_vocab_size,
        "prediction_csv_dir": str(PREDICTION_CSV_DIR),
        "model_path": str(BEST_MODEL_PATH) if SAVE_MODEL else None,
        "save_model": bool(SAVE_MODEL),
        "results": results,
        "total_time_seconds": total_time,
    }


def train_model(
    txt_dir=None,
    label_csv=None,
    ngram_min=None,
    ngram_max=None,
    min_df=None,
    max_df=None,
    max_features=None,
    test_size=None,
    seed_start=None,
    seed_end=None,
    print_confusion=None,
    confidence_threshold=None,
    prediction_csv_dir=None,
    content_preview_chars=None,
    save_model=None,
    best_model_path=None,
):
    overrides = {
        "TXT_DIR": Path(txt_dir) if txt_dir is not None else None,
        "LABEL_CSV": Path(label_csv) if label_csv is not None else None,
        "NGRAM_MIN": ngram_min,
        "NGRAM_MAX": ngram_max,
        "MIN_DF": min_df,
        "MAX_DF": max_df,
        "MAX_FEATURES": max_features,
        "TEST_SIZE": test_size,
        "SEED_START": seed_start,
        "SEED_END": seed_end,
        "PRINT_CONFUSION": print_confusion,
        "CONFIDENCE_THRESHOLD": confidence_threshold,
        "PREDICTION_CSV_DIR": Path(prediction_csv_dir) if prediction_csv_dir is not None else None,
        "CONTENT_PREVIEW_CHARS": content_preview_chars,
        "SAVE_MODEL": save_model,
        "BEST_MODEL_PATH": Path(best_model_path) if best_model_path is not None else None,
    }
    with temporary_config(overrides):
        return _run_impl()


def run(**kwargs):
    return train_model(**kwargs)


def main():
    train_model()


if __name__ == "__main__":
    main()
