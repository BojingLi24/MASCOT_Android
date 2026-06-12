# MASCOT Android AutoPipeline

This repository contains two components introduced in the paper **"MASCOT-Android: A Curated Dataset and Automated Collection Pipeline for Android Malware Source Code Specimens"**:

1. The manually reviewed `MASCOT_Android` dataset of Android malware source-code specimens.
2. An automated pipeline for collecting malware source-code repositories from GitHub, covering both Android and Windows malware repositories.

## MASCOT_Android Dataset

The disarmed Android malware source-code dataset mentioned in the paper is available on [Hugging Face](https://huggingface.co/datasets/Bojing94/MASCOT_Android) and [IEEE DataPort](https://ieee-dataport.org/documents/mascot-android-curated-dataset-and-automated-collection-pipeline-android-malware-source).

To the best of our knowledge, this is the largest human-reviewed dataset of Android malware source-code specimens.

This is a disarmed version of the dataset: all `.apk` and `.exe` files from the original `MASCOT_Android` dataset have been removed. The dataset is intended for research purposes only.

The archive password is:

```text
i_assume_all_risk_opening_malware
```

More details can be found in our paper, **"MASCOT-Android: A Curated Dataset and Automated Collection Pipeline for Android Malware Source Code Specimens"**.

## Automated Collection Pipeline

The pipeline searches GitHub for malware-related repositories, downloads source archives and README files, filters unusable or duplicate samples, classifies collected projects, and expands the collection through forks and authors.

## Main Files

```text
token01.py                  Full collection pipeline
util_keyword_search.py      GitHub keyword search and initial download
util_filter.py              Duplicate/no-README filtering
util_snowball_forks.py      Fork-based snowball expansion
util_snowball_author.py     Author/contributor-based snowball expansion
model_train_mal_vs_ben.py   Train malicious vs benign classifier
model_predict_mal_vs_ben.py Predict malicious vs benign labels
model_train_win_vs_and.py   Train Windows vs Android classifier
model_predict_win_vs_and.py Predict Windows vs Android labels
keyword.txt                 Search keywords
model_dataset/              Training labels and zipped text datasets
```

## Setup

Install the required Python packages:

```bash
pip install PyGithub requests pandas numpy scikit-learn
```

Before training, extract the training text datasets:

```bash
unzip model_dataset/mal_vs_ben.zip -d model_dataset/
unzip model_dataset/win_vs_and.zip -d model_dataset/
```

## Train Models

```bash
python model_train_mal_vs_ben.py
python model_train_win_vs_and.py
```

The full pipeline expects these model files in the project root:

```text
model_mal_vs_ben.pkl
model_win_vs_and.pkl
```

## Run Pipeline

Edit the configuration near the top of `token01.py`:

```python
START_DATE = "2025-04-13"
END_DATE = "2025-04-19"
COLLECTION_MODE = "android_only"
GITHUB_TOKEN = ""
```

For long-running malware repository collection, we recommend preparing three or more GitHub tokens and rotating them. A practical setting is to use one token for one week of data collection.

Then run:

```bash
python token01.py
```

Outputs are written under:

```text
collection_runs/<run_name>/
```

including `github_repo_search_results.csv`, downloaded zip files, and README files.

## Notes

This pipeline can be used to collect either Windows malware repositories or Android malware repositories. 
