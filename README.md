# Federated Learning for Financial Fraud Detection

This project implements federated learning experiments for credit card fraud detection under severe class imbalance and Non-IID client distributions.

The main proposed method is **FCFA / FA-FedAvg**: a fraud-contribution-aware federated averaging strategy. It adjusts server-side aggregation weights by considering both client sample size and client fraud sample contribution.

## Methods

Implemented methods include:

- Local training
- FedAvg
- FedProx
- FedAvgM
- SCAFFOLD
- FedAvg + Weighted Loss
- FA-FedAvg / FCFA
- CIA-FedAvg

## Dataset

This repository does **not** include the Kaggle dataset.

Download the Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Then place `creditcard.csv` here:

```text
fraud_federated_learning/data/creditcard.csv
```

## Environment

Install dependencies:

```bash
pip install -r fraud_federated_learning/requirements.txt
```

## Run

Check data preprocessing:

```bash
python fraud_federated_learning/main.py --mode prepare
```

Run the main experiment:

```bash
python fraud_federated_learning/main.py --mode experiment
```

Run without lambda sweep:

```bash
python fraud_federated_learning/main.py --mode experiment --skip-lambda-sweep
```

Run client count sensitivity:

```bash
python fraud_federated_learning/main.py --mode client_sweep
```

Run Non-IID alpha sensitivity:

```bash
python fraud_federated_learning/main.py --mode noniid_sweep
```

Generate plots from existing CSV files:

```bash
python fraud_federated_learning/make_plots.py
```

## Default Settings

| Item | Value |
|---|---:|
| Number of clients | 5 |
| Non-IID alpha | 0.35 |
| Federated rounds | 20 |
| Local epochs | 2 |
| Batch size | 128 |
| Learning rate | 0.001 |
| Default lambda | 0.9 |
| Optimizer | Adam; SCAFFOLD uses SGD |

MLP model:

```text
Input(30)
-> Linear(30, 64)
-> ReLU
-> Dropout(0.2)
-> Linear(64, 32)
-> ReLU
-> Linear(32, 1)
```

## Results

Selected result tables and figures are placed in:

```text
results/
```

Important files:

- `paper_main_table.md`
- `paper_threshold_table.md`
- `main_metric_bars_threshold_tuned.png`
- `precision_recall_curves.png`
- `confusion_matrices.png`
- `client_count_sweep.png`
- `noniid_alpha_sweep.png`

Large raw prediction files and the dataset are intentionally excluded from this GitHub-ready copy.

