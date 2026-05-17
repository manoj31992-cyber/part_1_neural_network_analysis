# Part 1: Neural Network Fundamentals and Training Behavior Analysis

## Overview
This project builds and analyzes a **feed-forward neural network** to predict **customer churn** from a structured telecom dataset. The goal is to demonstrate how neural networks learn: forward pass, loss calculation, backpropagation, and parameter updates.

---

## Dataset
- **File:** `customer_churn_nn.csv`
- **Rows:** 2,000 customers | **Columns:** 17 features + 1 target
- **Target:** `churn` (1 = churned, 0 = retained)
- **Class Imbalance:** Only 1.55% of customers churned — a key challenge

### Feature Types
| Type | Features |
|------|----------|
| Categorical | `region`, `plan_type`, `contract_type`, `payment_method` |
| Numerical | `tenure_months`, `monthly_charges_inr`, `avg_login_days_per_month`, `support_tickets_last_90_days`, `payment_delay_days`, `data_usage_gb`, `satisfaction_score`, `last_complaint_days_ago`, `discount_percent`, `autopay_enabled`, `referral_count` |
| Identifier (dropped) | `customer_id` |

---

## Project Structure
```
part-1-neural-network-analysis/
├── README.md
├── notebook.ipynb              ← Full analysis notebook
├── requirements.txt
└── results/
    ├── model_comparison_table.csv   ← Hyperparameter experiment results
    ├── model_comparison_table.png   ← Visual comparison chart
    └── evaluation_outputs.png       ← Training curves + confusion matrix
```

---

## Tasks Summary

### Task 1: Dataset Understanding
- 2,000 rows × 17 columns
- No missing values
- 4 categorical + 12 numerical features (customer_id dropped)
- Target: 1,969 Retained (98.45%) vs 31 Churned (1.55%) — highly imbalanced

### Task 2: Data Preprocessing
1. Dropped `customer_id`
2. No missing values to impute
3. One-hot encoded 4 categorical columns (`drop_first=True`) → 24 input features
4. Applied `StandardScaler` to all features
5. 80/20 stratified train/test split (1,600 train / 400 test)

### Task 3: Neural Network Architecture (Baseline)
```
Input Layer   : 24 features
Hidden Layer 1: Dense(64, activation='relu')
Hidden Layer 2: Dense(32, activation='relu')
Output Layer  : Dense(1,  activation='sigmoid')
Loss          : binary_crossentropy
Optimizer     : Adam (lr=0.001)
```

### Task 4: Training and Evaluation
| Metric | Train | Test |
|--------|-------|------|
| Accuracy | 99.14% | 98.50% |
| Loss | — | 0.0579 |

> **Important:** 98.5% accuracy is misleading due to class imbalance. The model predicts all customers as "Retained" and cannot detect actual churners (recall = 0.00 for Churned class).

### Task 5: Hyperparameter Experiments

| Configuration | Train Acc | Val Acc | Test Acc | Test Loss | Epochs |
|---|---|---|---|---|---|
| Baseline [64,32] lr=0.001 batch=32 | 0.9914 | 0.9937 | 0.9850 | 0.0579 | 18 |
| Deeper [128,64,32] lr=0.001 batch=32 | 1.0000 | 0.9937 | 0.9850 | 0.0603 | 15 |
| High LR [64,32] lr=0.01 batch=32 | 0.9961 | 0.9937 | 0.9850 | 0.0722 | 10 |
| Large Batch [64,32] lr=0.001 batch=128 | 0.9820 | 0.9937 | 0.8900 | 0.5211 | 10 |
| Tanh [64,32] lr=0.001 batch=32 | 0.9828 | 0.9937 | 0.9325 | 0.4687 | 10 |

**Key Findings:**
- **Deeper network** overfit slightly (train 100% vs test 98.5%), though the gap is small
- **High LR** converged faster (10 epochs) but with higher test loss — less precise
- **Large Batch** (128) degraded accuracy significantly — needs a tuned learning rate
- **Tanh** underperformed ReLU due to slower convergence and saturation

### Task 6: Reflections
- **Weights & Biases:** Weights scale input signals; biases shift activations. Together they form the learnable transformation `activation(Wx + b)`.
- **Activation Functions:** Introduce non-linearity; without them, the entire network collapses to a single linear transformation.
- **Learning Rate:** Too high → overshooting / divergence. Too low → slow or stuck convergence.
- **Overfitting / Underfitting:** The model underfits the minority class (churned). Accuracy is a misleading metric; F1 / AUC-ROC are more appropriate.

---

## Installation

```bash
pip install -r requirements.txt
```

## Run Notebook
```bash
jupyter notebook notebook.ipynb
```

---

## Requirements
See `requirements.txt`
