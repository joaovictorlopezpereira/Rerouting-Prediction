# Rerouting-Prediction

Comparative analysis of machine learning models applied to predicting route changes in computer networks based on *Traceroute* measurements. This project was developed as the final assignment for the **Computer Networks** (Redes de Computadores) course (UFRJ - 2025/2), using the dataset from the [Data Challenge 2025 RNP](https://www.kaggle.com/competitions/data-challenge-2025-rnp).

## Project Structure

```text
Rerouting-Prediction/
├── data-treatment.ipynb  # Data cleaning, sampling, feature engineering, and correlation analysis
├── models.ipynb          # Model training, cross-validation (101x 10-Fold), and evaluation
├── report.pdf            # Full technical report with methodology and results
└── README.md             # Repository documentation
```

## Methodology

### 1. Preprocessing and Sampling (`data-treatment.ipynb`)

The original dataset (`train.csv`) contains approximately 20 million entries that are heavily imbalanced regarding the target variable (`route_changed`). To make model training feasible while preserving the temporal dependency of the measurements:

* **Data Cleaning:** Removal of null values (`dropna`) and dropping the columns `tr_id` (an identifier with no predictive semantics) and `tr_attempts` (a constant value equal to `3`).

* **Pairwise Sampling (`trim_excess_data_pairwise`):** Temporal sorting by source/destination pair (`tr_src`, `tr_dst`) and selection of a random contiguous window of up to $k = 1000$ records per pair.

* **Class Balancing (`balance_dataset`):** Downsampling of the majority class to match the proportion of the minority class (`factor=1.0`).

* **Feature Engineering:**
  * Extraction of the mean (`mean_rtt`) and sample standard deviation (`std_rtt`, $\text{ddof}=1$) from the `all_rtts` list.
  * Calculation of the relative packet loss rate (`relative_dropped_probes`) between `total_probes_sent` and `total_replies_last_hop`.
  * **Sliding Window (`contextualize_sliding_window`):** Inclusion of the squared difference between consecutive measurements (`diff_sq_mean_1` and `diff_sq_std_1`) with a window size of $w = 2$.

* **Feature Selection:** After analyzing the **Pearson** and **Spearman** correlation matrices, `date_index` and `seconds_since_start` (perfect collinearity with each other and low isolated relevance) as well as `relative_dropped_probes` (low correlation with `route_changed`) were removed, exporting the final dataset to `treated_train.csv`.

### 2. Modeling and Validation (`models.ipynb`)

Experiments were conducted using a `Pipeline` with `MinMaxScaler` normalization and stratified cross-validation (`StratifiedKFold`, $k = 10$) repeated over $101$ runs (`random_state` from `0` to `100`):

* **KNN:** `n_neighbors=7`
* **Logistic Regression:** `max_iter=5000`
* **Perceptron:** `max_iter=2000`, `tol=1e-3`
* **Decision Tree:** `max_depth=12`
* **XGBoost:** `n_estimators=100`, `max_depth=8`, `learning_rate=0.1`, `objective='binary:logistic'`

## Results

Mean and standard deviation obtained across the 101 runs of *10-Fold Cross-Validation*:

| Model | Accuracy | F1-Score |
| :--- | :---: | :---: |
| **KNN ($k=7$)** | **$0.5357 \pm 0.0028$** | **$0.5410 \pm 0.0030$** |
| **XGBoost** | $0.5188 \pm 0.0038$ | $0.5281 \pm 0.0044$ |
| **Decision Tree** | $0.5159 \pm 0.0047$ | $0.5337 \pm 0.0087$ |
| **Logistic Regression** | $0.5117 \pm 0.0020$ | $0.5038 \pm 0.0026$ |
| **Perceptron** | $0.5004 \pm 0.0028$ | $0.1924 \pm 0.0734$ |

**KNN** achieved the best overall performance with low variance across runs, whereas **Perceptron** suffered significant degradation and instability in its *F1-Score*.

## How to Run

1. **Dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
   ```

2. **Execution:**
   * Download the `train.csv` file from the [Data Challenge 2025 RNP](https://www.kaggle.com/competitions/data-challenge-2025-rnp) competition and place it in the root directory of the repository.
   * Run all cells in `data-treatment.ipynb` to generate `treated_train.csv`.
   * Run `models.ipynb` to reproduce the metrics and distribution histograms.

## Authors

* **Gustavo de Mendonça Freire**
* **João Victor Lopez Pereira**
* **Vítor Amaral Bedin**
* **William Victor Quintela Paixão**
* **Yuri Rocha de Albuquerque**
