## Bank Loan Default Decision Tree

This project trains a Decision Tree classifier on a historical bank loan default dataset and uses it to predict defaults for new applications.

### 1) Environment

Install dependencies (no compiler required):

```bash
pip install -r requirements.txt
```

### 2) Data Format

- CSV/Excel file with feature columns and one target column (e.g., `default`).
- Features can be numeric or categorical. Missing values are handled automatically.
- Example (toy):

```csv
age,income,employment_type,loan_amount,default
35,52000,full_time,10000,0
52,85000,self_employed,20000,1
```

### 3) Train

```bash
python train.py --data path/to/dataset.csv --target default \
  --model_out model.joblib --max_depth 6 --min_samples_leaf 5 \
  --test_size 0.2 --random_state 42 --export_text tree.txt

Note: `--data` can also be an Excel file like `path/to/dataset.xlsx`.
```

Outputs:
- Confusion matrix and classification report on holdout set
- `model.joblib`: trained pipeline (preprocess + DecisionTree)
- `tree.txt`: optional text representation of the tree

### 4) Predict

- From CSV with the same feature columns (no target):

```bash
python predict.py --model model.joblib --input_csv path/to/new_apps.csv --output_csv predictions.csv
```

- From a single JSON object:
- From Excel file:

```bash
python predict.py --model model.joblib --input_xlsx path/to/new_apps.xlsx --output_csv predictions.csv
```

```bash
python predict.py --model model.joblib --json '{"age":30,"income":60000,"employment_type":"full_time","loan_amount":12000}'
```

### 5) Notes

- Preprocessing:
  - Numeric: median imputation + scaling
  - Categorical: most-frequent imputation + one-hot encoding (ignore unknowns)
- Model: pure-Python `SimpleDecisionTree` (no native build). Exports a readable `tree.txt`.
- Reproducibility via `--random_state`.


