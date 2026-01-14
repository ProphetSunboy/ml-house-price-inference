import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

TRAIN_PATH = "data/train.csv"
CURRENT_PATH = "data/inference.csv"
REPORT_PATH = "drift_report.html"

train_df = pd.read_csv(TRAIN_PATH)
current_df = pd.read_csv(CURRENT_PATH)

train_df = train_df.drop(columns=["SalePrice"])

train_df = train_df.sample(n=min(len(train_df), len(current_df)), random_state=42)

empty_cols = current_df.columns[current_df.isna().all()]
train_df = train_df.drop(columns=empty_cols)
current_df = current_df.drop(columns=empty_cols)

empty_cols = train_df.columns[train_df.isna().all()]
train_df = train_df.drop(columns=empty_cols)
current_df = current_df.drop(columns=empty_cols)

print(f"Dropped empty columns: {list(empty_cols)}")

report = Report(metrics=[DataDriftPreset()])

report.run(reference_data=train_df, current_data=current_df)

report.save_html(REPORT_PATH)

print(f"Drift report saved to {REPORT_PATH}")
