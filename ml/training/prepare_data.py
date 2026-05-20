import numpy as np
import pandas as pd
import os


def prepare_ims_data(data_dir):
    csv_path = os.path.join(data_dir, "..", "extracted_features.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(data_dir, "extracted_features.csv")

    for path in [csv_path, os.path.join(os.path.dirname(data_dir), "extracted_features.csv"),
                 "extracted_features.csv"]:
        if os.path.exists(path):
            csv_path = path
            break

    df = pd.read_csv(csv_path)
    n = len(df)

    labels = np.zeros(n, dtype=int)
    healthy_end = int(n * 0.65)
    watch_end = int(n * 0.80)
    alert_end = int(n * 0.90)

    labels[:healthy_end] = 0
    labels[healthy_end:watch_end] = 0
    labels[watch_end:alert_end] = 2
    labels[alert_end:] = 2

    return df, labels, healthy_end


def prepare_pronostia_data(data_dir):
    csv_path = None
    for path in [
        os.path.join(data_dir, "..", "time_series_data.csv"),
        os.path.join(os.path.dirname(data_dir), "time_series_data.csv"),
        "time_series_data.csv",
    ]:
        if os.path.exists(path):
            csv_path = path
            break

    if csv_path is None:
        return None, None, None

    df = pd.read_csv(csv_path)
    n = len(df)

    labels = np.zeros(n, dtype=int)
    healthy_end = int(n * 0.70)
    labels[healthy_end:int(n * 0.85)] = 0
    labels[int(n * 0.85):int(n * 0.95)] = 1
    labels[int(n * 0.95):] = 1

    return df, labels, healthy_end


def prepare_combined_training_data(base_dir="."):
    ims_df, ims_labels, ims_healthy_end = prepare_ims_data(base_dir)

    feature_cols = [c for c in ims_df.columns if any(
        k in c.lower() for k in ["rms", "peak", "kurtosis", "crestfactor", "crest"]
    )]

    X = ims_df[feature_cols].values
    y = ims_labels
    healthy_mask = np.arange(len(X)) < ims_healthy_end
    X_healthy = X[healthy_mask]

    return X, y, X_healthy, feature_cols
