import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from common import load_config, parse_config_arg, stage_dir


EXCLUDE_DUPLICATE_COLUMNS = ["label", "label_raw", "dataset_source"]


def get_feature_columns(df):
    return [col for col in df.columns if col not in EXCLUDE_DUPLICATE_COLUMNS]


def summarize_dataset(df, dataset_name, stage):
    return {
        "dataset": dataset_name,
        "stage": stage,
        "rows": df.shape[0],
        "cols": df.shape[1],
        "normal_count": int((df["label"] == 0).sum()),
        "attack_count": int((df["label"] == 1).sum()),
        "normal_pct": round((df["label"] == 0).mean() * 100, 4),
        "attack_pct": round((df["label"] == 1).mean() * 100, 4),
        "duplicate_rows_full": int(df.duplicated().sum()),
        "null_values": int(df.isnull().sum().sum()),
    }


def clean_duplicates_by_features(df, dataset_name):
    feature_cols = get_feature_columns(df)
    before_rows = df.shape[0]
    duplicated_mask = df.duplicated(subset=feature_cols, keep="first")
    df_clean = df.loc[~duplicated_mask].copy()
    removed = int(duplicated_mask.sum())
    return df_clean, {
        "dataset": dataset_name,
        "rows_before": before_rows,
        "rows_after": df_clean.shape[0],
        "duplicates_removed": removed,
        "duplicates_removed_pct": round((removed / before_rows) * 100, 4),
        "feature_columns_used": ", ".join(feature_cols),
    }


def check_conflicting_duplicates(df, dataset_name):
    feature_cols = get_feature_columns(df)
    grouped = df.groupby(feature_cols, dropna=False)["label"].nunique().reset_index(name="unique_labels")
    conflicts = grouped[grouped["unique_labels"] > 1]
    return {"dataset": dataset_name, "conflicting_feature_patterns": conflicts.shape[0]}


def main():
    args = parse_config_arg()
    cfg = load_config(args.config)
    input_path = Path(cfg["output_root"]) / "resultados3_normalizacion"
    output_path = stage_dir(cfg, "resultados4_limpieza")

    quality, duplicate_reports, conflict_reports, cleaned = [], [], [], []

    for name in cfg["datasets"].keys():
        file_path = input_path / f"{name}_normalized_rawscale.csv"
        print(f"Cleaning duplicates: {name}")
        df = pd.read_csv(file_path, low_memory=False, encoding="utf-8-sig")
        quality.append(summarize_dataset(df, name, "before_duplicate_cleaning"))
        conflict_reports.append(check_conflicting_duplicates(df, name))
        df_clean, report = clean_duplicates_by_features(df, name)
        duplicate_reports.append(report)
        quality.append(summarize_dataset(df_clean, name, "after_duplicate_cleaning"))
        df_clean.to_csv(output_path / f"{name}_clean_no_duplicates.csv", index=False, encoding="utf-8-sig")
        cleaned.append(df_clean)

    pd.concat(cleaned, ignore_index=True).to_csv(
        output_path / "all_datasets_clean_no_duplicates_rawscale.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(quality).to_csv(
        output_path / "quality_before_after_duplicate_cleaning.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(duplicate_reports).to_csv(
        output_path / "duplicate_cleaning_report.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(conflict_reports).to_csv(
        output_path / "conflicting_duplicates_report.csv", index=False, encoding="utf-8-sig"
    )
    print(f"Duplicate cleaning completed: {output_path}")


if __name__ == "__main__":
    main()
