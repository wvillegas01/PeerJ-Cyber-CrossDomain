import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from common import load_config, parse_config_arg, stage_dir


EXCLUDE_FEATURE_COLUMNS = ["label", "label_raw", "dataset_source"]


def get_feature_columns(df):
    return [col for col in df.columns if col not in EXCLUDE_FEATURE_COLUMNS]


def summarize_dataset(df, dataset_name, stage):
    feature_cols = get_feature_columns(df)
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
        "duplicate_feature_patterns": int(df.duplicated(subset=feature_cols).sum()),
        "null_values": int(df.isnull().sum().sum()),
    }


def identify_conflicting_patterns(df):
    feature_cols = get_feature_columns(df)
    grouped = df.groupby(feature_cols, dropna=False)["label"].nunique().reset_index(name="unique_labels")
    return grouped[grouped["unique_labels"] > 1].copy(), feature_cols


def remove_conflicting_patterns(df, conflicts, feature_cols):
    if conflicts.empty:
        return df.copy(), pd.DataFrame(columns=df.columns)
    keys = conflicts[feature_cols].copy()
    marked = df.merge(keys.assign(conflict_pattern_flag=1), on=feature_cols, how="left")
    removed_rows = marked[marked["conflict_pattern_flag"] == 1].copy()
    clean_df = marked[marked["conflict_pattern_flag"].isna()].copy()
    clean_df.drop(columns=["conflict_pattern_flag"], inplace=True)
    removed_rows.drop(columns=["conflict_pattern_flag"], inplace=True)
    return clean_df, removed_rows


def main():
    args = parse_config_arg()
    cfg = load_config(args.config)
    input_path = Path(cfg["output_root"]) / "resultados4_limpieza"
    output_path = stage_dir(cfg, "resultados5_conflictos")

    summary, global_reports, detail_reports, cleaned = [], [], [], []

    for name in cfg["datasets"].keys():
        print(f"Removing conflicts: {name}")
        df = pd.read_csv(input_path / f"{name}_clean_no_duplicates.csv", low_memory=False, encoding="utf-8-sig")
        summary.append(summarize_dataset(df, name, "before_conflict_removal"))
        conflicts, feature_cols = identify_conflicting_patterns(df)
        clean_df, removed_rows = remove_conflicting_patterns(df, conflicts, feature_cols)
        summary.append(summarize_dataset(clean_df, name, "after_conflict_removal"))
        global_reports.append(
            {
                "dataset": name,
                "rows_before": df.shape[0],
                "rows_after": clean_df.shape[0],
                "conflicting_feature_patterns": conflicts.shape[0],
                "rows_removed_due_to_conflicts": removed_rows.shape[0],
                "rows_removed_pct": round((removed_rows.shape[0] / df.shape[0]) * 100, 6),
                "feature_columns_used": ", ".join(feature_cols),
            }
        )
        if removed_rows.empty:
            detail_reports.append(
                pd.DataFrame(
                    [{"dataset": name, "conflict_pattern_id": None, "rows_removed": 0, "normal_count": 0, "attack_count": 0}]
                )
            )
        else:
            grouped = (
                removed_rows.groupby(feature_cols, dropna=False)["label"]
                .agg(
                    rows_removed="count",
                    unique_labels="nunique",
                    normal_count=lambda x: int((x == 0).sum()),
                    attack_count=lambda x: int((x == 1).sum()),
                )
                .reset_index()
            )
            grouped.insert(0, "dataset", name)
            grouped.insert(1, "conflict_pattern_id", range(1, len(grouped) + 1))
            detail_reports.append(grouped)

        clean_df.to_csv(output_path / f"{name}_final_clean_rawscale.csv", index=False, encoding="utf-8-sig")
        removed_rows.to_csv(output_path / f"{name}_removed_conflicting_rows.csv", index=False, encoding="utf-8-sig")
        cleaned.append(clean_df)

    pd.concat(cleaned, ignore_index=True).to_csv(
        output_path / "all_datasets_final_clean_rawscale.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(summary).to_csv(output_path / "quality_before_after_conflict_removal.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(global_reports).to_csv(output_path / "conflict_removal_global_report.csv", index=False, encoding="utf-8-sig")
    pd.concat(detail_reports, ignore_index=True).to_csv(output_path / "conflict_removal_detail_report.csv", index=False, encoding="utf-8-sig")
    print(f"Conflict removal completed: {output_path}")


if __name__ == "__main__":
    main()
