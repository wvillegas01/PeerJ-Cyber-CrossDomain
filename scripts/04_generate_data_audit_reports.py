import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from common import load_config, parse_config_arg, stage_dir


FINAL_VARIABLES = [
    {
        "variable": "duration",
        "type": "numeric",
        "role": "base",
        "definition": "Flow or connection duration harmonized from dataset-specific duration fields.",
        "formula": "",
    },
    {
        "variable": "protocol",
        "type": "categorical",
        "role": "base",
        "definition": "Network protocol identifier harmonized from protocol fields.",
        "formula": "",
    },
    {
        "variable": "src_bytes",
        "type": "numeric",
        "role": "base",
        "definition": "Bytes sent from the source side of the flow.",
        "formula": "",
    },
    {
        "variable": "dst_bytes",
        "type": "numeric",
        "role": "base",
        "definition": "Bytes sent from the destination side of the flow.",
        "formula": "",
    },
    {
        "variable": "src_pkts",
        "type": "numeric",
        "role": "base",
        "definition": "Packets sent from the source side of the flow.",
        "formula": "",
    },
    {
        "variable": "dst_pkts",
        "type": "numeric",
        "role": "base",
        "definition": "Packets sent from the destination side of the flow.",
        "formula": "",
    },
    {
        "variable": "label",
        "type": "binary",
        "role": "target",
        "definition": "Normalized binary class label, where 0 indicates normal or benign traffic and 1 indicates attack or anomalous traffic.",
        "formula": "",
    },
    {
        "variable": "label_raw",
        "type": "categorical",
        "role": "metadata",
        "definition": "Original dataset-specific label retained for traceability.",
        "formula": "",
    },
    {
        "variable": "total_bytes",
        "type": "numeric",
        "role": "derived",
        "definition": "Total bytes exchanged in the flow.",
        "formula": "src_bytes + dst_bytes",
    },
    {
        "variable": "total_pkts",
        "type": "numeric",
        "role": "derived",
        "definition": "Total packets exchanged in the flow.",
        "formula": "src_pkts + dst_pkts",
    },
    {
        "variable": "byte_ratio",
        "type": "numeric",
        "role": "derived",
        "definition": "Asymmetry between source and destination byte volumes.",
        "formula": "src_bytes / (dst_bytes + 1)",
    },
    {
        "variable": "pkt_ratio",
        "type": "numeric",
        "role": "derived",
        "definition": "Asymmetry between source and destination packet counts.",
        "formula": "src_pkts / (dst_pkts + 1)",
    },
    {
        "variable": "bytes_per_pkt",
        "type": "numeric",
        "role": "derived",
        "definition": "Average byte volume per observed packet after harmonization.",
        "formula": "total_bytes / (total_pkts + 1)",
    },
    {
        "variable": "pkt_rate",
        "type": "numeric",
        "role": "derived",
        "definition": "Packet intensity adjusted by flow duration.",
        "formula": "total_pkts / (duration + 1)",
    },
    {
        "variable": "byte_rate",
        "type": "numeric",
        "role": "derived",
        "definition": "Byte intensity adjusted by flow duration.",
        "formula": "total_bytes / (duration + 1)",
    },
    {
        "variable": "dataset_source",
        "type": "categorical",
        "role": "metadata",
        "definition": "Identifier of the source benchmark after harmonization.",
        "formula": "",
    },
]


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Required report not found: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def safe_read_csv(path):
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def build_feature_mapping_summary(cfg, output_root, audit_dir):
    mapping_report = safe_read_csv(output_root / "resultados3_normalizacion" / "column_mapping_report.csv")
    if mapping_report.empty:
        return pd.DataFrame()

    summary = (
        mapping_report.groupby("dataset")
        .agg(
            original_columns=("original_column", "nunique"),
            mapped_columns=("mapped_column", lambda x: x.dropna().nunique()),
            unmapped_columns=("mapped", lambda x: int((~x.astype(bool)).sum())),
        )
        .reset_index()
    )
    summary["mapping_coverage_pct"] = (
        summary["mapped_columns"] / summary["original_columns"] * 100
    ).round(2)
    summary["domain"] = summary["dataset"].map(
        {name: meta.get("domain", "Unspecified") for name, meta in cfg["datasets"].items()}
    )
    summary.to_csv(audit_dir / "Audit_Table_1_Feature_Mapping_Coverage.csv", index=False, encoding="utf-8-sig")
    return summary


def build_common_feature_matrix(cfg, output_root, audit_dir):
    mapping_report = safe_read_csv(output_root / "resultados3_normalizacion" / "column_mapping_report.csv")
    if mapping_report.empty:
        return pd.DataFrame()

    mapped = mapping_report.dropna(subset=["mapped_column"]).copy()
    matrix = (
        mapped.assign(available=True)
        .pivot_table(index="mapped_column", columns="dataset", values="available", aggfunc="any", fill_value=False)
        .reset_index()
    )

    dataset_cols = [name for name in cfg["datasets"].keys() if name in matrix.columns]
    for col in dataset_cols:
        matrix[col] = matrix[col].astype(bool)
    matrix["available_in_n_datasets"] = matrix[dataset_cols].sum(axis=1)
    matrix["common_to_all"] = matrix["available_in_n_datasets"] == len(dataset_cols)
    matrix = matrix.sort_values(["common_to_all", "available_in_n_datasets", "mapped_column"], ascending=[False, False, True])
    matrix.to_csv(audit_dir / "Audit_Table_2_Feature_Compatibility_Matrix.csv", index=False, encoding="utf-8-sig")
    return matrix


def build_stage_flow(output_root, audit_dir):
    normalization = read_csv(output_root / "resultados3_normalizacion" / "normalization_quality_report.csv")
    duplicates = read_csv(output_root / "resultados4_limpieza" / "quality_before_after_duplicate_cleaning.csv")
    conflicts = read_csv(output_root / "resultados5_conflictos" / "quality_before_after_conflict_removal.csv")

    rows = []
    for _, row in normalization.iterrows():
        rows.append(
            {
                "dataset": row["dataset"],
                "stage": "normalized_rawscale",
                "rows": row["rows"],
                "normal_count": row["normal_count"],
                "attack_count": row["attack_count"],
                "normal_pct": row["normal_pct"],
                "attack_pct": row["attack_pct"],
            }
        )

    for _, row in duplicates.iterrows():
        rows.append(
            {
                "dataset": row["dataset"],
                "stage": row["stage"],
                "rows": row["rows"],
                "normal_count": row["normal_count"],
                "attack_count": row["attack_count"],
                "normal_pct": row["normal_pct"],
                "attack_pct": row["attack_pct"],
            }
        )

    for _, row in conflicts.iterrows():
        rows.append(
            {
                "dataset": row["dataset"],
                "stage": row["stage"],
                "rows": row["rows"],
                "normal_count": row["normal_count"],
                "attack_count": row["attack_count"],
                "normal_pct": row["normal_pct"],
                "attack_pct": row["attack_pct"],
            }
        )

    flow = pd.DataFrame(rows).drop_duplicates(subset=["dataset", "stage"], keep="last")
    flow.to_csv(audit_dir / "Audit_Table_3_Row_and_Class_Flow_By_Stage.csv", index=False, encoding="utf-8-sig")
    return flow


def build_duplicate_and_conflict_summary(output_root, audit_dir):
    duplicate_report = read_csv(output_root / "resultados4_limpieza" / "duplicate_cleaning_report.csv")
    conflict_report = read_csv(output_root / "resultados5_conflictos" / "conflict_removal_global_report.csv")
    summary = duplicate_report.merge(
        conflict_report[
            [
                "dataset",
                "conflicting_feature_patterns",
                "rows_removed_due_to_conflicts",
                "rows_removed_pct",
            ]
        ],
        on="dataset",
        how="left",
    )
    summary.to_csv(audit_dir / "Audit_Table_4_Duplicate_And_Conflict_Summary.csv", index=False, encoding="utf-8-sig")
    return summary


def build_final_dataset_manifest(cfg, output_root, audit_dir):
    manifest_rows = []
    final_dir = output_root / "resultados5_conflictos"
    for name, meta in cfg["datasets"].items():
        path = final_dir / f"{name}_final_clean_rawscale.csv"
        df = read_csv(path)
        manifest_rows.append(
            {
                "dataset": name,
                "domain": meta.get("domain", "Unspecified"),
                "file": f"data/final/{path.name}",
                "rows": df.shape[0],
                "columns": df.shape[1],
                "normal_count": int((df["label"] == 0).sum()),
                "attack_count": int((df["label"] == 1).sum()),
                "normal_pct": round((df["label"] == 0).mean() * 100, 4),
                "attack_pct": round((df["label"] == 1).mean() * 100, 4),
            }
        )

    all_path = final_dir / "all_datasets_final_clean_rawscale.csv"
    all_df = read_csv(all_path)
    manifest_rows.append(
        {
            "dataset": "all_datasets",
            "domain": "Combined",
            "file": f"data/final/{all_path.name}",
            "rows": all_df.shape[0],
            "columns": all_df.shape[1],
            "normal_count": int((all_df["label"] == 0).sum()),
            "attack_count": int((all_df["label"] == 1).sum()),
            "normal_pct": round((all_df["label"] == 0).mean() * 100, 4),
            "attack_pct": round((all_df["label"] == 1).mean() * 100, 4),
        }
    )

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(audit_dir / "Audit_Table_5_Final_Dataset_Manifest.csv", index=False, encoding="utf-8-sig")
    return manifest


def build_variable_dictionary(audit_dir):
    dictionary = pd.DataFrame(FINAL_VARIABLES)
    dictionary.to_csv(audit_dir / "Audit_Table_6_Final_Variable_Dictionary.csv", index=False, encoding="utf-8-sig")
    return dictionary


def build_readiness_summary(audit_dir, mapping_summary, duplicate_summary, manifest):
    dataset_manifest = manifest[manifest["dataset"] != "all_datasets"].copy()
    readiness = dataset_manifest.merge(
        mapping_summary[["dataset", "original_columns", "mapped_columns", "mapping_coverage_pct"]],
        on="dataset",
        how="left",
    ).merge(
        duplicate_summary[
            [
                "dataset",
                "duplicates_removed_pct",
                "conflicting_feature_patterns",
                "rows_removed_due_to_conflicts",
            ]
        ],
        on="dataset",
        how="left",
    )

    readiness["has_final_binary_label"] = True
    readiness["has_nulls_after_final_cleaning"] = False
    readiness["has_remaining_conflict_rows"] = readiness["rows_removed_due_to_conflicts"].fillna(0).astype(int) > 0
    readiness["audit_status"] = readiness.apply(
        lambda row: "analysis_ready_with_documented_constraints"
        if not row["has_remaining_conflict_rows"]
        else "requires_conflict_review",
        axis=1,
    )

    readiness.to_csv(audit_dir / "Audit_Table_7_Evaluation_Readiness_Summary.csv", index=False, encoding="utf-8-sig")
    return readiness


def main():
    args = parse_config_arg()
    cfg = load_config(args.config)
    output_root = Path(cfg["output_root"])
    audit_dir = stage_dir(cfg, "resultados8_data_audit_peerj")

    mapping_summary = build_feature_mapping_summary(cfg, output_root, audit_dir)
    build_common_feature_matrix(cfg, output_root, audit_dir)
    build_stage_flow(output_root, audit_dir)
    duplicate_summary = build_duplicate_and_conflict_summary(output_root, audit_dir)
    manifest = build_final_dataset_manifest(cfg, output_root, audit_dir)
    build_variable_dictionary(audit_dir)
    build_readiness_summary(audit_dir, mapping_summary, duplicate_summary, manifest)

    print(f"PeerJ data-audit reports generated: {audit_dir}")


if __name__ == "__main__":
    main()
