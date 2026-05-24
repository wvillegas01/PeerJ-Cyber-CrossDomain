import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.append(str(Path(__file__).resolve().parent))
from common import dataset_paths, load_config, parse_config_arg, stage_dir


COMMON_FEATURES = [
    "duration",
    "protocol",
    "src_bytes",
    "dst_bytes",
    "src_pkts",
    "dst_pkts",
    "label",
]

NUMERIC_FEATURES = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "src_pkts",
    "dst_pkts",
]

COLUMN_MAPPING = {
    "dur": "duration",
    "duration": "duration",
    "flow duration": "duration",
    "proto": "protocol",
    "protocol": "protocol",
    "sbytes": "src_bytes",
    "src bytes": "src_bytes",
    "src_bytes": "src_bytes",
    "totlen fwd pkts": "src_bytes",
    "total length of fwd packets": "src_bytes",
    "dbytes": "dst_bytes",
    "dst bytes": "dst_bytes",
    "dst_bytes": "dst_bytes",
    "totlen bwd pkts": "dst_bytes",
    "total length of bwd packets": "dst_bytes",
    "spkts": "src_pkts",
    "src pkts": "src_pkts",
    "src_pkts": "src_pkts",
    "tot fwd pkts": "src_pkts",
    "total fwd packets": "src_pkts",
    "dpkts": "dst_pkts",
    "dst pkts": "dst_pkts",
    "dst_pkts": "dst_pkts",
    "tot bwd pkts": "dst_pkts",
    "total backward packets": "dst_pkts",
    "label": "label",
    "label ": "label",
}


def read_csv_safe(path):
    for enc in ["utf-8", "latin1", "cp1252"]:
        try:
            return pd.read_csv(path, low_memory=False, encoding=enc), enc
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, low_memory=False, encoding="latin1"), "latin1_fallback"


def clean_column_name(col):
    return (
        str(col)
        .strip()
        .lower()
        .replace("-", " ")
        .replace("_", " ")
        .replace(".", " ")
        .replace("/", " ")
        .replace("  ", " ")
    )


def normalize_columns(df):
    rename_dict = {}
    report = []
    for col in df.columns:
        clean_col = clean_column_name(col)
        mapped_col = COLUMN_MAPPING.get(clean_col)
        if mapped_col:
            rename_dict[col] = mapped_col
        report.append(
            {
                "original_column": col,
                "clean_column": clean_col,
                "mapped_column": mapped_col,
                "mapped": mapped_col is not None,
            }
        )
    return df.rename(columns=rename_dict), pd.DataFrame(report)


def normalize_binary_label(df, dataset_name):
    df["label_raw"] = df["label"]
    if dataset_name.startswith(("UNSW", "TON")):
        df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(1).astype(int)
    elif dataset_name.startswith("CICIDS"):
        raw = df["label"].astype(str).str.strip().str.upper()
        df["label"] = raw.apply(lambda x: 0 if x == "BENIGN" else 1)
    else:
        raw = df["label"].astype(str).str.strip().str.lower()
        df["label"] = raw.apply(lambda x: 0 if x in ["0", "normal", "benign"] else 1)
    return df


def clean_and_engineer(df, dataset_name):
    df, _ = normalize_columns(df)
    missing = [c for c in COMMON_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} missing required columns: {missing}")

    df = df[COMMON_FEATURES].copy()
    df = normalize_binary_label(df, dataset_name)
    df["protocol"] = df["protocol"].astype(str).str.strip().str.lower()

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    for col in NUMERIC_FEATURES:
        df[col] = df[col].fillna(df[col].median()).clip(lower=0)

    df["total_bytes"] = df["src_bytes"] + df["dst_bytes"]
    df["total_pkts"] = df["src_pkts"] + df["dst_pkts"]
    df["byte_ratio"] = df["src_bytes"] / (df["dst_bytes"] + 1)
    df["pkt_ratio"] = df["src_pkts"] / (df["dst_pkts"] + 1)
    df["bytes_per_pkt"] = df["total_bytes"] / (df["total_pkts"] + 1)
    df["pkt_rate"] = df["total_pkts"] / (df["duration"] + 1)
    df["byte_rate"] = df["total_bytes"] / (df["duration"] + 1)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    df["dataset_source"] = dataset_name
    return df


def save_scaled_versions(processed, output_path):
    all_protocols = pd.concat([df["protocol"].astype(str) for df in processed.values()])
    encoder = LabelEncoder().fit(all_protocols)
    protocol_map = pd.DataFrame(
        {"protocol": encoder.classes_, "protocol_encoded": encoder.transform(encoder.classes_)}
    )
    protocol_map.to_csv(output_path / "protocol_encoding_map.csv", index=False, encoding="utf-8-sig")

    numeric_cols = [
        "duration",
        "src_bytes",
        "dst_bytes",
        "src_pkts",
        "dst_pkts",
        "total_bytes",
        "total_pkts",
        "byte_ratio",
        "pkt_ratio",
        "bytes_per_pkt",
        "pkt_rate",
        "byte_rate",
    ]
    all_raw = pd.concat(processed.values(), ignore_index=True)
    scaler = StandardScaler().fit(all_raw[numeric_cols])

    scaled_parts = []
    for name, df in processed.items():
        scaled = df.copy()
        scaled[numeric_cols] = scaler.transform(scaled[numeric_cols])
        scaled["protocol"] = encoder.transform(scaled["protocol"].astype(str))
        scaled.to_csv(output_path / f"{name}_normalized_scaled.csv", index=False, encoding="utf-8-sig")
        scaled_parts.append(scaled)
    pd.concat(scaled_parts, ignore_index=True).to_csv(
        output_path / "all_datasets_unified_scaled.csv", index=False, encoding="utf-8-sig"
    )


def main():
    args = parse_config_arg()
    cfg = load_config(args.config)
    paths = dataset_paths(cfg)
    output_path = stage_dir(cfg, "resultados3_normalizacion")

    processed = {}
    quality = []
    mapping_reports = []

    for name, path in paths.items():
        print(f"Processing normalization: {name} -> {path}")
        df_raw, enc = read_csv_safe(path)
        _, map_report = normalize_columns(df_raw)
        map_report.insert(0, "dataset", name)
        mapping_reports.append(map_report)
        df_clean = clean_and_engineer(df_raw, name)
        df_clean.to_csv(output_path / f"{name}_normalized_rawscale.csv", index=False, encoding="utf-8-sig")
        processed[name] = df_clean
        quality.append(
            {
                "dataset": name,
                "encoding": enc,
                "rows": df_clean.shape[0],
                "cols": df_clean.shape[1],
                "normal_count": int((df_clean["label"] == 0).sum()),
                "attack_count": int((df_clean["label"] == 1).sum()),
                "normal_pct": round((df_clean["label"] == 0).mean() * 100, 4),
                "attack_pct": round((df_clean["label"] == 1).mean() * 100, 4),
                "duplicate_rows": int(df_clean.duplicated().sum()),
                "null_values": int(df_clean.isnull().sum().sum()),
            }
        )

    pd.concat(processed.values(), ignore_index=True).to_csv(
        output_path / "all_datasets_unified_rawscale.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(quality).to_csv(output_path / "normalization_quality_report.csv", index=False, encoding="utf-8-sig")
    pd.concat(mapping_reports, ignore_index=True).to_csv(
        output_path / "column_mapping_report.csv", index=False, encoding="utf-8-sig"
    )
    save_scaled_versions(processed, output_path)
    print(f"Normalization completed: {output_path}")


if __name__ == "__main__":
    main()
