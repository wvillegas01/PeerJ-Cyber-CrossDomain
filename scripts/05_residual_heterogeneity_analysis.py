import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from common import load_config, parse_config_arg, stage_dir


DATASET_ORDER = ["UNSW_train", "UNSW_test", "TON_network", "CICIDS_0214"]
DATASET_LABELS = {
    "UNSW_train": "UNSW train",
    "UNSW_test": "UNSW test",
    "TON_network": "TON IoT",
    "CICIDS_0214": "CICIDS 02-14",
}

NUMERIC_FEATURES = [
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


def js_divergence(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum() if p.sum() else p
    q = q / q.sum() if q.sum() else q
    m = 0.5 * (p + q)
    mask_p = p > 0
    mask_q = q > 0
    kl_pm = np.sum(p[mask_p] * np.log2(p[mask_p] / m[mask_p]))
    kl_qm = np.sum(q[mask_q] * np.log2(q[mask_q] / m[mask_q]))
    return 0.5 * (kl_pm + kl_qm)


def feature_histograms(data, feature, bins=40):
    transformed = np.log10(np.clip(data[feature].to_numpy(), a_min=0, a_max=None) + 1)
    edges = np.quantile(transformed, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        edges = np.linspace(transformed.min(), transformed.max() + 1e-9, bins + 1)

    histograms = {}
    for dataset in DATASET_ORDER:
        values = np.log10(
            np.clip(
                data.loc[data["dataset_source"].astype(str) == dataset, feature].to_numpy(),
                a_min=0,
                a_max=None,
            )
            + 1
        )
        counts, _ = np.histogram(values, bins=edges)
        histograms[dataset] = counts + 1e-12
    return histograms


def compute_divergence_tables(data):
    pair_rows = []
    feature_pair_rows = []
    hist_cache = {feature: feature_histograms(data, feature) for feature in NUMERIC_FEATURES}

    for i, left in enumerate(DATASET_ORDER):
        for right in DATASET_ORDER[i + 1 :]:
            feature_values = []
            for feature in NUMERIC_FEATURES:
                value = js_divergence(hist_cache[feature][left], hist_cache[feature][right])
                feature_values.append((feature, value))
                feature_pair_rows.append(
                    {
                        "Dataset pair": f"{DATASET_LABELS[left]} vs {DATASET_LABELS[right]}",
                        "Left source": DATASET_LABELS[left],
                        "Right source": DATASET_LABELS[right],
                        "Feature": feature,
                        "Jensen-Shannon divergence": value,
                    }
                )

            ranked = sorted(feature_values, key=lambda item: item[1], reverse=True)
            pair_rows.append(
                {
                    "Dataset pair": f"{DATASET_LABELS[left]} vs {DATASET_LABELS[right]}",
                    "Left source": DATASET_LABELS[left],
                    "Right source": DATASET_LABELS[right],
                    "Mean JS divergence": np.mean([value for _, value in feature_values]),
                    "Median JS divergence": np.median([value for _, value in feature_values]),
                    "Maximum JS divergence": ranked[0][1],
                    "Top divergent feature": ranked[0][0],
                    "Second divergent feature": ranked[1][0],
                    "Third divergent feature": ranked[2][0],
                }
            )

    pair_table = pd.DataFrame(pair_rows)
    feature_pair_table = pd.DataFrame(feature_pair_rows)
    feature_table = (
        feature_pair_table.groupby("Feature")["Jensen-Shannon divergence"]
        .agg(["mean", "median", "max"])
        .reset_index()
        .rename(
            columns={
                "mean": "Mean JS divergence",
                "median": "Median JS divergence",
                "max": "Maximum JS divergence",
            }
        )
        .sort_values("Mean JS divergence", ascending=False)
    )
    return pair_table, feature_table, feature_pair_table


def main():
    args = parse_config_arg()
    cfg = load_config(args.config)
    final_path = Path(cfg["output_root"]) / "resultados5_conflictos" / "all_datasets_final_clean_rawscale.csv"
    if not final_path.exists():
        raise FileNotFoundError(f"Final harmonized dataset not found: {final_path}")

    usecols = NUMERIC_FEATURES + ["dataset_source"]
    data = pd.read_csv(final_path, usecols=usecols, encoding="utf-8-sig")
    data["dataset_source"] = pd.Categorical(data["dataset_source"], categories=DATASET_ORDER, ordered=True)
    data = data.dropna().reset_index(drop=True)

    pair_table, feature_table, feature_pair_table = compute_divergence_tables(data)
    output_dir = stage_dir(cfg, "resultados9_residual_heterogeneity")
    pair_table.to_csv(output_dir / "Cross_Source_Distributional_Divergence.csv", index=False, encoding="utf-8-sig")
    feature_table.to_csv(output_dir / "Feature_Level_Divergence_Profile.csv", index=False, encoding="utf-8-sig")
    feature_pair_table.to_csv(output_dir / "Feature_Pair_Divergence_Detail.csv", index=False, encoding="utf-8-sig")
    print(f"Residual heterogeneity tables generated: {output_dir}")


if __name__ == "__main__":
    main()
