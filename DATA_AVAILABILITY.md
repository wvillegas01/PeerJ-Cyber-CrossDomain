# Data Availability

## Original Public Datasets

The original network intrusion datasets are not redistributed in this repository. They are large public datasets with their own official distribution channels, citation requirements, and usage conditions.

Users should obtain the source datasets from the official providers:

- UNSW-NB15.
- TON_IoT.
- CSE-CIC-IDS2018.

The manuscript uses the UNSW-NB15 training and testing partitions, the TON_IoT network traffic subset, and the CSE-CIC-IDS2018 02-14 traffic subset represented as `CICIDS_0214`.

## Deposited Derived Data

This repository deposits only derived and manuscript-specific artifacts:

```text
data/final/
  UNSW_train_final_clean_rawscale.csv
  UNSW_test_final_clean_rawscale.csv
  TON_network_final_clean_rawscale.csv
  CICIDS_0214_final_clean_rawscale.csv
  all_datasets_final_clean_rawscale.csv

data/audit_tables/
  Audit_Table_1_Feature_Mapping_Coverage.csv
  Audit_Table_2_Feature_Compatibility_Matrix.csv
  Audit_Table_3_Row_and_Class_Flow_By_Stage.csv
  Audit_Table_4_Duplicate_And_Conflict_Summary.csv
  Audit_Table_5_Final_Dataset_Manifest.csv
  Audit_Table_6_Final_Variable_Dictionary.csv
  Audit_Table_7_Evaluation_Readiness_Summary.csv

data/residual_heterogeneity/
  Cross_Source_Distributional_Divergence.csv
  Feature_Level_Divergence_Profile.csv
  Feature_Pair_Divergence_Detail.csv
```

These files are derived from the source datasets through semantic harmonization, duplicate-pattern auditing, feature-label conflict checking, class-composition tracking, and residual heterogeneity analysis.

## Reproducibility Statement

The scripts in `scripts/` regenerate the derived audit outputs from locally downloaded source datasets. The deposited derived files are provided to support verification of the manuscript results without redistributing the complete raw benchmark files.

Before redepositing or redistributing any derived dataset, users should verify the licensing terms of each original data provider.
