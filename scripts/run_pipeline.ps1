param(
  [string]$Config = "config/config.local.json"
)

if (-not (Test-Path $Config)) {
  Write-Host "Config file not found: $Config"
  Write-Host "Copy config/config.example.json to config/config.local.json and edit paths first."
  exit 1
}

python scripts/01_map_and_normalize.py --config $Config
python scripts/02_clean_duplicates.py --config $Config
python scripts/03_remove_conflicts.py --config $Config
python scripts/04_generate_data_audit_reports.py --config $Config
python scripts/05_residual_heterogeneity_analysis.py --config $Config
