# Outputs Directory

This directory is reserved for locally regenerated outputs.

Generated files are not required for repository use because the manuscript-specific derived artifacts are deposited under `data/`.

When running the pipeline with `config/config.local.json`, set `output_root` to a writable local folder, for example:

```json
"output_root": "outputs/generated"
```
