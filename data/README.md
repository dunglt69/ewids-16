# Dataset Placement (`data/`)

Large raw datasets and derived Parquet files are excluded from version control via `.gitignore`.

## AWID3 Benchmark Setup

1. Obtain the official **AWID3** dataset (`CSV/` splits for `Deauth`, `Disas`, `(Re)Assoc`, `Rogue_AP`, and `Evil_Twin`) from the Aegean Wi-Fi Intrusion Dataset project.
2. To inspect the scenario folders:
   ```bash
   PYTHONPATH=python python -m ewids.features --csv-root /path/to/AWID3/CSV
   ```
3. To extract windows from one CSV capture for front-end development:

   ```bash
   PYTHONPATH=python python -m ewids.features --csv-file capture.csv --scenario Deauth --out-file capture.parquet
   ```

   This command uses the Python extractor with its initial reference and exports per-window labels. The resulting file is a single-capture artifact. The published benchmark uses a separate, frozen split bundle.
4. Point the benchmark runner at the directory containing the preserved split bundle (`awid3_train_normal_32f.parquet`, `awid3_sandbox_dev_32f.parquet`, `awid3_quarantined_vault_UNTOUCHED.parquet`, and `awid3_boundary_transition_audit.csv`):
   ```bash
   export EWIDS_DATA_DIR=/path/to/derived_parquet
   PYTHONPATH=python python -m ewids.benchmark
   ```

   A new run writes to a timestamped directory under `results/runs` by default. The portable model and optional `--export-c` candidate headers go into that run's artifacts. Check a candidate before replacing the deployed weights or approved threshold.

All file paths are resolved via `--data-dir` or the `EWIDS_DATA_DIR` environment variable. No machine-specific paths are hardcoded anywhere in the codebase.
