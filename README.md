# iMATE

Code for Individualized Metabolite Association Topology Events (iMATE), used in the
manuscript:

**iMATE: Individualized Metabolite Association Topology Events for Detecting
Metabolic Remodeling Beyond Abundance in Colorectal Cancer**

iMATE infers a metabolite association network for each sample and extracts node-level
topological features from the weighted network. The aim is to detect metabolites
whose disease-associated signal appears in association structure as well as, or
instead of, marginal abundance.

## Method

For a metabolomics matrix with samples in rows and metabolites in columns,
iMATE follows this workflow:

1. Preprocess the abundance matrix, including missing-value imputation and
   log10 transformation.
2. Calculate metabolite-wise sample Z-scores against the control group.
3. Construct sample-specific metabolite association networks using LIONESS.
   The default implementation uses Pearson correlation in a control-reference
   background.
4. Retain the strongest weighted edges in each sample network. By default the
   lightweight pipeline keeps all edges (`TOP_N_PERCENT = 1.0`).
5. Apply a descending edge-weight filtration and compute 0D persistent-homology
   events on each weighted graph.
6. Project filtration events onto metabolite nodes:
   - `Birth`: edge-weight scale at which a metabolite first enters local
     high-weight connectivity.
   - `Death`: edge-weight scale at which its connected component merges into a
     larger component.
   - `Persistence`: interval between Birth and Death.
7. Use full-pipeline label permutations to estimate empirical p-values and
   Benjamini-Hochberg FDR values for Z-score, Birth, Death, and Persistence.

In the manuscript, this framework was applied to a serum colorectal cancer
metabolomics cohort from Metabolomics Workbench PR000226. The analyzed matrix
contained 158 samples, including 66 CRC patients and 92 healthy controls, with
113 retained metabolites after preprocessing and annotation.

## Repository Layout

```text
.
|-- lightweight_imate_pipeline.py
|-- requirements.txt
|-- CRCdata/
|   |-- CRC_data.csv
|   `-- name_mapping.xlsx
|-- examples/
|   `-- synthetic_crc_small.csv
|-- Model/
|   |-- data_loader.py
|   |-- zscore_calculator.py
|   |-- network_builder.py
|   |-- network_utils.py
|   |-- persistence.py
|   |-- permutation_test.py
|   |-- permutation_distribution_analysis.py
|   |-- persistence_stats_tests.py
|   |-- workflow.py
|   |-- visualization.py
|   `-- run_main.py
`-- Analysis/
    |-- event_edge_functional_attribution.py
    |-- feature_set_classification.py
    |-- make_order_randomization_inputs.py
    |-- PH_PD_PL.py
    |-- simulation_rcp_imate_p80.py
    |-- summarize_order_randomization_results.py
    `-- Analysis_KEGG.ipynb
```

`lightweight_imate_pipeline.py` is the recommended entry point for reproducing
the main iMATE statistics. It saves the lifecycle and permutation-summary files
needed for downstream analysis without writing every intermediate network
matrix.

`Model/` contains the core implementation. `Analysis/` contains downstream
scripts used for feature-set classification, event-edge attribution, pathway
annotation, order-randomization checks, persistence-distance analysis, and
simulation validation.

## Installation

Use Python 3.10 or newer. No GPU is required.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Input Format

The input CSV should contain one sample column, one group-label column, and
numeric metabolite columns:

```text
Sample,Group,Met_001,Met_002,...
H_001,H,10.2,4.1,...
C_001,C,15.6,3.7,...
```

The loader reads the first column as sample ID, the second column as group
label, and all remaining columns as metabolite abundances. The default labels
are:

```python
CONTROL_LABEL = "H"
DISEASE_LABEL = "C"
```

## Running the Lightweight Pipeline

From the repository root:

```bash
python lightweight_imate_pipeline.py
```

The default settings are defined near the top of
`lightweight_imate_pipeline.py`:

```python
CSV_FILE = "CRCdata/CRC_data.csv"
OUTPUT_DIR = "results/CRC"

CONTROL_LABEL = "H"
DISEASE_LABEL = "C"

STRATEGIES = ("younger_survives",)
TOP_N_PERCENT = 1.0
NETWORK_METHOD = "pearson"
N_PERMUTATIONS = 1000
RANDOM_SEED = 42
```

For a quick smoke test, change `CSV_FILE` to
`examples/synthetic_crc_small.csv`, set `N_PERMUTATIONS` to a small value such
as 20, and run the same command.

## Main Outputs

The lightweight pipeline writes:

```text
results/CRC/
|-- original_lifecycle/
|   `-- all_metabolite_lifecycles_younger_survives.csv
|-- permutation_test/
|   `-- permutation_lifecycle/
|-- distribution_analysis/
|   |-- permutation_distribution_zscore.csv
|   |-- permutation_distribution_birth_edge_weight.csv
|   |-- permutation_distribution_death_edge_weight.csv
|   |-- permutation_distribution_persistence.csv
|   |-- permutation_all_pvalues.csv
|   `-- permutation_distribution_summary.csv
|-- run_config.json
`-- run_summary.json
```

`permutation_all_pvalues.csv` is the main combined table for node-level
significance across abundance and topology-derived metrics.

## Notes

- Generated results are excluded from version control by `.gitignore`.
- `CRCdata/` is kept because the included files are small and support direct
  reproduction of the manuscript workflow. Private or larger datasets should be
  placed under `Data/`, which is ignored.
- The full workflow in `Model/run_main.py` writes more intermediate files,
  including preprocessed matrices, Z-score matrices, sample networks, Top-N
  networks, barcode plots, and persistence summaries.
- `Analysis/PH_PD_PL.py` requires `gudhi` for bottleneck-distance calculations.
