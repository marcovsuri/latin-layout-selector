# latin_layout_selector

`latin_layout_selector` is an simple experiment workbench for **layout selection in Latin text analysis** inspired by [DASlab Data Calculator](http://daslab.seas.harvard.edu/datacalculator/).

It benchmarks primitive operations on your actual hardware, fits cost models from those measurements, predicts which data-structure layout should win for a workload mix (`point`, `prefix`, `kwic_count`), then runs real end-to-end experiments and compares measured winners against predicted winners.

## What it does

For each workload mix (`point`, `prefix`, `kwic_count`), the pipeline:

1. Loads and tokenizes a local corpus.
2. Builds 4 layouts (`sorted`, `hash`, `hash_sorted_keys`, `trie`).
3. Calibrates primitive costs on the current machine.
4. Fits simple cost models.
5. Predicts total workload cost per layout.
6. Measures actual total workload runtime per layout.
7. Writes plots, tables, and a markdown report.

This gives you both:

- a model-based expectation of which layout should be fastest, and
- observed runtime evidence to validate (or challenge) that expectation.

## Workload queries

- `point`: exact token count (`token -> frequency`).
  Relevant for direct lexical lookup in Latin corpora.
  Example questions: "How often does `virtus` appear?" or "Is `catilina` more frequent than `consul`?"

- `prefix`: count for tokens starting with a prefix.
  Relevant for stem-like exploration when forms vary by inflection/orthography and you want quick narrowing before full morphological analysis.
  Example questions: "How many tokens begin with `bell`?" or "How common are forms starting with `amic`?"

- `kwic_count`: count + tiny per-match touch work (to model context-style effort without building large objects).
  Relevant for concordance-style analysis where each match implies additional context processing beyond just counting.
  Example questions: "How many contextual hits for `arma` would a KWIC-style pass need to touch?" or "Which term is likely to create heavier context-processing cost?"

These are mixed on a grid of `(p, r, kwic)` weights to build predicted/actual phase diagrams.

## Layouts compared

1. `sorted`

- Sorted `(token, pos)` pairs.
- Good for ordered scans; point/prefix use binary search + scans.

2. `hash`

- `token -> count` dictionary.
- Fast point lookups; prefix requires scanning keys.

3. `hash_sorted_keys`

- `token -> count` dictionary + sorted key list.
- Prefix uses binary search on keys plus matched-key scans.

4. `trie`

- Character trie with terminal and subtree occurrence counts.
- Prefix cost depends mainly on prefix length in the model.

## Current code structure

The project is split into multiple files to follow separation of concerns and make it easier to read and modify:

```text
latin_layout_selector/
  .gitignore
  README.md
  requirements.txt
  benchmarks.py              # primitive microbenchmarks used for calibration
  run.py                     # CLI entrypoint
  core.py                    # orchestration (pipeline flow)
  preprocess.py              # corpus load/tokenization + count builders
  workloads.py               # workload query generation
  timing.py                  # measured total runtime helpers
  cost_models.py             # fit primitive models from calibration data
  predict.py                 # per-layout predicted workload cost
  overheads.py               # calibrated per-layout constant overheads
  model_types.py             # dataclasses for models/calibration payloads
  layout_sorted.py           # sorted layout build/query
  layout_hash.py             # hash layout build/query
  layout_hash_sorted_keys.py # hash+sorted-keys layout build/query
  layout_trie.py             # trie layout build/query
  phase_experiment.py        # grid evaluation: predicted vs measured winners
  outputs.py                 # output directory + save orchestration
  plots.py                   # matplotlib output under out/plots
  tables.py                  # CSV/JSON output under out/tables
  report.py                  # report markdown generation
  data/
    sample_corpus.txt
    aeneid1.txt                # optional larger corpus
  out/                       # generated artifacts (report, plots, tables)
```

## Requirements

- Python 3.10+
- numpy
- matplotlib

## Setup (Windows PowerShell)

```powershell
cd latin_layout_selector
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Setup (macOS)

```bash
cd latin_layout_selector
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

Fast demo:

```bash
python run.py --fast
```

Typical full run:

```bash
python run.py --corpus data/aeneid1.txt --repeat-corpus 10 --grid-step 0.05 --queries 500 --seed 7
```

Another custom run:

```bash
python run.py --corpus data/sample_corpus.txt --repeat-corpus 20 --grid-step 0.1 --queries 400
```

## Key CLI flags

- `--corpus PATH`: local UTF-8 corpus path.
- `--out PATH`: output directory (default `out`).
- `--fast`: smaller calibration and coarser grid.
- `--queries Q`: number of queries per grid point.
- `--grid-step S`: phase-grid step size.
- `--repeat-corpus K`: repeat token stream to stabilize timing.
- `--zoom-small-prefix`: default `r_max=0.1` unless `--r-max` is set.
- `--r-max`, `--p-max`: cap evaluated mix region.
- `--seeds N`: average workload timing over seeds per grid point.
- `--split-que`: split enclitic `-que` when applicable.
- `--seed`: base random seed.

## Outputs

Primary outputs:

- `out/report.md`
- `out/plots/predicted_phase.png`
- `out/plots/actual_phase.png`
- `out/plots/regret_heatmap.png`
- `out/plots/calibration.png`

Raw numeric outputs:

- `out/tables/grid_results.csv`
- `out/tables/grid_results_per_seed.csv` (when `--seeds > 1`)
- `out/tables/phase_actual.csv`
- `out/tables/phase_predicted.csv`
- `out/tables/layout_codebook.csv`
- `out/tables/calib_scan.csv`
- `out/tables/calib_binsearch.csv`
- `out/tables/calib_dict_get.csv`
- `out/tables/calib_keyscan_prefix.csv`
- `out/tables/calib_kwic_touch.csv`
- `out/tables/calib_scan_tuple.csv`
- `out/tables/calib_trie_walk.csv`
- `out/tables/fitted_params.json`

## Metrics in report

- **Winner accuracy**: percent of grid points where predicted winner equals measured winner.
- **Regret**: slowdown of predicted choice vs best actual layout.
- **Margin**: gap between best and second-best actual layout.
- Worst regret case details.
