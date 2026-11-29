# Echo — CF-HPO: Counterfactual-Guided Hyperparameter Optimization

<p>
<a href="https://www.python.org/"><img alt="Python 3.10" src="https://img.shields.io/badge/python-3.10-blue"></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
<img alt="Paper" src="https://img.shields.io/badge/paper-under%20review%20(KBS)-orange">
<img alt="Funding" src="https://img.shields.io/badge/T%C3%9CB%C4%B0TAK%203501-126E763-red">
</p>

**CF-HPO** is a drop-in, Optuna-compatible sampler that makes hyperparameter
optimization explain itself *while it runs*. Each surrogate-guided proposal is a
**counterfactual edit** of the best configuration found so far ("momentum 0.64 → 0.82"),
and every such proposal is announced together with a **predicted outcome and a 95%
interval before the trial is trained**. The trial then runs, and the observed value
settles the claim. Optimization becomes a sequence of falsifiable, audited predictions.

This repository contains the sampler, the full experiment suite, the per-trial logs of
every run reported in the paper — **including every stated prediction** — and the
scripts that reproduce all tables and figures.

> S. Taha and S. Kaya, *CF-HPO: Counterfactual-guided hyperparameter optimization with
> verifiable outcome predictions*, submitted to Knowledge-Based Systems, 2026.

---

## The predict-then-verify loop

```mermaid
flowchart LR
    A[Warmup trials] --> B[Fit GP surrogate<br/>on completed trials]
    B --> C[Counterfactual edit:<br/>change 1–2 parameters<br/>of the incumbent]
    C --> D[State the claim:<br/>predicted value ± 95% CI]
    D --> E[Run the trial]
    E --> F{Observed vs. claimed}
    F -->|logged, audited| B
```

Every claim is logged before evaluation. Four real records from a single
phoneme run (seed 0; the logs label this task `credit-g`, see
[Task labels](#task-labels)):

| Trial | Proposed change | Stated prediction | Observed | Within CI |
|------:|-----------------|------------------:|---------:|:---------:|
| 7  | learning rate 0.014 → 0.076 | 75.65 ± 1.16 | 75.97 | yes |
| 12 | momentum 0.64 → 0.82        | 78.24 ± 1.08 | 79.54 | yes |
| 34 | layers 2 → 3                | 84.24 ± 2.43 | 90.02 | **no** |
| 48 | dropout 0.688 → 0.627       | 94.79 ± 0.05 | 94.78 | yes |

The miss at trial 34 is the point: the claim was wrong, visibly and on the record,
and the next refit absorbed the surprise.

## Headline results

Nine LCBench tasks (YAHPO Gym), 20 seeds, 50 trials, six samplers (1080 runs):

| Sampler | Best accuracy (mean ± sd) | Sampler cost / run |
|---|---:|---:|
| Random              | 79.79 ± 18.10 | 0.1 s |
| TPE (Optuna)        | 82.37 ± 16.78 | 0.5 s |
| RF-greedy           | 82.64 ± 16.65 | 8.8 s |
| SMAC-style (RF+EI)  | 82.86 ± 15.99 | 9.6 s |
| **CF-HPO**          | **83.88 ± 15.93** | 8.1 s |
| GP-BO (EI), our implementation | 85.89 ± 15.31 | 35.8 s |
| GPSampler (Optuna), reference package | 86.19 ± 14.93 | 3–4 × CF-HPO, measured side by side |

CF-HPO is significantly ahead of TPE and both forest samplers (Holm-corrected
p < 0.001) and has the higher mean on all nine tasks against TPE. Gaussian process
optimizers stay ahead on LCBench: our GP-BO by 2.0 points and Optuna's GPSampler,
run as a reference package, by 2.3. On two further model families (14 task
instances) CF-HPO is equivalent to both within half a point on random forest tuning
and trails their means by 0.81 and 0.66 on XGBoost, where the paired comparisons
split evenly (94 to 91 and 97 to 87). Its sampler takes a quarter to a third of
GPSampler's time.

The audit of the 7313 stated claims cuts both ways:

- The claims are accurate in absolute terms: mean absolute error **1.21** accuracy
  points, CRPS **1.06**. At the points the baselines themselves select, GP-BO's own
  predictions err **3.6×** and the SMAC-style sampler's **4.6×** more.
- Repeating the incumbent's value errs by only **1.02**, so on this deterministic
  benchmark the stated means carry **no skill** over that naive rule; what the
  surrogate adds is the stated spread and the predicted direction. With observation
  noise and a noise-aware surrogate the stated means do beat it.
- 95%-interval coverage is **88.3%** as stated and **93.5%** when the claims made on
  perturbed duplicates are scored at the configuration that was evaluated (see
  [Notes on the released sampler](#notes-on-the-released-sampler)).
- A candidate-generator ablation locates the gain over TPE in surrogate-guided
  search anchored on the incumbent, not in sparsity: a dense local variant ends 0.54
  points ahead of the sparse edits, and uniform candidates scored by the same
  surrogate do no better than TPE.

## Repository layout

```
echo/
├── echo_sampler.py                     # the CF-HPO sampler (Optuna BaseSampler)
├── experiment_manager.py               # GP-BO and random-forest baselines; runner of the
│                                       #   ablation and budget experiments
├── output_extendedv2/                  # logs of those experiments (Experiment_01 … _16)
├── paper1_experiments/
│   ├── run_echo_main_predlog.py        # main protocol, every prediction logged → results_echo/
│   ├── run_additional_experiments.py     # prediction-logged baselines, UCB variant, RF+EI,
│   │                                   #   further model families → results_additional/
│   ├── compute_faithfulness_scores.py  # persistence/skill, CRPS, interval scores → derived_scores.json
│   ├── derive_aggregates.py            # running-best curves, signed errors, ablation aggregates
│   ├── make_fig_convergence.py         # Figure 2
│   ├── make_fig_faithfulness.py        # Figure 3
│   ├── make_fig_surrogates.py          # Figure 4
│   ├── run_followup_experiments.py     # branch accounting, candidate-generator ablation,
│   │                                   #   observation-noise study, reference-package
│   │                                   #   baseline → results_followup/
│   ├── compute_followup_tables.py      # their tables, re-scored claims, online recalibration,
│   │                                   #   task-level statistics, equivalence tests
│   ├── time_samplers.py                # sampler time of CF-HPO, GPSampler and GP-BO side by side
│   ├── results_echo/                   # per-trial logs + stated predictions (main runs)
│   ├── results_additional/               # per-trial logs + stated predictions (prediction-logged
│   │                                   #   baselines, UCB variant, further families)
│   └── results_followup/               # per-step logs of the follow-up runs
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

Names used in the code and the logs:

| Key in the logs | Sampler in the paper |
|---|---|
| `echo` (`EchoSampler`) | CF-HPO, default configuration |
| `echo_ucb` | CF-HPO with UCB exploration |
| `gpbo` | GP-BO (EI) |
| `optuna_gp` | GPSampler (Optuna), reference package |
| `rfei` | SMAC-style (RF+EI) |
| `smac` | RF-greedy |
| `tpe`, `random` | TPE (Optuna), random search |

Every run is one JSON file, `checkpoints/<task>_s<seed>_<sampler>.json`, holding the
objective value of each trial, the running best, and — for the samplers whose claims
are audited — the predicted mean and standard deviation recorded before the trial
was evaluated. Trial indices are zero-based.

### Task labels

The lcbench runs are keyed by OpenML task. Five of the nine labels used in the
code, in the checkpoint file names and in the logs are **not** the names of the
datasets behind those tasks; the paper uses the dataset names.

| Label in code and logs | OpenML task | Dataset (name used in the paper) |
|---|---:|---|
| `segment` | 167149 | kr-vs-kp |
| `vehicle` | 167185 | cnae-9 |
| `kc1` | 167181 | kc1 |
| `credit-g` | 167190 | phoneme |
| `blood-transfusion` | 167184 | blood-transfusion-service-center |
| `australian` | 167104 | Australian |
| `higgs` | 168330 | jannis |
| `helena` | 168329 | helena |
| `jannis` | 168331 | volkert |

The labels are kept because the committed logs are keyed by them. The runs on
`iaml_ranger` and `rbv2_xgboost` are keyed by OpenML dataset id and are not affected.

### Notes on the released sampler

`echo_sampler.py` is the code the experiments were run with, unchanged, so that the
logs stay reproducible. Three properties are worth knowing before reusing it:

- **Settings.** The experiments pass `update_frequency=1` (surrogate refit after
  every trial) and `restart_patience=20` (15 in the `output_extendedv2` suite, 20 for
  its 100-trial budget). The constructor defaults are `update_frequency=3` and
  `restart_patience=15`.
- **Claims on duplicate steps.** When the selected edit repeats an earlier
  counterfactual proposal, one hyperparameter is perturbed and the perturbed
  configuration is evaluated, but the logged claim is still the surrogate's
  prediction for the unperturbed edit. This concerns 530 of the 7313 claims of the
  main experiment. `results_followup/` holds both versions of every claim:
  `pred_mean` / `pred_std` as stated, and `pred_mean_rescored` / `pred_std_rescored`
  at the configuration that was evaluated.
- **Restart strategy.** Random exploration runs at `min_exploration` (0.1)
  throughout; the higher `initial_exploration` rate is never reached, because the
  restart jump resets the stagnation counter first. In the 180 main runs the jump
  itself fired four times.

## Reproducing the paper

**1. Environment** (Python 3.10):

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the package versions; the logs were produced with Python
3.10.12. In this environment the committed logs are reproduced trial for trial. This
was re-checked for every CF-HPO run (main protocol, UCB variant and both further
families, 640 runs), every TPE and random-search run (920 runs) and a sample of 54
GP-BO and random-forest runs. It was checked again on a second machine, from a fresh
clone and a fresh environment, for a sample of 158 runs that covers every sampler and
every group of experiments; there too only the recorded run times differed.

- **Python.** The pinned packages also install under Python 3.11, and under 3.12 if
  `ConfigSpace` can be built from source. In a sample of 60 runs under each, the 58
  runs of the other samplers matched the logs trial for trial; the two GPSampler runs
  differed slightly in their proposals, with 98 of their 100 objective values and
  both best values unchanged. Python 3.13 and later were not tested: the pinned NumPy
  and ConfigSpace have no wheels for them.
- **Packages.** Optuna's TPE sampler draws differently in other Optuna releases, and
  `ConfigSpace==0.6.1`, which YAHPO Gym 1.0.2 depends on, needs `numpy<2`.
- **PyTorch** is needed only by the reference-package baseline
  (`run_followup_experiments.py --part reference`); `requirements.txt` gives the
  install command.
- **Run times** depend on the machine and on the number of BLAS threads. Re-running
  `time_samplers.py` on the second machine gave ratios of GPSampler's sampler time to
  CF-HPO's between 2.8 and 3.3, against 3.1 to 4.1 in the committed measurement.

**2. Tables and figures from the committed logs** — no re-running and no benchmark
data needed:

```bash
python paper1_experiments/compute_faithfulness_scores.py   # → results_additional/derived_scores.json
python paper1_experiments/derive_aggregates.py             # → derived_curves / derived_faith / derived_jan_aggregates
python paper1_experiments/compute_followup_tables.py       # → results_followup/aggregated/followup_summary.json
python paper1_experiments/make_fig_convergence.py
python paper1_experiments/make_fig_faithfulness.py
python paper1_experiments/make_fig_surrogates.py
```

`derive_aggregates.py --check` recomputes the three aggregate files from the logs and
compares them with the committed copies without rewriting anything.
`results_followup/FOLLOWUP_REPORT.txt` is the readable form of `followup_summary.json`.
Table and section numbers below are those of the current manuscript.

| In the paper | Produced by | Files |
|---|---|---|
| Table 1, per-task table in the appendix | `compute_followup_tables.py`; `run_echo_main_predlog.py --aggregate`, `run_additional_experiments.py --aggregate` | `followup_summary.json` (`text.main_comparison`, `text.per_task`); `results_echo/ECHO_MAIN_REPORT.txt`, `results_echo/aggregated/echo_main_results.csv`, `results_additional/ADDITIONAL_REPORT.txt` |
| Table 2 (task level) | `compute_followup_tables.py` | `results_followup/aggregated/followup_summary.json` (`task_level`) |
| Table 3 (ablations) | `compute_followup_tables.py` | `output_extendedv2/` → `followup_summary.json` (`text.ablation_vs_tpe`) |
| Sample efficiency (Section 5.3) | `derive_aggregates.py` | `output_extendedv2/` → `results_echo/derived_jan_aggregates.json` |
| Table 4 (candidate generators) | `compute_followup_tables.py` | `results_followup/checkpoints/generators/` → `followup_summary.json` (`generators`) |
| Table 5 (branches); re-scored claims and online recalibration (Section 5.4) | `compute_followup_tables.py` | `results_followup/checkpoints/accounting/` → `followup_summary.json` (`accounting`, `recalibration`) |
| Tables 6 and 7 | `compute_faithfulness_scores.py` | `results_additional/derived_scores.json` |
| Table 8; equivalence tests (Section 5.7) | `run_additional_experiments.py --aggregate`, `compute_followup_tables.py` | `results_additional/ADDITIONAL_REPORT.txt`, `results_additional/aggregated/additional_summary.json`, `followup_summary.json` (`text.families`, `task_level`) |
| Table 9 (observation noise) | `compute_followup_tables.py` | `results_followup/checkpoints/noisy/` → `followup_summary.json` (`noisy`) |
| GPSampler rows of Tables 1 and 8 | `compute_followup_tables.py` | `results_followup/checkpoints/reference/` → `followup_summary.json` (`reference`) |
| Sampler time of GPSampler relative to CF-HPO (Sections 5.1 and 5.7) | `time_samplers.py` | `results_followup/aggregated/sampler_seconds_side_by_side.json` |
| Other statistics quoted in the text: Holm corrections, interval and equivalence test of the ρ = 0 row, correlations of the claims, details of the noise study | `compute_followup_tables.py` | `followup_summary.json` (`text`) |
| Figure 1, Table 10 | `run_echo_main_predlog.py --qual` | `results_echo/qualitative_transcript.json` |
| Figure 2 | `make_fig_convergence.py` | `results_echo/derived_curves.json` |
| Figure 3 | `make_fig_faithfulness.py` | `results_echo/aggregated/echo_predictions.csv` |
| Figure 4 | `make_fig_surrogates.py` | `results_additional/derived_scores.json`, `results_additional/derived_faith.json` |

**3. Benchmark data** — needed only to re-run experiments. The YAHPO Gym surrogate
data are not committed here; download them next to the code:

```bash
git clone --depth 1 --branch v1.0.2 https://github.com/slds-lmu/yahpo_data.git yahpo_data
```

The runs used `yahpo_data` at commit `efdab90`, one commit after the tag `v1.0.2`;
that commit changes only the license file.

**4. Re-running the experiments** (from the repository root). Every run is
checkpointed, and a run whose checkpoint already exists is skipped, so move a
`checkpoints/` folder aside to recompute it:

```bash
python paper1_experiments/run_echo_main_predlog.py              # 900 main runs
python paper1_experiments/run_additional_experiments.py --part baselines
python paper1_experiments/run_additional_experiments.py --part ucb
python paper1_experiments/run_additional_experiments.py --part rfei
python paper1_experiments/run_additional_experiments.py --part families
python paper1_experiments/run_additional_experiments.py --part families2
python paper1_experiments/run_additional_experiments.py --aggregate
python experiment_manager.py                                    # ablations and budgets
python paper1_experiments/run_followup_experiments.py --part accounting   # 640 runs
python paper1_experiments/run_followup_experiments.py --part generators   # 720 runs
python paper1_experiments/run_followup_experiments.py --part noisy        # 360 runs
python paper1_experiments/run_followup_experiments.py --part reference    # 460 runs, needs PyTorch
```

The four parts of `run_followup_experiments.py` take about two hours on one core in
total; `--shard I/N` splits a part over parallel workers.

`experiment_manager.py` asks for confirmation and writes each of its sixteen
experiments to the next free `output_extendedv2/Experiment_NN` folder, after the
committed ones.

## Citing

See [`CITATION.cff`](CITATION.cff). BibTeX:

```bibtex
@article{TahaKaya2026cfhpo,
  author  = {Taha, Sham and Kaya, Samet},
  title   = {CF-HPO: Counterfactual-guided hyperparameter optimization with verifiable outcome predictions},
  journal = {Knowledge-Based Systems},
  year    = {2026},
  note    = {Under review}
}
```

## Funding

This work is supported by the Scientific and Technological Research Council of
Türkiye (TÜBİTAK) under the 3501 Career Development Program, grant **126E763**
("Echo: Karşı-Olgusal Rehberli Hiperparametre Optimizasyonu").

## License

[MIT](LICENSE) — the YAHPO Gym benchmark data have their own license and are
distributed by their authors.
