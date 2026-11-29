"""
ECHO Experiment Manager v2
===========================

Extended with additional baselines:
- Random Search
- TPE (Optuna default)
- GP-BO (Gaussian Process with EI acquisition)
- CMA-ES (Covariance Matrix Adaptation)
- SMAC-like (Random Forest surrogate)
- ECHO (our method)

All plots use "Experiment" with capital E.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import time
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict, field
from pathlib import Path
import warnings

import logging
import optuna
from optuna.samplers import TPESampler, RandomSampler, CmaEsSampler
from optuna.samplers import BaseSampler
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.study import Study
from optuna.trial import FrozenTrial, TrialState

# sklearn for GP-BO
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
from scipy.optimize import minimize

from yahpo_gym import local_config, benchmark_set
from echo_sampler import EchoSampler

logging.getLogger("yahpo_gym").setLevel(logging.ERROR)

# Setup YAHPO
if os.path.exists("./yahpo_data"):
    local_config.init_config()
    local_config.set_data_path("./yahpo_data")

optuna.logging.set_verbosity(optuna.logging.WARNING)


# =============================================================================
# Custom Samplers: GP-BO and SMAC-like
# =============================================================================

class GPBOSampler(BaseSampler):
    """
    Gaussian Process Bayesian Optimization Sampler.

    Uses sklearn's GaussianProcessRegressor with Expected Improvement (EI)
    acquisition function.
    """

    def __init__(self, seed: int = 42, n_startup_trials: int = 10):
        self.seed = seed
        self.n_startup_trials = n_startup_trials
        self.rng = np.random.RandomState(seed)

        # GP model
        kernel = ConstantKernel(1.0) * Matern(nu=2.5)
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=seed
        )
        self.scaler = StandardScaler()
        self.is_fitted = False

        # Cache
        self._param_names = None
        self._param_distributions = None

    def infer_relative_search_space(self, study: Study, trial: FrozenTrial):
        return {}

    def sample_relative(self, study: Study, trial: FrozenTrial, search_space):
        return {}

    def sample_independent(self, study: Study, trial: FrozenTrial,
                          param_name: str, param_distribution) -> Any:
        """Sample a parameter value."""

        # Get completed trials
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]

        # During startup, use random sampling
        if len(completed) < self.n_startup_trials:
            if isinstance(param_distribution, FloatDistribution):
                if param_distribution.log:
                    return float(np.exp(self.rng.uniform(
                        np.log(param_distribution.low),
                        np.log(param_distribution.high)
                    )))
                return float(self.rng.uniform(param_distribution.low, param_distribution.high))
            elif isinstance(param_distribution, IntDistribution):
                if param_distribution.log:
                    return int(np.exp(self.rng.uniform(
                        np.log(param_distribution.low),
                        np.log(param_distribution.high)
                    )))
                return int(self.rng.randint(param_distribution.low, param_distribution.high + 1))

        # Build param info on first real sample
        if self._param_names is None:
            self._build_param_info(study, trial)

        # Check if this is the first parameter being sampled for this trial
        if param_name == self._param_names[0]:
            # Fit GP and find next point
            self._fit_and_suggest(study)

        # Return the suggested value for this parameter
        if hasattr(self, '_next_suggestion') and param_name in self._next_suggestion:
            return self._next_suggestion[param_name]

        # Fallback to random
        if isinstance(param_distribution, FloatDistribution):
            if param_distribution.log:
                return float(np.exp(self.rng.uniform(
                    np.log(param_distribution.low),
                    np.log(param_distribution.high)
                )))
            return float(self.rng.uniform(param_distribution.low, param_distribution.high))
        elif isinstance(param_distribution, IntDistribution):
            return int(self.rng.randint(param_distribution.low, param_distribution.high + 1))

    def _build_param_info(self, study: Study, trial: FrozenTrial):
        """Extract parameter names and distributions from study."""
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
        if completed:
            self._param_names = list(completed[0].params.keys())
            self._param_distributions = {}
            for t in completed:
                for name, dist in t.distributions.items():
                    if name not in self._param_distributions:
                        self._param_distributions[name] = dist

    def _fit_and_suggest(self, study: Study):
        """Fit GP and suggest next point using EI."""
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]

        if len(completed) < self.n_startup_trials:
            return

        # Build X and y
        X = []
        y = []

        for t in completed:
            x_row = []
            for name in self._param_names:
                val = t.params[name]
                dist = self._param_distributions[name]
                # Normalize to [0, 1]
                if isinstance(dist, FloatDistribution):
                    if dist.log:
                        val = (np.log(val) - np.log(dist.low)) / (np.log(dist.high) - np.log(dist.low))
                    else:
                        val = (val - dist.low) / (dist.high - dist.low)
                elif isinstance(dist, IntDistribution):
                    if dist.log:
                        val = (np.log(val) - np.log(dist.low)) / (np.log(dist.high) - np.log(dist.low))
                    else:
                        val = (val - dist.low) / (dist.high - dist.low)
                x_row.append(val)
            X.append(x_row)
            y.append(t.value if study.direction.name == "MAXIMIZE" else -t.value)

        X = np.array(X)
        y = np.array(y)

        # Fit GP
        try:
            self.gp.fit(X, y)
            self.is_fitted = True
        except Exception as e:
            # Fallback to random if GP fails
            self._next_suggestion = self._random_suggestion()
            return

        # Find best point using EI
        best_y = np.max(y)

        def neg_ei(x):
            x = np.array(x).reshape(1, -1)
            mu, sigma = self.gp.predict(x, return_std=True)
            sigma = max(sigma[0], 1e-9)
            z = (mu[0] - best_y) / sigma
            ei = (mu[0] - best_y) * norm.cdf(z) + sigma * norm.pdf(z)
            return -ei

        # Multi-start optimization
        best_x = None
        best_ei = float('inf')

        for _ in range(10):
            x0 = self.rng.uniform(0, 1, len(self._param_names))
            try:
                result = minimize(neg_ei, x0, bounds=[(0, 1)] * len(self._param_names),
                                method='L-BFGS-B')
                if result.fun < best_ei:
                    best_ei = result.fun
                    best_x = result.x
            except:
                continue

        if best_x is None:
            best_x = self.rng.uniform(0, 1, len(self._param_names))

        # Convert back to original scale
        self._next_suggestion = {}
        for i, name in enumerate(self._param_names):
            dist = self._param_distributions[name]
            val = best_x[i]

            if isinstance(dist, FloatDistribution):
                if dist.log:
                    val = np.exp(val * (np.log(dist.high) - np.log(dist.low)) + np.log(dist.low))
                else:
                    val = val * (dist.high - dist.low) + dist.low
                self._next_suggestion[name] = float(val)
            elif isinstance(dist, IntDistribution):
                if dist.log:
                    val = np.exp(val * (np.log(dist.high) - np.log(dist.low)) + np.log(dist.low))
                else:
                    val = val * (dist.high - dist.low) + dist.low
                self._next_suggestion[name] = int(round(val))

    def _random_suggestion(self):
        """Generate random suggestion as fallback."""
        suggestion = {}
        for name, dist in self._param_distributions.items():
            if isinstance(dist, FloatDistribution):
                if dist.log:
                    val = np.exp(self.rng.uniform(np.log(dist.low), np.log(dist.high)))
                else:
                    val = self.rng.uniform(dist.low, dist.high)
                suggestion[name] = float(val)
            elif isinstance(dist, IntDistribution):
                suggestion[name] = int(self.rng.randint(dist.low, dist.high + 1))
        return suggestion


class SMACLikeSampler(BaseSampler):
    """
    SMAC-like sampler using Random Forest surrogate model.

    Simplified version of SMAC's approach using RF for surrogate
    and EI-based acquisition.
    """

    def __init__(self, seed: int = 42, n_startup_trials: int = 10):
        self.seed = seed
        self.n_startup_trials = n_startup_trials
        self.rng = np.random.RandomState(seed)

        # Random Forest model
        self.rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=seed,
            n_jobs=-1
        )
        self.is_fitted = False

        self._param_names = None
        self._param_distributions = None

    def infer_relative_search_space(self, study: Study, trial: FrozenTrial):
        return {}

    def sample_relative(self, study: Study, trial: FrozenTrial, search_space):
        return {}

    def sample_independent(self, study: Study, trial: FrozenTrial,
                          param_name: str, param_distribution) -> Any:
        """Sample a parameter value."""
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]

        # During startup, use random sampling
        if len(completed) < self.n_startup_trials:
            if isinstance(param_distribution, FloatDistribution):
                if param_distribution.log:
                    return float(np.exp(self.rng.uniform(
                        np.log(param_distribution.low),
                        np.log(param_distribution.high)
                    )))
                return float(self.rng.uniform(param_distribution.low, param_distribution.high))
            elif isinstance(param_distribution, IntDistribution):
                if param_distribution.log:
                    return int(np.exp(self.rng.uniform(
                        np.log(param_distribution.low),
                        np.log(param_distribution.high)
                    )))
                return int(self.rng.randint(param_distribution.low, param_distribution.high + 1))

        if self._param_names is None:
            self._build_param_info(study, trial)

        if param_name == self._param_names[0]:
            self._fit_and_suggest(study)

        if hasattr(self, '_next_suggestion') and param_name in self._next_suggestion:
            return self._next_suggestion[param_name]

        # Fallback
        if isinstance(param_distribution, FloatDistribution):
            if param_distribution.log:
                return float(np.exp(self.rng.uniform(
                    np.log(param_distribution.low),
                    np.log(param_distribution.high)
                )))
            return float(self.rng.uniform(param_distribution.low, param_distribution.high))
        elif isinstance(param_distribution, IntDistribution):
            return int(self.rng.randint(param_distribution.low, param_distribution.high + 1))

    def _build_param_info(self, study: Study, trial: FrozenTrial):
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
        if completed:
            self._param_names = list(completed[0].params.keys())
            self._param_distributions = {}
            for t in completed:
                for name, dist in t.distributions.items():
                    if name not in self._param_distributions:
                        self._param_distributions[name] = dist

    def _fit_and_suggest(self, study: Study):
        """Fit RF and suggest next point."""
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]

        if len(completed) < self.n_startup_trials:
            return

        # Build X and y (normalized)
        X = []
        y = []

        for t in completed:
            x_row = []
            for name in self._param_names:
                val = t.params[name]
                dist = self._param_distributions[name]
                if isinstance(dist, FloatDistribution):
                    if dist.log:
                        val = (np.log(val) - np.log(dist.low)) / (np.log(dist.high) - np.log(dist.low))
                    else:
                        val = (val - dist.low) / (dist.high - dist.low)
                elif isinstance(dist, IntDistribution):
                    if dist.log:
                        val = (np.log(val) - np.log(dist.low)) / (np.log(dist.high) - np.log(dist.low))
                    else:
                        val = (val - dist.low) / (dist.high - dist.low)
                x_row.append(val)
            X.append(x_row)
            y.append(t.value if study.direction.name == "MAXIMIZE" else -t.value)

        X = np.array(X)
        y = np.array(y)

        # Fit RF
        try:
            self.rf.fit(X, y)
            self.is_fitted = True
        except:
            self._next_suggestion = self._random_suggestion()
            return

        # Use RF to evaluate random candidates (SMAC-style)
        n_candidates = 1000
        candidates = self.rng.uniform(0, 1, (n_candidates, len(self._param_names)))

        # Get RF predictions (mean from trees)
        predictions = np.zeros(n_candidates)
        for tree in self.rf.estimators_:
            predictions += tree.predict(candidates)
        predictions /= len(self.rf.estimators_)

        # Select best candidate
        best_idx = np.argmax(predictions)
        best_x = candidates[best_idx]

        # Convert back to original scale
        self._next_suggestion = {}
        for i, name in enumerate(self._param_names):
            dist = self._param_distributions[name]
            val = best_x[i]

            if isinstance(dist, FloatDistribution):
                if dist.log:
                    val = np.exp(val * (np.log(dist.high) - np.log(dist.low)) + np.log(dist.low))
                else:
                    val = val * (dist.high - dist.low) + dist.low
                self._next_suggestion[name] = float(val)
            elif isinstance(dist, IntDistribution):
                if dist.log:
                    val = np.exp(val * (np.log(dist.high) - np.log(dist.low)) + np.log(dist.low))
                else:
                    val = val * (dist.high - dist.low) + dist.low
                self._next_suggestion[name] = int(round(val))

    def _random_suggestion(self):
        suggestion = {}
        for name, dist in self._param_distributions.items():
            if isinstance(dist, FloatDistribution):
                if dist.log:
                    val = np.exp(self.rng.uniform(np.log(dist.low), np.log(dist.high)))
                else:
                    val = self.rng.uniform(dist.low, dist.high)
                suggestion[name] = float(val)
            elif isinstance(dist, IntDistribution):
                suggestion[name] = int(self.rng.randint(dist.low, dist.high + 1))
        return suggestion


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class SearchSpace:
    """Hyperparameter search space definition."""
    batch_size: Tuple[int, int] = (16, 512)
    batch_size_log: bool = True
    learning_rate: Tuple[float, float] = (1.001e-4, 0.0999)  # Adjusted for LCBench
    learning_rate_log: bool = True
    momentum: Tuple[float, float] = (0.1001, 0.9899)  # Adjusted for LCBench
    weight_decay: Tuple[float, float] = (1.001e-5, 0.0999)  # Adjusted for LCBench
    weight_decay_log: bool = True
    num_layers: Tuple[int, int] = (1, 5)
    max_units: Tuple[int, int] = (64, 1024)
    max_units_log: bool = True
    max_dropout: Tuple[float, float] = (0.001, 0.999)  # Adjusted for LCBench
    epoch: int = 50


@dataclass
class EchoConfig:
    """ECHO sampler configuration."""
    warmup_trials: int = 5
    echo_ratio: float = 1.0
    exploration_noise: float = 0.05
    update_frequency: int = 1
    verbose: bool = False
    exploration_strategy: str = 'restart'
    initial_exploration: float = 0.3
    min_exploration: float = 0.1
    restart_patience: int = 15
    n_regions: int = 3
    ucb_beta: float = 2.0
    smart_noise: bool = True


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    name: str
    description: str
    datasets: Dict[str, str]
    n_seeds: int
    n_trials: int
    methods: List[str]  # NEW: Specify which methods to run
    search_space: SearchSpace = field(default_factory=SearchSpace)
    echo_config: EchoConfig = field(default_factory=EchoConfig)
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class TrialResult:
    """Single trial result."""
    trial_number: int
    config: Dict
    accuracy: float


@dataclass
class RunResult:
    """Single run (one seed, one method) result."""
    dataset: str
    seed: int
    method: str
    best_accuracy: float
    best_trial: int
    best_config: Dict
    trial_history: List[float]
    best_so_far: List[float]
    time_seconds: float
    all_trials: List[TrialResult]


# =============================================================================
# LCBench Dataset Definitions
# =============================================================================

LCBENCH_EASY = {
    "segment": "167149",
    "vehicle": "167185",
}

LCBENCH_MEDIUM = {
    "kc1": "167181",
    "credit-g": "167190",
    "blood-transfusion": "167184",
    "australian": "167104",
}

LCBENCH_HARD = {
    "higgs": "168330",
    "helena": "168329",
    "jannis": "168331",
}

LCBENCH_ALL = {**LCBENCH_EASY, **LCBENCH_MEDIUM, **LCBENCH_HARD}
LCBENCH_SUBSET = {**LCBENCH_EASY, **LCBENCH_MEDIUM}  # 6 datasets for ablations

# Default methods for experiments
DEFAULT_METHODS = ['random', 'tpe', 'gpbo', 'cmaes', 'smac', 'echo']
BASELINE_METHODS = ['random', 'tpe', 'gpbo', 'smac', 'echo']  # Without CMA-ES (can be slow)


# =============================================================================
# Experiment Manager
# =============================================================================

class ExperimentManager:
    """Manages experiment execution, saving, and reporting."""

    # Method display names and colors
    METHOD_INFO = {
        'random': {'name': 'Random', 'color': '#2ca02c', 'marker': 'o'},
        'tpe': {'name': 'TPE', 'color': '#1f77b4', 'marker': 's'},
        'gpbo': {'name': 'GP-BO', 'color': '#9467bd', 'marker': '^'},
        'cmaes': {'name': 'CMA-ES', 'color': '#8c564b', 'marker': 'D'},
        'smac': {'name': 'SMAC', 'color': '#e377c2', 'marker': 'v'},
        'echo': {'name': 'ECHO', 'color': '#ff7f0e', 'marker': '*'},
    }

    def __init__(self, output_base: str = "output_extended"):
        self.output_base = Path(output_base)
        self.output_base.mkdir(exist_ok=True)

        self.experiment_dir = None
        self.experiment_name = None
        self.experiment_num = None
        self.config = None
        self.results: List[RunResult] = []

    def _get_next_experiment_number(self) -> int:
        """Find next available experiment number."""
        existing = [d for d in self.output_base.iterdir()
                    if d.is_dir() and d.name.startswith("Experiment_")]

        if not existing:
            return 1

        numbers = []
        for d in existing:
            try:
                num = int(d.name.split("_")[1])
                numbers.append(num)
            except (IndexError, ValueError):
                continue

        return max(numbers) + 1 if numbers else 1

    def create_experiment(self, config: ExperimentConfig) -> Path:
        """Create new experiment directory."""
        exp_num = self._get_next_experiment_number()
        self.experiment_num = exp_num
        exp_name = f"Experiment_{exp_num:02d}"  # Capital E
        self.experiment_name = exp_name
        self.experiment_dir = self.output_base / exp_name
        self.experiment_dir.mkdir(exist_ok=True)

        # Create subdirectories
        (self.experiment_dir / "plots").mkdir(exist_ok=True)
        (self.experiment_dir / "data").mkdir(exist_ok=True)

        self.config = config
        self.results = []

        print(f"Created experiment: {self.experiment_dir}")
        return self.experiment_dir

    def _create_sampler(self, method: str, seed: int):
        """Create sampler for the specified method."""
        ec = self.config.echo_config

        if method == "random":
            return RandomSampler(seed=seed)
        elif method == "tpe":
            return TPESampler(seed=seed)
        elif method == "gpbo":
            return GPBOSampler(seed=seed, n_startup_trials=10)
        elif method == "cmaes":
            return CmaEsSampler(seed=seed, n_startup_trials=10)
        elif method == "smac":
            return SMACLikeSampler(seed=seed, n_startup_trials=10)
        elif method == "echo":
            return EchoSampler(
                warmup_trials=ec.warmup_trials,
                echo_ratio=ec.echo_ratio,
                exploration_noise=ec.exploration_noise,
                update_frequency=ec.update_frequency,
                seed=seed,
                verbose=ec.verbose,
                exploration_strategy=ec.exploration_strategy,
                initial_exploration=ec.initial_exploration,
                min_exploration=ec.min_exploration,
                restart_patience=ec.restart_patience,
                n_regions=ec.n_regions,
                ucb_beta=ec.ucb_beta,
                smart_noise=ec.smart_noise,
            )
        else:
            raise ValueError(f"Unknown method: {method}")

    def run_single(self, dataset: str, task_id: str, seed: int,
                   method: str) -> RunResult:
        """Run single experiment."""

        bench = benchmark_set.BenchmarkSet("lcbench")
        bench.set_instance(task_id)

        trial_history = []
        best_so_far = []
        all_trials = []
        current_best = -np.inf

        ss = self.config.search_space

        # LCBench bounds for clipping
        LCBENCH_BOUNDS = {
            "learning_rate": (1.0001e-4, 0.09999),
            "weight_decay": (1.0001e-5, 0.09999),
            "momentum": (0.1001, 0.9899),
            "max_dropout": (0.001, 0.999),
        }

        def clip_value(name, value):
            if name in LCBENCH_BOUNDS:
                low, high = LCBENCH_BOUNDS[name]
                return max(low, min(high, value))
            return value

        def objective(trial):
            nonlocal current_best

            config = {
                "batch_size": trial.suggest_int("batch_size", ss.batch_size[0],
                                                 ss.batch_size[1], log=ss.batch_size_log),
                "learning_rate": clip_value("learning_rate",
                    trial.suggest_float("learning_rate", ss.learning_rate[0],
                                        ss.learning_rate[1], log=ss.learning_rate_log)),
                "momentum": clip_value("momentum",
                    trial.suggest_float("momentum", ss.momentum[0], ss.momentum[1])),
                "weight_decay": clip_value("weight_decay",
                    trial.suggest_float("weight_decay", ss.weight_decay[0],
                                        ss.weight_decay[1], log=ss.weight_decay_log)),
                "num_layers": trial.suggest_int("num_layers", ss.num_layers[0], ss.num_layers[1]),
                "max_units": trial.suggest_int("max_units", ss.max_units[0],
                                                ss.max_units[1], log=ss.max_units_log),
                "max_dropout": clip_value("max_dropout",
                    trial.suggest_float("max_dropout", ss.max_dropout[0], ss.max_dropout[1])),
                "epoch": ss.epoch,
                "OpenML_task_id": task_id,
            }

            result = bench.objective_function(config)
            acc = result[0]["val_accuracy"]

            trial_history.append(acc)
            current_best = max(current_best, acc)
            best_so_far.append(current_best)

            all_trials.append(TrialResult(
                trial_number=len(trial_history),
                config={k: v for k, v in config.items() if k != "OpenML_task_id"},
                accuracy=acc
            ))

            return acc

        # Create sampler
        sampler = self._create_sampler(method, seed)

        study = optuna.create_study(direction="maximize", sampler=sampler)

        start = time.time()
        study.optimize(objective, n_trials=self.config.n_trials, show_progress_bar=False)
        elapsed = time.time() - start

        return RunResult(
            dataset=dataset,
            seed=seed,
            method=method,
            best_accuracy=study.best_value,
            best_trial=study.best_trial.number,
            best_config=study.best_params,
            trial_history=trial_history,
            best_so_far=best_so_far,
            time_seconds=elapsed,
            all_trials=all_trials
        )

    def run_experiment(self):
        """Run full experiment with all specified methods."""

        methods = self.config.methods
        n_methods = len(methods)

        print("\n" + "=" * 70)
        print(f"  EXPERIMENT: {self.config.name}")
        print("=" * 70)
        print(f"  {self.config.description}")
        print(f"  Datasets: {list(self.config.datasets.keys())}")
        print(f"  Seeds: {self.config.n_seeds}")
        print(f"  Trials: {self.config.n_trials}")
        print(f"  Methods: {', '.join([self.METHOD_INFO[m]['name'] for m in methods])}")
        print("=" * 70)

        total_runs = len(self.config.datasets) * self.config.n_seeds * n_methods
        run_count = 0

        for dataset, task_id in self.config.datasets.items():
            print(f"\n[DATASET] {dataset}")
            print("-" * 50)

            for seed in range(self.config.n_seeds):
                run_count += 1
                print(f"  Seed {seed+1}/{self.config.n_seeds}: ", end="", flush=True)

                for method in methods:
                    method_name = self.METHOD_INFO[method]['name']
                    print(f"{method_name}...", end=" ", flush=True)

                    try:
                        result = self.run_single(dataset, task_id, seed, method)
                        self.results.append(result)
                        print(f"{result.best_accuracy:.1f}%", end=" | ", flush=True)
                    except Exception as e:
                        print(f"ERROR: {e}", end=" | ", flush=True)
                        # Add placeholder result
                        self.results.append(RunResult(
                            dataset=dataset, seed=seed, method=method,
                            best_accuracy=0.0, best_trial=0, best_config={},
                            trial_history=[], best_so_far=[], time_seconds=0.0, all_trials=[]
                        ))

                print()  # newline

        print("\n" + "=" * 70)
        print("  Experiment completed!")
        print("=" * 70)

    def generate_plots(self):
        """Generate all plots with all methods."""

        print("\n  Generating plots...")
        plots_dir = self.experiment_dir / "plots"

        datasets = list(self.config.datasets.keys())
        methods = self.config.methods
        n_datasets = len(datasets)

        # =====================
        # 1. Convergence Curves
        # =====================
        n_cols = min(3, n_datasets)
        n_rows = (n_datasets + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
        if n_datasets == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)

        for idx, dataset in enumerate(datasets):
            row, col = idx // n_cols, idx % n_cols
            ax = axes[row, col]

            n_trials = self.config.n_trials
            trials = np.arange(1, n_trials + 1)

            for method in methods:
                method_results = [r for r in self.results
                                 if r.dataset == dataset and r.method == method
                                 and len(r.best_so_far) > 0]

                if not method_results:
                    continue

                best_curves = np.array([r.best_so_far for r in method_results])
                mean_curve = best_curves.mean(axis=0)
                std_curve = best_curves.std(axis=0)

                info = self.METHOD_INFO[method]
                ax.plot(trials, mean_curve, color=info['color'],
                       linewidth=2, label=info['name'])
                ax.fill_between(trials, mean_curve - std_curve, mean_curve + std_curve,
                              color=info['color'], alpha=0.2)

            ax.set_title(f'{dataset.upper()}', fontweight='bold')
            ax.set_xlabel('Trial')
            ax.set_ylabel('Best Accuracy (%)')
            ax.legend(loc='lower right', fontsize=8)
            ax.grid(True, linestyle='--', alpha=0.5)

        # Hide unused subplots
        for idx in range(n_datasets, n_rows * n_cols):
            row, col = idx // n_cols, idx % n_cols
            axes[row, col].set_visible(False)

        fig.suptitle(f'{self.experiment_name}: {self.config.name}\nConvergence Curves (Mean ± Std, n={self.config.n_seeds} seeds)',
                     fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(plots_dir / f"{self.experiment_name}_convergence_curves.png",
                   dpi=150, bbox_inches='tight')
        plt.close()

        # =====================
        # 2. Box Plot
        # =====================
        fig, ax = plt.subplots(figsize=(max(12, 2 * n_datasets * len(methods)), 6))

        positions = []
        all_data = {method: [] for method in methods}

        width = 0.8 / len(methods)

        for i, dataset in enumerate(datasets):
            base_pos = i * (len(methods) + 1)

            for j, method in enumerate(methods):
                accs = [r.best_accuracy for r in self.results
                       if r.dataset == dataset and r.method == method]
                all_data[method].append(accs)

                pos = base_pos + j * width
                info = self.METHOD_INFO[method]
                bp = ax.boxplot([accs], positions=[pos], widths=width * 0.8,
                               patch_artist=True,
                               boxprops=dict(facecolor=info['color'], alpha=0.7))

            positions.append(base_pos + (len(methods) - 1) * width / 2)

        ax.set_xticks(positions)
        ax.set_xticklabels([d.upper() for d in datasets])
        ax.set_ylabel('Best Accuracy (%)')

        # Legend
        legend_elements = [plt.Rectangle((0,0), 1, 1, facecolor=self.METHOD_INFO[m]['color'],
                          alpha=0.7, label=self.METHOD_INFO[m]['name'])
                          for m in methods]
        ax.legend(handles=legend_elements, loc='lower right')

        ax.set_title(f'{self.experiment_name}: Performance Distribution')
        ax.grid(True, linestyle='--', alpha=0.5, axis='y')

        plt.tight_layout()
        plt.savefig(plots_dir / f"{self.experiment_name}_boxplot_comparison.png",
                   dpi=150, bbox_inches='tight')
        plt.close()

        # =====================
        # 3. Summary Bar Plot
        # =====================
        fig, ax = plt.subplots(figsize=(max(10, n_datasets * 1.5), 6))

        x = np.arange(n_datasets)
        width = 0.8 / len(methods)

        for j, method in enumerate(methods):
            means = []
            stds = []
            for dataset in datasets:
                accs = [r.best_accuracy for r in self.results
                       if r.dataset == dataset and r.method == method]
                means.append(np.mean(accs) if accs else 0)
                stds.append(np.std(accs) if accs else 0)

            info = self.METHOD_INFO[method]
            offset = (j - len(methods)/2 + 0.5) * width
            ax.bar(x + offset, means, width * 0.9, yerr=stds,
                  label=info['name'], color=info['color'], alpha=0.8,
                  capsize=3)

        ax.set_xticks(x)
        ax.set_xticklabels([d.upper() for d in datasets])
        ax.set_ylabel('Best Accuracy (%)')
        ax.legend(loc='lower right')
        ax.set_title(f'{self.experiment_name}: Mean Performance Comparison')
        ax.grid(True, linestyle='--', alpha=0.5, axis='y')

        plt.tight_layout()
        plt.savefig(plots_dir / f"{self.experiment_name}_summary_barplot.png",
                   dpi=150, bbox_inches='tight')
        plt.close()

        # =====================
        # 4. Win Rate Heatmap
        # =====================
        # ECHO vs all others
        win_matrix = np.zeros((len(methods) - 1, n_datasets))
        method_names_no_echo = [m for m in methods if m != 'echo']

        for i, other_method in enumerate(method_names_no_echo):
            for j, dataset in enumerate(datasets):
                echo_accs = [r.best_accuracy for r in self.results
                            if r.dataset == dataset and r.method == 'echo']
                other_accs = [r.best_accuracy for r in self.results
                             if r.dataset == dataset and r.method == other_method]

                if echo_accs and other_accs:
                    wins = sum(1 for e, o in zip(echo_accs, other_accs) if e > o)
                    win_matrix[i, j] = wins / len(echo_accs) * 100

        if len(method_names_no_echo) > 0:
            fig, ax = plt.subplots(figsize=(max(8, n_datasets), max(4, len(method_names_no_echo))))

            im = ax.imshow(win_matrix, cmap='RdYlGn', vmin=0, vmax=100, aspect='auto')

            ax.set_xticks(np.arange(n_datasets))
            ax.set_yticks(np.arange(len(method_names_no_echo)))
            ax.set_xticklabels([d.upper() for d in datasets])
            ax.set_yticklabels([f"ECHO vs {self.METHOD_INFO[m]['name']}"
                               for m in method_names_no_echo])

            # Add text annotations
            for i in range(len(method_names_no_echo)):
                for j in range(n_datasets):
                    text = ax.text(j, i, f'{win_matrix[i, j]:.0f}%',
                                  ha='center', va='center', color='black', fontsize=10)

            ax.set_title(f'{self.experiment_name}: ECHO Win Rate (%)')
            plt.colorbar(im, ax=ax, label='Win Rate (%)')

            plt.tight_layout()
            plt.savefig(plots_dir / f"{self.experiment_name}_win_rate_heatmap.png",
                       dpi=150, bbox_inches='tight')
            plt.close()

        print(f"  Saved plots to {plots_dir}")

    def generate_report(self):
        """Generate detailed experiment report."""
        report_path = self.experiment_dir / f"{self.experiment_name}_report.txt"

        methods = self.config.methods

        with open(report_path, 'w', encoding='utf-8') as f:
            # Header
            f.write("=" * 80 + "\n")
            f.write(f"  ECHO EXPERIMENT REPORT - {self.experiment_name.upper()}\n")
            f.write("=" * 80 + "\n\n")

            # 1. Experiment Identification
            f.write("-" * 80 + "\n")
            f.write("  1. EXPERIMENT IDENTIFICATION\n")
            f.write("-" * 80 + "\n\n")

            f.write(f"  Experiment ID:    {self.experiment_name}\n")
            f.write(f"  Experiment #:     {self.experiment_num}\n")
            f.write(f"  Name:             {self.config.name}\n")
            f.write(f"  Description:      {self.config.description}\n")
            f.write(f"  Timestamp:        {self.config.timestamp}\n")
            f.write(f"  Output Directory: {self.experiment_dir}\n\n")

            # 2. Experiment Configuration
            f.write("-" * 80 + "\n")
            f.write("  2. EXPERIMENT CONFIGURATION\n")
            f.write("-" * 80 + "\n\n")

            f.write(f"  Datasets ({len(self.config.datasets)}):\n")
            for dataset, task_id in self.config.datasets.items():
                f.write(f"    - {dataset:<20} (task_id: {task_id})\n")
            f.write("\n")

            f.write(f"  Seeds:    {self.config.n_seeds}\n")
            f.write(f"  Trials:   {self.config.n_trials}\n")
            f.write(f"  Methods:  {', '.join([self.METHOD_INFO[m]['name'] for m in methods])}\n\n")

            n_runs = len(self.config.datasets) * self.config.n_seeds * len(methods)
            f.write(f"  Total Runs: {len(self.config.datasets)} × {self.config.n_seeds} × {len(methods)} = {n_runs}\n\n")

            # 3. Search Space
            f.write("-" * 80 + "\n")
            f.write("  3. HYPERPARAMETER SEARCH SPACE\n")
            f.write("-" * 80 + "\n\n")

            ss = self.config.search_space
            f.write(f"  {'Parameter':<20} {'Range':<30} {'Scale':<10}\n")
            f.write(f"  {'-'*60}\n")
            f.write(f"  {'batch_size':<20} [{ss.batch_size[0]}, {ss.batch_size[1]}]{'':>19} {'log' if ss.batch_size_log else 'linear'}\n")
            f.write(f"  {'learning_rate':<20} [{ss.learning_rate[0]:.2e}, {ss.learning_rate[1]:.2e}]{'':>10} {'log' if ss.learning_rate_log else 'linear'}\n")
            f.write(f"  {'momentum':<20} [{ss.momentum[0]}, {ss.momentum[1]}]{'':>17} linear\n")
            f.write(f"  {'weight_decay':<20} [{ss.weight_decay[0]:.2e}, {ss.weight_decay[1]:.2e}]{'':>10} {'log' if ss.weight_decay_log else 'linear'}\n")
            f.write(f"  {'num_layers':<20} [{ss.num_layers[0]}, {ss.num_layers[1]}]{'':>23} linear\n")
            f.write(f"  {'max_units':<20} [{ss.max_units[0]}, {ss.max_units[1]}]{'':>18} {'log' if ss.max_units_log else 'linear'}\n")
            f.write(f"  {'max_dropout':<20} [{ss.max_dropout[0]}, {ss.max_dropout[1]}]{'':>19} linear\n")
            f.write(f"  {'epoch':<20} {ss.epoch} (fixed)\n\n")

            # 4. ECHO Configuration
            f.write("-" * 80 + "\n")
            f.write("  4. ECHO SAMPLER CONFIGURATION\n")
            f.write("-" * 80 + "\n\n")

            ec = self.config.echo_config
            f.write(f"  {'Parameter':<25} {'Value':<20} {'Description'}\n")
            f.write(f"  {'-'*70}\n")
            f.write(f"  {'warmup_trials':<25} {ec.warmup_trials:<20} Initial random trials\n")
            f.write(f"  {'echo_ratio':<25} {ec.echo_ratio:<20} CF vs TPE ratio (1.0=100% CF)\n")
            f.write(f"  {'exploration_noise':<25} {ec.exploration_noise:<20} Noise magnitude\n")
            f.write(f"  {'update_frequency':<25} {ec.update_frequency:<20} GP update frequency\n")
            f.write(f"  {'exploration_strategy':<25} {ec.exploration_strategy:<20} Exploration mode\n")
            f.write(f"  {'initial_exploration':<25} {ec.initial_exploration:<20} Initial exploration rate\n")
            f.write(f"  {'min_exploration':<25} {ec.min_exploration:<20} Minimum exploration rate\n")
            f.write(f"  {'restart_patience':<25} {ec.restart_patience:<20} Trials before restart\n")
            f.write(f"  {'smart_noise':<25} {ec.smart_noise:<20} Use sensitivity-based noise\n")
            f.write(f"  {'ucb_beta':<25} {ec.ucb_beta:<20} UCB exploration coefficient\n")
            f.write(f"  {'n_regions':<25} {ec.n_regions:<20} Multi-region count\n\n")

            # 5. Per-Dataset Results
            f.write("-" * 80 + "\n")
            f.write("  5. PER-DATASET RESULTS\n")
            f.write("-" * 80 + "\n\n")

            from scipy import stats

            for dataset in self.config.datasets.keys():
                f.write(f"  [{dataset.upper()}]\n")
                f.write(f"  {'-'*60}\n")

                # Results per method
                method_results = {}
                for method in methods:
                    accs = [r.best_accuracy for r in self.results
                           if r.dataset == dataset and r.method == method]
                    if accs:
                        method_results[method] = accs
                        mean, std = np.mean(accs), np.std(accs)
                        f.write(f"  {self.METHOD_INFO[method]['name']:<15} {mean:.2f}% ± {std:.2f}%\n")

                f.write("\n")

                # Statistical tests (ECHO vs others)
                if 'echo' in method_results:
                    echo_accs = method_results['echo']
                    f.write("  Statistical Tests (ECHO vs others):\n")

                    for method in methods:
                        if method != 'echo' and method in method_results:
                            other_accs = method_results[method]
                            diff = np.mean(echo_accs) - np.mean(other_accs)

                            # Wilcoxon signed-rank test
                            try:
                                _, p_wilcox = stats.wilcoxon(echo_accs, other_accs)
                            except:
                                p_wilcox = 1.0

                            # Cohen's d
                            pooled_std = np.sqrt((np.std(echo_accs)**2 + np.std(other_accs)**2) / 2)
                            cohens_d = diff / pooled_std if pooled_std > 0 else 0

                            sig = '***' if p_wilcox < 0.001 else '**' if p_wilcox < 0.01 else '*' if p_wilcox < 0.05 else ''
                            f.write(f"    vs {self.METHOD_INFO[method]['name']:<10}: {diff:+.2f}% (p={p_wilcox:.4f}{sig}, d={cohens_d:.2f})\n")

                f.write("\n")

            # 6. Overall Statistical Analysis
            f.write("-" * 80 + "\n")
            f.write("  6. OVERALL STATISTICAL ANALYSIS\n")
            f.write("-" * 80 + "\n\n")

            # Overall means
            f.write("  Overall Means:\n")
            all_method_results = {}
            for method in methods:
                accs = [r.best_accuracy for r in self.results if r.method == method]
                if accs:
                    all_method_results[method] = accs
                    f.write(f"    {self.METHOD_INFO[method]['name']:<15} {np.mean(accs):.2f}% ± {np.std(accs):.2f}%\n")

            f.write("\n  Pairwise Comparisons (ECHO vs others):\n")
            f.write(f"  {'-'*75}\n")
            f.write(f"  {'Comparison':<20} {'Diff':>8} {'p-Wilcox':>12} {'p-ttest':>10} {'Cohen d':>10} {'Effect':>12} {'W/T/L':>10}\n")
            f.write(f"  {'-'*75}\n")

            if 'echo' in all_method_results:
                echo_all = all_method_results['echo']

                for method in methods:
                    if method != 'echo' and method in all_method_results:
                        other_all = all_method_results[method]
                        diff = np.mean(echo_all) - np.mean(other_all)

                        try:
                            _, p_wilcox = stats.wilcoxon(echo_all, other_all)
                        except:
                            p_wilcox = 1.0

                        _, p_ttest = stats.ttest_ind(echo_all, other_all)

                        pooled_std = np.sqrt((np.std(echo_all)**2 + np.std(other_all)**2) / 2)
                        cohens_d = diff / pooled_std if pooled_std > 0 else 0

                        # Effect size interpretation
                        if abs(cohens_d) < 0.2:
                            effect = "negligible"
                        elif abs(cohens_d) < 0.5:
                            effect = "small"
                        elif abs(cohens_d) < 0.8:
                            effect = "medium"
                        else:
                            effect = "large"

                        # Win/Tie/Loss
                        wins = sum(1 for e, o in zip(echo_all, other_all) if e > o)
                        ties = sum(1 for e, o in zip(echo_all, other_all) if e == o)
                        losses = len(echo_all) - wins - ties

                        sig = '***' if p_wilcox < 0.001 else '**' if p_wilcox < 0.01 else '*' if p_wilcox < 0.05 else ''

                        method_name = self.METHOD_INFO[method]['name']
                        f.write(f"  ECHO vs {method_name:<10} {diff:+.2f}%    {p_wilcox:.4f}{sig:<3}    {p_ttest:.4f}    {cohens_d:.3f} {effect:>12}    {wins}/{ties}/{losses}\n")

            f.write("\n  (* p<0.05, ** p<0.01, *** p<0.001)\n\n")

            # 7. Convergence Analysis
            f.write("-" * 80 + "\n")
            f.write("  7. CONVERGENCE ANALYSIS\n")
            f.write("-" * 80 + "\n\n")

            checkpoints = [10, 20, 30, 40, 50, 75, 100]
            checkpoints = [c for c in checkpoints if c <= self.config.n_trials]

            header = f"  {'Trial':<10}"
            for method in methods:
                header += f"{self.METHOD_INFO[method]['name']:>10}"
            f.write(header + "\n")
            f.write(f"  {'-'*70}\n")

            for cp in checkpoints:
                row = f"  {cp:<10}"
                for method in methods:
                    results_at_cp = []
                    for r in self.results:
                        if r.method == method and len(r.best_so_far) >= cp:
                            results_at_cp.append(r.best_so_far[cp-1])

                    if results_at_cp:
                        row += f"{np.mean(results_at_cp):>9.2f}%"
                    else:
                        row += f"{'N/A':>10}"
                f.write(row + "\n")

            f.write("\n")

            # 8. Timing
            f.write("-" * 80 + "\n")
            f.write("  8. TIMING INFORMATION\n")
            f.write("-" * 80 + "\n\n")

            for method in methods:
                times = [r.time_seconds for r in self.results if r.method == method]
                if times:
                    f.write(f"  {self.METHOD_INFO[method]['name']:<15} {np.mean(times):.1f}s ± {np.std(times):.1f}s per run\n")

            total_time = sum(r.time_seconds for r in self.results)
            f.write(f"\n  Total experiment time: {total_time/60:.1f} minutes\n\n")

            # 9. Output Files
            f.write("-" * 80 + "\n")
            f.write("  9. OUTPUT FILES\n")
            f.write("-" * 80 + "\n\n")

            f.write(f"  Directory: {self.experiment_dir}\n\n")
            f.write("  Plots:\n")
            f.write(f"    - {self.experiment_name}_convergence_curves.png\n")
            f.write(f"    - {self.experiment_name}_boxplot_comparison.png\n")
            f.write(f"    - {self.experiment_name}_summary_barplot.png\n")
            f.write(f"    - {self.experiment_name}_win_rate_heatmap.png\n\n")
            f.write("  Data:\n")
            f.write(f"    - {self.experiment_name}_results.json\n")
            f.write(f"    - {self.experiment_name}_config.json\n\n")

            # Footer
            f.write("=" * 80 + "\n")
            f.write(f"  END OF REPORT - {self.experiment_name.upper()}\n")
            f.write("=" * 80 + "\n")

        print(f"  Saved report to {report_path}")

    def save_data(self):
        """Save raw data as JSON."""

        data_dir = self.experiment_dir / "data"

        def convert(obj):
            if hasattr(obj, 'item'):
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj

        # Save config
        config_dict = {
            "experiment_id": self.experiment_name,
            "experiment_num": self.experiment_num,
            "name": self.config.name,
            "description": self.config.description,
            "timestamp": self.config.timestamp,
            "datasets": self.config.datasets,
            "n_seeds": self.config.n_seeds,
            "n_trials": self.config.n_trials,
            "methods": self.config.methods,
            "search_space": asdict(self.config.search_space),
            "echo_config": asdict(self.config.echo_config),
        }

        with open(data_dir / f"{self.experiment_name}_config.json", 'w') as f:
            json.dump(config_dict, f, indent=2)

        # Save results
        results_list = []
        for r in self.results:
            results_list.append({
                "experiment": self.experiment_name,
                "dataset": r.dataset,
                "seed": r.seed,
                "method": r.method,
                "best_accuracy": convert(r.best_accuracy),
                "best_trial": r.best_trial,
                "best_config": convert(r.best_config),
                "trial_history": convert(r.trial_history),
                "best_so_far": convert(r.best_so_far),
                "time_seconds": convert(r.time_seconds),
            })

        with open(data_dir / f"{self.experiment_name}_results.json", 'w') as f:
            json.dump(results_list, f, indent=2)

        print(f"  Saved data to {data_dir}")

    def run_full_pipeline(self, config: ExperimentConfig):
        """Run complete experiment pipeline."""
        self.create_experiment(config)
        self.run_experiment()
        self.generate_plots()
        self.generate_report()
        self.save_data()
        print(f"\n  ✓ Experiment complete: {self.experiment_dir}")


# =============================================================================
# Pre-configured Experiments
# =============================================================================

def get_main_experiment_config(n_seeds: int = 20, n_trials: int = 50) -> ExperimentConfig:
    """Main experiment: all methods on all datasets."""
    return ExperimentConfig(
        name="ECHO Main Experiment",
        description="Full comparison with all baselines on all LCBench datasets",
        datasets=LCBENCH_ALL,
        n_seeds=n_seeds,
        n_trials=n_trials,
        methods=['random', 'tpe', 'gpbo', 'smac', 'echo'],
        search_space=SearchSpace(),
        echo_config=EchoConfig(
            warmup_trials=5,
            echo_ratio=1.0,
            exploration_strategy='restart',
            smart_noise=True,
        ),
    )


def get_quick_test_config(n_seeds: int = 5, n_trials: int = 30) -> ExperimentConfig:
    """Quick test configuration."""
    return ExperimentConfig(
        name="Quick Test",
        description="Fast test run with fewer seeds and trials",
        datasets=LCBENCH_EASY,
        n_seeds=n_seeds,
        n_trials=n_trials,
        methods=['random', 'tpe', 'gpbo', 'echo'],
        search_space=SearchSpace(),
        echo_config=EchoConfig(),
    )


def get_ablation_strategy_config(strategy: str, n_seeds: int = 10) -> ExperimentConfig:
    """Ablation study for exploration strategy."""
    return ExperimentConfig(
        name=f"Ablation: Strategy={strategy}",
        description=f"Testing exploration strategy: {strategy}",
        datasets=LCBENCH_SUBSET,
        n_seeds=n_seeds,
        n_trials=50,
        methods=['random', 'tpe', 'gpbo', 'smac', 'echo'],
        search_space=SearchSpace(),
        echo_config=EchoConfig(exploration_strategy=strategy),
    )


def get_ablation_warmup_config(warmup: int, n_seeds: int = 10) -> ExperimentConfig:
    """Ablation study for warmup trials."""
    return ExperimentConfig(
        name=f"Ablation: Warmup={warmup}",
        description=f"Testing warmup_trials: {warmup}",
        datasets=LCBENCH_SUBSET,
        n_seeds=n_seeds,
        n_trials=50,
        methods=['random', 'tpe', 'gpbo', 'smac', 'echo'],
        search_space=SearchSpace(),
        echo_config=EchoConfig(warmup_trials=warmup),
    )


def get_ablation_ratio_config(ratio: float, n_seeds: int = 10) -> ExperimentConfig:
    """Ablation study for echo ratio."""
    return ExperimentConfig(
        name=f"Ablation: Ratio={ratio}",
        description=f"Testing echo_ratio: {ratio}",
        datasets=LCBENCH_SUBSET,
        n_seeds=n_seeds,
        n_trials=50,
        methods=['random', 'tpe', 'gpbo', 'smac', 'echo'],
        search_space=SearchSpace(),
        echo_config=EchoConfig(echo_ratio=ratio),
    )


def get_sample_efficiency_config(n_trials: int, n_seeds: int = 10) -> ExperimentConfig:
    """Sample efficiency experiment."""
    return ExperimentConfig(
        name=f"Efficiency: {n_trials} trials",
        description=f"Sample efficiency with {n_trials} trials",
        datasets=LCBENCH_SUBSET,
        n_seeds=n_seeds,
        n_trials=n_trials,
        methods=['random', 'tpe', 'gpbo', 'smac', 'echo'],
        search_space=SearchSpace(),
        echo_config=EchoConfig(
            restart_patience=max(15, n_trials // 5),
        ),
    )


def get_component_ablation_config(component: str, n_seeds: int = 10) -> ExperimentConfig:
    """Component ablation (smart_noise, cf_contribution)."""
    configs = {
        'smart_noise': EchoConfig(smart_noise=False),
        'no_cf': EchoConfig(echo_ratio=0.0),  # Pure random after warmup
    }

    return ExperimentConfig(
        name=f"Ablation: {component}",
        description=f"Testing component: {component}",
        datasets=LCBENCH_SUBSET,
        n_seeds=n_seeds,
        n_trials=50,
        methods=['random', 'tpe', 'gpbo', 'smac', 'echo'],
        search_space=SearchSpace(),
        echo_config=configs.get(component, EchoConfig()),
    )


# =============================================================================
# Main Entry Points
# =============================================================================

def run_all_paper_experiments(quick_mode: bool = False):
    """Run all experiments for the paper."""

    n_seeds_main = 10 if quick_mode else 20
    n_seeds_ablation = 5 if quick_mode else 10
    n_trials = 30 if quick_mode else 50

    experiments = []

    # 1. Main experiment
    experiments.append(("01_main", get_main_experiment_config(n_seeds=n_seeds_main, n_trials=n_trials)))

    # 2. Component ablations
    experiments.append(("02_ablation_smart_noise", get_component_ablation_config('smart_noise', n_seeds_ablation)))
    experiments.append(("03_ablation_no_cf", get_component_ablation_config('no_cf', n_seeds_ablation)))

    # 3. Strategy ablations
    for strategy in ['none', 'decay', 'restart', 'ucb']:
        experiments.append((f"04_strategy_{strategy}", get_ablation_strategy_config(strategy, n_seeds_ablation)))

    # 4. Warmup ablations
    for warmup in [3, 5, 10]:
        experiments.append((f"05_warmup_{warmup}", get_ablation_warmup_config(warmup, n_seeds_ablation)))

    # 5. Ratio ablations
    for ratio in [0.5, 0.75, 1.0]:
        experiments.append((f"06_ratio_{ratio}", get_ablation_ratio_config(ratio, n_seeds_ablation)))

    # 6. Sample efficiency
    for n_t in [25, 50, 100]:
        experiments.append((f"07_efficiency_{n_t}", get_sample_efficiency_config(n_t, n_seeds_ablation)))

    # Print plan
    print("\n" + "=" * 70)
    print("  ECHO PAPER EXPERIMENTS v2")
    print("  With baselines: Random, TPE, GP-BO, SMAC, ECHO")
    print("=" * 70)
    print(f"\n  Mode: {'QUICK' if quick_mode else 'FULL'}")
    print(f"  Total experiments: {len(experiments)}")

    total_runs = 0
    for name, config in experiments:
        n_runs = len(config.datasets) * config.n_seeds * len(config.methods)
        total_runs += n_runs
        print(f"    - {name}: {len(config.datasets)} datasets × {config.n_seeds} seeds × {len(config.methods)} methods = {n_runs} runs")

    print(f"\n  Total runs: {total_runs}")
    print("=" * 70)

    response = input("\n  Start experiments? [y/N]: ").strip().lower()
    if response != 'y':
        print("  Cancelled.")
        return

    # Run
    manager = ExperimentManager(output_base="output_extendedv2")

    for exp_name, config in experiments:
        print(f"\n{'#'*70}")
        print(f"  Starting: {exp_name}")
        print(f"{'#'*70}")

        try:
            manager.run_full_pipeline(config)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    # Quick test
    # manager = ExperimentManager()
    # manager.run_full_pipeline(get_quick_test_config(n_seeds=3))

    # Full paper experiments
    run_all_paper_experiments(quick_mode=False)