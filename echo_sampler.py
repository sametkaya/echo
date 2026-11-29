"""
ECHO Sampler - Enhanced Counterfactual-guided HPO
=================================================

A sampler for Optuna that uses counterfactual explanations (XAI) to guide
hyperparameter optimization.

Verbose Levels:
- 0 (False): Silent mode
- 1 (True):  Basic progress (warmup, new best, mode switches)
- 2:         Detailed (each trial's config, GP predictions, reasons)

Key Features:
- Counterfactual-guided exploration
- GP surrogate for predictions
- Multiple exploration strategies: decay, restart, ucb, multi_region
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
import warnings

# Suppress sklearn convergence warnings
warnings.filterwarnings('ignore', category=UserWarning)

import optuna
from optuna.samplers import BaseSampler, TPESampler
from optuna.distributions import (
    FloatDistribution,
    IntDistribution,
    CategoricalDistribution,
)
from optuna.trial import TrialState

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel
    from sklearn.preprocessing import StandardScaler
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    HAS_GP = True
except ImportError:
    HAS_GP = False
    warnings.warn("sklearn not found. Install with: pip install scikit-learn")


@dataclass
class Region:
    """A promising region in the search space."""
    center: Dict[str, float]
    best_value: float
    n_trials: int
    last_improvement: int


class EchoSampler(BaseSampler):
    """
    ECHO Sampler - Counterfactual-guided HPO with exploration strategies.

    Verbose Levels:
    - verbose=0 or False: Silent (no output)
    - verbose=1 or True:  Basic (warmup, new best, mode changes)
    - verbose=2:          Detailed (config changes, GP predictions, reasoning)

    Exploration Strategies:
    - 'none':        Pure exploitation
    - 'decay':       Start high exploration, decay over time
    - 'restart':     Jump to new region if stuck
    - 'ucb':         Upper Confidence Bound
    - 'multi_region': Maintain multiple promising regions

    Example:
        sampler = EchoSampler(
            warmup_trials=5,
            echo_ratio=1.0,
            exploration_strategy='restart',
            verbose=2  # Detailed explanations
        )
        study = optuna.create_study(sampler=sampler)
        study.optimize(objective, n_trials=50)
    """

    def __init__(
        self,
        warmup_trials: int = 5,
        echo_ratio: float = 1.0,
        exploration_noise: float = 0.05,
        update_frequency: int = 3,
        seed: Optional[int] = None,
        verbose: Union[bool, int] = 1,
        exploration_strategy: str = 'restart',
        initial_exploration: float = 0.3,
        min_exploration: float = 0.1,
        restart_patience: int = 15,
        n_regions: int = 3,
        ucb_beta: float = 2.0,
        smart_noise: bool = True,  # NEW: Enable/disable smart noise for ablation
    ):
        self.warmup_trials = warmup_trials
        self.echo_ratio = echo_ratio
        self.exploration_noise = exploration_noise
        self.update_frequency = update_frequency
        self.smart_noise = smart_noise  # NEW

        # Convert verbose to int: False=0, True=1, int=int
        if isinstance(verbose, bool):
            self.verbose = 1 if verbose else 0
        else:
            self.verbose = int(verbose)

        self.exploration_strategy = exploration_strategy
        self.initial_exploration = initial_exploration
        self.min_exploration = min_exploration
        self.restart_patience = restart_patience
        self.n_regions = n_regions
        self.ucb_beta = ucb_beta

        self._rng = np.random.RandomState(seed)
        self._tpe_sampler = TPESampler(seed=seed)

        # State
        self._param_names: List[str] = []
        self._distributions: Dict[str, Any] = {}
        self._X: List[np.ndarray] = []
        self._y: List[float] = []
        self._gp = None
        self._scaler = StandardScaler()
        self._is_fitted = False

        # Tracking
        self._best_value = -np.inf
        self._best_config = None
        self._trials_since_improvement = 0
        self._total_trials = 0
        self._regions: List[Region] = []
        self._current_region_idx = 0
        self._restart_count = 0

        # For detailed logging (used by callback)
        self._last_gp_prediction = None
        self._last_gp_std = None

        # Buffer for synchronized output (print in callback after trial completes)
        self._output_buffer: List[str] = []

        # Cache for tried configurations (Seçenek 3)
        self._tried_configs: set = set()
        self._max_cache_size = 1000  # Prevent memory issues

        # Parameter sensitivity tracking (for smart noise)
        self._param_sensitivity: Dict[str, float] = {}

    def get_callback(self, n_trials: int = None):
        """
        Return a callback function for Optuna study.optimize().

        This callback logs the actual result immediately after each trial completes.
        All output is synchronized - prints happen only after trial is done.

        Usage:
            study.optimize(objective, n_trials=50, callbacks=[sampler.get_callback(50)])
        """
        total_trials = n_trials
        first_trial_logged = [False]  # Use list to allow modification in closure

        def callback(study: "optuna.Study", trial: "optuna.trial.FrozenTrial"):
            if self.verbose < 2:
                self._output_buffer.clear()
                return

            # For first trial, sample_relative() wasn't called (no search space yet)
            # So we add initialization and header here
            if not first_trial_logged[0] and trial.number == 0:
                first_trial_logged[0] = True
                # Get param names from trial
                param_names = list(trial.params.keys())
                if param_names:
                    print(f"\n[ECHO] Initialized with {len(param_names)} parameters")
                    print(f"   Parameters: {', '.join(param_names)}")
                print(f"[ECHO] Warmup (1/{self.warmup_trials})")
                print(f"   Mode: Random exploration (building initial dataset)")

            # Print buffered output from sample_relative
            for line in self._output_buffer:
                print(line)
            self._output_buffer.clear()

            actual = trial.value
            if actual is None:
                return

            # Get GP prediction (stored during sample)
            gp_pred = self._last_gp_prediction

            # Check if this is a new best
            is_best = len(study.trials) == 1 or actual > study.best_value - 1e-10

            # Format result output
            result_line = f"   ┌─ Result: {actual:.4f}"

            if gp_pred is not None:
                error = actual - gp_pred
                result_line += f" (GP error: {error:+.4f})"

            if is_best:
                result_line += f" ★ NEW BEST!"
            else:
                result_line += f" (best: {study.best_value:.4f})"

            print(result_line)

            # Progress line
            n_completed = len(study.trials)
            if total_trials:
                pct = n_completed / total_trials * 100
                bar_len = int(pct / 5)  # 20 chars = 100%
                bar = "█" * bar_len + "░" * (20 - bar_len)
                print(f"   [{bar}] {n_completed}/{total_trials} ({pct:.0f}%) | Best: {study.best_value:.4f}")

            # Reset GP prediction
            self._last_gp_prediction = None

        return callback

    def _buffer(self, msg: str):
        """Add message to output buffer (will be printed in callback)."""
        self._output_buffer.append(msg)

    # =========================================================================
    # LOGGING METHODS
    # =========================================================================

    def _log(self, msg: str, level: int = 1):
        """Log message if verbose level is sufficient."""
        if self.verbose >= level:
            # Use buffer for synchronized output when verbose >= 2
            if self.verbose >= 2:
                self._buffer(f"[ECHO] {msg}")
            else:
                print(f"[ECHO] {msg}")

    def _log_trial_start(self, trial_num: int, mode: str, reason: str = ""):
        """Log the start of a trial with mode and reason."""
        if self.verbose >= 2:
            self._buffer(f"\n[Trial {trial_num}] {mode}")
            if reason:
                self._buffer(f"   Reason: {reason}")

    def _log_config_change(self, base_config: Dict, new_config: Dict, changed_params: List[str],
                           noise_added: bool = False, cache_hit: bool = False):
        """Log what parameters changed and why."""
        if self.verbose < 2:
            return

        # Handle special cases
        if cache_hit:
            self._buffer(f"   ⚠ Config already tried, falling back to TPE")
            return

        if not changed_params:
            self._buffer(f"   (No GP changes - same as best config)")
            return

        # Filter to only actually changed parameters
        actual_changes = []
        for param in changed_params:
            old_val = base_config.get(param)
            new_val = new_config.get(param)
            if old_val is None or new_val is None:
                continue
            # Check if actually different
            if isinstance(old_val, (int, float)) and isinstance(new_val, (int, float)):
                if abs(old_val - new_val) < 1e-6:
                    continue  # Skip unchanged
            elif old_val == new_val:
                continue  # Skip unchanged
            actual_changes.append(param)

        if not actual_changes:
            self._buffer(f"   (No effective changes after filtering)")
            return

        # Show noise indicator if applicable
        noise_indicator = " [+noise]" if noise_added else ""

        self._buffer(f"   Base config: {self._format_config(base_config)}")
        self._buffer(f"   Changes{noise_indicator}:")
        for param in actual_changes:
            old_val = base_config.get(param, "?")
            new_val = new_config.get(param, "?")
            dist = self._distributions.get(param)

            # Format values
            if isinstance(dist, FloatDistribution) and dist.log:
                self._buffer(f"      {param}: {old_val:.2e} → {new_val:.2e}")
            elif isinstance(old_val, float):
                self._buffer(f"      {param}: {old_val:.4f} → {new_val:.4f}")
            else:
                self._buffer(f"      {param}: {old_val} → {new_val}")

    def _log_gp_prediction(self, config: Dict, mean: float, std: float):
        """Log GP prediction for the configuration."""
        # Store for comparison with actual result
        self._last_gp_prediction = mean
        self._last_gp_std = std

        if self.verbose >= 2:
            self._buffer(f"   GP Prediction: {mean:.4f} ± {std:.4f} (95% CI: [{mean-1.96*std:.4f}, {mean+1.96*std:.4f}])")
            if self._best_value > -np.inf:
                delta = mean - self._best_value
                self._buffer(f"   vs Current Best: {delta:+.4f} ({'improvement' if delta > 0 else 'exploration'})")

    def _log_trial_result(self, actual: float, predicted: Optional[float] = None):
        """Log actual result and prediction accuracy."""
        if self.verbose >= 2 and predicted is not None:
            error = abs(actual - predicted)
            print(f"   Actual Result: {actual:.4f}")
            print(f"   Prediction Error: {error:.4f} ({'good' if error < 1.0 else 'high variance'})")

    def _format_config(self, config: Dict, max_params: int = 4) -> str:
        """Format config for display."""
        parts = []
        for i, (k, v) in enumerate(config.items()):
            if i >= max_params:
                parts.append("...")
                break
            dist = self._distributions.get(k)
            if isinstance(dist, FloatDistribution) and dist.log:
                parts.append(f"{k}={v:.2e}")
            elif isinstance(v, float):
                parts.append(f"{k}={v:.3f}")
            else:
                parts.append(f"{k}={v}")
        return ", ".join(parts)

    # =========================================================================
    # EXPLORATION RATE & STRATEGY
    # =========================================================================

    def _get_exploration_rate(self) -> float:
        """Get current exploration rate based on strategy."""
        if self.exploration_strategy == 'none':
            return 0.0
        elif self.exploration_strategy == 'decay':
            decay_trials = 100
            progress = min(1.0, self._total_trials / decay_trials)
            rate = self.initial_exploration - progress * (self.initial_exploration - self.min_exploration)
            return rate
        elif self.exploration_strategy == 'restart':
            if self._trials_since_improvement > self.restart_patience:
                return self.initial_exploration
            return self.min_exploration
        else:
            return self.initial_exploration

    def _should_explore(self) -> bool:
        """Decide whether to explore or exploit."""
        rate = self._get_exploration_rate()
        return self._rng.random() < rate

    def _should_restart(self) -> bool:
        """Check if we should restart from a new region."""
        if self.exploration_strategy not in ['restart', 'multi_region']:
            return False
        return self._trials_since_improvement >= self.restart_patience

    # =========================================================================
    # SAMPLING METHODS
    # =========================================================================

    def _sample_random_config(self) -> Dict[str, float]:
        """Sample a completely random configuration."""
        config = {}
        for name, dist in self._distributions.items():
            if isinstance(dist, FloatDistribution):
                if dist.log:
                    log_val = self._rng.uniform(np.log(dist.low), np.log(dist.high))
                    config[name] = float(np.exp(log_val))
                else:
                    config[name] = float(self._rng.uniform(dist.low, dist.high))
            elif isinstance(dist, IntDistribution):
                if dist.log:
                    log_val = self._rng.uniform(np.log(dist.low), np.log(dist.high))
                    config[name] = int(np.round(np.exp(log_val)))
                else:
                    config[name] = int(self._rng.randint(dist.low, dist.high + 1))
            elif isinstance(dist, CategoricalDistribution):
                config[name] = self._rng.choice(dist.choices)
        return config

    def _sample_far_from_explored(self) -> Dict[str, float]:
        """Sample from unexplored regions (for restart)."""
        if len(self._X) < 3:
            return self._sample_random_config()

        best_config = None
        best_min_dist = -1

        for _ in range(50):
            config = self._sample_random_config()
            config_array = self._config_to_array(config)

            if config_array is None:
                continue

            X_array = np.array(self._X)
            distances = np.sqrt(np.sum((X_array - config_array) ** 2, axis=1))
            min_dist = np.min(distances)

            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_config = config

        if self.verbose >= 2:
            self._buffer(f"   Sampled far point (distance from explored: {best_min_dist:.3f})")

        return best_config if best_config else self._sample_random_config()

    def _sample_ucb(self) -> Dict[str, float]:
        """Sample using Upper Confidence Bound strategy."""
        if not self._is_fitted:
            return self._sample_random_config()

        candidates = [self._sample_random_config() for _ in range(100)]

        best_config = None
        best_ucb = -np.inf
        best_mean = 0
        best_std = 0

        for config in candidates:
            config_array = self._config_to_array(config)
            if config_array is None:
                continue

            X_scaled = self._scaler.transform(config_array.reshape(1, -1))
            mean, std = self._gp.predict(X_scaled, return_std=True)
            ucb = mean[0] + self.ucb_beta * std[0]

            if ucb > best_ucb:
                best_ucb = ucb
                best_config = config
                best_mean = mean[0]
                best_std = std[0]

        if self.verbose >= 2 and best_config:
            self._buffer(f"   UCB selection: mean={best_mean:.4f}, std={best_std:.4f}, ucb={best_ucb:.4f}")
            self._buffer(f"   High uncertainty → exploring")

        return best_config if best_config else self._sample_random_config()

    # =========================================================================
    # DUPLICATE PREVENTION & SMART NOISE (Seçenek 2 + 3)
    # =========================================================================

    def _config_to_key(self, config: Dict[str, float]) -> tuple:
        """Convert config to hashable key for cache lookup."""
        # Round floats to 4 decimal places to catch near-duplicates
        items = []
        for name in sorted(config.keys()):
            val = config[name]
            if isinstance(val, float):
                val = round(val, 4)
            items.append((name, val))
        return tuple(items)

    def _is_duplicate_config(self, config: Dict[str, float]) -> bool:
        """Check if config was already tried."""
        key = self._config_to_key(config)
        return key in self._tried_configs

    def _add_to_cache(self, config: Dict[str, float]):
        """Add config to tried configs cache."""
        key = self._config_to_key(config)
        self._tried_configs.add(key)

        # Prevent unbounded memory growth
        if len(self._tried_configs) > self._max_cache_size:
            # Remove oldest entries (convert to list, remove first half)
            as_list = list(self._tried_configs)
            self._tried_configs = set(as_list[len(as_list)//2:])

    def _update_param_sensitivity(self):
        """Update parameter sensitivity based on GP gradients."""
        if not self._is_fitted or self._best_config is None:
            return

        base_array = self._config_to_array(self._best_config)
        if base_array is None:
            return

        X_scaled = self._scaler.transform(base_array.reshape(1, -1))
        base_pred, _ = self._gp.predict(X_scaled, return_std=True)

        # Test sensitivity for each parameter
        for i, param in enumerate(self._param_names):
            dist = self._distributions.get(param)
            if dist is None:
                continue

            # Create perturbed config (10% change)
            test_config = self._best_config.copy()
            current_val = test_config[param]

            if isinstance(dist, FloatDistribution):
                if dist.log:
                    new_val = current_val * 1.1  # +10%
                else:
                    range_size = dist.high - dist.low
                    new_val = current_val + 0.1 * range_size
                new_val = np.clip(new_val, dist.low, dist.high)
            elif isinstance(dist, IntDistribution):
                new_val = min(current_val + 1, dist.high)
            else:
                continue

            test_config[param] = new_val
            test_array = self._config_to_array(test_config)
            if test_array is None:
                continue

            X_test_scaled = self._scaler.transform(test_array.reshape(1, -1))
            test_pred, _ = self._gp.predict(X_test_scaled, return_std=True)

            # Sensitivity = absolute change in prediction
            self._param_sensitivity[param] = abs(test_pred[0] - base_pred[0])

    def _add_smart_noise(self, config: Dict[str, float]) -> Tuple[Dict[str, float], List[str]]:
        """
        Add intelligent noise to config when GP suggests no changes.

        Uses parameter sensitivity to choose which parameter to perturb.

        Returns:
            config: Modified configuration
            changed_params: List of changed parameter names
        """
        config = config.copy()

        # Update sensitivity if we have enough data
        if self._total_trials % 5 == 0:
            self._update_param_sensitivity()

        # Choose parameter to perturb
        if self._param_sensitivity:
            # Weight by sensitivity (more sensitive = more likely to try)
            params = list(self._param_sensitivity.keys())
            weights = np.array([self._param_sensitivity[p] for p in params])
            if weights.sum() > 0:
                weights = weights / weights.sum()
                param = self._rng.choice(params, p=weights)
            else:
                param = self._rng.choice(self._param_names)
        else:
            param = self._rng.choice(self._param_names)

        dist = self._distributions.get(param)
        if dist is None:
            return config, []

        # Add ±10-20% noise
        noise_factor = self._rng.uniform(0.85, 1.15)
        current_val = config[param]

        if isinstance(dist, FloatDistribution):
            if dist.log:
                new_val = current_val * noise_factor
            else:
                range_size = dist.high - dist.low
                new_val = current_val + (noise_factor - 1.0) * range_size
            new_val = float(np.clip(new_val, dist.low, dist.high))
            config[param] = new_val

        elif isinstance(dist, IntDistribution):
            # For int, shift by ±1 or ±2, ensure actual change
            possible_shifts = [-2, -1, 1, 2]
            valid_shifts = [s for s in possible_shifts
                           if dist.low <= current_val + s <= dist.high]

            if valid_shifts:
                shift = self._rng.choice(valid_shifts)
                new_val = int(current_val + shift)
            else:
                # Can't shift, pick random valid value different from current
                valid_vals = [v for v in range(dist.low, dist.high + 1) if v != current_val]
                if valid_vals:
                    new_val = int(self._rng.choice(valid_vals))
                else:
                    new_val = current_val  # Only one value possible
            config[param] = new_val
        else:
            return config, []

        if self.verbose >= 2:
            self._buffer(f"   [Smart Noise] Perturbing {param}: {current_val:.4g} → {new_val:.4g}")

        return config, [param]

    def _generate_counterfactual(self) -> Tuple[Optional[Dict[str, float]], List[str], float, float, bool]:
        """
        Generate counterfactual with GP-guided search.

        Includes:
        - Smart noise when GP suggests no changes (Seçenek 2)
        - Cache check to prevent duplicate trials (Seçenek 3)

        Returns:
            config: The counterfactual configuration (None if TPE fallback needed)
            changed_params: List of parameters that changed
            pred_mean: GP predicted mean
            pred_std: GP predicted std
            noise_added: Whether smart noise was added
        """
        noise_added = False

        if not self._is_fitted or self._best_config is None:
            config = self._sample_random_config()
            self._add_to_cache(config)
            return config, [], 0, 0, False

        base_config = self._best_config.copy()

        best_cf = None
        best_score = -np.inf
        best_mean = 0
        best_std = 0
        best_changed = []

        for _ in range(20):
            n_changes = self._rng.randint(1, 3)
            params_to_change = self._rng.choice(
                self._param_names,
                size=min(n_changes, len(self._param_names)),
                replace=False
            )

            cf_config = base_config.copy()

            for param in params_to_change:
                dist = self._distributions.get(param)
                if dist is None:
                    continue

                if isinstance(dist, FloatDistribution):
                    if dist.log:
                        cf_config[param] = float(np.exp(self._rng.uniform(
                            np.log(dist.low), np.log(dist.high))))
                    else:
                        cf_config[param] = float(self._rng.uniform(dist.low, dist.high))
                elif isinstance(dist, IntDistribution):
                    if dist.log:
                        cf_config[param] = int(np.round(np.exp(self._rng.uniform(
                            np.log(dist.low), np.log(dist.high)))))
                    else:
                        cf_config[param] = int(self._rng.randint(dist.low, dist.high + 1))
                elif isinstance(dist, CategoricalDistribution):
                    cf_config[param] = self._rng.choice(dist.choices)

            # Score with GP
            cf_array = self._config_to_array(cf_config)
            if cf_array is None:
                continue

            X_scaled = self._scaler.transform(cf_array.reshape(1, -1))
            pred_mean, pred_std = self._gp.predict(X_scaled, return_std=True)

            # Score: mean + small exploration bonus
            score = pred_mean[0] + 0.5 * pred_std[0]

            if score > best_score:
                best_score = score
                best_cf = cf_config
                best_mean = pred_mean[0]
                best_std = pred_std[0]
                best_changed = list(params_to_change)

        # === SEÇENEK 2: No changes? Add smart noise (if enabled) ===
        if best_cf is None or not best_changed:
            if self.smart_noise:
                if self.verbose >= 2:
                    self._buffer(f"   [GP] No improvement found, adding smart noise")
                best_cf, best_changed = self._add_smart_noise(base_config)
                noise_added = True

                # Re-evaluate with GP
                cf_array = self._config_to_array(best_cf)
                if cf_array is not None:
                    X_scaled = self._scaler.transform(cf_array.reshape(1, -1))
                    pred_mean, pred_std = self._gp.predict(X_scaled, return_std=True)
                    best_mean = pred_mean[0]
                    best_std = pred_std[0]
            else:
                # Smart noise disabled - use random perturbation
                if self.verbose >= 2:
                    self._buffer(f"   [GP] No improvement found, random perturbation (smart_noise=OFF)")
                best_cf = base_config.copy()
                # Pick random param and perturb
                if self._param_names:
                    param = self._rng.choice(self._param_names)
                    dist = self._distributions.get(param)
                    if dist and isinstance(dist, FloatDistribution):
                        noise = self._rng.uniform(-0.1, 0.1) * (dist.high - dist.low)
                        best_cf[param] = float(np.clip(best_cf[param] + noise, dist.low, dist.high))
                        best_changed = [param]

        # === SEÇENEK 3: Check cache for duplicates ===
        if self._is_duplicate_config(best_cf):
            # Try adding more noise up to 3 times
            for attempt in range(3):
                if self.smart_noise:
                    best_cf, best_changed = self._add_smart_noise(best_cf)
                else:
                    # Random perturbation when smart noise disabled
                    if self._param_names:
                        param = self._rng.choice(self._param_names)
                        dist = self._distributions.get(param)
                        if dist and isinstance(dist, FloatDistribution):
                            noise = self._rng.uniform(-0.1, 0.1) * (dist.high - dist.low)
                            best_cf[param] = float(np.clip(best_cf[param] + noise, dist.low, dist.high))
                            best_changed = [param]
                noise_added = True
                if not self._is_duplicate_config(best_cf):
                    break

            # Still duplicate? Fall back to TPE
            if self._is_duplicate_config(best_cf):
                if self.verbose >= 2:
                    self._buffer(f"   [Cache] Config still duplicate after noise, TPE fallback")
                return None, [], 0, 0, False

        # Add to cache
        self._add_to_cache(best_cf)

        return best_cf, best_changed, best_mean, best_std, noise_added

    # =========================================================================
    # HELPER METHODS
    # =========================================================================

    def _config_to_array(self, config: Dict[str, float]) -> Optional[np.ndarray]:
        """Convert config to normalized array."""
        arr = []
        for name in self._param_names:
            if name not in config:
                return None
            val = config[name]
            dist = self._distributions.get(name)

            if dist is None:
                return None

            if isinstance(dist, (FloatDistribution, IntDistribution)):
                if dist.log:
                    norm = (np.log(val) - np.log(dist.low)) / (np.log(dist.high) - np.log(dist.low) + 1e-10)
                else:
                    norm = (val - dist.low) / (dist.high - dist.low + 1e-10)
                arr.append(np.clip(norm, 0, 1))
            elif isinstance(dist, CategoricalDistribution):
                idx = list(dist.choices).index(val) if val in dist.choices else 0
                arr.append(idx / (len(dist.choices) - 1 + 1e-10))

        return np.array(arr)

    def _fit_gp(self):
        """Fit GP model on observations."""
        if len(self._X) < 3 or not HAS_GP:
            return

        X = np.array(self._X)
        y = np.array(self._y)

        try:
            X_scaled = self._scaler.fit_transform(X)

            kernel = ConstantKernel(1.0) * Matern(nu=2.5)
            self._gp = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                n_restarts_optimizer=3,
                random_state=42
            )
            self._gp.fit(X_scaled, y)
            self._is_fitted = True

            if self.verbose >= 2:
                self._buffer(f"   [GP] Fitted with {len(X)} observations")

        except Exception as e:
            if self.verbose >= 2:
                self._buffer(f"   [GP] Fit failed: {e}")
            self._is_fitted = False

    def _update_regions(self, config: Dict[str, float], value: float):
        """Update multi-region tracking."""
        for region in self._regions:
            dist = sum((config.get(k, 0) - region.center.get(k, 0))**2
                       for k in self._param_names) ** 0.5
            if dist < 0.3:
                if value > region.best_value:
                    region.center = config.copy()
                    region.best_value = value
                    region.last_improvement = self._total_trials
                region.n_trials += 1
                return

        if len(self._regions) < self.n_regions:
            self._regions.append(Region(
                center=config.copy(),
                best_value=value,
                n_trials=1,
                last_improvement=self._total_trials
            ))
        else:
            worst_idx = min(range(len(self._regions)),
                           key=lambda i: self._regions[i].best_value)
            if value > self._regions[worst_idx].best_value:
                self._regions[worst_idx] = Region(
                    center=config.copy(),
                    best_value=value,
                    n_trials=1,
                    last_improvement=self._total_trials
                )

    # =========================================================================
    # OPTUNA INTERFACE
    # =========================================================================

    def infer_relative_search_space(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
    ) -> Dict[str, Any]:
        """Return the search space for relative sampling."""
        search_space = {}

        for t in study.trials:
            if t.state == TrialState.COMPLETE:
                for name, dist in t.distributions.items():
                    if name not in search_space:
                        search_space[name] = dist

        if not search_space:
            return self._tpe_sampler.infer_relative_search_space(study, trial)

        return search_space

    def sample_independent(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        param_name: str,
        param_distribution: Any,
    ) -> Any:
        """Sample a single parameter (fallback to TPE)."""
        return self._tpe_sampler.sample_independent(
            study, trial, param_name, param_distribution
        )

    def sample_relative(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        search_space: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Sample all parameters using ECHO strategy."""

        if not search_space:
            return {}

        # Initialize distributions (without logging - callback handles first trial)
        if not self._param_names:
            self._param_names = list(search_space.keys())
            self._distributions = search_space

        # Update distributions if new params found
        for name, dist in search_space.items():
            if name not in self._distributions:
                self._param_names.append(name)
                self._distributions[name] = dist

        # Get completed trials
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
        n_completed = len(completed)
        self._total_trials = n_completed

        # Update observation history and log previous trial's actual result
        if completed and len(self._X) < n_completed:
            latest = completed[-1]
            config = {k: latest.params[k] for k in self._param_names if k in latest.params}

            if len(config) == len(self._param_names):
                config_array = self._config_to_array(config)
                if config_array is not None:
                    self._X.append(config_array)
                    self._y.append(latest.value)

                    # Result logging is now handled by callback (get_callback())

                    if latest.value > self._best_value:
                        self._best_value = latest.value
                        self._best_config = config.copy()
                        self._trials_since_improvement = 0
                        # "New best" is shown via "★ NEW BEST!" in callback result line
                    else:
                        self._trials_since_improvement += 1

                    if self.exploration_strategy == 'multi_region':
                        self._update_regions(config, latest.value)

        # =====================================================================
        # SAMPLING DECISION
        # =====================================================================

        # Warmup phase - use random sampling
        if n_completed < self.warmup_trials:
            self._log(f"Warmup ({n_completed + 1}/{self.warmup_trials})", level=1)
            if self.verbose >= 2:
                self._buffer(f"   Mode: Random exploration (building initial dataset)")
            self._last_gp_prediction = None
            return self._sample_random_config()

        # Update GP periodically
        if n_completed % self.update_frequency == 0:
            self._fit_gp()

        # Decide: ECHO or TPE?
        use_echo = self._rng.random() < self.echo_ratio

        if not use_echo:
            self._log("TPE fallback", level=1)
            if self.verbose >= 2:
                self._buffer(f"   Mode: TPE sampling (echo_ratio={self.echo_ratio:.0%})")
            self._last_gp_prediction = None
            return self._tpe_sampler.sample_relative(study, trial, search_space)

        # =====================================================================
        # ECHO SAMPLING WITH EXPLORATION STRATEGIES
        # =====================================================================

        config = None
        mode = "Counterfactual Exploitation"
        reason = ""

        # Check for restart
        if self._should_restart():
            self._restart_count += 1
            mode = f"RESTART #{self._restart_count}"
            reason = f"No improvement for {self._trials_since_improvement} trials (patience={self.restart_patience})"

            self._log_trial_start(n_completed + 1, mode, reason)
            config = self._sample_far_from_explored()
            self._trials_since_improvement = 0
            self._last_gp_prediction = None

        # Check for exploration
        elif self._should_explore():
            exploration_rate = self._get_exploration_rate()

            if self.exploration_strategy == 'ucb':
                mode = "UCB Exploration"
                reason = f"Exploration rate={exploration_rate:.0%}, using uncertainty"
                self._log_trial_start(n_completed + 1, mode, reason)
                config = self._sample_ucb()
                self._last_gp_prediction = None

            elif self.exploration_strategy == 'multi_region':
                self._current_region_idx = (self._current_region_idx + 1) % max(1, len(self._regions))
                if self._regions:
                    mode = f"Multi-Region (region {self._current_region_idx + 1}/{len(self._regions)})"
                    reason = f"Round-robin through {len(self._regions)} promising regions"
                    self._log_trial_start(n_completed + 1, mode, reason)
                    region = self._regions[self._current_region_idx]
                    config = self._sample_from_region(region)
                else:
                    config = self._sample_random_config()
                self._last_gp_prediction = None

            else:  # decay or other
                mode = "Random Exploration"
                reason = f"Exploration rate={exploration_rate:.0%} (strategy={self.exploration_strategy})"
                self._log_trial_start(n_completed + 1, mode, reason)
                config = self._sample_random_config()
                self._last_gp_prediction = None

        # Default: Counterfactual exploitation
        else:
            mode = "Counterfactual Exploitation"
            reason = "GP-guided search from best known config"
            self._log_trial_start(n_completed + 1, mode, reason)

            result = self._generate_counterfactual()
            config, changed_params, pred_mean, pred_std, noise_added = result

            # TPE fallback if config is None (cache hit after retries)
            if config is None:
                if self.verbose >= 2:
                    self._buffer(f"   → Falling back to TPE (duplicate config)")
                self._last_gp_prediction = None
                return self._tpe_sampler.sample_relative(study, trial, search_space)

            if self.verbose >= 2 and self._best_config:
                self._log_config_change(self._best_config, config, changed_params, noise_added=noise_added)
                if pred_mean > 0:
                    self._log_gp_prediction(config, pred_mean, pred_std)
                else:
                    self._last_gp_prediction = None

        # Basic level logging
        if self.verbose == 1:
            self._log(mode, level=1)

        return config if config else self._sample_random_config()

    def _sample_from_region(self, region: Region) -> Dict[str, float]:
        """Sample counterfactual from a region center."""
        config = region.center.copy()

        for name, dist in self._distributions.items():
            if name not in config:
                continue

            if isinstance(dist, FloatDistribution):
                if dist.log:
                    log_val = np.log(config[name])
                    noise = self._rng.normal(0, self.exploration_noise * (np.log(dist.high) - np.log(dist.low)))
                    new_log_val = np.clip(log_val + noise, np.log(dist.low), np.log(dist.high))
                    config[name] = float(np.exp(new_log_val))
                else:
                    noise = self._rng.normal(0, self.exploration_noise * (dist.high - dist.low))
                    config[name] = float(np.clip(config[name] + noise, dist.low, dist.high))
            elif isinstance(dist, IntDistribution):
                if dist.log:
                    log_val = np.log(config[name])
                    noise = self._rng.normal(0, self.exploration_noise * (np.log(dist.high) - np.log(dist.low)))
                    new_log_val = np.clip(log_val + noise, np.log(dist.low), np.log(dist.high))
                    config[name] = int(np.round(np.exp(new_log_val)))
                else:
                    noise = self._rng.normal(0, self.exploration_noise * (dist.high - dist.low))
                    config[name] = int(np.clip(round(config[name] + noise), dist.low, dist.high))

        return config


# =============================================================================
# DEMO
# =============================================================================

def demo():
    """Demo showing different verbose levels."""
    import time

    print("=" * 70)
    print("  ECHO Sampler Verbose Levels Demo")
    print("=" * 70)

    # Simple objective
    def objective(trial):
        x = trial.suggest_float("x", -5, 5)
        y = trial.suggest_float("y", -5, 5)
        return -(x**2 + y**2)  # Maximum at (0, 0)

    print("\n[1] verbose=0 (Silent)")
    print("-" * 40)
    sampler = EchoSampler(warmup_trials=3, verbose=0, seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=10, show_progress_bar=False)
    print(f"Best: {study.best_value:.4f} at {study.best_params}")

    print("\n[2] verbose=1 (Basic)")
    print("-" * 40)
    sampler = EchoSampler(warmup_trials=3, verbose=1, seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=10, show_progress_bar=False)
    print(f"Best: {study.best_value:.4f}")

    print("\n[3] verbose=2 (Detailed)")
    print("-" * 40)
    sampler = EchoSampler(warmup_trials=3, verbose=2, seed=42, exploration_strategy='restart')
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=10, show_progress_bar=False)
    print(f"\nBest: {study.best_value:.4f} at {study.best_params}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    demo()