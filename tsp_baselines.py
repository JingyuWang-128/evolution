"""
TSP Baseline Algorithms: GA and GA+SA Hybrid

This module provides two baseline algorithm implementations for TSP:
1. Pure Genetic Algorithm (GA)
2. Hybrid Genetic Algorithm with Simulated Annealing (GA+SA)

Both algorithms reuse the core components from tsp_ga_core.py to ensure
consistency and avoid code duplication.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from tsp_ga_core import (
    GAConfig,
    SAConfig,
    build_distance_matrix,
    eval_fitness,
    init_population,
    route_distance,
    run_ga_detailed,
    run_sa as core_run_sa,
    select_parent,
    crossover,
    mutate,
    set_seed,
    load_dataset,
)


@dataclass
class BaselineResult:
    """Result container for baseline algorithm runs."""
    algorithm: str
    best_route: List[int]
    best_distance: float
    history: List[float]
    stage_times: Dict[str, float]
    metadata: Dict


class PureGABaseline:
    """
    Pure Genetic Algorithm baseline for TSP.

    Uses standard GA operations: selection, crossover, mutation, and elitism.
    All core operations are imported from tsp_ga_core.py.
    """

    def __init__(
        self,
        config: GAConfig | None = None,
        generations: int = 800,
    ):
        """
        Initialize the Pure GA baseline.

        Args:
            config: GA configuration. Uses default if not provided.
            generations: Number of generations to run.
        """
        self.config = config or GAConfig(
            name="PureGA",
            pop_size=100,
            mutation_rate=0.05,
            elite_ratio=0.1,
            selection="tournament",
            tournament_size=3,
            crossover="ox",
            mutation="swap",
            initializer="random",
        )
        self.generations = generations

    def run(
        self,
        dist_matrix: np.ndarray,
        on_generation: Callable[[int, List[int], float], None] | None = None,
    ) -> BaselineResult:
        """
        Execute the pure GA baseline algorithm.

        Args:
            dist_matrix: Distance matrix between cities.
            on_generation: Optional callback for each generation.

        Returns:
            BaselineResult containing the optimization results.
        """
        start_time = time.perf_counter()

        # Run GA using the core implementation
        ga_result = run_ga_detailed(
            config=self.config,
            dist_matrix=dist_matrix,
            generations=self.generations,
            on_generation=on_generation,
        )

        elapsed = time.perf_counter() - start_time

        return BaselineResult(
            algorithm="PureGA",
            best_route=ga_result.best_route,
            best_distance=ga_result.best_distance,
            history=ga_result.history,
            stage_times={"ga": elapsed},
            metadata={
                "generations": self.generations,
                "pop_size": self.config.pop_size,
                "mutation_rate": self.config.mutation_rate,
                "elite_ratio": self.config.elite_ratio,
                "selection": self.config.selection,
                "crossover": self.config.crossover,
                "mutation": self.config.mutation,
            },
        )


class GASAHybridBaseline:
    """
    Hybrid Genetic Algorithm with Simulated Annealing baseline for TSP.

    This algorithm first runs GA to find a good solution, then refines it
    using Simulated Annealing. All core operations are imported from tsp_ga_core.py.
    """

    def __init__(
        self,
        ga_config: GAConfig | None = None,
        sa_config: SAConfig | None = None,
        generations: int = 800,
    ):
        """
        Initialize the GA+SA Hybrid baseline.

        Args:
            ga_config: GA configuration. Uses default if not provided.
            sa_config: SA configuration. Uses default if not provided.
            generations: Number of generations for GA phase.
        """
        self.ga_config = ga_config or GAConfig(
            name="HybridGA",
            pop_size=100,
            mutation_rate=0.05,
            elite_ratio=0.1,
            selection="tournament",
            tournament_size=3,
            crossover="ox",
            mutation="swap",
            initializer="random",
        )
        self.sa_config = sa_config or SAConfig(
            initial_temp=1000.0,
            cooling_rate=0.995,
            min_temp=0.01,
            iters_per_temp=200,
        )
        self.generations = generations

    def run(
        self,
        dist_matrix: np.ndarray,
        on_ga_generation: Callable[[int, List[int], float], None] | None = None,
        on_sa_step: Callable[[int, float, List[int], float, List[int], float], None] | None = None,
    ) -> BaselineResult:
        """
        Execute the GA+SA hybrid baseline algorithm.

        Args:
            dist_matrix: Distance matrix between cities.
            on_ga_generation: Optional callback for each GA generation.
            on_sa_step: Optional callback for each SA temperature step.

        Returns:
            BaselineResult containing the optimization results.
        """
        stage_times: Dict[str, float] = {}

        # Phase 1: Genetic Algorithm
        ga_start = time.perf_counter()
        ga_result = run_ga_detailed(
            config=self.ga_config,
            dist_matrix=dist_matrix,
            generations=self.generations,
            on_generation=on_ga_generation,
        )
        stage_times["ga"] = time.perf_counter() - ga_start

        # Phase 2: Simulated Annealing refinement
        sa_start = time.perf_counter()
        sa_route, sa_dist, sa_history = core_run_sa(
            route=ga_result.best_route,
            dist_matrix=dist_matrix,
            config=self.sa_config,
            on_temperature_step=on_sa_step,
        )
        stage_times["sa"] = time.perf_counter() - sa_start

        # Combine histories
        combined_history = list(ga_result.history)
        if combined_history and sa_history:
            combined_history.extend([combined_history[-1]] + sa_history)
        elif sa_history:
            combined_history.extend(sa_history)

        total_time = sum(stage_times.values())

        return BaselineResult(
            algorithm="HybridGA_SA",
            best_route=sa_route,
            best_distance=sa_dist,
            history=combined_history,
            stage_times=stage_times,
            metadata={
                "ga_generations": self.generations,
                "ga_pop_size": self.ga_config.pop_size,
                "ga_mutation_rate": self.ga_config.mutation_rate,
                "sa_initial_temp": self.sa_config.initial_temp,
                "sa_cooling_rate": self.sa_config.cooling_rate,
                "sa_min_temp": self.sa_config.min_temp,
                "sa_iters_per_temp": self.sa_config.iters_per_temp,
                "ga_best_distance": ga_result.best_distance,
                "improvement": ga_result.best_distance - sa_dist,
            },
        )


def run_baseline_comparison(
    dataset_name: str = "berlin52",
    seed: int = 42,
    generations: int = 800,
    verbose: bool = True,
) -> Dict[str, BaselineResult]:
    """
    Run both baseline algorithms on the same dataset for comparison.

    Args:
        dataset_name: Name of the dataset to use.
        seed: Random seed for reproducibility.
        generations: Number of generations for GA.
        verbose: Whether to print progress information.

    Returns:
        Dictionary mapping algorithm names to their results.
    """
    # Set seed for reproducibility
    set_seed(seed)

    # Load dataset
    cities = load_dataset(dataset_name, strict=False)
    dist_matrix = build_distance_matrix(cities)
    city_count = len(cities)

    if verbose:
        print(f"Running baseline comparison on {dataset_name} ({city_count} cities)")
        print(f"Seed: {seed}, Generations: {generations}")
        print("-" * 50)

    results: Dict[str, BaselineResult] = {}

    # Run Pure GA
    if verbose:
        print("Running Pure GA...")
    ga_baseline = PureGABaseline(generations=generations)
    results["PureGA"] = ga_baseline.run(dist_matrix)

    if verbose:
        print(f"  Best distance: {results['PureGA'].best_distance:.2f}")
        print(f"  Time: {results['PureGA'].stage_times['ga']:.2f}s")

    # Reset seed for fair comparison
    set_seed(seed)

    # Run GA+SA Hybrid
    if verbose:
        print("Running GA+SA Hybrid...")
    hybrid_baseline = GASAHybridBaseline(generations=generations)
    results["HybridGA_SA"] = hybrid_baseline.run(dist_matrix)

    if verbose:
        print(f"  Best distance: {results['HybridGA_SA'].best_distance:.2f}")
        print(f"  GA time: {results['HybridGA_SA'].stage_times['ga']:.2f}s")
        print(f"  SA time: {results['HybridGA_SA'].stage_times['sa']:.2f}s")
        print(f"  Total time: {sum(results['HybridGA_SA'].stage_times.values()):.2f}s")
        print("-" * 50)

    # Print comparison
    if verbose:
        ga_dist = results["PureGA"].best_distance
        hybrid_dist = results["HybridGA_SA"].best_distance
        improvement = ga_dist - hybrid_dist
        improvement_pct = (improvement / ga_dist) * 100 if ga_dist > 0 else 0

        print("Comparison Summary:")
        print(f"  Pure GA distance:      {ga_dist:.2f}")
        print(f"  Hybrid GA+SA distance: {hybrid_dist:.2f}")
        print(f"  Improvement:           {improvement:.2f} ({improvement_pct:.2f}%)")

    return results


def create_experiment_spec(
    algorithm: str,
    name: str,
    generations: int = 800,
    ga_config: GAConfig | None = None,
    sa_config: SAConfig | None = None,
) -> "ExperimentSpec":
    """
    Create an ExperimentSpec for use with the benchmark framework.

    Args:
        algorithm: Algorithm type ('ga' or 'hybrid').
        name: Experiment name.
        generations: Number of generations.
        ga_config: GA configuration.
        sa_config: SA configuration (for hybrid only).

    Returns:
        ExperimentSpec compatible with tsp_benchmark_framework.
    """
    # Import here to avoid circular dependency issues
    from tsp_benchmark_framework import ExperimentSpec

    if algorithm == "ga":
        return ExperimentSpec(
            name=name,
            algorithm="ga",
            generations=generations,
            ga_config=ga_config or GAConfig(
                name=name,
                pop_size=100,
                mutation_rate=0.05,
            ),
        )
    elif algorithm in ("hybrid", "ga_sa"):
        return ExperimentSpec(
            name=name,
            algorithm="hybrid",
            generations=generations,
            ga_config=ga_config or GAConfig(
                name=name,
                pop_size=100,
                mutation_rate=0.05,
            ),
            sa_config=sa_config or SAConfig(
                initial_temp=1000.0,
                cooling_rate=0.995,
                min_temp=0.01,
                iters_per_temp=200,
            ),
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")


if __name__ == "__main__":
    # Demo run when executed directly
    print("=" * 60)
    print("TSP Baseline Algorithms Demo")
    print("=" * 60)

    results = run_baseline_comparison(
        dataset_name="berlin52",
        seed=42,
        generations=200,  # Reduced for quick demo
        verbose=True,
    )

    print("\nDemo completed successfully!")
    print("Use tsp_benchmark_framework.py for formal experiments.")
