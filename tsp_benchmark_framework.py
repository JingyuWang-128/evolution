from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tsp_ga_core import (
    DatasetLoadError,
    GAConfig,
    SAConfig,
    apply_2opt_with_history,
    build_distance_matrix,
    load_dataset_with_meta,
    nearest_neighbor_multi_start,
    random_search,
    run_ga_detailed,
    run_sa as core_run_sa,
    save_json,
    set_seed,
)


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    algorithm: str  # random | nn | 2opt | sa | ga | ga_sa | ga_2opt | hybrid
    generations: int = 800
    random_iterations: int = 5000
    ga_config: GAConfig | None = None
    sa_config: SAConfig | None = None


@dataclass
class ExperimentRunResult:
    route: List[int]
    best_distance: float
    history: List[float]
    stage_times: Dict[str, float]


DEFAULT_SA = SAConfig(initial_temp=1000.0, cooling_rate=0.995, min_temp=0.01, iters_per_temp=200)
DEFAULT_GA = GAConfig(name="GA_Default", pop_size=100, mutation_rate=0.05, elite_ratio=0.1)


def run_ga(config: GAConfig, dist_matrix: np.ndarray, generations: int = 800):
    return run_ga_detailed(config, dist_matrix, generations=generations)


def run_sa(route: Sequence[int], dist_matrix: np.ndarray, config: SAConfig):
    return core_run_sa(route, dist_matrix, config)


def run_2opt(route: Sequence[int], dist_matrix: np.ndarray):
    return apply_2opt_with_history(route, dist_matrix)


def run_hybrid(
    config: GAConfig,
    dist_matrix: np.ndarray,
    sa_config: SAConfig = DEFAULT_SA,
    generations: int = 800,
) -> ExperimentRunResult:
    stage_times: Dict[str, float] = {}

    start = time.perf_counter()
    ga_result = run_ga(config, dist_matrix, generations=generations)
    stage_times["ga"] = time.perf_counter() - start

    start = time.perf_counter()
    sa_route, sa_dist, sa_history = run_sa(ga_result.best_route, dist_matrix, sa_config)
    stage_times["sa"] = time.perf_counter() - start

    start = time.perf_counter()
    final_route, final_dist, opt_history = run_2opt(sa_route, dist_matrix)
    stage_times["2opt"] = time.perf_counter() - start

    history = list(ga_result.history)
    history.extend([history[-1]] + sa_history if history else sa_history)
    history.extend([history[-1]] + opt_history if history else opt_history)

    return ExperimentRunResult(route=final_route, best_distance=final_dist, history=history, stage_times=stage_times)


def run_ga_sa(config: GAConfig, dist_matrix: np.ndarray, sa_config: SAConfig, generations: int) -> ExperimentRunResult:
    stage_times: Dict[str, float] = {}

    start = time.perf_counter()
    ga_result = run_ga(config, dist_matrix, generations=generations)
    stage_times["ga"] = time.perf_counter() - start

    start = time.perf_counter()
    sa_route, sa_dist, sa_history = run_sa(ga_result.best_route, dist_matrix, sa_config)
    stage_times["sa"] = time.perf_counter() - start

    history = list(ga_result.history)
    history.extend([history[-1]] + sa_history if history else sa_history)
    return ExperimentRunResult(route=sa_route, best_distance=sa_dist, history=history, stage_times=stage_times)


def run_ga_2opt(config: GAConfig, dist_matrix: np.ndarray, generations: int) -> ExperimentRunResult:
    stage_times: Dict[str, float] = {}

    start = time.perf_counter()
    ga_result = run_ga(config, dist_matrix, generations=generations)
    stage_times["ga"] = time.perf_counter() - start

    start = time.perf_counter()
    final_route, final_dist, opt_history = run_2opt(ga_result.best_route, dist_matrix)
    stage_times["2opt"] = time.perf_counter() - start

    history = list(ga_result.history)
    history.extend([history[-1]] + opt_history if history else opt_history)
    return ExperimentRunResult(route=final_route, best_distance=final_dist, history=history, stage_times=stage_times)


def run_experiment(spec: ExperimentSpec, dist_matrix: np.ndarray) -> ExperimentRunResult:
    stage_times: Dict[str, float] = {}
    sa_cfg = spec.sa_config or DEFAULT_SA
    ga_cfg = spec.ga_config or DEFAULT_GA

    if spec.algorithm == "random":
        start = time.perf_counter()
        history, route, dist = random_search(dist_matrix, iterations=spec.random_iterations)
        stage_times["random_search"] = time.perf_counter() - start
        return ExperimentRunResult(route=route, best_distance=dist, history=history, stage_times=stage_times)

    if spec.algorithm == "nn":
        start = time.perf_counter()
        route, dist = nearest_neighbor_multi_start(dist_matrix)
        stage_times["nearest_neighbor"] = time.perf_counter() - start
        return ExperimentRunResult(route=route, best_distance=dist, history=[dist], stage_times=stage_times)

    if spec.algorithm == "2opt":
        start = time.perf_counter()
        nn_route, _ = nearest_neighbor_multi_start(dist_matrix)
        stage_times["init_nn"] = time.perf_counter() - start

        start = time.perf_counter()
        route, dist, history = run_2opt(nn_route, dist_matrix)
        stage_times["2opt"] = time.perf_counter() - start
        return ExperimentRunResult(route=route, best_distance=dist, history=history, stage_times=stage_times)

    if spec.algorithm == "sa":
        start = time.perf_counter()
        nn_route, _ = nearest_neighbor_multi_start(dist_matrix)
        stage_times["init_nn"] = time.perf_counter() - start

        start = time.perf_counter()
        route, dist, history = run_sa(nn_route, dist_matrix, sa_cfg)
        stage_times["sa"] = time.perf_counter() - start
        return ExperimentRunResult(route=route, best_distance=dist, history=history, stage_times=stage_times)

    if spec.algorithm == "ga":
        start = time.perf_counter()
        result = run_ga(ga_cfg, dist_matrix, generations=spec.generations)
        stage_times["ga"] = time.perf_counter() - start
        return ExperimentRunResult(
            route=result.best_route,
            best_distance=result.best_distance,
            history=result.history,
            stage_times=stage_times,
        )

    if spec.algorithm == "ga_sa":
        return run_ga_sa(ga_cfg, dist_matrix, sa_cfg, generations=spec.generations)

    if spec.algorithm == "ga_2opt":
        return run_ga_2opt(ga_cfg, dist_matrix, generations=spec.generations)

    if spec.algorithm == "hybrid":
        return run_hybrid(ga_cfg, dist_matrix, sa_cfg, generations=spec.generations)

    raise ValueError(f"Unknown algorithm: {spec.algorithm}")


def plot_convergence(history: Sequence[float], out_path: Path, title: str) -> None:
    if not history:
        return
    plt.style.use("bmh")
    plt.figure(figsize=(8, 4.5))
    plt.plot(history, linewidth=2, color="#1f77b4")
    plt.title(title)
    plt.xlabel("Iteration / Generation")
    plt.ylabel("Best Distance")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_route(cities: np.ndarray, route: Sequence[int], out_path: Path, title: str) -> None:
    if not route:
        return
    coords = np.array([cities[i] for i in route] + [cities[route[0]]])
    plt.style.use("bmh")
    plt.figure(figsize=(8, 5))
    plt.plot(coords[:, 0], coords[:, 1], "-o", markersize=3, linewidth=1.2, color="#d62728")
    plt.scatter(coords[0, 0], coords[0, 1], marker="*", s=160, color="gold", edgecolors="black", linewidths=0.6)
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def _safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text)


def summarize(records: Sequence[dict]) -> dict:
    grouped: Dict[str, List[dict]] = {}
    for row in records:
        key = f"{row['dataset']}::{row['experiment']}"
        grouped.setdefault(key, []).append(row)

    summary = {}
    for key, rows in grouped.items():
        best_values = [r["best_distance"] for r in rows]
        total_times = [r["time_total_sec"] for r in rows]
        summary[key] = {
            "runs": len(rows),
            "best_min": min(best_values),
            "best_mean": statistics.mean(best_values),
            "best_std": statistics.stdev(best_values) if len(best_values) > 1 else 0.0,
            "time_mean": statistics.mean(total_times),
            "time_std": statistics.stdev(total_times) if len(total_times) > 1 else 0.0,
        }
    return summary


def _prepare_output_dirs(output_dir: str, run_name: str | None) -> dict[str, Path]:
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_tag = f"{run_name or 'benchmark'}_{ts}"
    root = Path(output_dir) / run_tag
    dirs = {
        "root": root,
        "records": root / "records",
        "summary": root / "summary",
        "metadata": root / "metadata",
        "plots_convergence": root / "artifacts" / "convergence",
        "plots_route": root / "artifacts" / "routes",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def benchmark(
    config_list: Sequence[ExperimentSpec],
    dataset_list: Sequence[str],
    seed_list: Sequence[int],
    output_dir: str = "outputs",
    strict_datasets: bool = False,
    run_name: str | None = None,
) -> List[dict]:
    dirs = _prepare_output_dirs(output_dir=output_dir, run_name=run_name)

    records: List[dict] = []
    dataset_metadata: Dict[str, dict] = {}

    for dataset in dataset_list:
        try:
            cities, meta = load_dataset_with_meta(dataset, strict=strict_datasets)
        except DatasetLoadError as exc:
            print(f"[ERROR] {exc}")
            raise

        if "warning" in meta:
            print(f"[WARN] {dataset}: {meta['warning']}")
        dataset_metadata[dataset] = meta
        dist_matrix = build_distance_matrix(cities)

        for seed in seed_list:
            for spec in config_list:
                set_seed(seed)
                run_id = f"{_safe_name(dataset)}__{_safe_name(spec.name)}__seed{seed}"

                start_total = time.perf_counter()
                result = run_experiment(spec, dist_matrix)
                total_elapsed = time.perf_counter() - start_total

                row = {
                    "run_id": run_id,
                    "dataset": dataset,
                    "dataset_source": meta.get("source"),
                    "city_count": int(dist_matrix.shape[0]),
                    "seed": seed,
                    "experiment": spec.name,
                    "algorithm": spec.algorithm,
                    "best_distance": float(result.best_distance),
                    "time_total_sec": float(total_elapsed),
                    "history_len": len(result.history),
                    "generations": spec.generations,
                    "random_iterations": spec.random_iterations,
                    "ga_config": asdict(spec.ga_config) if spec.ga_config else None,
                    "sa_config": asdict(spec.sa_config) if spec.sa_config else None,
                    "stage_times": {k: float(v) for k, v in result.stage_times.items()},
                }
                records.append(row)

                plot_convergence(
                    result.history,
                    dirs["plots_convergence"] / f"{run_id}_convergence.png",
                    title=f"{dataset} | {spec.name} | seed={seed}",
                )
                plot_route(
                    cities,
                    result.route,
                    dirs["plots_route"] / f"{run_id}_route.png",
                    title=f"{dataset} | {spec.name} | dist={result.best_distance:.2f}",
                )

                print(
                    f"[{dataset}] {spec.name} seed={seed} -> dist={result.best_distance:.2f}, "
                    f"time={total_elapsed:.2f}s"
                )

    csv_path = dirs["records"] / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "run_id",
                "dataset",
                "dataset_source",
                "city_count",
                "seed",
                "experiment",
                "algorithm",
                "best_distance",
                "time_total_sec",
                "history_len",
                "generations",
                "random_iterations",
                "ga_config",
                "sa_config",
                "stage_times",
            ],
        )
        writer.writeheader()
        for row in records:
            row_to_write = dict(row)
            row_to_write["ga_config"] = json.dumps(row_to_write["ga_config"], ensure_ascii=False)
            row_to_write["sa_config"] = json.dumps(row_to_write["sa_config"], ensure_ascii=False)
            row_to_write["stage_times"] = json.dumps(row_to_write["stage_times"], ensure_ascii=False)
            writer.writerow(row_to_write)

    jsonl_path = dirs["records"] / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary_map = summarize(records)
    summary_payload = {
        "num_runs": len(records),
        "datasets": list(dataset_list),
        "seeds": list(seed_list),
        "strict_datasets": strict_datasets,
        "summary": summary_map,
    }
    save_json(dirs["summary"] / "summary.json", summary_payload)

    summary_csv = dirs["summary"] / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["dataset_experiment", "runs", "best_min", "best_mean", "best_std", "time_mean", "time_std"],
        )
        writer.writeheader()
        for key, val in summary_map.items():
            writer.writerow(
                {
                    "dataset_experiment": key,
                    "runs": val["runs"],
                    "best_min": val["best_min"],
                    "best_mean": val["best_mean"],
                    "best_std": val["best_std"],
                    "time_mean": val["time_mean"],
                    "time_std": val["time_std"],
                }
            )

    run_manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "output_root": str(dirs["root"]),
        "strict_datasets": strict_datasets,
        "dataset_metadata": dataset_metadata,
        "spec_count": len(config_list),
        "datasets": list(dataset_list),
        "seeds": list(seed_list),
    }
    save_json(dirs["metadata"] / "run_manifest.json", run_manifest)

    return records


def default_experiment_specs() -> List[ExperimentSpec]:
    specs: List[ExperimentSpec] = [
        ExperimentSpec(name="RandomSearch", algorithm="random", random_iterations=5000),
        ExperimentSpec(name="NearestNeighbor", algorithm="nn"),
        ExperimentSpec(name="TwoOpt", algorithm="2opt"),
        ExperimentSpec(name="SimulatedAnnealing", algorithm="sa", sa_config=DEFAULT_SA),
        ExperimentSpec(name="GA", algorithm="ga", ga_config=DEFAULT_GA, generations=800),
        ExperimentSpec(
            name="Ablation_GA_SA",
            algorithm="ga_sa",
            ga_config=DEFAULT_GA,
            sa_config=DEFAULT_SA,
            generations=800,
        ),
        ExperimentSpec(
            name="Ablation_GA_2opt",
            algorithm="ga_2opt",
            ga_config=DEFAULT_GA,
            generations=800,
        ),
        ExperimentSpec(
            name="Hybrid_GA_SA_2opt",
            algorithm="hybrid",
            ga_config=DEFAULT_GA,
            sa_config=DEFAULT_SA,
            generations=800,
        ),
        ExperimentSpec(
            name="GA_Tournament_OX_Swap",
            algorithm="ga",
            ga_config=GAConfig(
                name="GA_Tournament_OX_Swap",
                pop_size=100,
                mutation_rate=0.05,
                elite_ratio=0.1,
                selection="tournament",
                crossover="ox",
                mutation="swap",
            ),
            generations=800,
        ),
        ExperimentSpec(
            name="GA_Roulette_PMX_Inversion",
            algorithm="ga",
            ga_config=GAConfig(
                name="GA_Roulette_PMX_Inversion",
                pop_size=100,
                mutation_rate=0.05,
                elite_ratio=0.1,
                selection="roulette",
                crossover="pmx",
                mutation="inversion",
            ),
            generations=800,
        ),
        ExperimentSpec(
            name="GA_Tournament_CX_Swap",
            algorithm="ga",
            ga_config=GAConfig(
                name="GA_Tournament_CX_Swap",
                pop_size=100,
                mutation_rate=0.05,
                elite_ratio=0.1,
                selection="tournament",
                crossover="cx",
                mutation="swap",
            ),
            generations=800,
        ),
    ]

    for pop_size in [80, 120, 200]:
        specs.append(
            ExperimentSpec(
                name=f"GA_Param_Pop{pop_size}",
                algorithm="ga",
                ga_config=GAConfig(name=f"GA_Param_Pop{pop_size}", pop_size=pop_size, mutation_rate=0.05, elite_ratio=0.1),
                generations=800,
            )
        )
    for mutation_rate in [0.02, 0.05, 0.1]:
        specs.append(
            ExperimentSpec(
                name=f"GA_Param_Mut{mutation_rate}",
                algorithm="ga",
                ga_config=GAConfig(name=f"GA_Param_Mut{mutation_rate}", pop_size=100, mutation_rate=mutation_rate, elite_ratio=0.1),
                generations=800,
            )
        )
    for elite_ratio in [0.05, 0.1, 0.2]:
        specs.append(
            ExperimentSpec(
                name=f"GA_Param_Elite{elite_ratio}",
                algorithm="ga",
                ga_config=GAConfig(name=f"GA_Param_Elite{elite_ratio}", pop_size=100, mutation_rate=0.05, elite_ratio=elite_ratio),
                generations=800,
            )
        )

    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serial benchmark entry for TSP baselines.")
    parser.add_argument("--output-dir", default="outputs", help="Root output directory.")
    parser.add_argument("--run-name", default="benchmark", help="Prefix used in run directory naming.")
    parser.add_argument("--strict-datasets", action="store_true", help="Fail fast if TSPLIB dataset cannot be loaded.")
    parser.add_argument("--datasets", nargs="+", default=["berlin52", "eil51", "st70", "kroA100", "pr124"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = default_experiment_specs()

    benchmark(
        config_list=specs,
        dataset_list=args.datasets,
        seed_list=args.seeds,
        output_dir=args.output_dir,
        strict_datasets=bool(args.strict_datasets),
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
