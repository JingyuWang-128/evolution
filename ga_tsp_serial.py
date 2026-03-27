import time

from tsp_benchmark_framework import ExperimentSpec, benchmark
from tsp_ga_core import GAConfig, SAConfig


def main() -> None:
    """
    Minimal demo entry.
    Formal experiments should run via tsp_benchmark_framework.py.
    """
    start = time.perf_counter()

    demo_specs = [
        ExperimentSpec(name="Demo_GA", algorithm="ga", generations=120, ga_config=GAConfig(name="Demo_GA", pop_size=100, mutation_rate=0.05)),
        ExperimentSpec(
            name="Demo_Hybrid_GA_SA_2opt",
            algorithm="hybrid",
            generations=120,
            ga_config=GAConfig(name="Demo_Hybrid", pop_size=100, mutation_rate=0.05),
            sa_config=SAConfig(initial_temp=300.0, cooling_rate=0.99, min_temp=1.0, iters_per_temp=60),
        ),
    ]

    benchmark(
        config_list=demo_specs,
        dataset_list=["berlin52"],
        seed_list=[0],
        output_dir="outputs",
        strict_datasets=False,
        run_name="demo",
    )

    elapsed = time.perf_counter() - start
    print(f"Demo finished in {elapsed:.2f}s")
    print("For full baseline/ablation/parameter experiments, run: python tsp_benchmark_framework.py")


if __name__ == "__main__":
    main()
