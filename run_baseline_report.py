from __future__ import annotations

import json
from pathlib import Path

from tsp_benchmark_framework import ExperimentSpec, benchmark, DEFAULT_GA, DEFAULT_SA


def build_specs() -> list[ExperimentSpec]:
    generations = 500
    return [
        ExperimentSpec(name='RandomSearch', algorithm='random', random_iterations=5000),
        ExperimentSpec(name='NearestNeighbor', algorithm='nn'),
        ExperimentSpec(name='TwoOpt', algorithm='2opt'),
        ExperimentSpec(name='SimulatedAnnealing', algorithm='sa', sa_config=DEFAULT_SA),
        ExperimentSpec(name='GA', algorithm='ga', ga_config=DEFAULT_GA, generations=generations),
        ExperimentSpec(name='Ablation_GA_SA', algorithm='ga_sa', ga_config=DEFAULT_GA, sa_config=DEFAULT_SA, generations=generations),
        ExperimentSpec(name='Ablation_GA_2opt', algorithm='ga_2opt', ga_config=DEFAULT_GA, generations=generations),
        ExperimentSpec(name='Hybrid_GA_SA_2opt', algorithm='hybrid', ga_config=DEFAULT_GA, sa_config=DEFAULT_SA, generations=generations),
    ]


def latest_run(root: Path) -> Path:
    runs = [p for p in root.iterdir() if p.is_dir()]
    if not runs:
        raise RuntimeError('No run directory found under outputs')
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def write_report(run_dir: Path) -> None:
    summary_json = run_dir / 'summary' / 'summary.json'
    payload = json.loads(summary_json.read_text(encoding='utf-8'))
    summary = payload['summary']

    by_dataset = {}
    for key, val in summary.items():
        ds, exp = key.split('::', 1)
        by_dataset.setdefault(ds, []).append((exp, val))

    lines = []
    lines.append('# Baseline Serial Report Summary')
    lines.append('')
    lines.append(f"run_dir: `{run_dir}`")
    lines.append(f"strict_datasets: `{payload.get('strict_datasets')}`")
    lines.append(f"num_runs: `{payload.get('num_runs')}`")
    lines.append('')

    for ds in sorted(by_dataset.keys()):
        lines.append(f'## {ds}')
        lines.append('')
        lines.append('| experiment | best_min | best_mean | best_std | time_mean(s) |')
        lines.append('|---|---:|---:|---:|---:|')
        rows = sorted(by_dataset[ds], key=lambda x: x[1]['best_mean'])
        for exp, val in rows:
            lines.append(
                f"| {exp} | {val['best_min']:.2f} | {val['best_mean']:.2f} | {val['best_std']:.2f} | {val['time_mean']:.3f} |"
            )
        lines.append('')

    out = run_dir / 'summary' / 'baseline_report.md'
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Report markdown written: {out}')


def main() -> None:
    output_root = Path(__file__).resolve().parent / 'outputs'
    output_root.mkdir(parents=True, exist_ok=True)

    specs = build_specs()
    datasets = ['berlin52', 'eil51', 'st70', 'kroA100', 'pr124']
    seeds = [0, 1, 2]

    benchmark(
        config_list=specs,
        dataset_list=datasets,
        seed_list=seeds,
        output_dir=str(output_root),
        strict_datasets=True,
        run_name='baseline_full',
    )

    run_dir = latest_run(output_root)
    print(f'Latest run directory: {run_dir}')
    write_report(run_dir)


if __name__ == '__main__':
    main()
