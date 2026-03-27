from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
import random
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

DEFAULT_CITY_COUNT = 52
DATASET_SIZES: Dict[str, int] = {
    "berlin52": 52,
    "eil51": 51,
    "st70": 70,
    "kroA100": 100,
    "pr124": 124,
}
DATASET_URLS: Dict[str, str] = {
    "berlin52": "https://raw.githubusercontent.com/jvkersch/heuristics/master/data/tsplib/berlin52.tsp",
    "eil51": "https://raw.githubusercontent.com/jvkersch/heuristics/master/data/tsplib/eil51.tsp",
    "st70": "https://raw.githubusercontent.com/jvkersch/heuristics/master/data/tsplib/st70.tsp",
    "kroA100": "https://raw.githubusercontent.com/jvkersch/heuristics/master/data/tsplib/kroA100.tsp",
    "pr124": "https://raw.githubusercontent.com/jvkersch/heuristics/master/data/tsplib/pr124.tsp",
}
DATASET_URL_CANDIDATES: Dict[str, List[str]] = {
    name: [
        f"http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/{name}.tsp",
        f"https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/{name}.tsp",
        url,
    ]
    for name, url in DATASET_URLS.items()
}


class DatasetLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class SAConfig:
    initial_temp: float = 1000.0
    cooling_rate: float = 0.995
    min_temp: float = 0.01
    iters_per_temp: int = 200


@dataclass(frozen=True)
class GAConfig:
    name: str
    pop_size: int
    mutation_rate: float
    elite_ratio: float = 0.1
    selection: str = "roulette"  # roulette | tournament
    tournament_size: int = 3
    crossover: str = "ox"  # ox | pmx | cx
    mutation: str = "swap"  # swap | inversion
    initializer: str = "random"  # random | nn


@dataclass
class GAResult:
    history: List[float]
    best_route: List[int]
    best_distance: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_tsplib_text(text: str) -> np.ndarray:
    cities: List[List[float]] = []
    reading_nodes = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "NODE_COORD_SECTION":
            reading_nodes = True
            continue
        if line == "EOF":
            break
        if not reading_nodes:
            continue

        parts = line.split()
        if len(parts) >= 3:
            cities.append([float(parts[1]), float(parts[2])])

    if not cities:
        raise ValueError("Failed to parse TSPLIB coordinates.")
    return np.array(cities, dtype=np.float64)


def _fallback_cities(name_or_size: str | int) -> np.ndarray:
    if isinstance(name_or_size, int):
        size = name_or_size
        seed = name_or_size
    else:
        size = DATASET_SIZES.get(name_or_size, DEFAULT_CITY_COUNT)
        seed = abs(hash(name_or_size)) % (2**32)
    rng = np.random.default_rng(seed)
    return rng.random((size, 2)) * 2000.0


def _default_cache_roots() -> List[Path]:
    roots: List[Path] = []
    cwd = Path.cwd()
    roots.extend(
        [
            cwd / "datasets",
            cwd / "datasets" / "tsplib",
            cwd / "data",
            cwd / "data" / "tsplib",
            Path.home() / ".cache" / "tsplib",
            Path.home() / ".cache" / "tsplib95",
        ]
    )

    env_paths = [
        os.environ.get("TSPLIB_DIR"),
        os.environ.get("TSP_DATA_DIR"),
    ]
    for raw in env_paths:
        if raw:
            roots.append(Path(raw))
    return roots


def _local_dataset_candidates(dataset: str) -> List[Path]:
    path = Path(dataset)
    candidates: List[Path] = []

    if path.suffix.lower() == ".tsp":
        candidates.append(path)
    else:
        candidates.append(path.with_suffix(".tsp"))
        candidates.append(path)

    if dataset in DATASET_SIZES:
        for root in _default_cache_roots():
            candidates.append(root / f"{dataset}.tsp")
            candidates.append(root / dataset / f"{dataset}.tsp")
    return candidates


def _try_load_local_dataset(dataset: str) -> Tuple[np.ndarray, dict] | None:
    for candidate in _local_dataset_candidates(dataset):
        if candidate.exists() and candidate.is_file():
            cities = parse_tsplib_text(candidate.read_text(encoding="utf-8", errors="ignore"))
            return cities, {
                "dataset": dataset,
                "source": "local_file",
                "strict": False,
                "path": str(candidate.resolve()),
            }
    return None


def _try_load_remote_dataset(dataset: str) -> Tuple[np.ndarray, dict] | None:
    urls = DATASET_URL_CANDIDATES.get(dataset, [])
    errors: List[str] = []
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as response:
                text = response.read().decode("utf-8", errors="ignore")
            cities = parse_tsplib_text(text)
            return cities, {
                "dataset": dataset,
                "source": "remote_tsplib",
                "strict": False,
                "url": url,
            }
        except Exception as exc:
            errors.append(f"{url} -> {type(exc).__name__}: {exc}")
    return None


def load_dataset_with_meta(dataset: str, strict: bool = False) -> Tuple[np.ndarray, dict]:
    local_loaded = _try_load_local_dataset(dataset)
    if local_loaded is not None:
        cities, meta = local_loaded
        meta["strict"] = strict
        return cities, meta

    remote_loaded = _try_load_remote_dataset(dataset)
    if remote_loaded is not None:
        cities, meta = remote_loaded
        meta["strict"] = strict
        return cities, meta

    if strict:
        local_candidates = [str(p) for p in _local_dataset_candidates(dataset)]
        remote_candidates = DATASET_URL_CANDIDATES.get(dataset, [])
        raise DatasetLoadError(
            "Strict mode: failed to load dataset "
            f"'{dataset}' from local paths and remote TSPLIB mirrors.\n"
            f"Local candidates: {local_candidates}\n"
            f"Remote candidates: {remote_candidates}"
        )
    return _fallback_cities(dataset), {
        "dataset": dataset,
        "source": "fallback_random",
        "strict": strict,
        "warning": "Dataset load failed for local+remote sources. Fallback synthetic cities were used.",
    }


def load_dataset(dataset: str, strict: bool = False) -> np.ndarray:
    cities, _ = load_dataset_with_meta(dataset=dataset, strict=strict)
    return cities


def load_berlin52(city_count: int = DEFAULT_CITY_COUNT) -> np.ndarray:
    if city_count == DEFAULT_CITY_COUNT:
        return load_dataset("berlin52", strict=False)
    return _fallback_cities(city_count)


def build_distance_matrix(cities: np.ndarray) -> np.ndarray:
    diff = cities[:, None, :] - cities[None, :, :]
    return np.linalg.norm(diff, axis=2)


def route_distance(route: Sequence[int], dist_matrix: np.ndarray) -> float:
    n = len(route)
    return float(sum(dist_matrix[route[i - 1], route[i]] for i in range(n)))


def eval_fitness(route: Sequence[int], dist_matrix: np.ndarray) -> Tuple[float, float]:
    dist = route_distance(route, dist_matrix)
    return 1.0 / dist, dist


def random_route(city_count: int) -> List[int]:
    return random.sample(range(city_count), city_count)


def nearest_neighbor_route(dist_matrix: np.ndarray, start_city: int = 0) -> List[int]:
    city_count = dist_matrix.shape[0]
    unvisited = set(range(city_count))
    route = [start_city]
    unvisited.remove(start_city)

    current = start_city
    while unvisited:
        nxt = min(unvisited, key=lambda c: dist_matrix[current, c])
        route.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    return route


def nearest_neighbor_multi_start(dist_matrix: np.ndarray) -> Tuple[List[int], float]:
    city_count = dist_matrix.shape[0]
    best_route = nearest_neighbor_route(dist_matrix, start_city=0)
    best_distance = route_distance(best_route, dist_matrix)

    for start in range(1, city_count):
        route = nearest_neighbor_route(dist_matrix, start_city=start)
        dist = route_distance(route, dist_matrix)
        if dist < best_distance:
            best_route, best_distance = route, dist
    return best_route, best_distance


def init_population_random(pop_size: int, city_count: int, _: np.ndarray) -> List[List[int]]:
    return [random_route(city_count) for _ in range(pop_size)]


def init_population_nearest_neighbor(pop_size: int, city_count: int, dist_matrix: np.ndarray) -> List[List[int]]:
    starts = list(range(city_count))
    random.shuffle(starts)
    starts = (starts * ((pop_size // len(starts)) + 1))[:pop_size]
    return [nearest_neighbor_route(dist_matrix, start_city=s) for s in starts]


def init_population(pop_size: int, city_count: int, dist_matrix: np.ndarray, strategy: str = "random") -> List[List[int]]:
    initializers: Dict[str, Callable[[int, int, np.ndarray], List[List[int]]]] = {
        "random": init_population_random,
        "nn": init_population_nearest_neighbor,
    }
    if strategy not in initializers:
        raise ValueError(f"Unknown initializer: {strategy}")
    return initializers[strategy](pop_size, city_count, dist_matrix)


def select_parent_roulette(population: Sequence[Sequence[int]], fitnesses: Sequence[float]) -> Sequence[int]:
    pick = random.uniform(0.0, sum(fitnesses))
    current = 0.0
    for individual, fitness in zip(population, fitnesses):
        current += fitness
        if current >= pick:
            return individual
    return population[-1]


def select_parent_tournament(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[float],
    tournament_size: int,
) -> Sequence[int]:
    indices = random.sample(range(len(population)), k=min(tournament_size, len(population)))
    best_idx = max(indices, key=lambda idx: fitnesses[idx])
    return population[best_idx]


def select_parent(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[float],
    strategy: str = "roulette",
    tournament_size: int = 3,
) -> Sequence[int]:
    if strategy == "tournament":
        return select_parent_tournament(population, fitnesses, tournament_size)
    if strategy == "roulette":
        return select_parent_roulette(population, fitnesses)
    raise ValueError(f"Unknown selection strategy: {strategy}")


def crossover_order(p1: Sequence[int], p2: Sequence[int]) -> List[int]:
    n = len(p1)
    start, end = sorted(random.sample(range(n), 2))
    child = [-1] * n
    child[start:end] = p1[start:end]

    p2_idx = 0
    for i in range(n):
        if child[i] != -1:
            continue
        while p2[p2_idx] in child:
            p2_idx += 1
        child[i] = p2[p2_idx]
    return child


def crossover_pmx(p1: Sequence[int], p2: Sequence[int]) -> List[int]:
    n = len(p1)
    start, end = sorted(random.sample(range(n), 2))
    child = [-1] * n
    child[start:end] = p1[start:end]

    mapping = {p1[i]: p2[i] for i in range(start, end)}
    segment_values = set(child[start:end])

    for i in list(range(0, start)) + list(range(end, n)):
        gene = p2[i]
        while gene in segment_values:
            gene = mapping[gene]
        child[i] = gene
    return child


def crossover_cx(p1: Sequence[int], p2: Sequence[int]) -> List[int]:
    n = len(p1)
    child = [-1] * n
    unvisited = set(range(n))
    value_to_index_p1 = {value: idx for idx, value in enumerate(p1)}
    use_p1 = True

    while unvisited:
        start = next(iter(unvisited))
        cycle: List[int] = []
        idx = start
        while idx in unvisited:
            cycle.append(idx)
            unvisited.remove(idx)
            idx = value_to_index_p1[p2[idx]]

        for pos in cycle:
            child[pos] = p1[pos] if use_p1 else p2[pos]
        use_p1 = not use_p1

    return child


def crossover(p1: Sequence[int], p2: Sequence[int], strategy: str = "ox") -> List[int]:
    if strategy == "pmx":
        return crossover_pmx(p1, p2)
    if strategy == "cx":
        return crossover_cx(p1, p2)
    if strategy == "ox":
        return crossover_order(p1, p2)
    raise ValueError(f"Unknown crossover strategy: {strategy}")


def mutate_swap(route: List[int], mutation_rate: float) -> List[int]:
    if random.random() < mutation_rate:
        i, j = random.sample(range(len(route)), 2)
        route[i], route[j] = route[j], route[i]
    return route


def mutate_inversion(route: List[int], mutation_rate: float) -> List[int]:
    if random.random() < mutation_rate:
        i, j = sorted(random.sample(range(len(route)), 2))
        route[i:j] = list(reversed(route[i:j]))
    return route


def mutate(route: List[int], mutation_rate: float, strategy: str = "swap") -> List[int]:
    if strategy == "inversion":
        return mutate_inversion(route, mutation_rate)
    if strategy == "swap":
        return mutate_swap(route, mutation_rate)
    raise ValueError(f"Unknown mutation strategy: {strategy}")


def random_search(dist_matrix: np.ndarray, iterations: int = 5000) -> Tuple[List[float], List[int], float]:
    city_count = dist_matrix.shape[0]
    best_route = random_route(city_count)
    best_dist = route_distance(best_route, dist_matrix)
    history = [best_dist]

    for _ in range(iterations - 1):
        candidate = random_route(city_count)
        candidate_dist = route_distance(candidate, dist_matrix)
        if candidate_dist < best_dist:
            best_route = candidate
            best_dist = candidate_dist
        history.append(best_dist)

    return history, best_route, best_dist


def apply_2opt(route: Sequence[int], dist_matrix: np.ndarray) -> Tuple[List[int], float]:
    best_route, best_dist, _ = apply_2opt_with_history(route, dist_matrix)
    return best_route, best_dist


def apply_2opt_with_history(route: Sequence[int], dist_matrix: np.ndarray) -> Tuple[List[int], float, List[float]]:
    best_route = list(route)
    best_dist = route_distance(best_route, dist_matrix)
    history = [best_dist]
    n = len(best_route)

    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                if j - i <= 1:
                    continue
                # Hotspot: full-route distance recompute for every 2-opt neighbor.
                candidate = best_route[:i] + best_route[i:j][::-1] + best_route[j:]
                candidate_dist = route_distance(candidate, dist_matrix)
                if candidate_dist < best_dist:
                    best_route = candidate
                    best_dist = candidate_dist
                    history.append(best_dist)
                    improved = True
                    break
            if improved:
                break

    return best_route, best_dist, history


def run_sa(
    route: Sequence[int],
    dist_matrix: np.ndarray,
    config: SAConfig,
    on_temperature_step: Callable[[int, float, List[int], float, List[int], float], None] | None = None,
) -> Tuple[List[int], float, List[float]]:
    current_route = list(route)
    current_dist = route_distance(current_route, dist_matrix)
    best_route = list(current_route)
    best_dist = current_dist
    history = [best_dist]
    n = len(current_route)

    temp = config.initial_temp
    step = 0
    while temp > config.min_temp:
        for _ in range(config.iters_per_temp):
            i, j = sorted(random.sample(range(n), 2))
            if j - i <= 1 or (i == 0 and j == n - 1):
                continue

            candidate = current_route[:i] + current_route[i:j][::-1] + current_route[j:]
            # Hotspot: full-route distance recompute for SA candidate evaluation.
            candidate_dist = route_distance(candidate, dist_matrix)
            delta = candidate_dist - current_dist

            if delta < 0 or random.random() < math.exp(-delta / temp):
                current_route = candidate
                current_dist = candidate_dist
                if current_dist < best_dist:
                    best_route = list(current_route)
                    best_dist = current_dist

        history.append(best_dist)
        if on_temperature_step is not None:
            on_temperature_step(step, temp, current_route, current_dist, best_route, best_dist)
        temp *= config.cooling_rate
        step += 1

    return best_route, best_dist, history


def apply_sa_2opt(
    route: Sequence[int],
    dist_matrix: np.ndarray,
    initial_temp: float = 1000.0,
    cooling_rate: float = 0.995,
    min_temp: float = 0.01,
    iters_per_temp: int = 200,
) -> Tuple[List[int], float]:
    best_route, best_dist, _ = run_sa(
        route,
        dist_matrix,
        SAConfig(
            initial_temp=initial_temp,
            cooling_rate=cooling_rate,
            min_temp=min_temp,
            iters_per_temp=iters_per_temp,
        ),
    )
    return best_route, best_dist


def run_ga_detailed(
    config: GAConfig,
    dist_matrix: np.ndarray,
    generations: int = 800,
    on_generation: Callable[[int, List[int], float], None] | None = None,
) -> GAResult:
    city_count = dist_matrix.shape[0]
    elite_size = max(1, int(config.pop_size * config.elite_ratio))

    population = init_population(
        pop_size=config.pop_size,
        city_count=city_count,
        dist_matrix=dist_matrix,
        strategy=config.initializer,
    )
    history: List[float] = []
    global_best_dist = float("inf")
    global_best_route: List[int] | None = None

    for gen in range(generations):
        # Hotspot: per-generation full population fitness evaluation.
        results = [eval_fitness(individual, dist_matrix) for individual in population]
        fitnesses = [x[0] for x in results]
        distances = [x[1] for x in results]

        current_best_dist = min(distances)
        if current_best_dist < global_best_dist:
            global_best_dist = current_best_dist
            global_best_route = list(population[distances.index(current_best_dist)])
        history.append(global_best_dist)

        if on_generation is not None and global_best_route is not None:
            on_generation(gen, list(global_best_route), global_best_dist)

        elite_indices = np.argsort(fitnesses)[-elite_size:]
        next_population = [list(population[idx]) for idx in elite_indices]

        while len(next_population) < config.pop_size:
            p1 = select_parent(
                population,
                fitnesses,
                strategy=config.selection,
                tournament_size=config.tournament_size,
            )
            p2 = select_parent(
                population,
                fitnesses,
                strategy=config.selection,
                tournament_size=config.tournament_size,
            )
            child = crossover(p1, p2, strategy=config.crossover)
            child = mutate(child, config.mutation_rate, strategy=config.mutation)
            next_population.append(child)

        population = next_population

    if global_best_route is None:
        raise RuntimeError("GA did not produce a valid route.")

    return GAResult(history=history, best_route=global_best_route, best_distance=global_best_dist)


def run_ga(
    config: GAConfig,
    dist_matrix: np.ndarray,
    generations: int = 800,
) -> Tuple[List[float], List[int], float]:
    result = run_ga_detailed(config, dist_matrix, generations)
    return result.history, result.best_route, result.best_distance


def save_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def to_dict(dataclass_obj: object) -> dict:
    return asdict(dataclass_obj)
