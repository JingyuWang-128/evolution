import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from tsp_ga_core import (
    GAConfig,
    SAConfig,
    apply_2opt_with_history,
    build_distance_matrix,
    load_dataset,
    run_ga_detailed,
    run_sa,
)

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def build_gif_frames(
    dist_matrix: np.ndarray,
    ga_config: GAConfig,
    sa_config: SAConfig,
    generations: int = 800,
) -> tuple[list[dict], list[int], float]:
    frames: list[dict] = []

    def on_ga(gen: int, best_route: list[int], best_dist: float) -> None:
        if gen % 20 == 0 or gen == generations - 1:
            frames.append(
                {
                    "label": f"Stage 1: GA Evolution | Generation: {gen}",
                    "dist": best_dist,
                    "route": list(best_route),
                    "color": "#8C0900",
                }
            )

    ga_result = run_ga_detailed(ga_config, dist_matrix, generations=generations, on_generation=on_ga)

    def on_sa(step: int, temp: float, current_route: list[int], current_dist: float, best_route: list[int], best_dist: float) -> None:
        if step % 5 == 0:
            frames.append(
                {
                    "label": f"Stage 2: SA Escape | Temp: {temp:.1f}",
                    "dist": best_dist,
                    "route": list(best_route),
                    "color": "#E24A33",
                }
            )

    frames.append(
        {
            "label": "Stage 2: SA Start (from GA best)",
            "dist": ga_result.best_distance,
            "route": list(ga_result.best_route),
            "color": "#E24A33",
        }
    )

    sa_route, sa_dist, _ = run_sa(
        route=ga_result.best_route,
        dist_matrix=dist_matrix,
        config=sa_config,
        on_temperature_step=on_sa,
    )

    final_route, final_dist, _ = apply_2opt_with_history(sa_route, dist_matrix)

    frames.extend(
        [
            {
                "label": "Stage 3: Final 2-opt Refinement",
                "dist": final_dist,
                "route": list(final_route),
                "color": "#2CA02C",
            }
            for _ in range(20)
        ]
    )

    return frames, final_route, final_dist


def render_gif(cities: np.ndarray, history_frames: list[dict], gif_filename: str) -> None:
    plt.style.use("bmh")
    fig, ax = plt.subplots(figsize=(10, 6))

    def update(frame_data: dict) -> None:
        ax.clear()
        route = frame_data["route"]
        route_coords = np.array([cities[i] for i in route] + [cities[route[0]]])

        ax.plot(
            route_coords[:, 0],
            route_coords[:, 1],
            marker="o",
            markersize=4,
            linestyle="-",
            color=frame_data["color"],
            linewidth=1.5,
        )
        ax.plot(route_coords[0, 0], route_coords[0, 1], marker="*", markersize=15, color="gold")

        ax.set_title(f"{frame_data['label']} | Best Distance: {frame_data['dist']:.2f}", fontsize=15, fontweight="bold")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(True, linestyle="--", alpha=0.7)

    ani = animation.FuncAnimation(fig, update, frames=history_frames, interval=200)
    ani.save(gif_filename, writer="pillow", fps=5, dpi=120)


def main() -> None:
    dataset = "berlin52"
    cities = load_dataset(dataset, strict=False)
    dist_matrix = build_distance_matrix(cities)

    ga_config = GAConfig(
        name="GIF_GA",
        pop_size=300,
        mutation_rate=0.05,
        elite_ratio=0.1,
        selection="roulette",
        crossover="ox",
        mutation="swap",
        initializer="random",
    )
    sa_config = SAConfig(initial_temp=1000.0, cooling_rate=0.99, min_temp=1.0, iters_per_temp=50)

    print("[1/3] Generating stage snapshots from unified configs...")
    frames, final_route, final_dist = build_gif_frames(dist_matrix, ga_config, sa_config, generations=800)
    print(f"[2/3] Final hybrid distance: {final_dist:.2f}")

    gif_filename = Path(__file__).resolve().parent / "ga_berlin52_ultimate.gif"
    print(f"[3/3] Rendering GIF with {len(frames)} frames...")
    render_gif(cities, frames, str(gif_filename))
    print(f"Saved GIF to: {gif_filename}")


if __name__ == "__main__":
    main()
