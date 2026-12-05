"""Plot cross-season retrieval along a simulated drone flight over test tiles.

Writes traverse_route (teaser), traverse_similarity (AnyLoc-style similarity over the route),
and optionally traverse_flight.gif to --output-dir.
"""
import argparse
from pathlib import Path
import sys

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import torch
from matplotlib import animation
from matplotlib.lines import Line2D
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial import cKDTree
from torch.nn import functional as F

from src.datasets.seasonet import resolve_rgb_path
from src.preprocessing.normalization import normalize_rgb

DATA_DIR = (REPO_DIR / "data").resolve()
PAIRS_PATH = REPO_DIR / "artifacts/pairs_clouds50_block10km_buffer2000m.parquet"
BASELINE_PATH = REPO_DIR / "artifacts/features_dinov3_vits16_pairs_clouds50_block10km_buffer2000m.pt"
TILE_KM = 1.2
NEIGHBOR_KM = 1.3
ROUTE_STEP_KM = 1.75
CORRECT_KM = 1.0
NEAR_KM = 2.0
COLORS = {"correct": "#e000ff", "near": "#ffbf00", "wrong": "#d62728"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot cross-season retrieval along a simulated flight.")
    parser.add_argument("embeddings", type=Path, help="Output of scripts/embed_test_split.py")
    parser.add_argument("--label", default="Ours (49-region attention pooling)", help="Name of the trained model in titles")
    parser.add_argument("--output-dir", type=Path, default=REPO_DIR / "figures/traverse")
    parser.add_argument("--waypoints", type=int, default=5)
    parser.add_argument("--query-step", type=int, default=None, help="Route index for the similarity panel")
    parser.add_argument("--gif", action="store_true")
    return parser.parse_args()


def to_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    x = (lon - lon0) * 111.32 * np.cos(np.radians(lat0))
    y = (lat - lat0) * 110.54
    return np.c_[x, y]


def load_rgb(rel_path: str) -> np.ndarray:
    rgb = tifffile.imread(resolve_rgb_path(str(DATA_DIR), rel_path))
    return np.clip(normalize_rgb(rgb, gamma=True) * 1.15, 0, 1)


def load_embeddings(path: Path, loc_ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    split = data["splits"]["test"] if "splits" in data else data
    order = {loc_id: i for i, loc_id in enumerate(split["loc_id"])}
    index = torch.tensor([order[loc_id] for loc_id in loc_ids])
    summer, snow = (F.normalize(split[season].float()[index], dim=1) for season in ("summer", "snow"))
    return summer, snow


def largest_region(test: pd.DataFrame) -> pd.DataFrame:
    tiles = test[test["Grid_summer"] == 1].reset_index(drop=True)
    lat0 = tiles["Latitude_summer"].mean()
    xy = to_km(tiles["Latitude_summer"].values, tiles["Longitude_summer"].values, lat0, 0.0)
    edges = cKDTree(xy).query_pairs(NEIGHBOR_KM, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(tiles),) * 2)
    _, labels = connected_components(graph, directed=False)
    return tiles[labels == np.bincount(labels).argmax()].reset_index(drop=True)


def plan_route(xy: np.ndarray, waypoint_count: int) -> np.ndarray:
    edges = cKDTree(xy).query_pairs(ROUTE_STEP_KM, output_type="ndarray")
    weights = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    graph = coo_matrix((weights, (edges[:, 0], edges[:, 1])), shape=(len(xy),) * 2).tocsr()
    hops = shortest_path(graph, directed=False)

    # Farthest-point sampling spreads the waypoints over the region.
    waypoints = [int(np.argmax(hops[np.argmin(xy[:, 0])]))]
    for _ in range(waypoint_count - 1):
        waypoints.append(int(np.argmax(hops[waypoints].min(axis=0))))
    ordered = [waypoints.pop(0)]
    while waypoints:
        ordered.append(waypoints.pop(int(np.argmin(hops[ordered[-1], waypoints]))))

    # Each leg avoids tiles already flown so the route never doubles back.
    route = [ordered[0]]
    for end in ordered[1:]:
        start = route[-1]
        keep = np.ones(len(xy), dtype=bool)
        keep[route[:-1]] = False
        sub = graph[keep][:, keep]
        index = np.flatnonzero(keep)
        local = {node: i for i, node in enumerate(index)}
        _, leg_predecessors = shortest_path(sub, directed=False, indices=local[start], return_predecessors=True)
        if leg_predecessors[local[end]] < 0:
            continue
        leg, node = [], local[end]
        while node != local[start]:
            leg.append(index[node])
            node = leg_predecessors[node]
        route.extend(reversed(leg))

    return np.array(route)


def basemap(meta: pd.DataFrame, season: str, bounds: tuple, lat0: float, lon0: float, ax) -> None:
    lat_min, lat_max, lon_min, lon_max = bounds
    tiles = meta[
        (meta["Season"] == season)
        & meta["Latitude"].between(lat_min, lat_max)
        & meta["Longitude"].between(lon_min, lon_max)
    ]
    # Grid 2 fills holes in grid 1; least cloudy tiles are drawn last.
    tiles = tiles.sort_values(["Grid", "Clouds"], ascending=[False, False])
    xy = to_km(tiles["Latitude"].values, tiles["Longitude"].values, lat0, lon0)
    half = TILE_KM / 2
    for (x, y), rel_path in zip(xy, tiles["Path"]):
        ax.imshow(load_rgb(rel_path), extent=(x - half, x + half, y - half, y + half), interpolation="bilinear")


def classify(errors_km: np.ndarray) -> np.ndarray:
    return np.where(errors_km < CORRECT_KM, "correct", np.where(errors_km < NEAR_KM, "near", "wrong"))


def style_map(ax, xy: np.ndarray, title: str) -> None:
    pad = 1.0
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    ax.set_facecolor("#9a9a9a")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11)
    scale_x, scale_y = ax.get_xlim()[0] + 1.0, ax.get_ylim()[0] + 0.8
    ax.plot([scale_x, scale_x + 5], [scale_y, scale_y], color="white", lw=3)
    ax.text(scale_x + 2.5, scale_y + 0.4, "5 km", color="white", ha="center", fontsize=8)


def retrieve(queries: torch.Tensor, gallery: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    similarity = queries @ gallery.T
    best = similarity.argmax(dim=1)
    return best.numpy(), similarity.numpy()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_parquet(PAIRS_PATH)
    test = pairs[pairs["split"] == "test"].reset_index(drop=True)
    loc_ids = test["loc_id"].astype(str).tolist()
    methods = {
        "Frozen DINOv3": load_embeddings(BASELINE_PATH, loc_ids),
        args.label: load_embeddings(args.embeddings, loc_ids),
    }

    region = largest_region(test)
    lat0, lon0 = region["Latitude_summer"].mean(), region["Longitude_summer"].mean()
    region_xy = to_km(region["Latitude_summer"].values, region["Longitude_summer"].values, lat0, lon0)
    route = plan_route(region_xy, args.waypoints)
    route_rows = test.set_index("loc_id").index.get_indexer(region["loc_id"].iloc[route])
    route_xy = region_xy[route]
    all_xy = to_km(test["Latitude_summer"].values, test["Longitude_summer"].values, lat0, lon0)

    pad_deg = 0.02
    bounds = (
        region["Latitude_summer"].min() - pad_deg,
        region["Latitude_summer"].max() + pad_deg,
        region["Longitude_summer"].min() - pad_deg * 1.5,
        region["Longitude_summer"].max() + pad_deg * 1.5,
    )
    meta = pd.read_csv(DATA_DIR / "meta.csv", usecols=["Season", "Grid", "Latitude", "Longitude", "Clouds", "Path"])

    results = {}
    for name, (summer, snow) in methods.items():
        best, similarity = retrieve(summer[route_rows], snow)
        errors = np.linalg.norm(all_xy[best] - route_xy, axis=1)
        results[name] = {"best": best, "similarity": similarity, "errors": errors, "status": classify(errors)}
        exact = (best == route_rows).mean()
        print(
            f"{name}: route length {len(route)} tiles, exact R@1 {exact:.3f}, "
            f"within {CORRECT_KM} km {np.mean(errors < CORRECT_KM):.3f}, "
            f"median error {np.median(errors):.2f} km, max error {errors.max():.1f} km"
        )

    route_km = np.linalg.norm(np.diff(route_xy, axis=0), axis=1).sum()
    print(f"Region: {len(region)} grid-1 test tiles, lat {lat0:.3f}, lon {lon0:.3f}; route {route_km:.0f} km")

    plot_route_figure(args, meta, bounds, lat0, lon0, region_xy, route_xy, all_xy, results, route_km)
    query_step = args.query_step if args.query_step is not None else len(route) // 3
    plot_similarity_figure(args, meta, bounds, lat0, lon0, region_xy, route_xy, route_rows, test, results, query_step)
    if args.gif:
        plot_flight_gif(args, meta, bounds, lat0, lon0, region_xy, route_xy, all_xy, results)


def plot_route_figure(args, meta, bounds, lat0, lon0, region_xy, route_xy, all_xy, results, route_km) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    basemap(meta, "Summer", bounds, lat0, lon0, axes[0])
    axes[0].plot(*route_xy.T, color="#ff8c00", lw=2.5, alpha=0.9)
    axes[0].scatter(*route_xy.T, s=28, color="#ff8c00", edgecolor="white", linewidth=0.5, zorder=3)
    axes[0].scatter(*route_xy[0], s=160, marker="o", color="white", edgecolor="black", zorder=4)
    style_map(axes[0], region_xy, f"Query: summer flight ({len(route_xy)} tiles, {route_km:.0f} km)")

    for ax, (name, result) in zip(axes[1:], results.items()):
        basemap(meta, "Snow", bounds, lat0, lon0, ax)
        ax.plot(*route_xy.T, color="white", lw=1, ls="--", alpha=0.6)
        retrieved = all_xy[result["best"]]
        for status, color in COLORS.items():
            mask = result["status"] == status
            ax.scatter(*retrieved[mask].T, s=40, color=color, edgecolor="black", linewidth=0.8, zorder=3)
        off_map = np.sum(result["errors"] > 30)
        hits = np.mean(result["status"] == "correct") * 100
        subtitle = f"{hits:.0f}% within 1 km" + (f", {off_map} land >30 km away (off map)" if off_map else "")
        style_map(ax, region_xy, f"{name}: top-1 from winter map\n{subtitle}")

    legend = [
        Line2D([], [], marker="o", ls="", color="white", markeredgecolor="black", label="flight start"),
        Line2D([], [], marker="o", ls="", color=COLORS["correct"], label="< 1 km (correct tile)"),
        Line2D([], [], marker="o", ls="", color=COLORS["near"], label="1-2 km (neighbouring tile)"),
        Line2D([], [], marker="o", ls="", color=COLORS["wrong"], label="> 2 km (wrong place)"),
        Line2D([], [], color="white", ls="--", label="true route"),
    ]
    axes[2].legend(handles=legend, loc="lower right", fontsize=8, facecolor="#222222", labelcolor="white")
    for suffix in ("png", "pdf"):
        fig.savefig(args.output_dir / f"traverse_route.{suffix}", dpi=200)
    plt.close(fig)


def plot_similarity_figure(args, meta, bounds, lat0, lon0, region_xy, route_xy, route_rows, test, results, step) -> None:
    fig = plt.figure(figsize=(15, 5.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, width_ratios=[1.45, 1.45, 1, 1])
    names = list(results)
    query_row = route_rows[step]

    for column, name in enumerate(names):
        ax = fig.add_subplot(grid[:, column])
        basemap(meta, "Snow", bounds, lat0, lon0, ax)
        scores = results[name]["similarity"][step, route_rows]
        order = np.argsort(scores)
        points = ax.scatter(
            *route_xy[order].T, c=scores[order], cmap="hot", s=36, edgecolor="none", vmin=scores.min(), vmax=scores.max()
        )
        best_on_route = int(np.argmax(scores))
        ax.scatter(*route_xy[best_on_route], marker="*", s=420, color="#ffd700", edgecolor="black", zorder=4)
        ax.scatter(*route_xy[step], marker="o", s=180, facecolor="none", edgecolor="#00e5ff", linewidth=2.2, zorder=5)
        style_map(ax, region_xy, f"Similarity to one summer query\n{name}")
        fig.colorbar(points, ax=ax, fraction=0.035, pad=0.01, label="cosine similarity")

    ours = results[names[-1]]["best"][step]
    baseline = results[names[0]]["best"][step]
    panels = [
        ("Summer query", test["Path_summer"].iloc[query_row]),
        ("Winter ground truth", test["Path_snow"].iloc[query_row]),
        (f"Top-1, frozen DINOv3\n({results[names[0]]['errors'][step]:.1f} km off)", test["Path_snow"].iloc[baseline]),
        (f"Top-1, ours\n({results[names[-1]]['errors'][step]:.1f} km off)", test["Path_snow"].iloc[ours]),
    ]
    for index, (title, rel_path) in enumerate(panels):
        ax = fig.add_subplot(grid[index // 2, 2 + index % 2])
        ax.imshow(load_rgb(rel_path))
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    for suffix in ("png", "pdf"):
        fig.savefig(args.output_dir / f"traverse_similarity.{suffix}", dpi=200)
    plt.close(fig)


def plot_flight_gif(args, meta, bounds, lat0, lon0, region_xy, route_xy, all_xy, results) -> None:
    name = list(results)[-1]
    retrieved = all_xy[results[name]["best"]]
    status = results[name]["status"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    basemap(meta, "Summer", bounds, lat0, lon0, axes[0])
    basemap(meta, "Snow", bounds, lat0, lon0, axes[1])
    style_map(axes[0], region_xy, "Drone flight (summer query)")
    style_map(axes[1], region_xy, "Position estimate from winter map (ours)")
    query_line, = axes[0].plot([], [], color="#ff8c00", lw=2.5)
    query_head = axes[0].scatter([], [], s=120, color="#ff8c00", edgecolor="white", zorder=4)
    estimates = axes[1].scatter([], [], s=28, zorder=3)
    estimate_head = axes[1].scatter([], [], s=120, edgecolor="white", zorder=4)

    def update(frame: int):
        query_line.set_data(*route_xy[: frame + 1].T)
        query_head.set_offsets(route_xy[frame])
        estimates.set_offsets(retrieved[: frame + 1])
        estimates.set_color([COLORS[s] for s in status[: frame + 1]])
        estimate_head.set_offsets(retrieved[frame])
        estimate_head.set_color(COLORS[status[frame]])
        return query_line, query_head, estimates, estimate_head

    gif = animation.FuncAnimation(fig, update, frames=len(route_xy), interval=120, blit=True)
    gif.save(args.output_dir / "traverse_flight.gif", writer=animation.PillowWriter(fps=8), dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
