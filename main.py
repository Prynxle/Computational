import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np

N = 31
NUM_GEN = 31
OUTPUT_IMAGE = "diamond_growth.png"


def initialize_world(size):
    world = np.zeros((size, size), dtype=int)
    world[size // 2, size // 2] = 1
    return world


def count_neighbors(z):
    return (
        np.roll(z, 1, axis=0)
        + np.roll(z, -1, axis=0)
        + np.roll(z, 1, axis=1)
        + np.roll(z, -1, axis=1)
    )


def update_world(world):
    neighbor_1 = count_neighbors(world == 1)
    new_world = world.copy()

    new_world[(world == 0) & (neighbor_1 == 1)] = 1
    new_world[(world == 1) & (neighbor_1 == 1)] = 2
    return new_world


def print_matrix(world, generation):
    print(f"\nGENERATION: {generation}")
    for row in world:
        print(" ".join(str(val) for val in row))


def simulate(size, num_generations):
    world = initialize_world(size)
    history = [world.copy()]

    for generation in range(1, num_generations + 1):
        world = update_world(world)
        history.append(world.copy())
        print_matrix(world, generation)

    return history


def plot_growth(history, output_path):
    generations_to_show = [0, 5, 10, 15, 20, 25, len(history) - 1]
    unique_generations = []
    for generation in generations_to_show:
        if generation not in unique_generations:
            unique_generations.append(generation)

    cols = 4
    rows = int(np.ceil(len(unique_generations) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 8))
    axes = np.ravel(axes)

    cmap = ListedColormap(["#f6f8fb", "#4e79a7", "#f28e2b"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    for idx, generation in enumerate(unique_generations):
        ax = axes[idx]
        ax.imshow(history[generation], cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(f"Generation {generation}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    for idx in range(len(unique_generations), len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Diamond Growth Pattern Over Generations", fontsize=14, y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    initial_world = initialize_world(N)
    print_matrix(initial_world, 0)
    simulation_history = simulate(N, NUM_GEN)
    plot_growth(simulation_history, OUTPUT_IMAGE)
