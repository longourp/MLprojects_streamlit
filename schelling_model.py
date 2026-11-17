"""Numerical model for the Schelling segregation demonstration."""

import numpy as np


def create_map_pop(size, empty_ratio, rng=None):
    rng = rng or np.random.default_rng()
    population = rng.integers(1, 3, size=(size, size))
    empty_count = int(size * size * empty_ratio)
    empty_indices = rng.choice(size * size, size=empty_count, replace=False)
    population.flat[empty_indices] = 0
    empty_places = [divmod(int(index), size) for index in empty_indices]
    return population, empty_places


def create_map_insatisfaction(population):
    """Return each occupied cell's share of unlike occupied neighbors."""
    occupied = population != 0
    occupied_neighbors = np.zeros(population.shape, dtype=np.int16)
    same_neighbors = np.zeros(population.shape, dtype=np.int16)

    for row_shift in (-1, 0, 1):
        for column_shift in (-1, 0, 1):
            if row_shift == 0 and column_shift == 0:
                continue
            neighbor = np.roll(
                np.roll(population, row_shift, axis=0),
                column_shift,
                axis=1,
            )
            neighbor_occupied = neighbor != 0
            occupied_neighbors += neighbor_occupied
            same_neighbors += (neighbor == population) & occupied & neighbor_occupied

    dissatisfaction = np.zeros(population.shape, dtype=np.float32)
    has_neighbors = occupied & (occupied_neighbors > 0)
    dissatisfaction[has_neighbors] = 1 - (
        same_neighbors[has_neighbors] / occupied_neighbors[has_neighbors]
    )
    return dissatisfaction


class Population:
    def __init__(self, size, dissatisfaction_threshold, empty_ratio, seed=None):
        self.size = size
        self.dissatisfaction_threshold = dissatisfaction_threshold
        self.empty_ratio = empty_ratio
        self.rng = np.random.default_rng(seed)
        self.map_pop, self.empty_places = create_map_pop(
            size,
            empty_ratio,
            self.rng,
        )
        self.map_insatisfaction = create_map_insatisfaction(self.map_pop)
        self.iteration = 0

    def simulate(self, iterations, progress_bar=None):
        completed = 0
        progress_step = max(1, iterations // 100)

        while completed < iterations:
            unsatisfied_rows, unsatisfied_columns = np.where(
                self.map_insatisfaction > self.dissatisfaction_threshold
            )
            if len(unsatisfied_rows) == 0 or len(self.empty_places) == 0:
                break

            moving_index = int(self.rng.integers(len(unsatisfied_rows)))
            empty_index = int(self.rng.integers(len(self.empty_places)))
            source = (
                int(unsatisfied_rows[moving_index]),
                int(unsatisfied_columns[moving_index]),
            )
            destination = self.empty_places[empty_index]
            self.map_pop[destination] = self.map_pop[source]
            self.map_pop[source] = 0
            self.empty_places[empty_index] = source

            self.map_insatisfaction = create_map_insatisfaction(self.map_pop)
            completed += 1
            if progress_bar and completed % progress_step == 0:
                progress_bar.progress(completed / iterations)

        self.iteration += completed
        if progress_bar:
            progress_bar.empty()
        return completed
