import unittest

import numpy as np

from schelling_model import Population, create_map_insatisfaction, create_map_pop


class SchellingModelTests(unittest.TestCase):
    def test_population_has_requested_empty_cell_count(self):
        population, empty_places = create_map_pop(
            20,
            0.25,
            np.random.default_rng(42),
        )

        self.assertEqual(np.count_nonzero(population == 0), 100)
        self.assertEqual(len(empty_places), 100)

    def test_insatisfaction_stays_between_zero_and_one(self):
        population = np.array(
            [
                [1, 1, 0, 2],
                [1, 2, 2, 0],
                [0, 2, 1, 1],
                [2, 0, 1, 2],
            ]
        )

        dissatisfaction = create_map_insatisfaction(population)

        self.assertTrue(np.all(dissatisfaction >= 0))
        self.assertTrue(np.all(dissatisfaction <= 1))
        self.assertTrue(np.all(dissatisfaction[population == 0] == 0))

    def test_simulation_preserves_agents_and_empty_cell_index(self):
        population = Population(20, 0.2, 0.25, seed=7)
        occupied_before = np.count_nonzero(population.map_pop)

        completed = population.simulate(40)

        self.assertGreater(completed, 0)
        self.assertEqual(np.count_nonzero(population.map_pop), occupied_before)
        self.assertEqual(
            len(population.empty_places),
            np.count_nonzero(population.map_pop == 0),
        )
        self.assertEqual(len(set(population.empty_places)), len(population.empty_places))


if __name__ == "__main__":
    unittest.main()
