"""
Unit tests for the genetic encoding (genome.py).

These cover the pure genotype logic - random genome creation, the
genotype-to-phenotype gene spec, and the mutation / crossover operators.
None of this needs PyBullet, so the suite runs in well under a second.

Run from the repo root with:  python -m unittest discover -s tests
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from genome import Genome  # noqa: E402


class TestRandomGenome(unittest.TestCase):
    def test_gene_has_requested_length(self):
        gene = Genome.get_random_gene(12)
        self.assertEqual(len(gene), 12)

    def test_gene_values_are_normalised(self):
        # Genes drive scaled physical parameters, so every raw value must
        # stay in [0, 1) for the gene spec scaling to behave.
        gene = Genome.get_random_gene(50)
        self.assertTrue(np.all(gene >= 0.0))
        self.assertTrue(np.all(gene < 1.0))

    def test_genome_has_requested_shape(self):
        genome = Genome.get_random_genome(gene_length=17, gene_count=5)
        self.assertEqual(len(genome), 5)
        self.assertTrue(all(len(g) == 17 for g in genome))


class TestGeneSpec(unittest.TestCase):
    def test_indices_are_unique_and_contiguous(self):
        spec = Genome.get_gene_spec()
        indices = sorted(v["ind"] for v in spec.values())
        # Indices must be 0..N-1 with no gaps/dupes, since they index into
        # the raw gene vector.
        self.assertEqual(indices, list(range(len(spec))))

    def test_gene_dict_applies_scale(self):
        spec = Genome.get_gene_spec()
        # A gene of all-ones should map each field to exactly its scale.
        gene = np.ones(len(spec))
        gdict = Genome.get_gene_dict(gene, spec)
        for key, meta in spec.items():
            self.assertAlmostEqual(gdict[key], meta["scale"])


class TestMutationOperators(unittest.TestCase):
    def setUp(self):
        self.genome = Genome.get_random_genome(gene_length=17, gene_count=6)

    def test_point_mutate_keeps_values_in_bounds(self):
        # point_mutate nudges values up and then clamps; the invariant that
        # matters is that no value ever escapes [0, 1).
        mutated = Genome.point_mutate(self.genome, rate=1.0, amount=0.5)
        for gene in mutated:
            self.assertTrue(np.all(gene >= 0.0))
            self.assertTrue(np.all(gene < 1.0))

    def test_grow_mutate_adds_one_gene_when_rate_is_certain(self):
        grown = Genome.grow_mutate(self.genome, rate=1.0)
        self.assertEqual(len(grown), len(self.genome) + 1)

    def test_grow_mutate_is_noop_when_rate_is_zero(self):
        grown = Genome.grow_mutate(self.genome, rate=0.0)
        self.assertEqual(len(grown), len(self.genome))

    def test_shrink_mutate_removes_one_gene_when_rate_is_certain(self):
        shrunk = Genome.shrink_mutate(self.genome, rate=1.0)
        self.assertEqual(len(shrunk), len(self.genome) - 1)

    def test_shrink_mutate_never_empties_a_single_gene_genome(self):
        single = Genome.get_random_genome(gene_length=17, gene_count=1)
        shrunk = Genome.shrink_mutate(single, rate=1.0)
        self.assertEqual(len(shrunk), 1)


class TestCrossover(unittest.TestCase):
    def test_child_never_longer_than_first_parent(self):
        g1 = Genome.get_random_genome(gene_length=17, gene_count=4)
        g2 = Genome.get_random_genome(gene_length=17, gene_count=9)
        # Run repeatedly because crossover picks random split points.
        for _ in range(50):
            child = Genome.crossover(g1, g2)
            self.assertLessEqual(len(child), len(g1))
            self.assertGreater(len(child), 0)


if __name__ == "__main__":
    unittest.main()
