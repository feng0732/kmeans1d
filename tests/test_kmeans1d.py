from concurrent.futures import ThreadPoolExecutor
import ctypes
import random
import subprocess
import sys
import sysconfig
import textwrap
import unittest

from kmeans1d import cluster
from kmeans1d.core import _DLL

class TestKmeans1D(unittest.TestCase):
    """kmeans1d tests"""
    def test(self):
        x = [4.0, 4.1, 4.2, -50, 200.2, 200.4, 200.9, 80, 100, 102]
        k = 4
        expected_clusters = [1, 1, 1, 0, 3, 3, 3, 2, 2, 2]
        expected_centroids = [-50.0, 4.1, 94.0, 200.5]

        clusters, centroids = cluster(x, k)
        self.assertEqual(clusters, expected_clusters)
        self.assertEqual(centroids, expected_centroids)

        # Next, use multithreading so that thread-safety is checked under free-threaded Python.

        num_threads = 4
        iterations_per_thread = 100000

        def run():
            for _ in range(iterations_per_thread):
                clusters, centroids = cluster(x, k)
                self.assertEqual(clusters, expected_clusters)
                self.assertEqual(centroids, expected_centroids)

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(run) for _ in range(num_threads)]
            [f.result() for f in futures]  # this will raise exceptions in the main thread

    def test_duplicates(self):
        # With fewer distinct values than k, only the distinct centroids that have points are returned.
        self.assertEqual(cluster([5.0] * 4, 2), ([0, 0, 0, 0], [5.0]))
        self.assertEqual(cluster([2.0, 1.0, 2.0, 1.0], 4), ([1, 0, 1, 0], [1.0, 2.0]))
        self.assertEqual(cluster([3.0, 3.0, 7.0], 3), ([0, 0, 1], [3.0, 7.0]))
        self.assertEqual(cluster([0.0] * 10 + [1.0] * 10, 3), ([0] * 10 + [1] * 10, [0.0, 1.0]))
        # With enough distinct values, all k clusters are returned.
        self.assertEqual(cluster([3.0, 1.0, 2.0], 3), ([2, 0, 1], [1.0, 2.0, 3.0]))

    def test_large_offset(self):
        # 64 groups of 8 points, 0.1 wide and spaced 1 apart, offset by 1e9. Without
        # centering, the offset loses enough precision that the groups aren't properly found.
        rng = random.Random(1)
        expected = [g for g in range(64) for _ in range(8)]
        x = [1e9 + g + rng.uniform(0, 0.1) for g in expected]
        clusters, _ = cluster(x, 64)
        self.assertEqual(clusters, expected)

    def test_too_large(self):
        # n fits in a size_t, but k * n doesn't. The object only reports a length, so no
        # memory is used.
        n = 2 ** (4 * ctypes.sizeof(ctypes.c_size_t))

        class Huge:
            def __len__(self):
                return n

        with self.assertRaises(ValueError):
            cluster(Huge(), n)

    def test_import_warnings(self):
        # Run in a new process, so kmeans1d hasn't already been imported. -W error turns any
        # warning into an error. E.g.:
        # RuntimeWarning("The global interpreter lock (GIL) has been enabled to load module
        # 'kmeans1d._core', which has not declared that it can run safely without the GIL...")
        result = subprocess.run(
            [sys.executable, '-W', 'error', '-c', 'import kmeans1d'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_abi3t_build(self):
        # Free-threaded Python 3.15+ should use abi3t. Otherwise, it falls back to a
        # version-specific build.
        if sysconfig.get_config_var('Py_GIL_DISABLED') != 1 or sys.version_info < (3, 15):
            self.skipTest('Not free-threaded Python 3.15+')
        self.assertTrue(hasattr(_DLL, 'PyModExport__core'))

    def test_subinterpreters(self):
        # Per-interpreter GILs are supported on Python 3.12+, but this test uses
        # concurrent.interpreters, which requires Python 3.14.
        if sys.version_info < (3, 14):
            self.skipTest('concurrent.interpreters is not available')

        from concurrent import interpreters

        code = textwrap.dedent('''
            from kmeans1d import cluster
            x = [4.0, 4.1, 4.2, -50, 200.2, 200.4, 200.9, 80, 100, 102]
            for _ in range(10000):
                clusters, centroids = cluster(x, 4)
                assert clusters == [1, 1, 1, 0, 3, 3, 3, 2, 2, 2], clusters
                assert centroids == [-50.0, 4.1, 94.0, 200.5], centroids
        ''')

        num_interpreters = 4
        interpreter_list = [interpreters.create() for _ in range(num_interpreters)]
        try:
            # On versions without the fix, import ctypes one at a time first. Importing it in one
            # interpreter while others use ctypes sometimes fails due to a bug in CPython:
            #   https://github.com/python/cpython/issues/163231
            # Fixed in 3.16, 3.15.3, and 3.14.11:
            #   https://github.com/python/cpython/pull/163251
            #   https://github.com/python/cpython/pull/163277
            #   https://github.com/python/cpython/pull/163278
            v = sys.version_info[:3]
            fixed = (
                v >= (3, 16)
                or (v[:2] == (3, 15) and v >= (3, 15, 3))
                or (v[:2] == (3, 14) and v >= (3, 14, 11))
            )
            if not fixed:
                for interpreter in interpreter_list:
                    interpreter.exec('import ctypes')
            # Use multiple interpreters in parallel, since per-interpreter GILs don't share a lock.
            with ThreadPoolExecutor(max_workers=num_interpreters) as executor:
                futures = [executor.submit(interpreter.exec, code) for interpreter in interpreter_list]
                [f.result() for f in futures]  # this will raise exceptions in the main thread
        finally:
            for interpreter in interpreter_list:
                interpreter.close()

class TestDuplicateCompression(unittest.TestCase):
    """Tests for the frequency-compressed path used when observations repeat."""

    @staticmethod
    def _weighted_reference(values, counts, k):
        """Independent O(k d^2) weighted 1-D k-means DP (stdlib only).

        ``values`` are the sorted distinct values and ``counts`` their
        frequencies. Returns (atom_labels, centroids, optimal_wcss).
        """
        d = len(values)
        k = min(k, d)
        cost = [[0.0] * d for _ in range(d)]
        mean = [[0.0] * d for _ in range(d)]
        for i in range(d):
            total_w = total_s = total_q = 0.0
            for j in range(i, d):
                w = counts[j]
                v = values[j]
                total_w += w
                total_s += w * v
                total_q += w * v * v
                mu = total_s / total_w
                cost[i][j] = total_q - total_s * mu
                mean[i][j] = mu

        inf = float('inf')
        dp = [[inf] * d for _ in range(k)]
        back = [[-1] * d for _ in range(k)]
        for j in range(d):
            dp[0][j] = cost[0][j]
        for layer in range(1, k):
            for j in range(layer, d):
                best = inf
                best_t = layer - 1
                for t in range(layer - 1, j):
                    candidate = dp[layer - 1][t] + cost[t + 1][j]
                    if candidate < best:
                        best = candidate
                        best_t = t
                dp[layer][j] = best
                back[layer][j] = best_t

        atom_labels = [0] * d
        centroids = []
        j = d - 1
        for layer in range(k - 1, -1, -1):
            t = back[layer][j] if layer > 0 else -1
            for a in range(t + 1, j + 1):
                atom_labels[a] = layer
            centroids.append(mean[t + 1][j])
            j = t
        centroids.reverse()
        return atom_labels, centroids, dp[k - 1][d - 1]

    @staticmethod
    def _wcss(x, labels, centroids):
        return sum((xi - centroids[label]) ** 2
                   for xi, label in zip(x, labels))

    def test_uneven_frequencies_and_order_restoration(self):
        # Sorted distinct values are [1, 2, 10] with frequencies [3, 1, 1].
        # The optimal k=2 partition groups the heavy 1s with the single 2
        # (weighted centroid 1.25) and leaves 10 alone. The input is given
        # in a shuffled order to check labels/centroids are restored to the
        # original observations rather than returned in sorted order.
        x = [10.0, 1.0, 1.0, 2.0, 1.0]
        clusters, centroids = cluster(x, 2)
        self.assertEqual(clusters, [1, 0, 0, 0, 0])
        self.assertEqual(centroids, [1.25, 10.0])

        # A single cluster must be the frequency-weighted mean (2.5, not the
        # unweighted mean of the two distinct values, which would be 5.0).
        self.assertEqual(cluster([0.0, 0.0, 0.0, 10.0], 1),
                         ([0, 0, 0, 0], [2.5]))

    def test_task_shaped_repetitive_workload(self):
        # The reported workload: 48,000 observations, 24 distinct values,
        # 12 clusters, with strongly uneven repeat frequencies.
        rng = random.Random(604)
        values = [float(v) for v in range(24)]
        weights = [rng.randint(1, 100) for _ in values]
        total_weight = sum(weights)
        counts = [max(1, round(48000 * w / total_weight)) for w in weights]
        counts[0] += 48000 - sum(counts)
        self.assertEqual(sum(counts), 48000)
        self.assertEqual(len(values), 24)

        x = []
        for value, count in zip(values, counts):
            x.extend([value] * count)
        rng.shuffle(x)

        clusters, centroids = cluster(x, 12)

        # Outputs are fully restored to the original input: one label per
        # observation, valid ids, and identical values always share a label.
        self.assertEqual(len(clusters), len(x))
        self.assertEqual(len(centroids), 12)
        value_to_label = {}
        for xi, label in zip(x, clusters):
            self.assertGreaterEqual(label, 0)
            self.assertLess(label, 12)
            if xi in value_to_label:
                self.assertEqual(value_to_label[xi], label)
            else:
                value_to_label[xi] = label

        # The result must attain the same optimal WCSS as the independent
        # frequency-weighted DP over the distinct values.
        atom_labels, _ref_centroids, ref_cost = self._weighted_reference(
            values, counts, 12)
        got_cost = self._wcss(x, clusters, centroids)
        self.assertAlmostEqual(got_cost, ref_cost,
                              delta=1e-8 * max(1.0, abs(ref_cost)))

        # Each returned centroid is the mean of the original observations
        # carrying that label (frequencies included).
        for label, centroid in enumerate(centroids):
            members = [xi for xi, lab in zip(x, clusters) if lab == label]
            self.assertTrue(members)
            self.assertAlmostEqual(centroid, sum(members) / len(members),
                                   places=10)

        # The labels must realize the reference's optimal grouping of the
        # distinct values (mapped back through the shuffled input order).
        value_to_atom_label = {
            value: atom_labels[i] for i, value in enumerate(values)}
        expected = [value_to_atom_label[xi] for xi in x]
        self.assertEqual(clusters, expected)

    def test_repetitive_cases_match_reference_randomly(self):
        rng = random.Random(20261209)
        for trial in range(120):
            d = rng.randint(1, 10)
            values = sorted(rng.uniform(-20, 20) for _ in range(d))
            counts = [rng.randint(1, 40) for _ in range(d)]
            k = rng.randint(1, d + 2)
            x = []
            for value, count in zip(values, counts):
                x.extend([value] * count)
            rng.shuffle(x)

            clusters, centroids = cluster(x, k)
            _atom_labels, _ref_centroids, ref_cost = self._weighted_reference(
                values, counts, min(k, d))
            got_cost = self._wcss(x, clusters, centroids)
            self.assertAlmostEqual(
                got_cost, ref_cost,
                delta=1e-7 * max(1.0, abs(ref_cost)),
                msg=f'trial {trial}: d={d} k={k}')

            # Labels align with the input and every repeated value is grouped.
            self.assertEqual(len(clusters), len(x))
            seen = {}
            for xi, label in zip(x, clusters):
                self.assertEqual(seen.setdefault(xi, label), label)


if __name__ == '__main__':
    unittest.main()
