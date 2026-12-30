"""Small data-free checks. Full-dataset assertions are in measure and fast."""

import unittest

import numpy as np

import seed
from reduction import binary, classifier, compact, lossless
from reduction.engine import SCALE, expansion
from reduction.geometry import deskew
from reduction.measure import run_source


class TestReduced(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(51)
        self.images = np.vstack(
            [
                rng.random((13, 28, 28)),
                np.zeros((1, 28, 28)),
                np.ones((1, 28, 28)),
                np.eye(28)[None],
            ]
        )
        self.features = np.array([seed.features(x)[:54] for x in self.images])

    def test_base95(self):
        for code in (seed.SHORT, b" " * 54, b"~" * 54, bytes(range(32, 86))):
            buf = lossless.pack(code)
            self.assertEqual(len(buf), 45)
            self.assertEqual(lossless.unpack(buf), code)
        with self.assertRaises(ValueError):
            lossless.unpack(bytes([255]) * 45)
        self.assertEqual((95**54 - 1).bit_length(), 355)

    def test_rank_and_border(self):
        ix, e = expansion(43)
        f = self.features
        np.testing.assert_allclose(f[:, ix] @ e.T, f, atol=2e-14, rtol=0)
        ix, e = expansion(42)
        self.assertGreater(abs(f - f[:, ix] @ e.T).max(), 1e-6)
        center = np.pad(self.images[:, :24, :24], ((0, 0), (2, 2), (2, 2)))
        f = np.array([seed.features(x)[:54] for x in center])
        np.testing.assert_allclose(f[:, ix] @ e.T, f, atol=2e-14, rtol=0)

    def test_published(self):
        ref = self.features @ seed.weights(seed.SHORT).T * (SCALE / 2**63)
        actual = lossless.build()(self.images)
        np.testing.assert_allclose(actual, ref, atol=2e-10, rtol=0)
        np.testing.assert_array_equal(classifier(45)(self.images), ref.argmin(1))

    def test_roundtrips(self):
        for size in (42, 52):
            buf = compact.payload(size)
            self.assertEqual(len(buf), size)
            self.assertEqual(buf, compact.pack(*compact.unpack(buf)))
            for value in (0x00, 0xFF, 0x55, 0x37):
                b = bytes([value]) * size
                self.assertEqual(b, compact.pack(*compact.unpack(b)))
        self.assertEqual(binary.pack_mixed(binary.decode()), binary.PAYLOAD)
        for b in (binary.TWO_BIT, binary.TWO_BIT_SHEAR):
            self.assertEqual(b, binary.pack_two_bit(compact.unpack_two_bit(b)))

    def test_packed_inference(self):
        for n in (42, 52, 105):
            buf = compact.payload(n)
            ref = np.array([compact.literal(i, buf) for i in self.images])
            logits = compact.build(buf)(self.images)
            np.testing.assert_allclose(
                logits, (ref - ref[:, 1:2]) * SCALE, atol=2e-10, rtol=0
            )
            predict = classifier(n)
            self.assertEqual(predict.cache_bytes, 384840)
            np.testing.assert_array_equal(predict(self.images), ref.argmax(1))
            np.testing.assert_array_equal(
                [predict(x) for x in self.images], ref.argmax(1)
            )

    def test_shear(self):
        np.testing.assert_allclose(
            deskew(self.images, 0.75),
            np.array([deskew(x, 0.75) for x in self.images]),
            atol=1e-12,
        )
        np.testing.assert_array_equal(deskew(self.images, 0), self.images)

    def test_program_files(self):
        for n in (132, 144, 146):
            p = run_source(n, self.images[:2])
            self.assertTrue(np.all((p >= 0) & (p < 10)))


if __name__ == "__main__":
    unittest.main()
