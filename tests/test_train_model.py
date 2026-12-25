"""Tests for train_model.load_training_data.

Only pandas/numpy are needed (scikit-learn/joblib are imported lazily
by train()), so these run without the training stack installed.
"""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from train_model import load_training_data  # noqa: E402

HEADER = "size,nb_rooms,garden,orientation,price\n"


def write_csv(test_case, body):
    fd, path = tempfile.mkstemp(suffix=".csv")
    test_case.addCleanup(os.unlink, path)
    with os.fdopen(fd, "w") as f:
        f.write(HEADER + body)
    return path


class LoadTrainingDataTest(unittest.TestCase):
    def load(self, body):
        path = write_csv(self, body)
        out = io.StringIO()
        with redirect_stdout(out):
            X, y, y_class = load_training_data(path)
        return X, y, y_class, out.getvalue()

    def test_negative_and_zero_prices_are_dropped(self):
        X, y, y_class, output = self.load(
            "100,2,0,Est,200000\n"
            "150,3,1,Sud,320000\n"
            "120,2,1,Ouest,-289382.83\n"
            "90,1,0,Nord,0\n"
        )
        self.assertEqual(len(X), 2)
        self.assertTrue((y > 0).all())
        self.assertEqual(sorted(y_class), [0, 1])
        self.assertIn("dropped 2 row(s) with a non-positive price", output)

    def test_missing_and_non_numeric_values_are_dropped(self):
        X, y, y_class, output = self.load(
            "100,2,0,Est,200000\n"
            "150,3,1,Sud,320000\n"
            ",2,1,Ouest,250000\n"
            "110,2,0,Est,not_a_price\n"
        )
        self.assertEqual(len(X), 2)
        self.assertIn("dropped 2 row(s) with missing", output)

    def test_missing_column_raises_clear_error(self):
        fd, path = tempfile.mkstemp(suffix=".csv")
        self.addCleanup(os.unlink, path)
        with os.fdopen(fd, "w") as f:
            f.write("size,nb_rooms,price\n100,2,200000\n")
        with self.assertRaisesRegex(ValueError, "missing required column.*garden"):
            load_training_data(path)

    def test_single_class_after_cleaning_raises(self):
        path = write_csv(
            self,
            "100,2,0,Est,200000\n"
            "110,2,1,Sud,210000\n"
            "120,3,1,Ouest,-50000\n",
        )
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "same side"):
                load_training_data(path)

    def test_no_usable_rows_raises(self):
        path = write_csv(self, "100,2,0,Est,-200000\n")
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "no usable training rows"):
                load_training_data(path)

    def test_shipped_houses_csv(self):
        # The dataset in the repo: 40 rows, 3 with a negative price.
        repo_root = os.path.join(os.path.dirname(__file__), "..")
        houses = os.path.join(repo_root, "houses.csv")
        if not os.path.exists(houses):
            self.skipTest("houses.csv not present next to train_model.py")
        out = io.StringIO()
        with redirect_stdout(out):
            X, y, y_class = load_training_data(houses)
        self.assertEqual(len(X), 37)
        self.assertTrue((y > 0).all())
        self.assertEqual(y_class.value_counts().sort_index().tolist(), [19, 18])
        self.assertIn("dropped 3 row(s) with a non-positive price",
                      out.getvalue())


if __name__ == "__main__":
    unittest.main()
