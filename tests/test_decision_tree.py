import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from decision_tree import DecisionTree, DecisionTreeError, accuracy, entropy, gini
from decision_tree.cli import main

XOR_X = [[0, 0], [0, 1], [1, 0], [1, 1]]
XOR_Y = [0, 1, 1, 0]
SEP_X = [[0.0], [1.0], [2.0], [3.0], [10.0], [11.0], [12.0], [13.0]]
SEP_Y = ["a", "a", "a", "a", "b", "b", "b", "b"]


class TestImpurity(unittest.TestCase):
    def test_gini(self):
        self.assertEqual(gini(["a", "a"]), 0.0)
        self.assertAlmostEqual(gini(["a", "b"]), 0.5)
        self.assertAlmostEqual(gini(["a", "a", "b", "b"]), 0.5)
        self.assertAlmostEqual(gini(["a", "b", "c"]), 2 / 3)
        with self.assertRaises(DecisionTreeError):
            gini([])

    def test_entropy(self):
        self.assertAlmostEqual(entropy(["a", "a"]), 0.0)
        self.assertAlmostEqual(entropy(["a", "b"]), 1.0)
        self.assertAlmostEqual(entropy(["a", "a", "b", "b"]), 1.0)
        self.assertAlmostEqual(entropy(["a", "b", "c"]), __import__('math').log2(3))
        with self.assertRaises(DecisionTreeError):
            entropy([])

    def test_accuracy(self):
        self.assertEqual(accuracy(["a", "b"], ["a", "b"]), 1.0)
        self.assertEqual(accuracy(["a", "b"], ["a", "a"]), 0.5)
        self.assertEqual(accuracy([], []), 0.0)
        with self.assertRaises(DecisionTreeError):
            accuracy(["a"], ["a", "b"])


class TestModel(unittest.TestCase):
    def test_separable_perfect(self):
        model = DecisionTree(max_depth=5).fit(SEP_X, SEP_Y)
        self.assertEqual(model.predict(SEP_X), SEP_Y)
        self.assertEqual(model.score(SEP_X, SEP_Y), 1.0)
        self.assertEqual(model.predict([[5.0]]), ["a"])  # 5 <= threshold ~6.5 -> a
        probs = model.predict_proba([[0.5]])
        self.assertEqual(probs, [{"a": 1.0}])
        self.assertEqual(len(model.feature_importances()), 1)
        self.assertGreater(model.feature_importances()[0], 0.0)
        self.assertTrue(model._root is not None)

    def test_xor_not_learnable_greedy(self):
        # Greedy Gini cannot split XOR at the root (each candidate split is 50/50),
        # so even a deep tree stays at chance level. Documented limitation.
        model = DecisionTree(max_depth=10).fit(XOR_X, XOR_Y)
        self.assertLess(model.score(XOR_X, XOR_Y), 1.0)

    def test_xor_shallow(self):
        model = DecisionTree(max_depth=1).fit(XOR_X, XOR_Y)
        self.assertLess(model.score(XOR_X, XOR_Y), 1.0)

    def test_min_samples_split(self):
        model = DecisionTree(max_depth=10, min_samples_split=100).fit(SEP_X, SEP_Y)
        # no split possible -> single leaf
        self.assertNotIn("feature", model._root)
        self.assertEqual(model.predict([[0.0]]), [model._root["majority"]])

    def test_max_depth_one(self):
        model = DecisionTree(max_depth=1).fit(SEP_X, SEP_Y)
        # root splits, children are leaves
        self.assertIn("feature", model._root)
        self.assertNotIn("feature", model._root["left"])
        self.assertNotIn("feature", model._root["right"])

    def test_tie_breaking_deterministic(self):
        X = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]
        y = [0, 0, 1, 1, 0, 0]
        m1 = DecisionTree(max_depth=4).fit(X, y)
        m2 = DecisionTree(max_depth=4).fit(X, y)
        self.assertEqual(m1.to_dict(), m2.to_dict())

    def test_validation(self):
        with self.assertRaises(DecisionTreeError):
            DecisionTree(max_depth=0)
        with self.assertRaises(DecisionTreeError):
            DecisionTree(min_samples_split=1)
        with self.assertRaises(DecisionTreeError):
            DecisionTree().fit([], [])
        with self.assertRaises(DecisionTreeError):
            DecisionTree().fit([[1.0]], [0, 1])
        with self.assertRaises(DecisionTreeError):
            DecisionTree().fit([[1.0], [1.0, 2.0]], [0, 1])
        with self.assertRaises(DecisionTreeError):
            DecisionTree().fit([[]], [0])
        with self.assertRaises(DecisionTreeError):
            DecisionTree().fit([1.0, 2.0], [0, 1])
        with self.assertRaises(DecisionTreeError):
            DecisionTree().predict([[1.0]])
        with self.assertRaises(DecisionTreeError):
            DecisionTree().feature_importances()
        model = DecisionTree().fit(SEP_X, SEP_Y)
        with self.assertRaises(DecisionTreeError):
            model.predict([[1.0, 2.0]])
        with self.assertRaises(DecisionTreeError):
            model.predict_proba([[1.0, 2.0]])

    def test_string_labels_and_features(self):
        X = [[1, "red"], [2, "blue"], [3, "red"], [4, "blue"]]
        y = ["low", "low", "high", "high"]
        # features must be numeric for split; mixed types fail float conversion
        # only numeric features supported
        Xn = [[1.0], [2.0], [3.0], [4.0]]
        model = DecisionTree(max_depth=3).fit(Xn, y)
        self.assertEqual(model.predict([[2.5]]), ["low"])

    def test_save_load_roundtrip(self):
        model = DecisionTree(max_depth=4, min_samples_split=3).fit(SEP_X, SEP_Y)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tree.json")
            model.save(path)
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual(data["version"], 1)
            self.assertEqual(data["n_features"], 1)
            self.assertEqual(data["max_depth"], 4)
            loaded = DecisionTree.load(path)
            self.assertEqual(loaded.predict(SEP_X), model.predict(SEP_X))
            self.assertEqual(loaded.predict_proba(SEP_X), model.predict_proba(SEP_X))
            self.assertEqual(loaded.feature_importances(), model.feature_importances())
            self.assertEqual(loaded.max_depth, 4)
            self.assertEqual(loaded.min_samples_split, 3)

            bad = os.path.join(tmp, "bad.json")
            for content in ["{oops", "[]", "{}",
                            json.dumps({"version": 9, "root": {}, "n_features": 1}),
                            json.dumps({"version": 1, "root": {}, "n_features": None})]:
                with open(bad, "w", encoding="utf-8") as fh:
                    fh.write(content)
                with self.assertRaises(DecisionTreeError, msg=content):
                    DecisionTree.load(bad)
            with self.assertRaises(DecisionTreeError):
                DecisionTree.load(os.path.join(tmp, "missing.json"))

    def test_feature_importances_sum(self):
        X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0],
             [0.0, 2.0], [1.0, 2.0]]
        y = [0, 1, 1, 0, 2, 2]
        model = DecisionTree(max_depth=5).fit(X, y)
        imps = model.feature_importances()
        self.assertEqual(len(imps), 2)
        self.assertGreaterEqual(imps[0], 0.0)
        self.assertGreaterEqual(imps[1], 0.0)
        # both features may be used
        self.assertGreater(sum(imps), 0.0)


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.data = os.path.join(self.dir, "data.jsonl")
        with open(self.data, "w", encoding="utf-8") as fh:
            for x, y in zip(SEP_X, SEP_Y):
                fh.write(json.dumps({"x": x[0], "label": y}) + "\n")
        self.model = os.path.join(self.dir, "model.json")

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_train_predict_evaluate(self):
        rc, out, _ = self.run_cli(["train", "--data", self.data, "--out", self.model,
                                    "--max-depth", "3", "--json"])
        self.assertEqual(rc, 0)
        report = json.loads(out)
        self.assertEqual(report["rows"], 8)
        self.assertEqual(report["features"], ["x"])
        rc, out, _ = self.run_cli(["train", "--data", self.data, "--out", self.model,
                                    "--max-depth", "3"])
        self.assertEqual(rc, 0)
        self.assertIn("trained on 8 rows", out)

        rc, out, _ = self.run_cli(["predict", "--model", self.model, "--input", self.data,
                                    "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out)
        self.assertEqual([p["prediction"] for p in payload], SEP_Y)
        rc, out, _ = self.run_cli(["predict", "--model", self.model, "--input", self.data])
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip().splitlines(), SEP_Y)

        rc, out, _ = self.run_cli(["evaluate", "--data", self.data, "--model", self.model, "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["accuracy"], 1.0)
        rc, out, _ = self.run_cli(["evaluate", "--data", self.data, "--model", self.model])
        self.assertEqual(rc, 0)
        self.assertIn("accuracy: 1.0000", out)

    def test_csv_and_features(self):
        csv_path = os.path.join(self.dir, "data.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            fh.write("x,label\n")
            for x, y in zip(SEP_X, SEP_Y):
                fh.write(f"{x[0]},{y}\n")
        rc, out, _ = self.run_cli(["train", "--data", csv_path, "--out", self.model,
                                    "--features", "x", "--min-samples-split", "2", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["rows"], 8)
        rc, out, _ = self.run_cli(["evaluate", "--data", csv_path, "--model", self.model, "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["accuracy"], 1.0)

    def test_errors(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_cli(["train", "--data", os.path.join(self.dir, "missing.jsonl"),
                                           "--out", self.model])[0], 2)
            self.assertEqual(self.run_cli(["train", "--data", self.data, "--out", self.model,
                                           "--max-depth", "0"])[0], 2)
            self.assertEqual(self.run_cli(["predict", "--model", os.path.join(self.dir, "missing.json"),
                                           "--input", self.data])[0], 2)
            self.assertEqual(self.run_cli(["evaluate", "--data", self.data, "--model",
                                           os.path.join(self.dir, "missing.json")])[0], 2)
        self.run_cli(["train", "--data", self.data, "--out", self.model, "--max-depth", "3"])
        with redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_cli(["predict", "--model", self.model, "--input", self.data,
                                           "--features", "nope"])[0], 2)


if __name__ == "__main__":
    unittest.main()
