import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from scripts import source_quality as quality


class SourceQualityTests(unittest.TestCase):
    def test_inclusive_limits_and_test_multiplier(self):
        for is_test, lines, parameters in ((False, 80, 6), (True, 160, 12)):
            item = dict(symbol="f", file="x.py", line=1, kind="function",
                        test=is_test, complexity=15, lines=lines,
                        parameters=parameters)
            self.assertEqual([], quality.findings([item]))
            item.update(complexity=16, lines=lines + 1, parameters=parameters + 1)
            self.assertEqual(3, len(quality.findings([item])))

    def test_class_limits(self):
        for is_test, limit in ((False, 500), (True, 1000)):
            item = dict(symbol="C", file="x.py", line=1, kind="class",
                        test=is_test, complexity=0, lines=limit, parameters=0)
            self.assertEqual([], quality.findings([item]))
            item["lines"] += 1
            self.assertEqual(1, len(quality.findings([item])))

    def test_comments_docstrings_and_blank_lines_are_not_code(self):
        source = 'def f():\n    """Documentation."""\n    # comment\n\n    return "if x"\n'
        item = quality.measure(source, "app.py")[0]
        self.assertEqual(2, item["lines"])
        self.assertEqual(1, item["complexity"])

    def test_nested_function_decisions_are_not_counted_twice(self):
        source = ("def outer(a, b):\n"
                  "    if a and b: pass\n"
                  "    def inner():\n"
                  "        if a: pass\n"
                  "    return inner\n")
        items = quality.measure(source, "app.py")
        self.assertEqual([3, 2], [item["complexity"] for item in items])

    def test_implicit_receiver_is_excluded_but_static_parameters_are_not(self):
        source = ("class C:\n"
                  "    def normal(self, a, b): pass\n"
                  "    @staticmethod\n"
                  "    def static(self, a, b): pass\n")
        items = quality.measure(source, "app.py")
        self.assertEqual([2, 3], [x["parameters"] for x in items if x["kind"] == "function"])

    def test_test_classification_is_path_based(self):
        self.assertTrue(quality.measure("def f(): pass", "tests/test_app.py")[0]["test"])
        self.assertFalse(quality.measure("def test_f(): pass", "engines/app.py")[0]["test"])

    def test_match_guards_and_comprehensions_contribute_decisions(self):
        source = ("def f(items, value):\n"
                  "    match value:\n"
                  "        case 1 if items: pass\n"
                  "        case _: pass\n"
                  "    return [x for x in items if x]\n")
        self.assertEqual(5, quality.measure(source, "app.py")[0]["complexity"])

    def test_baseline_rejects_new_and_increased_values(self):
        original = {"complexity:app.py:f": 20}
        self.assertEqual([], quality.check_allowances({"complexity:app.py:f": 18}, original))
        self.assertTrue(quality.check_allowances({"complexity:app.py:f": 21}, original))
        self.assertTrue(quality.check_allowances({"complexity:app.py:new": 18}, original))

    def test_invalid_source_fails_explicitly(self):
        with self.assertRaises(SyntaxError):
            quality.measure("def broken(", "app.py")

    def test_string_in_if_body_is_not_a_docstring(self):
        source = 'def f():\n    if True:\n        "not documentation"\n'
        self.assertEqual(3, quality.measure(source, "app.py")[0]["lines"])

    def test_removed_legacy_violation_requires_ratchet(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "app.py"
            options = SimpleNamespace(root=folder, command="create-baseline", base=None, report=None)
            path.write_text("def f(a, b, c, d, e, f, g): pass\n", encoding="utf-8")
            self.assertEqual(0, self.run_quality(options))
            path.write_text("def f(): pass\n", encoding="utf-8")
            options.command = "check"
            self.assertEqual(1, self.run_quality(options))
            options.command = "ratchet"
            self.assertEqual(0, self.run_quality(options))
            options.command = "check"
            self.assertEqual(0, self.run_quality(options))

    @staticmethod
    def run_quality(options):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            return quality.run(options)


if __name__ == "__main__":
    unittest.main()
