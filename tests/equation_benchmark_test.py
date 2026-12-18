"""Model-free regression tests for the rendered PDF audit."""
import unittest
from unittest.mock import patch

from equation_benchmark import compare, equations, evaluate, pages


class EquationAudit(unittest.TestCase):
    def test_strict_boundaries_and_errors(self):
        ref = {"equations": ["s=1", "m=3,10", "y=a+b"]}
        result = compare(ref, "s=10\nm=3,1\ny=a+b+q")
        self.assertEqual(len(result["unmatched_output"]), 3)
        self.assertFalse(any(c["status"] == "exact" for c in result["checks"]))
        self.assertEqual(equations("Имеем s=1, m=3.10."), ["s=1", "m=3,10"])

    def test_repeated_reference_is_not_a_free_hit(self):
        row = compare({"equations": ["x=1", "x=1"]}, "x=1", {"2": "image"})
        self.assertEqual([x["status"] for x in row["checks"]], ["exact", "image"])
        self.assertEqual(compare({"equations": []}, "z=0")["unmatched_output"], ["z=0"])

    def test_relation_and_connector_are_required(self):
        self.assertEqual(equations("z=u\nили v=q"), ["z=uилиv=q"])
        self.assertEqual(equations("z=u при y>0"), ["z=uприy>0"])
        self.assertEqual(equations("Для x при n=3"), ["n=3"])
        self.assertEqual(equations("s=a=\n=b≤\n≤c"), ["s=a=b≤c"])
        row = compare({"equations": ["z=u или v=q"]}, "z=uwnv=q")
        self.assertEqual(row["checks"][0]["status"], "unclassified")

    def test_attached_cyrillic_labels_are_part_of_the_equation(self):
        ref = {"equations": ["E=Eкин+Eпот", "σср=2"]}
        row = compare(ref, "Итого E=Eкин+Eпот.\nДалее σср = 2")
        self.assertEqual([x["status"] for x in row["checks"]], ["exact", "exact"])
        self.assertFalse(row["unmatched_output"])

    def test_labels_never_hide_mismatches_or_join_prose(self):
        for text in ("E=Eпот+Eкин", "E=E+E", "E=Eкин+Eпот+q", "E=Eкин+Eпoт"):
            row = compare({"equations": ["E=Eкин+Eпот"]}, text)
            self.assertEqual(row["checks"][0]["status"], "unclassified")
        self.assertEqual(equations("R=Qмакс"), ["R=Qмакс"])
        self.assertEqual(equations("R=Qмакс2"), ["R=Qмакс2"])
        self.assertEqual(equations("R=Q для t=2"), ["R=Q", "t=2"])
        self.assertEqual(equations("Для x при n=3"), ["n=3"])
        self.assertEqual(equations("u=Q при n=3"), ["u=Qприn=3"])

    def test_audit_cannot_promote_a_miss(self):
        with self.assertRaises(ValueError):
            compare({"equations": ["y=1"]}, "y=2", {"1": "exact"})
        with self.assertRaises(ValueError):
            compare({"equations": ["y=1"]}, "y=1", {"1": "image"})
        with self.assertRaises(ValueError):
            compare({"equations": ["100%"]}, "100%")

    @patch("equation_benchmark.subprocess.check_output")
    def test_slides_and_combining_marks(self, output):
        output.return_value = "СЛАЙД 1\nδₓ̂=1\fLECTURE2PDF КОНСПЕКТ\nСЛАЙД 2\nz=5"
        refs = [{"equations": ["δₓ̂=1"]}, {"equations": []}]
        result = evaluate(refs, "a.pdf")
        self.assertEqual(result["counts"], {"exact": 1})
        self.assertEqual(result["slides"][1]["unmatched_output"], ["z=5"])
        output.return_value = "СЛАЙД 1\na=1\nСЛАЙД 1\nz=4"
        with self.assertRaises(ValueError):
            pages("a.pdf")


if __name__ == "__main__":
    unittest.main()
