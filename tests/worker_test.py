"""Run with the optional worker environment. Tests never download weights."""
import runpy
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

script = Path(__file__).resolve().parents[1] / "tools" / "ocr_worker.py"
worker = runpy.run_path(str(script))


class WorkerTests(unittest.TestCase):
    def test_strict_math(self):
        canon = worker["canonical"]
        self.assertEqual(canon(r"a\times 15^{p}"), "a×15^{p}")
        self.assertEqual(canon(r"2\leq|c|<19"), "2≤|c|<19")
        self.assertNotEqual(canon(r"x_{3}"), canon(r"x^{3}"))
        for token in [r"\input{file}", r"\frac{3}{2}", "a×15^{p}...", "2≤|c<19", "12°"]:
            self.assertFalse(canon(token))

    def test_equation_without_template(self):
        reader = worker["Reader"]()
        value = r"\delta(\hat{x})=\frac{\Delta(\hat{x})}{|\hat{x}|}"
        reader.math = Mock(return_value=(value, 0))
        result = reader.formula(Image.new("L", (110, 30)), "unreadable", discover=True)
        self.assertEqual(result, "δ(x̂)=⟦Δ(x̂)∕|x̂|⟧")
        self.assertEqual(reader.math.call_count, 2)

    def test_strong_geometry_can_be_challenged(self):
        reader = worker["Reader"]()
        reader.math = Mock(return_value=("15^{m}", 0))
        self.assertEqual(reader.formula(Image.new("L", (30, 20)), "15^{n}"), "conflict")

    def test_numeric_consistency(self):
        check = worker["checked_reading"]
        correct = r"\hat{a}=0,173+17,45-0,004=17,619."
        self.assertEqual(check(correct, correct, correct), "â=0,173+17,45−0,004=17,619.")
        self.assertEqual(check("x_2=0.734", "x_{2}=0,734", "12 = 0,734"), "x₂=0,734")
        for a, b, context in [
            ("a=2,00", "a=2,77", "a=2,77"), ("x=2,00", "x=2,00", "x=2,77"),
            ("2+2=5", "2+2=5", "2+2=5"), ("2+2=5", "2+2=5", "2+2=4"),
            ("0,01+0,0001+0,0001=0,01011",)*3,
            ("3.75", "3.75", "x = 3.75"),
            ("1+1=2", "1+1=2", "1+1=3"),
            (r"\frac{x+y}{x\cdot y}", r"\frac{x+y}{x\cdot y}", "Xty_ x-y"),
        ]:
            self.assertFalse(check(a, b, context), a)

    def test_unsupported_is_not_executed(self):
        parse = worker["expression"]
        for text in [r"\input{file}", r"\frac{1}{", r"\frac{\sin x}{x}", r"\write18{bad}",
                     r"\frac{\hat{x}}{y", r"\left|\hat{x}", "a=b+", "⟦x∕y⟧", "a" * 1500]:
            self.assertFalse(parse(text), text)

    def test_disagreeing_readings(self):
        reader = worker["Reader"]()
        reader.math = Mock(side_effect=[("15^{n}", 0), ("15^{m}", 0)])
        self.assertFalse(reader.formula(Image.new("L", (30, 20)), "15^{n}"))
        self.assertEqual(reader.math.call_count, 2)

    def test_text_safeguards(self):
        propose = worker["propose"]
        self.assertEqual(propose("one smali object", "one small object"), "1 small")
        self.assertEqual(propose("мой первын опыт", "мой первый опыт"), "1 первый")
        for a, b in [("the value 14", "the value 15"), ("a < b", "a ≤ b"),
                     ("one small test", "one large exam"), ("one cat", "one car")]:
            self.assertFalse(propose(a, b))

    def test_bad_input_and_oversize(self):
        data = struct.pack(">cI", b"M", 4) + b"bad!" + struct.pack(">cI", b"T", 2**31)
        process = subprocess.run([sys.executable, "-IBu", script], input=data, capture_output=True,
                                 timeout=15, check=True)
        self.assertEqual(process.stdout, bytes(4))

    def test_empty_model_directory(self):
        self.assertFalse(worker["Reader"]().formula(Image.new("L", (20, 20)), "2^{x}"))


if __name__ == "__main__":
    unittest.main()
