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

    def test_retries_do_not_starve_later_expressions(self):
        reader = worker["Reader"]()
        reader.window, reader.extra_limit = 25, 5
        reader.retries.extend([(1, 3), (2, 2)])
        self.assertFalse(reader.retry_available(25))
        self.assertTrue(reader.retry_available(26))
        reader.retries.append((worker["time"].monotonic(), 5))
        reader.math = Mock(return_value=("???", 0))
        self.assertFalse(reader.formula(Image.new("L", (120, 35)), "unknown", True))
        self.assertEqual(reader.math.call_count, 2)

    def test_formatting_variants(self):
        parse = worker["expression"]
        self.assertEqual(parse(r"\widehat { a } = 1 7 { , } 6 2 ."), "â=17,62.")
        self.assertEqual(parse(r"\frac{m \: + \: n}{m-n}"), "⟦m+n∕m−n⟧")
        self.assertEqual(parse(r"\Delta(z) \mathop { = } a ~ + ~ b"), "Δ(z)=a+b")
        self.assertEqual(parse(r"\begin{array} { r } { \big |x\big | { = } 2 } \end{array}"), "|x|=2")
        self.assertFalse(parse(r"\begin{array}{r}{a\\b}\end{array}"))
        self.assertFalse(parse(r"\begin{array}{r}{a&b}\end{array}"))
        self.assertFalse(parse(r"\textstyle\input{foo}"))

    def test_maximum_quality_uses_page_deadline(self):
        reader = worker["Reader"]()
        reader.window, reader.extra_limit = 120, 52.5
        reader.retries.append((90, 60))
        self.assertTrue(reader.retry_available(91))
        self.assertGreaterEqual(reader.retry_remaining(91), 8)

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

    def test_nested_moduli_and_continuations(self):
        parse = worker["expression"]
        self.assertEqual(parse(r"|a+b|\geqslant||a|-|b||"), "|a+b|≥||a|−|b||")
        self.assertEqual(parse(r"\left|1-\left|\hat{x}\right|\right|"), "|1−|x̂||")
        self.assertEqual(parse(r"{\frac{|a|}{|b|}}"), "⟦|a|∕|b|⟧")
        for value in ("|x||", "|(|x)|", "x||y", "|x+|", "a=b+c=", "x+z+"):
            self.assertFalse(parse(value), value)
        self.assertEqual(parse(r"=|x+y|\leq", "= x+y < "), "=|x+y|≤")
        self.assertFalse(parse(r"=|x+y|\leq", "= x+y > "))

    def test_voting_rejects_ties_and_changed_numbers(self):
        vote = worker["consensus"]
        self.assertFalse(vote(["x=2", "x=3"] * 2, "x=2"))
        self.assertFalse(vote(["x=1.20"] * 4, "x=1.02"))
        self.assertFalse(vote([r"\frac{x+y}{x\cdot y}"] * 5, "x+y x-y"))
        self.assertFalse(vote(["x=4.0+2.0=6.0"] * 3, "x=4.5+2.0=6.0"))
        self.assertFalse(vote(["x=4.0+2.0=6.0"] * 3, "x=4.0+2.0=9.9"))
        self.assertFalse(vote(["x=4.0+2.0=6.0"] * 3, ""))
        self.assertFalse(vote(["a=1.01+0.01=1.12"] * 3, "a=1.01+0.01=1.12"))
        self.assertEqual(vote(["a=1.01+0.01=1.02"] * 2, "a=1,01+0,01=1,0 2"),
                         "a=1,01+0,01=1,02")
        product = r"a=x_1\cdot x_2=2.25\cdot0.50=1.125"
        hint = "a= t - 2 = 2,25 - 0,50 = 1.725"
        self.assertFalse(vote([product] * 2, hint))
        self.assertEqual(vote([product] * 3, hint), "a=x₁·x₂=2,25·0,50=1,125")
        pair = r"x=a\pm b,y=c\pm d"
        self.assertFalse(vote([pair] * 2, "x=a+b,y=c+d"))
        from PIL import ImageDraw
        sample = Image.new("L", (120, 45), 255)
        draw = ImageDraw.Draw(sample)
        for x in (20, 90):
            draw.line((x, 5, x, 34), fill=0, width=3)
            draw.line((x-15, 20, x+15, 20), fill=0, width=3)
        self.assertFalse(vote([pair] * 3, "x=a+b,y=c+d", sample))
        for x in (20, 90):
            draw.line((x-15, 34, x+15, 34), fill=0, width=3)
        self.assertEqual(vote([pair] * 3, "x=a+b,y=c+d", sample), "x=a±b,y=c±d")

    def test_retry_after_contradictory_predictions(self):
        reader = worker["Reader"]()
        reader.math = Mock(side_effect=[("x=3.12", 0), ("x=T", 0), ("", 0),
                                        ("x=3,12", 0), ("", 0), ("x=3.12", 0)])
        self.assertEqual(reader.formula(Image.linear_gradient("L").resize((140, 32)),
                                        "x=3,12", True), "x=3,12")
        self.assertLessEqual(reader.math.call_count, 6)

    def test_clean_shadow_and_keep_fraction(self):
        import numpy as np
        pixels = np.full((96, 500), 212, dtype=np.uint8)
        pixels[15:30, 210:230] = 45
        pixels[46:49, 40:460] = 15
        pixels[61:77, 220:244] = 45
        pixels[89:] = 150
        cleaned = np.asarray(worker["clean_crop"](Image.fromarray(pixels)))
        self.assertLess(len(cleaned), len(pixels))
        self.assertGreater(len(cleaned), 77)
        self.assertTrue(np.array_equal(cleaned, pixels[:len(cleaned)]))
        tilted = Image.fromarray(pixels[:82]).rotate(2, fillcolor=212, expand=True)
        corrected = np.asarray(worker["deskew"](tilted))
        self.assertGreater((corrected < 80).sum(axis=1).max(), 340)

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

    def test_second_model_on_disagreement(self):
        reader = worker["Reader"]()
        reader.math = Mock(side_effect=[("x=3", 0), ("x=5", 0)])
        reader.secondary = Mock(return_value="x=3")
        self.assertEqual(reader.formula(Image.new("L", (120, 35)), "x=3", True), "x=3")
        reader.secondary.assert_called_once()

    def test_secondary_cannot_override_arithmetic(self):
        reader = worker["Reader"]()
        reader.math = Mock(return_value=("?", 0))
        reader.secondary = Mock(return_value="1+2=5")
        self.assertFalse(reader.formula(Image.new("L", (120, 35)), "1+2=5", True))

    def test_secondary_failure_preserves_fallback(self):
        reader = worker["Reader"]()
        reader.math = Mock(side_effect=[("?", 0), ("?", 0)] + [("x=4", 0)] * 3)
        reader.secondary = Mock(side_effect=RuntimeError())
        self.assertEqual(reader.formula(Image.new("L", (120, 35)), "x=4", True), "x=4")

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
