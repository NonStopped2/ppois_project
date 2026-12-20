"""Run with the optional worker environment. Tests never download weights."""
import runpy
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

script = Path(__file__).resolve().parents[1] / "tools" / "ocr_worker.py"
worker = runpy.run_path(str(script))


class WorkerTests(unittest.TestCase):
    def test_isolated_superscript_needs_a_lower_variable_and_matching_readings(self):
        from PIL import ImageDraw
        sample = Image.new("L", (52, 48), 255)
        draw = ImageDraw.Draw(sample)
        draw.line((2,9,15,1,25,9), fill=0, width=3)
        draw.line((4,16,24,46), fill=0,width=5)
        draw.line((24,16,4,46), fill=0,width=5)
        draw.line((34,3,48,3,35,22,49,22),fill=0,width=3)
        check = worker["raised_digit"]
        with patch.dict(check.__globals__, {"local_token": Mock(side_effect=["2","2"])}):
            self.assertTrue(check(worker["np"].asarray(sample), "²"))
        with patch.dict(check.__globals__, {"local_token": Mock(side_effect=["2","3"])}):
            self.assertFalse(check(worker["np"].asarray(sample), "²"))
        draw.line((46,20,46,46), fill=0,width=3)
        with patch.dict(check.__globals__, {"local_token": Mock(return_value="2")}):
            self.assertFalse(check(worker["np"].asarray(sample), "²"))

    def test_anchored_literal_signs_require_ink_and_match_order(self):
        from PIL import ImageDraw
        sample = Image.new("L", (460, 84), 255)
        draw = ImageDraw.Draw(sample)
        for x in (25,174,320):
            draw.rectangle((x,20,x+3,55),fill=0)
            draw.rectangle((x-6,52,x+9,55),fill=0)
            draw.rectangle((x-6,20,x+2,23),fill=0)
            draw.rectangle((x+35,35,x+64,38),fill=0)
        check = worker["literal_signs"]
        self.assertFalse(check(sample, ["+","−","−"]))
        draw.rectangle((73,22,76,51),fill=0)
        self.assertTrue(check(sample, ["+","−","−"]))
        self.assertFalse(check(sample, ["−","+","−"]))
        draw.rectangle((378,18,381,55),fill=0)
        self.assertFalse(check(sample, ["+","−","−"]))

    def test_merged_quotient_needs_original_digits_and_independent_percent(self):
        reader = worker["Reader"]()
        sample = Image.new("L", (340, 70), 255)
        reader.window = 120
        read = reader.merged_quotient
        for equation, hint, expected in [
            ("1.5/6=0.25", "(25%).", True), ("1,5/6=0,25", "(25%)", True),
            ("1.5/6=0.26", "(26%)", False), ("1.5/6=0.25", "(2.5%)", False),
            ("1.5/0=0.25", "(25%)", False), ("1.5/6=0.25", "(25)", False),
        ]:
            with patch.dict(read.__globals__, {"local_token": Mock(return_value=equation)}):
                reader.pix_pass = Mock(return_value=equation)
                self.assertEqual(read(sample, hint), equation if expected else "")
        with patch.dict(read.__globals__, {"local_token": Mock(return_value="1.5/6=0.25")}):
            for bad in ("1.5/6=0.250", "1.5/6=0.26", "", "1.5/6"):
                reader.pix_pass = Mock(side_effect=["1.5/6=0.25", bad])
                self.assertFalse(read(sample, "(25%)"))

    def test_derivation_needs_all_dots_and_no_unpaired_minus(self):
        from PIL import ImageDraw
        sample = Image.new("L", (800, 140), 255)
        draw = ImageDraw.Draw(sample)
        for x in (102, 740):
            for y in (62, 72):
                draw.rectangle((x, y, x+32, y+3), fill=0)
        for x in (172, 476):
            draw.rectangle((x, 65, x+225, 69), fill=0)
        for x,y in [(60,65), (242,38), (241,94)]:
            draw.ellipse((x,y,x+6,y+6), fill=0)
        check = worker["validate"]
        candidate = "f(â·b̂)=⟦â·b̂∕|â·b̂|⟧≤⟦|â|+|b̂|∕|â|·|b̂|⟧="
        hint = "f(a b) < (3 - 4) ="
        self.assertFalse(check(candidate, hint, 2, sample, paired=True))
        draw.ellipse((532,94,538,100), fill=0)
        self.assertFalse(check(candidate, hint, 2, sample))
        self.assertEqual(check(candidate, hint, 2, sample, paired=True), candidate)
        draw.rectangle((286, 96, 316, 99), fill=0)
        self.assertFalse(check(candidate, hint, 2, sample, paired=True))

    def test_segmented_zero_conditions_require_crossed_bars(self):
        from PIL import ImageDraw
        sample = Image.new("L", (340, 70), 255)
        draw = ImageDraw.Draw(sample)
        for x in (12,202):
            draw.line((x,25,x+20,51), fill=0, width=4)
            for y in (26,38):
                draw.rectangle((x+44,y,x+79,y+3), fill=0)
            draw.ellipse((x+101,14,x+124,49), outline=0, width=4)
        draw.line((202,19,213,11,224,19),fill=0,width=3)
        draw.rectangle((158,24,177,47),fill=0)
        check = worker["verified_nonzero"]
        parts = ["p≠0","p̂≠0"]
        self.assertFalse(check(parts, "p 7 O и p- 0", sample))
        for x in (12,202):
            draw.line((x+47,56,x+76,11),fill=0,width=4)
        self.assertTrue(check(parts, "p 7 O и p- 0", sample))
        self.assertFalse(check(parts, "p 7 O и p- 2", sample))
        self.assertFalse(check(["p≠0","q̂≠0"], "p 7 O и p- 0", sample))
        draw.line((113,33,136,33),fill=0,width=4)
        self.assertFalse(check(parts, "p 7 O и p- 0", sample))

    def test_lowered_word_requires_independent_ink_and_precise_decimals(self):
        value = r"\sigma(\hat{t}_3)=\sigma+\sigma_{\mathrm{abc}}=0,5+|6,2-6,1|=0,6"
        hint = "s(t) = s + sab = 0,5 + |6,2-6,1| = 0,6"
        vote = worker["consensus"]
        sample = Image.new("L", (960, 60), 255)
        self.assertFalse(vote([value]*2, hint, sample, pix_count=2))
        with patch.dict(vote.__globals__, {"read_lowered_label": Mock(return_value="сум")}):
            self.assertEqual(vote([value]*2, hint, sample, pix_count=2),
                             "σ(t̂₃)=σ+σсум=0,5+|6,2−6,1|=0,6")
            self.assertFalse(vote([value, value.replace("_3", "_4")], hint, sample, pix_count=2))
            self.assertFalse(vote([value]*2, hint.replace("6,2", "6,3"), sample, pix_count=2))
            for bad in (value.replace("0,6", "0,7"), value.replace("abc", "a1"),
                        value.replace("abc", r"\input{a}"), value.replace("+|", "-|")):
                self.assertFalse(vote([bad]*2, hint, sample, pix_count=2))
            self.assertFalse(vote([value]*2, hint, sample))

    def test_compound_exponents_preserve_signs_and_parentheses(self):
        parse = worker["expression"]
        self.assertEqual(parse(r"q=7^{-4+2}"), "q=7⁻⁴⁺²")
        self.assertEqual(parse(r"z=8^{3-(-1)}"), "z=8³⁻⁽⁻¹⁾")
        self.assertFalse(parse(r"q=7^{-2+}"))
        self.assertFalse(parse(r"u=8^{2-(-1}"))
        self.assertFalse(parse(r"u=8^{2-\input{a}}"))

    def test_fraction_groups_and_ambiguous_connectors(self):
        parse = worker["expression"]
        self.assertEqual(parse(r"\frac{|b-{\hat{c}}|}{|d|}"), "⟦|b−ĉ|∕|d|⟧")
        self.assertEqual(parse(r"(\frac{\hat{m}}{\hat{n}})+q"), "(⟦m̂∕n̂⟧)+q")
        bad = r"b=\frac{u}{v}ab\delta=\frac{q}{r}"
        self.assertFalse(worker["consensus"]([bad, bad], ""))

    def test_continuation_needs_a_real_sign_and_matching_bodies(self):
        reader = worker["Reader"]()
        reader.pix_pass = Mock(return_value="z=|u-v|")
        blank = Image.new("L", (460, 92), 255)
        self.assertFalse(reader.continuation(blank, "", None))
        with patch.dict(reader.continuation.__globals__,
                        {"edge_inequality": lambda *a, **k: ("≥", 420)}):
            self.assertEqual(reader.continuation(blank, "", None), "z=|u−v|≥")
            self.assertFalse(reader.continuation(blank, "z=|u-v|<", None))
            reader.pix_pass.side_effect = ["q=|r+s|", "q=|r-s|"]
            self.assertFalse(reader.continuation(blank, "", None))

    def test_isolated_percent_quantities_need_both_visible_numbers(self):
        from PIL import ImageDraw
        sample = Image.new("L", (500, 94), 255)
        draw = ImageDraw.Draw(sample)
        for x in (248, 469):
            draw.line((x+22, 24, x, 57), fill=0, width=3)
            for dx in (15, 33, 50):
                draw.rectangle((x-dx, 27, x-dx+7, 57), fill=0)
        draw.rectangle((446, 53, 448, 59), fill=0)
        value = "β₄=⟦2∕5⟧·10⁻²⁺¹·100%₀≈4,0%₀"
        check = worker["checked_percentage"]
        with patch.dict(check.__globals__, {"local_token": Mock(side_effect=["100%", "4,0%"])}):
            self.assertEqual(check(value, "1008 ... 4.07", sample), value.replace("₀", ""))
        for bad in (["100%", "4,1%"], ["100%", "4,00%"], ["10%", "4,0%"], ["100%", "40%"]):
            with patch.dict(check.__globals__, {"local_token": Mock(side_effect=bad)}):
                self.assertFalse(check(value, "1008 ... 4.07", sample))
        with patch.dict(check.__globals__, {"local_token": Mock(return_value="100%")}):
            self.assertFalse(check(value, "100% ... 4.1%", sample))

    def test_percentage_checks_rounding_and_visual_slashes(self):
        from PIL import ImageDraw
        sample = Image.new("L", (400, 90), 255)
        draw = ImageDraw.Draw(sample)
        value = "β₄=⟦2∕5⟧·10⁻²⁺¹·100%₀≈4,0%₀"
        check = worker["checked_percentage"]
        hint = "100% ... 4.0%"
        self.assertFalse(check(value, hint, sample))
        for x in (194, 368):
            draw.line((x+22, 24, x, 57), fill=0, width=3)
        self.assertEqual(check(value, hint, sample), value.replace("₀", ""))
        self.assertFalse(check(value, "100% ... 4.1%", sample))
        self.assertFalse(check(value.replace("∕5","∕6"), hint, sample))
        self.assertFalse(check(value.replace("∕5","∕0"), hint, sample))

    def test_hat_is_still_a_fraction_argument(self):
        parse = worker["expression"]
        self.assertEqual(parse(r"\frac{\widehat{x}}{\hat{y}}"), "⟦x̂∕ŷ⟧")
        self.assertEqual(parse(r"{\hat{z}}=1"), "ẑ=1")
        self.assertFalse(parse(r"\frac{\hat{x}}{}"))
        self.assertFalse(parse(r"\frac{\hat{x}}{\input{foo}}"))

    def test_symbolic_offsets_and_hatted_indices(self):
        parse = worker["expression"]
        self.assertEqual(parse(r"\Delta_{\hat{x}}"), "Δₓ̂")
        self.assertEqual(parse(r"a_{-m}10^{-m}+a_{n-1}10^{n-1}"), "a₋ₘ10⁻ᵐ+aₙ₋₁10ⁿ⁻¹")
        self.assertEqual(parse(r"10^{i-n}"), "10ⁱ⁻ⁿ")
        for bad in (r"10^{i-}", r"10^{i-junk}", r"a_{-}", r"10^{--2}"):
            self.assertFalse(parse(bad))

    def test_pointer_requires_detached_location_and_open_centre(self):
        from PIL import ImageDraw
        sample = Image.new("L", (360, 85), 255)
        draw = ImageDraw.Draw(sample)
        draw.rectangle((30, 30, 64, 54), fill=0)
        draw.polygon([(316, 29), (316, 46), (320, 44), (323, 50),
                      (326, 50), (324, 43), (329, 43)], outline=0, width=2)
        clean = worker["without_pointer"](sample)
        self.assertEqual(clean.crop((310, 20, 350, 60)).getextrema(), (255, 255))
        self.assertEqual(sample.getpixel((316, 35)), 0)
        draw.rectangle((300, 30, 306, 45), fill=0)
        self.assertIs(worker["without_pointer"](sample), sample)
        draw.rectangle((316, 29, 329, 50), fill=0)
        self.assertIs(worker["without_pointer"](sample), sample)

    def test_paired_assignments_need_two_real_equalities_and_two_pm_signs(self):
        from PIL import ImageDraw
        sample = Image.new("L", (540, 60), 255)
        draw = ImageDraw.Draw(sample)
        value = r"p=\hat{p}\pm A(\hat{p}),q=\hat{q}\pm A(\hat{q})"
        vote = worker["consensus"]
        for x in (45, 296):
            for y in (22, 32):
                draw.rectangle((x, y, x+25, y+2), fill=0)
            draw.rectangle((x+87, 16, x+90, 43), fill=0)
            draw.rectangle((x+75, 28, x+102, 31), fill=0)
        hint = "p=p+A(p), q=q-=A(q)"
        self.assertFalse(vote([value]*3, hint, sample, pix_count=2))
        for x in (45, 296):
            draw.rectangle((x+75, 43, x+102, 46), fill=0)
        self.assertFalse(vote([value]*2, hint, sample, pix_count=2))
        self.assertEqual(vote([value]*3, hint, sample, pix_count=2), "p=p̂±A(p̂),q=q̂±A(q̂)")
        self.assertFalse(vote([value]*3, hint+"=0", sample, pix_count=2))
        draw.rectangle((196, 25, 222, 28), fill=0)
        self.assertFalse(vote([value]*3, hint, sample, pix_count=2))

    def test_delta_after_plus_minus_is_not_a_zero(self):
        from PIL import ImageDraw
        sample = Image.new("L", (180, 62), 255)
        draw = ImageDraw.Draw(sample)
        for x in (4, 25, 45, 154):
            draw.rectangle((x, 13, x+5, 48), fill=0)
        draw.rectangle((69, 13, 72, 48), fill=0)
        draw.rectangle((64, 45, 77, 48), fill=0)
        draw.rectangle((100, 14, 103, 44), fill=0)
        draw.rectangle((88, 27, 115, 30), fill=0)
        draw.rectangle((88, 44, 115, 47), fill=0)
        draw.ellipse((124, 9, 144, 48), outline=0, width=4)
        check = worker["verified_symbols"]
        self.assertFalse(check("u=(1±δ)", "(1-0)", sample, True))
        draw.rectangle((124, 9, 144, 48), fill=255)
        draw.ellipse((124, 28, 142, 48), outline=0, width=5)
        draw.line([(144, 11), (134, 11), (134, 19), (140, 32)], fill=0, width=5)
        self.assertTrue(check("u=(1±δ)", "(1-0)", sample, True))
        self.assertFalse(check("u=(1±δ)", "(1-0)", sample, False))
        self.assertFalse(check("u=(1±δ)", "(1-8)", sample, True))
        draw.rectangle((88, 44, 115, 47), fill=255)
        self.assertFalse(check("u=(1±δ)", "(1-0)", sample, True))

    def test_extra_equals_requires_both_engines_and_visible_plus_minus(self):
        from PIL import ImageDraw
        sample = Image.new("L", (240, 60), 255)
        draw = ImageDraw.Draw(sample)
        for y in [22, 32]:
            draw.rectangle((42, y, 67, y+2), fill=0)
        draw.rectangle((140, 16, 143, 43), fill=0)
        draw.rectangle((128, 28, 155, 31), fill=0)
        value = r"u=\hat{u}\pm\Delta"
        vote = worker["consensus"]
        self.assertFalse(vote([value]*3, "== A", sample, pix_count=2))
        draw.rectangle((128, 43, 155, 46), fill=0)
        self.assertFalse(vote([value]*2, "== A", sample, pix_count=2))
        self.assertEqual(vote([value]*3, "== A", sample, pix_count=2), "u=û±Δ")
        self.assertFalse(vote([value]*3, "2== A", sample, pix_count=2))

    def test_scientific_notation_preserves_precision(self):
        vote = worker["consensus"]
        value = r"\Delta(\hat{u}_2)=10^{-3}=0{\mathrm{,}}001."
        self.assertEqual(vote([value]*2, "A = 10- = 0,001."), "Δ(û₂)=10⁻³=0,001.")
        self.assertFalse(vote([value]*2, "A = 10- = 0,0010."))
        self.assertFalse(vote([value.replace("-3", "-2")]*2, "A = 10- = 0,001."))
        self.assertFalse(worker["expression"](r"10^{-3+}"))
        pair = r"u=4\mathrm{,}3\mathrm{;~}v=4\mathrm{,}5\mathrm{.}"
        self.assertEqual(vote([pair]*2, "u=4,3; v=4,5."), "u=4,3;v=4,5.")
        self.assertFalse(worker["expression"](r"x=1;abc"))

    def test_inequality_lower_stroke_is_required(self):
        from PIL import ImageDraw, ImageOps
        crop = Image.new("L", (230, 100), 255)
        draw = ImageDraw.Draw(crop)
        draw.line([(44, 24), (10, 40), (44, 56)], fill=0, width=4)
        draw.line([(62, 45), (222, 45)], fill=0, width=4)
        check = worker["edge_inequality"]
        formula = r"<\frac{x}{y}"
        vote = worker["consensus"]
        self.assertFalse(check(crop))
        self.assertEqual(vote([formula]*2, "<", crop), "<⟦x∕y⟧")
        draw.line([(10, 51), (44, 67)], fill=0, width=4)
        self.assertEqual(check(crop), "≤")
        self.assertEqual(check(ImageOps.mirror(crop), True), "≥")
        self.assertEqual(vote([formula]*2, "<", crop), "≤⟦x∕y⟧")
        self.assertFalse(vote([formula.replace("<", ">")]*2, ">", crop))
        self.assertFalse(check(crop.crop((0, 0, 230, 55))))

    def test_prose_repairs_preserve_numbers_and_context(self):
        repair = worker["prose_repair"]
        self.assertEqual(repair("Список (7, 2, 1.18).", "Список (7, 2, 1 и 8)."), "3 1 1 и 8).")
        self.assertEqual(repair("6, 1, Зи 9. Далее", "6, 1, 3 и 9. Далее"), "2 1 3 и")
        self.assertEqual(repair("видно, 3TO CLOBO здесь", "видно,это слово здесь"),
                         "1 2 это слово")
        for a,b in [("Вес 3.14 кг", "Вес 3 и 4 кг"), ("1, 2, 5.57 далее", "1, 2, 5 и 8 далее"),
                    ("вход USB LAN доступен", "вход юсб лан доступен"),
                    ("6, 1, Зи 9. Далее", "6, 1, 3 и 8. Далее")]:
            self.assertFalse(repair(a,b))

    def test_fast_mode_does_not_infer_quotients(self):
        reader = worker["Reader"]()
        reader.window = 60
        self.assertEqual(reader.merged_quotient(Image.new("L", (340,70)), "(25%)"), "")

    def test_list_repair_checks_context_and_digits(self):
        pair = worker["enumeration_pair"]
        src = "Числа (1, 7, 2, 6и3)."
        self.assertEqual(pair(src, "Числа (1, 7, 2, 6 и 3)."), "pair 4 6 3).")
        for changed in ("Числа (1, 9, 2, 6 и 3).", "Числа (1, 7, 2, 8 и 3).",
                        "Числа (1, 7, 2, 6 и 4).", "Числа (1, 7, 2, 6 + 3)."):
            self.assertFalse(pair(src, changed))
        self.assertFalse(pair("Вес 6.3", "Вес 6 и 3"))
        self.assertEqual(worker["propose"]("в этом 6лове ошибка", "в этом слове ошибка"), "2 слове")
        self.assertFalse(worker["propose"]("в этом 6лове ошибка", "в этом слове опечатка"))

    def test_extended_expressions_keep_closed_notation(self):
        parse = worker["expression"]
        self.assertEqual(parse(r"\Delta(\hat{x})\leq10^i/2"), "Δ(x̂)≤10ⁱ/2")
        self.assertEqual(parse(r"x_{-2}=5\%"), "x₋₂=5%")
        self.assertEqual(parse(r"x=1,2,\ldots"), "x=1,2,…")
        self.assertEqual(parse(r"x>0\text{или}y<0"), "x>0 или y<0")
        self.assertEqual(parse(r"x=1\text{при}y=2"), "x=1 при y=2")
        self.assertFalse(parse(r"x=1\text{unknown}y=2"))
        self.assertFalse(parse("x=1①y=2"))
        self.assertEqual(parse(r"\hat{x}=a_na_{n-1}\ldots a_0,a_{-1}a_{-2}\ldots"), "x̂=aₙaₙ₋₁…a₀,a₋₁a₋₂…")
        self.assertFalse(parse(r"a_{n-}=1"))

    def test_font_switches_and_ellipsis_remain_closed(self):
        parse = worker["expression"]
        self.assertEqual(parse(r"\mathrm { x } > 0"), "x>0")
        self.assertEqual(parse(r"\mathsf{a}^2+\mathsf{b}^2=\mathsf{c}^2"), "a²+b²=c²")
        self.assertEqual(parse(r"\Delta\mathrm{x}"), "Δx")
        self.assertEqual(parse(r"a_{n-1} \dots a_0"), "aₙ₋₁…a₀")
        for value in (r"\dotsx", r"\ldotsx", r"\mathrm{xy}", r"\mathrm{1}",
                      r"\mathsf{n p w}", r"\mathrm{\unknown{x}}", r"\input{a}"):
            self.assertFalse(parse(value), value)

    def test_incremental_decoder_resets_at_each_crop(self):
        import numpy as np
        model = worker["PixReader"].__new__(worker["PixReader"])
        model.encoder = Mock()
        model.encoder.run.return_value = [np.zeros((1, 3, 384), np.float32)]
        model.context = Mock()
        model.context.get_outputs.return_value = []
        model.context.run.return_value = []
        model.tokenizer = Mock()
        model.tokenizer.decode.return_value = "x"
        model.decoder = Mock()
        steps = []

        def step(_, feed):
            position = int(feed["position"][0, 0])
            steps.append((position, int(feed["input_ids"][0, 0]), feed["past_0"].shape[1]))
            scores = np.zeros((1, 1, 4))
            scores[0, 0, 3 if position == 2 else 2] = 1
            return [scores] + [np.zeros((8, 1, 32))] * 12

        model.decoder.run.side_effect = step
        for _ in range(2):
            self.assertEqual(model(Image.new("L", (60, 30)), float("inf")), "x")
        self.assertEqual(steps, [(2, 1, 0), (3, 3, 1)] * 2)
        self.assertEqual(model.context.run.call_count, 2)
        self.assertFalse(model(Image.new("L", (60, 30)), 0))
        self.assertEqual(model.context.run.call_count, 2)

    def test_quality_runs_pix_first_and_limits_complex_pass(self):
        reader = worker["Reader"]()
        reader.window = 120
        reader.math = Mock(side_effect=AssertionError("unexpected Rapid pass"))
        reader.pix_pass = Mock(return_value=r"\frac{x}{y}")
        self.assertEqual(reader.formula(Image.new("L", (200, 40)), "", True), "⟦x∕y⟧")
        self.assertEqual([c.args[1] for c in reader.pix_pass.call_args_list], [16, 16])

    def test_empty_context_deadline_does_not_affect_next_fragment(self):
        reader = worker["Reader"]()
        reader.window = 120
        reader.secondary = Mock(return_value="t=u")
        reader.math = Mock(side_effect=AssertionError("exhausted retry budget"))
        crop = Image.new("L", (200, 40))
        with patch.object(worker["time"], "monotonic", side_effect=[0, 20, 31, 32]):
            self.assertFalse(reader.formula(crop, "", True))
        self.assertEqual(reader.secondary.call_count, 1)
        self.assertEqual(reader.secondary.call_args.args[1], 30)
        self.assertEqual(reader.formula(crop, "", True), "t=u")

    def test_quality_ambiguous_decimal_needs_both_engines(self):
        reader = worker["Reader"]()
        reader.window = 120
        reader.secondary = Mock(return_value="t=2.53")
        reader.math = Mock(return_value=("t=2,53", 0))
        crop = Image.new("L", (140, 50))
        self.assertEqual(reader.formula(crop, "?", True), "t=2.53")
        self.assertFalse(reader.formula(crop, "t=2.58", True))
        reader.math.return_value = ("t=2,58", 0)
        self.assertFalse(reader.formula(crop, "?", True))

    def test_split_only_isolated_equals_with_fraction(self):
        from PIL import ImageDraw
        sample = Image.new("L", (700, 100), 255)
        draw = ImageDraw.Draw(sample)
        draw.rectangle((50, 50, 285, 53), fill=0)
        draw.rectangle((335, 45, 360, 47), fill=0)
        draw.rectangle((335, 52, 360, 54), fill=0)
        draw.rectangle((471, 42, 482, 60), fill=0)
        cuts = worker["separators"](sample)
        self.assertEqual(cuts, [(335, 361, "=")])
        reader = worker["Reader"]()
        reader.pix_pass = Mock(side_effect=[r"\frac{x}{y}"]*2 + ["z"]*2)
        self.assertEqual(reader.segmented(sample, "", cuts), "⟦x∕y⟧=z")
        reader.pix_pass = Mock(side_effect=[r"\frac{x}{y}"]*2 + ["z", "w"])
        self.assertFalse(reader.segmented(sample, "", cuts))
        draw.line((345, 39, 345, 61), fill=0, width=3)
        self.assertFalse(worker["separators"](sample))

    def test_cyrillic_join_requires_stems_and_two_conditions(self):
        from PIL import ImageDraw
        crop = Image.new("L", (300, 60), 255)
        draw = ImageDraw.Draw(crop)
        for x in (140, 156):
            draw.rectangle((x, 20, x+4, 40), fill=0)
        self.assertFalse(worker["separators"](crop))
        draw.line((142, 39, 158, 21), fill=0, width=4)
        cuts = worker["separators"](crop)
        self.assertEqual(cuts, [(140, 161, " и ")])
        reader = worker["Reader"]()
        reader.pix_pass = Mock(side_effect=[r"u\ne 0"]*2 + [r"\hat{u}\ne 0"]*2)
        self.assertEqual(reader.segmented(crop, "", cuts), "u≠0 и û≠0")
        reader.pix_pass = Mock(return_value="x+y")
        self.assertFalse(reader.segmented(crop, "", cuts))

    def test_product_requires_distinct_engines_and_exact_result(self):
        vote = worker["consensus"]
        value = r"b=2.50\cdot1.20=3.00"
        hint = "b=2,58 · 1,20 = 3,00"
        self.assertFalse(vote([value]*3, hint))
        self.assertFalse(vote([value]*2 + ["?"], hint, pix_count=2))
        self.assertEqual(vote([value]*3, hint, pix_count=2), "b=2,50·1,20=3,00")
        for bad in ["2,58 - 1,20 = 3,00", "b=2,58 · 1,25 = 3,00", "2,58 + 1,20 = 3,00",
                    "2,58 · 1,20 = 3,01", "2,58 · 1,20", "2,5 · 1,20 = 3,00"]:
            self.assertFalse(vote([value]*3, bad, pix_count=2))
        self.assertFalse(vote([r"2.5\cdot0.0=0.0"]*3, "2.6 · 0.0 = 0.0", pix_count=2))
        self.assertFalse(vote([r"2.5\cdot2.0=6.0"]*3, "3.5 · 2.0 = 6.0", pix_count=2))

    def test_comparison_needs_zero_ink_direction_and_independent_vote(self):
        from PIL import ImageDraw
        sample = Image.new("L", (114, 60), 255)
        draw = ImageDraw.Draw(sample)
        draw.rectangle((8, 12, 21, 43), fill=0)
        draw.line([(60, 10), (32, 30), (60, 50)], fill=0, width=4)
        draw.ellipse((75, 9, 97, 50), outline=0, width=4)

        def vote(value="u<0", hint="?", count=3):
            return worker["consensus"]([value]*count, hint, sample, pix_count=2)

        self.assertEqual(vote(), "u<0")
        self.assertFalse(vote(count=2))
        self.assertFalse(vote("u>0"))
        for hint in ("u<8", "u>?", "u=O", "u<-O"):
            self.assertFalse(vote(hint=hint))
        draw.rectangle((78, 13, 94, 47), fill=0)
        self.assertFalse(vote())

    def test_repeated_symbolic_terms_use_all_strokes_and_anchored_digits(self):
        from PIL import ImageDraw
        sample = Image.new("L", (360, 60), 255)
        draw = ImageDraw.Draw(sample)
        text = "(1+b)<(1-b)"
        for i, symbol in enumerate(text):
            x = 7 + i*31
            if symbol == "1":
                draw.line((x+8, 8, x+8, 50), fill=0, width=4)
                draw.line((x, 50, x+16, 50), fill=0, width=4)
            elif symbol in "+-":
                draw.line((x, 30, x+24, 30), fill=0, width=3)
                if symbol == "+":
                    draw.line((x+12, 17, x+12, 43), fill=0, width=3)
            elif symbol == "<":
                draw.line([(x+20, 17), (x, 30), (x+20, 43)], fill=0, width=3)
            else:
                draw.ellipse((x, 10, x+17, 47), outline=0, width=4)

        def vote(hint, crop=sample):
            return worker["consensus"]([text]*2, hint, crop, pix_count=2)

        self.assertEqual(vote("(1+8)<(1-6)"), "(1+b)<(1−b)")
        for hint in ("(2+8)<(1-6)", "(1-8)<(1-6)", "(1+8)>(1-6)", "(1+8)<(1-6.5)"):
            self.assertFalse(vote(hint))
        self.assertFalse(vote("(1+8)<(1-6)", sample.crop((10, 0, 360, 60))))
        draw.rectangle((346, 8, 351, 12), fill=0)
        self.assertFalse(vote("(1+8)<(1-6)"))

    def test_symbolic_noise_needs_anchored_integer_terms(self):
        vote = worker["consensus"]
        raw = r"|2+\hat{u}|\geq|2-\hat{u}|=|2-\hat{v}|"
        hint = "2+4(9)| > |2 — |a| = 2 69|."
        self.assertTrue(vote([raw]*3, hint, pix_count=2))
        self.assertFalse(vote([raw]*3, hint))
        for bad in ["3+4| > |2 — a| = 2 69|.", "2+4| > |2 — a| = 3 69|.",
                    "2+4| > |2 — a| = 2 + 69|.", "2+4| > |2 — a| = 2.69|."]:
            self.assertFalse(vote([raw]*3, bad, pix_count=2))

    def test_missing_hint_fraction_checks_trailing_ink(self):
        from PIL import ImageDraw
        vote = worker["consensus"]
        raw = r"\frac{|\hat{u}|}{1+\hat{u}}"
        readings = [raw, raw, raw + r"\cdot z"]
        crop = Image.new("L", (260, 100), 255)
        draw = ImageDraw.Draw(crop)
        draw.rectangle((20, 49, 239, 51), fill=0)
        self.assertTrue(vote(readings, "", crop, pix_count=2))
        self.assertFalse(vote(readings, "2+u", crop, pix_count=2))
        self.assertFalse(vote([raw]*2 + [raw+"+1"], "", crop, pix_count=2))
        draw.rectangle((244, 30, 250, 55), fill=0)
        self.assertFalse(vote(readings, "", crop, pix_count=2))

    def test_no_duplicate_inference_or_repeated_numeric_veto(self):
        reader = worker["Reader"]()
        reader.window = 120
        reader.secondary = False
        reader.math = Mock(return_value=("x=5", 0))
        crop = Image.new("L", (130, 45), 255)
        self.assertFalse(reader.formula(crop, "x=5", True))
        self.assertEqual(reader.math.call_count, 1)
        reader.secondary = Mock(return_value="t=3.40")
        reader.math = Mock(return_value=("t=3.40", 0))
        self.assertFalse(reader.formula(Image.linear_gradient("L"), "t=3.48", True))
        self.assertEqual(reader.math.call_count, 1)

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
        result = reader.formula(Image.linear_gradient("L").resize((110, 30)), "unreadable", discover=True)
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
        reader.window, reader.extra_limit = 60, 22.5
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
        self.assertEqual(reader.formula(Image.linear_gradient("L").resize((120, 35)), "x=4", True), "x=4")

    def test_pix_recovers_after_temporary_failure(self):
        reader = worker["Reader"]()
        reader.secondary = Mock(side_effect=RuntimeError())
        new_model = Mock(return_value="x=4")
        with patch("time.monotonic", return_value=100) as now, patch.object(Path, "is_dir", return_value=True), \
                patch.dict(reader.pix_pass.__globals__, PixReader=Mock(return_value=new_model)):
            self.assertEqual(reader.pix_pass(None, 1), "")
            now.return_value = 129
            self.assertEqual(reader.pix_pass(None, 1), "")
            new_model.assert_not_called()
            now.return_value = 130
            self.assertEqual(reader.pix_pass(None, 1), "x=4")

    def test_detector_bounds_and_empty_page(self):
        reader = worker["Reader"]()
        detector, model = Mock(), Mock()
        reader.detector = detector, model
        detector.letterbox.return_value = (None, None)
        model.run.return_value = [None]
        image = Image.new("RGB", (768, 384))
        detector.decode.return_value = []
        self.assertEqual(reader.detect(image), "OK")
        detector.decode.return_value = [{"bounds": [10, 20, 50, 30]}] * 30
        self.assertEqual(reader.detect(image), "OK" + " 10 20 50 30" * 24)

    def test_letter_between_list_items_requires_unchanged_digits_and_prose(self):
        propose = worker["propose"]
        source = "Выбор (7, 3, 8 w 4)."
        target = "Выбор (7, 3, 8 и 4)."
        self.assertEqual(propose(source, target), "4 и")
        self.assertFalse(propose(source, target.replace("8", "9")))
        self.assertFalse(propose("Числа 7 w 4", "Числа 7 и 4"))
        self.assertFalse(propose(source[6:], target[6:]))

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
