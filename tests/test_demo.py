# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for the demo system.

Every registered metric must have a demo that runs, and the menu must survive
whatever a user types at it. The parametrised sweeps are driven off the registry
rather than a hand-written list, so a newly registered metric without a working
demo fails here immediately.
"""

import io

import numpy as np
import pytest

# Imported by name rather than as a module: distmeasures exports the demo()
# function, which shadows the distmeasures.demo submodule attribute.
from distmeasures.demo import (
    SAMPLES,
    DemoError,
    available_demos,
    demo,
    run_demo,
    _formula_for,
    _format_result,
    _sample_data,
    _ASCII_NOTATION,
    _ConsoleSafe,
    _console_safe,
)
from distmeasures.registry import DISTANCE_REGISTRY

ALL_METRICS = sorted(DISTANCE_REGISTRY)


def _render(name):
    """Run a demo into a string."""
    buffer = io.StringIO()
    run_demo(name, out=buffer)
    return buffer.getvalue()


class TestEveryMetricHasAWorkingDemo:

    @pytest.mark.parametrize("name", ALL_METRICS)
    def test_demo_runs_without_raising(self, name):
        assert _render(name)

    @pytest.mark.parametrize("name", ALL_METRICS)
    def test_demo_names_the_metric_and_family(self, name):
        text = _render(name)
        family = DISTANCE_REGISTRY[name][0].split(".")[1]
        assert f"=== {name}  ({family}) ===" in text

    @pytest.mark.parametrize("name", ALL_METRICS)
    def test_demo_ends_with_an_interpretation(self, name):
        assert "->" in _render(name).splitlines()[-1]

    @pytest.mark.parametrize("name", ALL_METRICS)
    def test_demo_produces_at_least_one_result(self, name):
        """A demo whose every mode errored would still print a header, so
        require that something was actually computed."""
        body = [l for l in _render(name).splitlines()
                if l.startswith("  ") and "n/a -" not in l and "===" not in l]
        assert body, f"{name} produced no successful output"

    def test_sweep_covers_the_whole_registry(self):
        """Guard the guard: these sweeps must span every registered metric."""
        covered = {n for names in available_demos().values() for n in names}
        assert covered == set(DISTANCE_REGISTRY)


class TestDemoContent:

    def test_formula_is_shown_when_the_docstring_declares_one(self):
        assert "J(x, y) = |A ∩ B| / |A ∪ B|" in _render("jaccard")

    def test_every_metric_declares_a_formula(self):
        """All 91 state one, so a new metric added without one fails here."""
        missing = [n for n in ALL_METRICS if _formula_for(n) is None]
        assert not missing, f"metrics with no Formula: line: {missing}"

    def test_formulas_are_quoted_not_invented(self):
        """The demo may only show a formula the metric's own docstring states.

        This is what stops a plausible-looking formula being written at display
        time. Metrics defined by a recurrence state the recurrence; none of
        them get a closed form they do not satisfy.
        """
        import importlib
        import inspect
        for name in ALL_METRICS:
            formula = _formula_for(name)
            module_path, class_name = DISTANCE_REGISTRY[name]
            obj = getattr(importlib.import_module(module_path), class_name)
            doc = "\n".join(filter(None, [inspect.getdoc(obj),
                                          inspect.getdoc(getattr(obj, "compute", None))]))
            assert formula in doc, f"{name}: formula not found in its own docstring"

    @pytest.mark.parametrize("name", ALL_METRICS)
    def test_declared_formula_comes_from_the_docstring(self, name):
        """Whatever the demo prints as the formula must appear in the metric's
        own docstring, so the demo can never assert maths the library doesn't."""
        formula = _formula_for(name)
        if formula is None:
            return
        assert formula in _render(name)

    def test_unsupported_mode_explains_itself(self):
        """A refused mode is usually a real constraint; say which.

        This used to point at seuclidean, whose axis=1 row read "V length 5
        must match number of features 4". That was not a constraint of the
        metric: the demo passed one variance vector to every mode, and under
        axis=1 the columns are the points, so the length was simply wrong.
        The demo now computes V per axis and the mode works, so the example
        here is a metric that genuinely refuses - the columns of a
        row-normalised matrix do not sum to 1, so they are not distributions.
        """
        text = _render("kullback_leibler")
        assert "n/a -" in text
        assert "must sum to 1.0" in text

    def test_distribution_demo_rejects_column_axis(self):
        """Columns of a row-normalised matrix do not sum to 1, so axis=1 is
        correctly refused rather than silently computed."""
        assert "must sum to 1.0" in _render("kullback_leibler")

    def test_learned_demo_reports_the_axis_restriction(self):
        assert "tied to its training feature space" in _render("nca")

    def test_unknown_metric_raises(self):
        with pytest.raises(DemoError, match="Unknown metric"):
            run_demo("not_a_metric")


class TestSampleData:

    def test_distributions_are_normalised(self):
        """Rounding for display must not break the sum-to-1 invariant."""
        for sample in SAMPLES["distribution"]:
            np.testing.assert_allclose(np.sum(sample, axis=1), 1.0, rtol=0, atol=1e-12)

    def test_binary_samples_are_binary(self):
        for sample in SAMPLES["binary"]:
            assert set(np.unique(sample)).issubset({0, 1})

    def test_samples_are_deterministic(self):
        """Demo output is asserted on, so the data behind it must be fixed."""
        first = _sample_data()["numeric"][0]
        second = _sample_data()["numeric"][0]
        np.testing.assert_array_equal(first, second)

    def test_no_demo_warns_about_its_own_sample_data(self):
        """A warning from a demo means its sample does not suit the metric.

        The local metric's demo warned on every run: its regions were cut from
        structureless data, and one held a single sample of a class. The
        failure names every demo that warns, and what it said.
        """
        import warnings

        noisy = {}
        for name in ALL_METRICS:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                run_demo(name, out=io.StringIO())
            shown = {str(w.message) for w in caught
                     if issubclass(w.category, (UserWarning, RuntimeWarning))}
            if shown:
                noisy[name] = sorted(shown)
        assert not noisy, noisy


class TestFormatResult:

    def test_scalar(self):
        assert _format_result(0.5) == "0.500000"

    def test_vector_is_single_line(self):
        assert "\n" not in _format_result(np.array([1.0, 2.0]))

    def test_matrix_rows_are_indented_to_align(self):
        assert "\n" + " " * 19 in _format_result(np.eye(3))


class TestMenu:

    def _drive(self, answers):
        buffer = io.StringIO()
        replies = iter(answers)
        demo(out=buffer, input_fn=lambda _: next(replies))
        return buffer.getvalue()

    def test_menu_lists_every_metric(self):
        text = self._drive(["q"])
        for name in ALL_METRICS:
            assert name in text

    def test_choice_by_number(self):
        assert "=== angular_distance" in self._drive(["1", "q"])

    def test_choice_by_name(self):
        assert "=== jaccard" in self._drive(["jaccard", "q"])

    def test_choice_by_family_runs_that_family(self):
        text = self._drive(["distribution", "q"])
        assert text.count("(distribution)") == len(available_demos()["distribution"])

    def test_all_runs_every_demo(self):
        text = self._drive(["all", "q"])
        for name in ALL_METRICS:
            assert f"=== {name}" in text

    def test_unknown_choice_is_reported_not_fatal(self):
        text = self._drive(["banana", "q"])
        assert "no such metric or option" in text
        assert text.rstrip().endswith("bye.")

    def test_blank_input_redisplays_the_menu(self):
        assert self._drive(["", "q"]).count("distmeasures demos") == 2

    @pytest.mark.parametrize("word", ["q", "quit", "exit"])
    def test_quit_words(self, word):
        assert self._drive([word]).rstrip().endswith("bye.")

    def test_eof_exits_cleanly(self):
        """Ctrl-D at the prompt should not raise."""
        buffer = io.StringIO()

        def raise_eof(_):
            raise EOFError

        demo(out=buffer, input_fn=raise_eof)
        assert "bye." in buffer.getvalue()

    def test_keyboard_interrupt_exits_cleanly(self):
        buffer = io.StringIO()

        def raise_interrupt(_):
            raise KeyboardInterrupt

        demo(out=buffer, input_fn=raise_interrupt)
        assert "bye." in buffer.getvalue()

    def test_named_metric_bypasses_the_menu(self):
        buffer = io.StringIO()
        demo("jaccard", out=buffer)
        assert "distmeasures demos" not in buffer.getvalue()
        assert "=== jaccard" in buffer.getvalue()

    def test_python_dash_m_starts_without_a_warning(self, monkeypatch, capsys):
        """`python -m distmeasures.demo` runs the menu, and runs it once.

        The package imports the demo on startup. While the demo was a plain
        module it was therefore already in sys.modules when runpy came to run
        it as __main__, so every launch printed a RuntimeWarning and executed
        a second copy of the file. runpy.run_module is the code path the
        command line takes, entered with the package already imported, as it
        is by the time runpy looks.
        """
        import runpy
        import sys
        import warnings

        monkeypatch.setattr(sys, "stdin", io.StringIO("q\n"))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            runpy.run_module("distmeasures.demo", run_name="__main__")
        assert capsys.readouterr().out.rstrip().endswith("bye.")


def _narrow_stream(encoding):
    """A text stream that refuses anything outside ``encoding``, like a legacy console."""
    # newline="" disables translation on write. Left at the default, TextIOWrapper
    # rewrites every "\n" to os.linesep, so on Windows this stream returned
    # "\r\n" where io.StringIO returned "\n" and all 77 assertions below failed -
    # on the one platform these tests were added to protect.
    return io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors="strict", newline="")


def _rendered(stream):
    stream.flush()
    return stream.buffer.getvalue().decode(stream.encoding)


class TestFormulasSurviveANarrowConsole:
    """A Windows console in a legacy code page must not crash a demo.

    The formulas quote real notation from the docstrings - Σ, ∩, χ² - which
    cp1252 cannot encode, and Linux runners are UTF-8, so nothing else in CI
    would notice a UnicodeEncodeError on such a console. The sweep below
    renders every demo on a strict cp1252 stream and a strict ASCII one.
    """

    @pytest.mark.parametrize("name", ALL_METRICS)
    def test_every_demo_renders_on_cp1252(self, name):
        stream = _narrow_stream("cp1252")
        run_demo(name, out=stream)
        assert _rendered(stream).startswith(f"\n=== {name}")

    @pytest.mark.parametrize("name", ALL_METRICS)
    def test_every_demo_renders_on_pure_ascii(self, name):
        stream = _narrow_stream("ascii")
        run_demo(name, out=stream)
        text = _rendered(stream)
        assert text.isascii()
        assert f"-> " in text  # the reading line survived too

    def test_utf8_output_is_untouched(self):
        """Where the console can show the notation, nothing is rewritten."""
        for name in ("jaccard", "kullback_leibler", "cosine", "smirnov"):
            stream = _narrow_stream("utf-8")
            run_demo(name, out=stream)
            assert _rendered(stream) == _render(name)

    def test_notation_is_rewritten_not_dropped(self):
        """On a narrow console the formula still says what it says."""
        stream = _narrow_stream("ascii")
        run_demo("jaccard", out=stream)
        text = _rendered(stream)
        formula = _formula_for("jaccard")
        assert "\u2229" in formula          # the docstring uses ∩
        assert "|A n B| / |A u B|" in text  # rendered as ASCII set notation

    def test_only_unencodable_writes_are_rewritten(self):
        stream = _narrow_stream("ascii")
        safe = _ConsoleSafe(stream)
        safe.write("plain text stays\n")
        safe.write("\u2211 x\u00b2\n")
        assert _rendered(stream) == "plain text stays\nsum x^2\n"

    def test_unforeseen_glyphs_degrade_rather_than_raise(self):
        stream = _narrow_stream("ascii")
        _ConsoleSafe(stream).write("snowman \u2603\n")
        assert _rendered(stream) == "snowman ?\n"

    def test_streams_without_an_encoding_pass_through(self):
        buffer = io.StringIO()
        safe = _ConsoleSafe(buffer)
        safe.write("\u2211")
        assert buffer.getvalue() == "\u2211"

    def test_a_missing_console_is_a_silent_no_op(self):
        """pythonw.exe sets sys.stdout to None; print() is a no-op there, so is this."""
        safe = _ConsoleSafe(None)
        assert safe.write("∑ x\n") == len("∑ x\n")

    def test_wrapping_is_idempotent(self):
        safe = _console_safe(io.StringIO())
        assert _console_safe(safe) is safe

    def test_flush_and_attributes_reach_the_wrapped_stream(self):
        stream = _narrow_stream("cp1252")
        safe = _ConsoleSafe(stream)
        safe.write("x")
        safe.flush()                      # delegated, not swallowed
        assert stream.buffer.getvalue() == b"x"
        assert safe.encoding == "cp1252"  # unknown attributes pass through

    def test_stream_without_flush_is_tolerated(self):
        class Bare:
            encoding = None
            def __init__(self): self.chunks = []
            def write(self, text): self.chunks.append(text)
        bare = Bare()
        safe = _ConsoleSafe(bare)
        safe.write("ok"); safe.flush()
        assert bare.chunks == ["ok"]

    def test_every_notation_glyph_the_demos_emit_has_a_stand_in(self):
        emitted = set()
        for name in ALL_METRICS:
            emitted |= {c for c in _render(name) if ord(c) > 127}
        assert emitted, "the demos are expected to use real notation"
        assert emitted <= set(_ASCII_NOTATION), sorted(emitted - set(_ASCII_NOTATION))

    def test_menu_renders_on_cp1252(self):
        stream = _narrow_stream("cp1252")
        demo(out=stream, input_fn=lambda _: "q")
        assert "distmeasures demos" in _rendered(stream)
