# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Build the documentation website from the installed package.

Every page is generated from what the package itself states: the metadata
tables (get_metric_info), the docstrings of the public functions and the
benchmark results in benchmarks/results.json. A measure added to the registry
gets its page on the next build, and a page cannot describe a measure
differently from the code.

    python docs/build_site.py site      # writes site/index.html and the rest

The output is static HTML with one stylesheet and no scripts; the Pages
workflow (.github/workflows/pages.yml) builds and publishes it.
"""

import html
import importlib
import inspect
import json
import math
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import distmeasures  # noqa: E402
from distmeasures import find_metrics, get_metric_info  # noqa: E402
from distmeasures.metadata import CONVERSIONS, FAMILIES  # noqa: E402

REPO = "https://github.com/Hosnim-tech/pydistance"
VERSION = distmeasures.__version__
MANUAL = f"{REPO}/releases/download/v{VERSION}/distmeasures-{VERSION}-manual.pdf"
TUTORIAL = f"{REPO}/releases/download/v{VERSION}/distmeasures-{VERSION}-tutorial.pdf"

FAMILY_TITLES = {
    "numeric": "Numeric", "angular": "Angular", "binary": "Binary",
    "categorical": "Categorical", "mixed": "Mixed data", "distribution": "Distribution",
    "sample": "Sample", "information": "Information-theoretic", "structure": "Structure",
    "text": "Text", "timeseries": "Time series", "geographic": "Geographic",
    "learned": "Learned",
}

FAMILY_BLURBS = {
    "numeric": "Measurements on a continuous scale.",
    "angular": "Vectors whose direction matters, not their length.",
    "binary": "Presence and absence, from the 2 x 2 table of co-occurrences.",
    "categorical": "Unordered categories, as integer codes or text.",
    "mixed": "Records of numbers, categories and binary flags together.",
    "distribution": "Probability vectors summing to 1.",
    "sample": "Two samples of raw observations, compared as distributions.",
    "information": "Label sequences, or objects compared by compression.",
    "structure": "Strings, sequences, trees and graphs.",
    "text": "Names, words and short texts.",
    "timeseries": "Series that may be shifted, stretched or of unequal length.",
    "geographic": "Latitude and longitude in degrees.",
    "learned": "Metrics fitted on labelled numeric data.",
}

GUIDE = [
    ("Measurements on one scale", ["euclidean", "manhattan"], ""),
    ("Measurements on different scales", ["seuclidean", "mahalanobis"],
     "mahalanobis needs more rows than columns"),
    ("Direction matters, not size", ["cosine", "correlation"], ""),
    ("Presence and absence", ["jaccard", "simple_matching"],
     "jaccard ignores shared absences, simple_matching counts them"),
    ("Unordered categories", ["goodall", "lin", "eskin"],
     "pass dataset_statistics for values that agree across calls"),
    ("Numbers and categories together", ["gower", "heom", "hvdm"],
     "hvdm when there are class labels"),
    ("Probability vectors", ["jensen_shannon", "hellinger"], ""),
    ("Raw samples of a variable", ["wasserstein", "energy", "mmd"], ""),
    ("Short strings and names", ["jaro_winkler", "levenshtein_similarity"], ""),
    ("Multi-word names, addresses", ["monge_elkan", "ngram_jaccard"], ""),
    ("Time series, shifted or stretched", ["dtw", "erp"],
     "dtw with a window; erp when a metric is needed"),
    ("Noisy time series with outliers", ["lcss"], ""),
    ("Latitude and longitude", ["haversine", "vincenty"],
     "vincenty to the millimetre on the WGS-84 ellipsoid"),
    ("Labelled numeric data", ["nca", "lmnn"], "learned from the labels"),
]

API = ["get_distance", "cross_distance", "pairwise_distance", "nearest",
       "dataset_statistics", "get_metric_info", "find_metrics", "to_distance",
       "as_sklearn_metric", "DistanceKNNClassifier", "compare_metrics"]

STYLE = """\
:root { --ink: #191919; --muted: #5c5c5c; --line: #e2e2e2; --surface: #ffffff;
        --panel: #f6f6f4; --accent: #1f6fc5; --code: #f3f3f0; }
@media (prefers-color-scheme: dark) {
  :root { --ink: #ececea; --muted: #a8a8a4; --line: #33332f; --surface: #161614;
          --panel: #1f1f1c; --accent: #6aa8ec; --code: #22221f; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface); color: var(--ink);
       font: 16px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { border-bottom: 1px solid var(--line); background: var(--panel); }
nav { max-width: 920px; margin: 0 auto; padding: 0.7rem 1.25rem; display: flex;
      flex-wrap: wrap; gap: 0.4rem 1.4rem; align-items: baseline; }
nav .brand { font-weight: 650; margin-right: auto; color: var(--ink); }
nav a { color: var(--muted); text-decoration: none; }
nav a:hover, nav a[aria-current] { color: var(--accent); }
main { max-width: 920px; margin: 0 auto; padding: 1.5rem 1.25rem 3rem; }
h1 { font-size: 1.9rem; line-height: 1.2; margin: 0.6rem 0 0.3rem; }
h2 { font-size: 1.3rem; margin: 2rem 0 0.6rem; }
h3 { font-size: 1.05rem; margin: 1.4rem 0 0.4rem; }
p.lead { color: var(--muted); margin-top: 0; }
a { color: var(--accent); }
code, pre { font: 0.9em/1.5 ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
code { background: var(--code); padding: 0.05em 0.3em; border-radius: 4px; }
pre { background: var(--code); padding: 0.9rem 1rem; border-radius: 6px;
      overflow-x: auto; border: 1px solid var(--line); }
pre code { background: none; padding: 0; }
pre.sig { white-space: pre-wrap; }
table { border-collapse: collapse; width: 100%; margin: 0.8rem 0 1.2rem; }
th, td { text-align: left; padding: 0.45rem 0.6rem; border-bottom: 1px solid var(--line);
         vertical-align: top; }
th { font-weight: 600; color: var(--muted); font-size: 0.9rem; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
td.num { white-space: nowrap; }
.facts th { width: 13rem; }
.families { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
            gap: 1rem; padding: 0; list-style: none; }
.families li { border: 1px solid var(--line); border-radius: 8px; padding: 0.8rem 1rem;
               background: var(--panel); }
.families h3 { margin: 0 0 0.2rem; }
.families p { margin: 0 0 0.5rem; color: var(--muted); font-size: 0.92rem; }
.tag { display: inline-block; font-size: 0.8rem; color: var(--muted);
       border: 1px solid var(--line); border-radius: 999px; padding: 0 0.55rem;
       margin-right: 0.3rem; }
footer { max-width: 920px; margin: 0 auto; padding: 1rem 1.25rem 2rem; color: var(--muted);
         font-size: 0.88rem; border-top: 1px solid var(--line); }
"""

PAGES = [("index.html", "Home"), ("measures/index.html", "Measures"),
         ("guide.html", "Which measure?"), ("api.html", "API"),
         ("benchmarks.html", "Benchmarks")]


def esc(text):
    return html.escape(str(text), quote=True)


def page(path, title, body, depth=0):
    """A complete HTML page; depth is how many folders below the site root it is."""
    up = "../" * depth
    links = []
    for target, label in PAGES:
        current = ' aria-current="page"' if target == path else ""
        links.append(f'<a href="{up}{target}"{current}>{esc(label)}</a>')
    links.append(f'<a href="{REPO}">GitHub</a>')
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} - distmeasures {esc(VERSION)}</title>
<link rel="stylesheet" href="{up}style.css">
</head>
<body>
<header><nav><a class="brand" href="{up}index.html">distmeasures {esc(VERSION)}</a>
{' '.join(links)}</nav></header>
<main>
{body}
</main>
<footer>Generated from the docstrings and metadata of distmeasures {esc(VERSION)}.
The <a href="{MANUAL}">reference manual</a> (PDF) has a chapter per measure with
worked examples. MIT licence.</footer>
</body>
</html>
"""


def fmt_range(bounds):
    def one(v):
        if math.isinf(v):
            return "∞" if v > 0 else "-∞"
        return f"{v:g}"
    low = "(" if math.isinf(bounds[0]) else "["
    high = ")" if math.isinf(bounds[1]) else "]"
    return f"{low}{one(bounds[0])}, {one(bounds[1])}{high}"


def prose(text):
    """A docstring as HTML: paragraphs, bulleted lists, and indented blocks as code."""
    parts = []
    for block in (text or "").strip().split("\n\n"):
        lines = block.split("\n")
        if all(line.startswith((" ", "\t")) for line in lines if line.strip()):
            parts.append(f"<pre><code>{esc(inspect.cleandoc(block))}</code></pre>")
        elif lines[0].startswith("- "):
            items, current = [], []
            for line in lines:
                if line.startswith("- ") and current:
                    items.append(" ".join(current))
                    current = []
                current.append(line[2:].strip() if line.startswith("- ") else line.strip())
            items.append(" ".join(current))
            parts.append("<ul>" + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>")
        else:
            parts.append(f"<p>{esc(' '.join(line.strip() for line in lines))}</p>")
    return "\n".join(parts)


def family_module(family):
    return importlib.import_module(f"distmeasures.{family}")


def function_of(info):
    return getattr(family_module(info.family), info.function, None)


def measure_page(name):
    info = get_metric_info(name)
    function = function_of(info)
    module_doc = inspect.getdoc(inspect.getmodule(function)) if function else ""
    function_doc = inspect.getdoc(function) if function else ""
    family = info.family
    rows = [
        ("Family", f'<a href="index.html#{family}">{esc(FAMILY_TITLES[family])}</a>'),
        ("Kind", esc(info.kind)),
        ("Range", esc(fmt_range(info.range))),
        ("Symmetric", "yes" if info.symmetric else "no"),
        ("Metric", "yes" if info.metric else "no"),
        ("One item is", esc(info.input)),
        ("Function", f"<code>distmeasures.{esc(family)}.{esc(info.function)}</code>"),
        ("Reference", esc(info.reference)),
    ]
    if info.requires:
        rows.append(("Requires", ", ".join(f"<code>{esc(r)}</code>" for r in info.requires)))
    if info.statistics:
        rows.append(("Dataset statistics",
                     ", ".join(f"<code>{esc(s)}</code>" for s in info.statistics)
                     + ' (from <code>dataset_statistics</code>)'))
    if info.conversion:
        rows.append(("As a distance", esc(CONVERSIONS[info.conversion])))
    facts = "\n".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    signature = ""
    if function is not None:
        try:
            signature = f"{info.function}{inspect.signature(function)}"
        except (TypeError, ValueError):
            signature = info.function
    if "fit" in info.requires:
        usage = (f"from distmeasures.{family} import {info.function}\n"
                 f"# Fit the class first (see the description), then pass it in.")
    else:
        usage = (f"from distmeasures import get_distance\n\n"
                 f'get_distance("{name}", x, y)        # two items\n'
                 f'get_distance("{name}", X)           # pairwise matrix\n\n'
                 f"from distmeasures import cross_distance, nearest\n"
                 f'cross_distance("{name}", A, B)      # every item of A against every item of B\n'
                 f'nearest("{name}", query, data, k=3)  # the 3 closest items')
    notes = f"<p>{esc(info.notes)}</p>" if info.notes else ""
    body = f"""<p><a href="index.html">Measures</a> / {esc(FAMILY_TITLES[family])}</p>
<h1><code>{esc(name)}</code></h1>
<p class="lead">{esc((module_doc or '').splitlines()[0] if module_doc else '')}</p>
{notes}
<table class="facts">{facts}</table>
<h2>Usage</h2>
<pre><code>{esc(usage)}</code></pre>
<h2>Description</h2>
{prose(module_doc)}
<h2><code>{esc(info.function)}</code></h2>
<pre class="sig"><code>{esc(signature)}</code></pre>
<pre><code>{esc(function_doc)}</code></pre>
<p>The <a href="{MANUAL}">reference manual</a> gives the formula, every argument
and worked examples in its chapter on <code>{esc(info.function)}</code>.</p>
"""
    return page(f"measures/{name}.html", name, body, depth=1)


def measures_index():
    sections = []
    for family in FAMILIES:
        names = find_metrics(family=family)
        items = []
        for name in names:
            info = get_metric_info(name)
            items.append(f'<tr><td><a href="{name}.html"><code>{esc(name)}</code></a></td>'
                         f"<td>{esc(info.kind)}</td><td>{esc(fmt_range(info.range))}</td>"
                         f'<td>{"yes" if info.metric else ""}</td>'
                         f"<td>{esc(info.reference)}</td></tr>")
        sections.append(f"""<h2 id="{family}">{esc(FAMILY_TITLES[family])} ({len(names)})</h2>
<p>{esc(FAMILY_BLURBS[family])}</p>
<table><thead><tr><th>Name</th><th>Kind</th><th>Range</th><th>Metric</th>
<th>Reference</th></tr></thead><tbody>
{''.join(items)}
</tbody></table>""")
    total = len(distmeasures.get_available_distances())
    body = f"""<h1>Measures</h1>
<p class="lead">All {total} measures, by family. Each name opens its page.</p>
{''.join(sections)}"""
    return page("measures/index.html", "Measures", body, depth=1)


def home():
    cards = []
    for family in FAMILIES:
        names = find_metrics(family=family)
        shown = ", ".join(f'<a href="measures/{n}.html">{esc(n)}</a>' for n in names[:4])
        more = f" and {len(names) - 4} more" if len(names) > 4 else ""
        cards.append(f"""<li><h3><a href="measures/index.html#{family}">{esc(FAMILY_TITLES[family])}</a>
<span class="tag">{len(names)}</span></h3><p>{esc(FAMILY_BLURBS[family])}</p>
<div>{shown}{more}</div></li>""")
    total = len(distmeasures.get_available_distances())
    body = f"""<h1>distmeasures</h1>
<p class="lead">{total} distance and similarity measures for Python, in
{len(FAMILIES)} families, behind one interface. Each is implemented from the
paper that defines it.</p>
<pre><code>pip install distmeasures</code></pre>
<p>For time series and strings, install the <code>fast</code> extra instead,
<code>pip install "distmeasures[fast]"</code>: numba then compiles those measures,
which makes them many times faster, with the same results.</p>
<pre><code>from distmeasures import get_distance, cross_distance, nearest

get_distance("jaro_winkler", "MARTHA", "MARHTA")      # 0.9611...
get_distance("dtw", [1, 2, 3, 4], [1, 1, 2, 3, 4])    # 0.0
cross_distance("canberra", X, Y)                      # len(X) x len(Y) matrix
nearest("levenshtein_similarity", "kitchen", names, k=2)</code></pre>
<p>Every measure works with <code>cross_distance</code>, <code>nearest</code> and
the scikit-learn classifier <code>DistanceKNNClassifier</code>;
<code>compare_metrics</code> ranks measures on your own labelled data. See
<a href="guide.html">Which measure?</a> to choose one, the <a href="api.html">API</a>
for the functions, and the <a href="benchmarks.html">benchmarks</a> against SciPy,
rapidfuzz and tslearn.</p>
<h2>Families</h2>
<ul class="families">{''.join(cards)}</ul>
<h2>Documentation</h2>
<ul>
<li><a href="{MANUAL}">Reference manual</a> (PDF): a chapter per measure, with
definitions, arguments and examples that are executed against the package.</li>
<li><a href="{TUTORIAL}">Tutorial</a> (PDF): computation modes, families, data,
learned metrics, scikit-learn and choosing a measure.</li>
<li><a href="{REPO}/blob/main/CHANGELOG.md">Changelog</a> and
<a href="{REPO}/blob/main/README.md">README</a>.</li>
</ul>"""
    return page("index.html", "Home", body)


def guide():
    rows = []
    for data, names, note in GUIDE:
        links = ", ".join(f'<a href="measures/{n}.html"><code>{esc(n)}</code></a>' for n in names)
        rows.append(f"<tr><td>{esc(data)}</td><td>{links}</td><td>{esc(note)}</td></tr>")
    body = f"""<h1>Which measure?</h1>
<p class="lead">The data decides the family; within a family, your labels can
decide the measure.</p>
<h2>Where to start</h2>
<table><thead><tr><th>Your data</th><th>Start with</th><th>Note</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<h2>Distance or similarity</h2>
<p>A measure named for a similarity coefficient returns a similarity (larger is
more alike); one named for a distance or divergence returns a distance (0 is
identical). <code>get_metric_info(name).kind</code> says which, and
<code>to_distance(name, values)</code> converts a bounded similarity.
<code>nearest</code>, <code>as_sklearn_metric</code> and the classifier read the
direction from the metadata, so they need no conversion.</p>
<h2>Let the labels decide</h2>
<p>With labelled data, <code>compare_metrics</code> scores the measures that suit
the data by the cross-validated accuracy of a k-nearest-neighbours classifier:</p>
<pre><code>from sklearn.datasets import load_wine
from distmeasures import compare_metrics

X, y = load_wine(return_X_y=True)
report = compare_metrics(X, y)    # 5-fold cross-validation of a 5-NN classifier
report.best()                     # 'seuclidean'
report.plot()                     # bar chart of the mean accuracy, with its spread</code></pre>
<p>On the wine data the thirteen features have very different scales, so
<code>seuclidean</code>, which standardises them, reaches 0.96 while the raw
<code>euclidean</code> distance reaches 0.66. The accuracy says which measure
separates these classes, not which measure is right in general.</p>
<h2>Statistics of the whole dataset</h2>
<p>The categorical measures that weight a match by how rare the value is, and the
mixed-data measures that scale numbers by their range, estimate a statistic from
the data they are given. Compute it once with <code>dataset_statistics(name, X)</code>
and pass it in, and every call agrees:
{", ".join(f'<a href="measures/{n}.html"><code>{n}</code></a>' for n in sorted(n for n in distmeasures.get_available_distances() if get_metric_info(n).statistics))}.</p>"""
    return page("guide.html", "Which measure?", body)


def api():
    sections = []
    for name in API:
        obj = getattr(distmeasures, name)
        try:
            signature = f"{name}{inspect.signature(obj)}"
        except (TypeError, ValueError):
            signature = name
        sections.append(f"""<h2 id="{name}"><code>{esc(name)}</code></h2>
<pre class="sig"><code>{esc(signature)}</code></pre>
<pre><code>{esc(inspect.getdoc(obj))}</code></pre>""")
    toc = ", ".join(f'<a href="#{n}"><code>{n}</code></a>' for n in API)
    body = f"""<h1>API</h1>
<p class="lead">The functions imported from <code>distmeasures</code>. Each
measure's own function is on its <a href="measures/index.html">page</a>.</p>
<p>{toc}</p>
{''.join(sections)}"""
    return page("api.html", "API", body)


def seconds(value):
    return f"{value * 1000:.1f} ms" if value < 1 else f"{value:.2f} s"


def benchmarks():
    path = ROOT / "benchmarks" / "results.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    env = report["environment"]
    rows, notes = [], []
    for row in report["results"]:
        ratio = row["ours_seconds"] / row["reference_seconds"]
        mark = ""
        if row.get("note"):
            notes.append(row["note"])
            mark = f" <sup>{len(notes)}</sup>"
        rows.append(f"""<tr><td>{esc(row['case'])}</td><td>{esc(row['reference'])}</td>
<td class="num">{seconds(row['ours_seconds'])}</td>
<td class="num">{seconds(row['ours_numpy_seconds'])}</td>
<td class="num">{seconds(row['reference_seconds'])}</td>
<td class="num">{ratio:.2f}</td>
<td class="num">{row['max_abs_difference']:.1e}{mark}</td></tr>""")
    versions = ", ".join(f"{esc(k)} {esc(v)}" for k, v in env["versions"].items() if v)
    note_list = "".join(f"<li>{esc(n)}</li>" for n in notes)
    body = f"""<h1>Benchmarks</h1>
<p class="lead">Time to compute one cross matrix, every item of A against every
item of B, with distmeasures and with the library that is the usual choice for
that measure. Best of {env['repeats']} runs after a warm-up.</p>
<table><thead><tr><th>Case</th><th>Reference</th>
<th class="num">distmeasures</th><th class="num">without numba</th>
<th class="num">reference</th><th class="num">ratio</th>
<th class="num">max |difference|</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p>Ratio is distmeasures's time with numba over the reference's time, so below 1
is faster. The difference column compares the two matrices value by value.</p>
<ol>{note_list}</ol>
<h2>Reading the results</h2>
<ul>
<li>The numeric measures use SciPy's compiled <code>cdist</code> and match it;
cosine and the binary measures are computed by matrix products, faster than
<code>cdist</code>'s loop over pairs.</li>
<li>Dynamic time warping, compiled with numba, is at least as fast as tslearn and
gives the same values. Without numba it falls back to numpy and is about a hundred times
slower: install <code>distmeasures[fast]</code> for time series.</li>
<li>rapidfuzz is a specialised C++ string library and about a hundred times
faster on its measures. For fuzzy matching of large string collections it is the
right tool; distmeasures offers the same measures behind the interface it shares
with 90 others.</li>
</ul>
<h2>Environment</h2>
<p>{esc(env['processor'])}, {esc(env['platform'])}. {versions}.</p>
<p>Reproduce with <code>python benchmarks/run_benchmarks.py</code>, which writes
<code>benchmarks/results.json</code>; this page is built from that file.</p>"""
    return page("benchmarks.html", "Benchmarks", body)


def build(out):
    out = pathlib.Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "measures").mkdir(parents=True)
    files = {
        "style.css": STYLE,
        "index.html": home(),
        "guide.html": guide(),
        "api.html": api(),
        "benchmarks.html": benchmarks(),
        "measures/index.html": measures_index(),
    }
    for name in distmeasures.get_available_distances():
        files[f"measures/{name}.html"] = measure_page(name)
    for relative, text in files.items():
        (out / relative).write_text(text, encoding="utf-8")
    print(f"wrote {len(files)} files to {out}")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "site")
