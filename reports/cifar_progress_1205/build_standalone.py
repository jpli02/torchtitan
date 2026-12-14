"""A single-file copy of the progress page for when the claude.ai artifact cannot be opened (user, 2026-12-06: "打不开网页"):
index.html with app.js inlined, the six CSV datasets inlined, a minimal stand-in for the Data type's `dash` API, and d3 7.9.0 from
cdnjs (the only network request). Open it directly in a browser.

  /home/jli199/boptim-agent/.venv/bin/python reports/cifar_progress_1205/build_standalone.py
Writes reports/cifar_progress_1205/cifar_progress_standalone.html
"""
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
data = {}
for p in sorted(glob.glob(os.path.join(HERE, "data", "*.csv"))):
    with open(p) as f:
        data[os.path.basename(p)[:-4]] = [{k: (v if v != "" else None) for k, v in r.items()} for r in csv.DictReader(f)]
page = open(os.path.join(HERE, "index.html")).read().replace('<meta name="dash-one-writer">\n', "")
app = open(os.path.join(HERE, "app.js")).read()
assert '<script src="app.js"></script>' in page
page = page.replace('<script src="app.js"></script>', "<script>\n" + app + "\n</script>")
TOKENS = """--color-fg:#1b1b1a; --color-fg-muted:#5f5e59; --color-bg:#fafaf8; --color-panel:#ffffff; --color-border-line:#e3e2dd;
  --color-ok:#1baf7a; --color-warn:#d9a21b; --color-bad:#d64545;
  --font-anthropic-sans: Inter, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', Arial, sans-serif;
  --font-anthropic-serif: Georgia, 'Songti SC', 'Noto Serif CJK SC', serif;
  --cds-font-size-caption:12px; --cds-font-size-body:15px; --cds-font-size-heading:20px; --cds-font-size-title:30px; --cds-font-weight-medium:600;
  --cds-gap-xs:4px; --cds-gap-sm:8px; --cds-gap-md:12px; --cds-gap-lg:20px; --cds-gap-xl:32px; --cds-pad-md:12px; --cds-pad-lg:16px; --cds-radius:8px;
  --cds-chart-muted:#a3a29c; --cds-chart-grid:#ecebe7; --cds-chart-axis:#c9c8c2; --cds-chart-reference:#8f8e88; --cds-text-secondary:#6b6a65;
  --cds-surface-popover:#ffffff; --cds-border:#dddcd6; --cds-shadow-popover:0 2px 8px rgba(0,0,0,.12);
  --c1:#257de0; --c2:#f47230; --c3:#00b894; --c4:#f2a600; --c5:#ee7fac; --c6:#008a17; --c7:#6a4ce2; --c8:#ec4647;"""
mock = """<script>
window.dash = (function () {
  const DATA = %s;
  const draws = {};
  return {
    colors: [1, 2, 3, 4, 5, 6, 7, 8].map(function (i) { return 'var(--c' + i + ')'; }),
    data: function (id) { return DATA[id] ? {status: 'ok', data: DATA[id]} : {status: 'missing', data: []}; },
    calc: function (id, spec) { DATA[id] = spec.fn.apply(null, spec.inputs.map(function (i) { return DATA[i] || []; })); },
    draw: function (name, fn) { draws[name] = fn; },
    onData: function (fn) { fn(); },
    run: function () {
      Object.keys(draws).forEach(function (name) {
        document.querySelectorAll('[data-draw="' + name + '"]').forEach(function (el) { draws[name](el); });
      });
    }
  };
})();
</script>""" % json.dumps(data, ensure_ascii=False)
html = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>CIFAR LLM-BO Progress</title>'
        '<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>'
        '<style>:root{' + TOKENS + '} body{margin:0;padding:24px 16px;background:var(--color-bg);font-family:var(--font-anthropic-sans);}</style>'
        + mock + '</head><body><div id="dash-root">' + page + '</div>'
        '<script>dash.run(); var t; window.addEventListener("resize", function () { clearTimeout(t); t = setTimeout(dash.run, 200); });</script>'
        '</body></html>')
out = os.path.join(HERE, "cifar_progress_standalone.html")
open(out, "w").write(html)
print(out, len(html), "bytes")
