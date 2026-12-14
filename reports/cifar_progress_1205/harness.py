"""Local test of the progress page: a stand-in for the Data type's `dash` API (data, calc, draw, colors, onData) fed with the same
CSV files, d3 7.9.0 from cdnjs, the page's index.html and app.js; screenshots with headless Chrome at desktop width and in a
375 px frame (phones), light theme. Script errors are printed into the page in red so the screenshots show them.

  /home/jli199/boptim-agent/.venv/bin/python reports/cifar_progress_1205/harness.py
"""
import csv
import glob
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
data = {}
for p in sorted(glob.glob(os.path.join(HERE, "data", "*.csv"))):
    with open(p) as f:
        data[os.path.basename(p)[:-4]] = [{k: (v if v != "" else None) for k, v in r.items()} for r in csv.DictReader(f)]
page = open(os.path.join(HERE, "index.html")).read().replace('<meta name="dash-one-writer">', "")
TOKENS = """--color-fg:#1b1b1a; --color-fg-muted:#5f5e59; --color-bg:#fafaf8; --color-panel:#ffffff; --color-border-line:#e3e2dd;
  --color-ok:#1baf7a; --color-warn:#d9a21b; --color-bad:#d64545;
  --font-anthropic-sans: Inter, 'Noto Sans CJK SC', Arial, sans-serif; --font-anthropic-serif: Georgia, 'Noto Serif CJK SC', serif;
  --cds-font-size-caption:12px; --cds-font-size-body:15px; --cds-font-size-heading:20px; --cds-font-size-title:30px; --cds-font-weight-medium:600;
  --cds-gap-xs:4px; --cds-gap-sm:8px; --cds-gap-md:12px; --cds-gap-lg:20px; --cds-gap-xl:32px; --cds-pad-md:12px; --cds-pad-lg:16px; --cds-radius:8px;
  --cds-chart-muted:#a3a29c; --cds-chart-grid:#ecebe7; --cds-chart-axis:#c9c8c2; --cds-chart-reference:#8f8e88; --cds-text-secondary:#6b6a65;
  --cds-surface-popover:#ffffff; --cds-border:#dddcd6; --cds-shadow-popover:0 2px 8px rgba(0,0,0,.12);
  --c1:#257de0; --c2:#f47230; --c3:#00b894; --c4:#f2a600; --c5:#ee7fac; --c6:#008a17; --c7:#6a4ce2; --c8:#ec4647;"""
mock = f"""<script>
window.addEventListener('error', function (e) {{ document.body.insertAdjacentHTML('beforeend', '<pre style="color:red">' + e.message + '</pre>'); }});
window.dash = (function () {{
  const DATA = {json.dumps(data, ensure_ascii=False)};
  const draws = {{}};
  return {{
    colors: [1, 2, 3, 4, 5, 6, 7, 8].map(function (i) {{ return 'var(--c' + i + ')'; }}),
    data: function (id) {{ return DATA[id] ? {{status: 'ok', data: DATA[id]}} : {{status: 'missing', data: []}}; }},
    calc: function (id, spec) {{
      try {{ DATA[id] = spec.fn.apply(null, spec.inputs.map(function (i) {{ return DATA[i] || []; }})); }}
      catch (e) {{ document.body.insertAdjacentHTML('beforeend', '<pre style="color:red">calc ' + id + ': ' + e + '</pre>'); }}
    }},
    draw: function (name, fn) {{ draws[name] = fn; }},
    onData: function (fn) {{ fn(); }},
    _run: function () {{
      Object.keys(draws).forEach(function (name) {{
        document.querySelectorAll('[data-draw="' + name + '"]').forEach(function (el) {{
          try {{ draws[name](el); }} catch (e) {{ document.body.insertAdjacentHTML('beforeend', '<pre style="color:red">draw ' + name + ': ' + e + '</pre>'); }}
        }});
      }});
    }}
  }};
}})();
</script>"""
html = (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f'<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>'
        f'<style>:root{{{TOKENS}}} body{{margin:0;padding:24px 16px;background:var(--color-bg);font-family:var(--font-anthropic-sans);}}</style>'
        f'{mock}</head><body><div id="dash-root">{page}</div>'
        f'<script>dash._run(); setTimeout(function () {{ dash._run(); }}, 1500);</script></body></html>')
main = os.path.join(HERE, "harness.html")
open(main, "w").write(html)
frame = os.path.join(HERE, "harness_phone.html")
open(frame, "w").write('<!doctype html><html><body style="margin:0"><iframe src="harness.html" '
                       'style="width:375px;height:9000px;border:0;display:block"></iframe></body></html>')


def shot(url, png, size):
    subprocess.run(["timeout", "90", "google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                    "--virtual-time-budget=8000", f"--window-size={size}", f"--screenshot={png}", url], capture_output=True)
    print(png, os.path.exists(png))


shot(f"file://{main}", os.path.join(HERE, "shot_wide.png"), "1150,5600")
shot(f"file://{frame}", os.path.join(HERE, "shot_phone.png"), "500,9000")
