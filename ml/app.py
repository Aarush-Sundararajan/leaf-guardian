"""
LEAF Guardian Site Analyzer: a local web app for testing the plant-health tools.

Four modes:
  Site / drone survey  find plants and ranked problem areas in a stitched site image
  Close-up             same analysis, tuned for a photo filled by one plant
  Orchard trees        per-tree dieback screening (e.g. Eutypa in apricot)
  Cover crop           growth stage and termination timing (one or several dated images)

Run from the repo root, then open http://127.0.0.1:7860 in a browser:
    .venv/Scripts/python ml/app.py
"""

import base64
import html
import io
import os
import sys
import threading
import time

import cv2
import numpy as np
from flask import Flask, abort, jsonify, request, send_file
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(__file__))
from analyze_areas import analyze   # noqa: E402
from analyze_orchard import ACTIONS, HEALTHY, LIMB, SEVERE, DIFFUSE, analyze_orchard   # noqa: E402
from cover_crop import analyze_cover_crop, photo_date   # noqa: E402
from health_model import load_model   # noqa: E402
from stitch_grid import scan_grid_folder, stitch_composite   # noqa: E402

RUN = os.environ.get('LEAF_RUN', 'health_v3')
MAX_UPLOAD_MB = 80
KINDS = ('site', 'closeup', 'orchard', 'covercrop')

# One-click examples: (id, title, subtitle, image file or row.col.jpg folder, mode)
SAMPLES = [
    ('real_overhead', 'Real overhead photos', 'Rose bed + walkway, 2x2 stitched', 'data/drone_imagery/grid_test', 'site'),
    ('site_A', 'Mock site A', 'Wilting block upper-left + one tile lower-right', 'ml/test_samples/sites/site_A_cluster.jpg', 'site'),
    ('site_B', 'Mock site B', 'All healthy (checks false alarms)', 'ml/test_samples/sites/site_B_all_healthy.jpg', 'site'),
    ('site_C', 'Mock site C', 'Diagonal band of stressed plants', 'ml/test_samples/sites/site_C_band.jpg', 'site'),
    ('healthy_photo', 'Healthy plant close-up', 'Single phone photo of one plant', 'data/drone_imagery/test/healthy_image.jpg', 'closeup'),
    ('mock_orchard', 'Mock orchard', '16 trees: limb dieback, stress, decline', 'ml/test_samples/orchard/mock_orchard.jpg', 'orchard'),
    ('larch', 'Tree crowns (real drone)', 'Larch forest with moth damage, Sweden', 'ml/test_samples/orchard/larch_drone_sample.jpg', 'orchard'),
    ('mustard', 'Mustard in flower', 'Brassica cover crop stage check', 'ml/test_samples/cover_crop/mustard_flowering.jpg', 'covercrop'),
]
TIER = {'Healthy': '--healthy', 'Monitor': '--monitor', 'Action Needed': '--action', 'Critical': '--critical'}
STATUS = {HEALTHY: '--healthy', DIFFUSE: '--action', LIMB: '--critical', SEVERE: '--severe'}

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024
print(f'Loading model {RUN} ...')
MODEL, META = load_model(os.path.join('ml', 'runs', RUN, 'best.pt'))
print(f"Model ready on {META['device']}")
GPU_LOCK = threading.Lock()
esc = html.escape


def load_sample(path):
    if os.path.isdir(path):
        tiles, r, c = scan_grid_folder(path)
        return stitch_composite(tiles, r, c)[0]
    return cv2.imread(path)


def read_upload(file_storage):
    """Decode an uploaded image, honoring phone EXIF rotation. Returns (bgr, photo date or None)."""
    raw = Image.open(io.BytesIO(file_storage.read()))
    date = photo_date(file_storage.filename, raw)
    img = ImageOps.exif_transpose(raw).convert('RGB')
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR), date


def to_b64(bgr, quality=88):
    ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()


def pill(text, var):
    return f'<span class="pill" style="--c:var({var})">{esc(text)}</span>'


def stat(label, value, color=None, sub='', bar=None):
    return {'label': label, 'value': value, 'color': color, 'sub': sub, 'bar': bar}


# ---------------------------------------------------------------------------
# Result builders: turn each analysis into stats, image views, and panels
# ---------------------------------------------------------------------------

TIER_LEGEND = ''.join(f'<span style="--c:var({v})">{t}</span>' for t, v in TIER.items())


def build_area(r):
    s = r['summary']
    h = s['overall_health']
    hv = None if h is None else ('--healthy' if h >= .65 else '--monitor' if h >= .4 else '--action' if h >= .2 else '--critical')
    counts = ' '.join(f'<span style="color:var({TIER[t]})">●</span> {n} {t}' for t, n in s['tier_counts'].items() if n)
    areas = s['problem_areas']
    focus = ''.join(
        f'<div class="item"><div class="num" style="--c:var({TIER[a["tier"]]})">{a["rank"]}</div><div>'
        f'<h3>{esc(a["location"].capitalize())}{pill(a["tier"], TIER[a["tier"]])}</h3>'
        f'<p>Health {a["score"]:.2f} | {esc(a["size"])}</p></div></div>' for a in areas
    ) or '<div class="ok">No Action Needed or Critical areas found. Keep the regular monitoring schedule.</div>'
    plants = s['plants']
    table = ('<table><tr><th>#</th><th>Location</th><th>Health</th><th>Tier</th><th>Size</th></tr>' + ''.join(
        f'<tr><td>{p["id"]}</td><td>{esc(p["location"])}</td><td>{p["score"]:.2f}</td>'
        f'<td>{pill(p["tier"], TIER[p["tier"]])}</td><td>{esc(p["size"].split(",")[0])}</td></tr>' for p in plants[:25])
        + '</table>') if plants else '<p class="note">No vegetation detected.</p>'
    return {
        'stats': [stat('Overall plant health', 'n/a' if h is None else f'{h:.2f}', hv, bar=h),
                  stat('Plant cover', f"{s['plant_cover']:.0%}", '--brand', bar=s['plant_cover']),
                  stat('Plants / patches', str(len(plants)), sub=counts),
                  stat('Problem areas', str(len(areas)), '--critical' if areas else '--healthy')],
        'views': [{'label': 'Problem areas', 'src': to_b64(r['map_img']),
                   'legend': TIER_LEGEND + '<span style="--c:var(--none)">No plants (dimmed)</span>'},
                  {'label': 'Health heatmap', 'src': to_b64(r['heat_img']),
                   'legend': '<span style="--c:#c0392b">Unhealthy</span><span style="--c:#f1c40f">Uncertain</span>'
                             '<span style="--c:#2c3e9e">Healthy</span>'},
                  {'label': 'Original', 'src': to_b64(r['work']), 'legend': ''}],
        'panels': [{'title': 'Where to focus', 'html': focus}, {'title': 'Plants found', 'html': table}],
    }


def build_orchard(r):
    s = r['summary']
    trees = s['trees']
    c = s['counts']
    flagged = sorted([t for t in trees if t['status'] != HEALTHY], key=lambda t: -t['dieback_pct'])
    inspect = ''.join(
        f'<div class="item"><div class="num" style="--c:var({STATUS[t["status"]]})">{t["id"]}</div><div>'
        f'<h3>Tree #{t["id"]} | {esc(t["location"])}{pill(t["status"], STATUS[t["status"]])}</h3>'
        f'<p>{t["dieback_pct"]:.0f}% of crown dead or stressed'
        + (f', on the <b>{esc(t["damaged_side"])}</b> side' if t['damaged_side'] else '') + '</p>'
        f'<p>{esc(ACTIONS[t["status"]])}</p></div></div>' for t in flagged[:15]
    ) or '<div class="ok">No trees with dieback found in this image.</div>'
    table = ('<table><tr><th>Tree</th><th>Location</th><th>Dieback</th><th>One-sided</th><th>Status</th></tr>' + ''.join(
        f'<tr><td>{t["id"]}</td><td>{esc(t["location"])}</td><td>{t["dieback_pct"]:.0f}%</td>'
        f'<td>{t["one_sided"]:.0%}</td><td>{pill(t["status"], STATUS[t["status"]])}</td></tr>' for t in trees[:60])
        + '</table>') if trees else '<p class="note">No tree crowns found. Try setting the crown diameter.</p>'
    legend = ''.join(f'<span style="--c:var({v})">{k}</span>' for k, v in STATUS.items()) + \
        '<span style="--c:#e6282c">Red tint = dead / stressed foliage</span>'
    return {
        'stats': [stat('Trees found', str(len(trees)), sub=f"crown about {s['crown_diameter_px']} px"),
                  stat('Healthy', str(c[HEALTHY]), '--healthy'),
                  stat('Limb dieback (Eutypa-like)', str(c[LIMB]), '--critical' if c[LIMB] else None),
                  stat('Other stress / decline', str(c[DIFFUSE] + c[SEVERE]), '--action' if c[DIFFUSE] + c[SEVERE] else None)],
        'views': [{'label': 'Trees', 'src': to_b64(r['map_img']), 'legend': legend},
                  {'label': 'Original', 'src': to_b64(r['work']), 'legend': ''}],
        'panels': [{'title': 'Trees to inspect', 'html': inspect}, {'title': 'All trees', 'html': table}],
    }


def build_cover(r):
    s = r['summary']
    last = s['flights'][-1]
    urgent = 'Terminate' in r['decision'] or 'Schedule' in r['decision']
    rec = (f'<div class="decision {"urgent" if urgent else ""}">{esc(r["decision"])}</div>'
           + ''.join(f'<p>• {esc(n)}</p>' for n in r['notes']))
    table = ('<table><tr><th>Flight</th><th>Green cover</th><th>Greenness</th><th>Flowering</th><th>Straw</th><th>Stage</th></tr>'
             + ''.join(f'<tr><td>{esc(f["date"][:10] if f["date"] else f["name"][:14])}</td><td>{f["green_cover"]:.0%}</td>'
                       f'<td>{f["greenness"]:.2f}</td><td>{f["flowering"]:.1%}</td><td>{f["mature"]:.0%}</td>'
                       f'<td>{esc(f["stage"])}</td></tr>' for f in s['flights']) + '</table>')
    legend = ('<span style="--c:#2ea043">Green plants</span><span style="--c:#e63cc8">Flowers</span>'
              '<span style="--c:#e6aa3c">Straw / drying</span><span style="--c:var(--none)">Other (dimmed)</span>')
    views = ([{'label': 'Growth chart', 'src': to_b64(r['chart']), 'legend': ''}] if r['chart'] is not None else [])
    views += [{'label': (sr['date'].strftime('%b %d') if sr['date'] else sr['name'][:12]), 'src': to_b64(sr['overlay']),
               'legend': legend} for sr in reversed(r['series'])]
    return {
        'stats': [stat('Flights analyzed', str(len(s['flights']))),
                  stat('Latest stage', last['stage'], '--critical' if last['stage'] != 'Vegetative' else '--healthy'),
                  stat('Green cover', f"{last['green_cover']:.0%}", '--brand', bar=last['green_cover']),
                  stat('Flowering', f"{last['flowering']:.1%}", '--severe' if last['flowering'] >= .02 else None)],
        'views': views,
        'panels': [{'title': 'Termination recommendation', 'html': rec}, {'title': 'Flights', 'html': table}],
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get('/')
def index():
    return PAGE


@app.get('/samples')
def samples():
    return jsonify([{'id': i, 'title': t, 'subtitle': s, 'kind': k} for i, t, s, _, k in SAMPLES])


@app.get('/sample_thumb/<sid>')
def sample_thumb(sid):
    path = next((p for i, _, _, p, _ in SAMPLES if i == sid), None)
    if not path:
        abort(404)
    img = load_sample(path)
    h, w = img.shape[:2]
    s = 360 / max(h, w)
    ok, buf = cv2.imencode('.jpg', cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA))
    return send_file(io.BytesIO(buf.tobytes()), mimetype='image/jpeg', max_age=3600)


@app.post('/analyze')
def run_analyze():
    kind = request.form.get('kind') if request.form.get('kind') in KINDS else 'site'
    gsd = request.form.get('gsd', type=float) or None
    crown_m = request.form.get('crown_m', type=float) or None
    crop = request.form.get('crop') if request.form.get('crop') in ('cereal', 'brassica', 'mix') else 'mix'

    images = []   # (name, bgr, date)
    uploads = [f for f in request.files.getlist('image') if f.filename]
    if uploads:
        for f in uploads[:20 if kind == 'covercrop' else 1]:
            try:
                bgr, date = read_upload(f)
            except Exception:
                return jsonify(error=f'Could not read {f.filename} as an image (try JPG or PNG).'), 400
            images.append((os.path.splitext(os.path.basename(f.filename))[0] or 'upload', bgr, date))
    else:
        sid = request.form.get('sample')
        row = next((x for x in SAMPLES if x[0] == sid), None)
        if not row:
            return jsonify(error='Choose an image or a sample first.'), 400
        images, kind = [(sid, load_sample(row[3]), None)], row[4]   # samples know their mode
    if any(b is None or min(b.shape[:2]) < 64 for _, b, _ in images):
        return jsonify(error='Image is too small to analyze.'), 400

    small = [f'{n} ({b.shape[1]}x{b.shape[0]})' for n, b, _ in images if max(b.shape[:2]) < 1000]
    warning = (f'Low resolution: {", ".join(small)}. The model needs leaf-level detail, so results on small images '
               'are less reliable. Use the original photos if you can.') if small else None
    if crown_m and not gsd and kind == 'orchard':
        warning = ((warning + ' ') if warning else '') + 'Crown diameter needs the drone resolution (cm per pixel) too; it was estimated instead.'

    t = time.time()
    name, bgr, _ = images[0]
    with GPU_LOCK:
        if kind == 'orchard':
            r = analyze_orchard(bgr, MODEL, META, name, gsd, crown_m)
            out = build_orchard(r)
        elif kind == 'covercrop':
            r = analyze_cover_crop(images, crop, name if len(images) == 1 else 'cover_crop_plot')
            out = build_cover(r)
        else:
            r = analyze(bgr, MODEL, META, name, gsd, kind)
            out = build_area(r)
    return jsonify(mode=kind, report=r['report'], seconds=round(time.time() - t, 1), warning=warning,
                   site=name, **out)


@app.errorhandler(413)
def too_big(_):
    return jsonify(error=f'Upload is larger than {MAX_UPLOAD_MB} MB.'), 413


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LEAF Guardian Site Analyzer</title>
<style>
:root{
  --bg:#f5f7f4; --panel:#ffffff; --ink:#1b2a21; --muted:#5d6b62; --line:#dfe6e0;
  --brand:#2e7d4f; --brand-ink:#ffffff; --soft:#e9f3ec;
  --healthy:#2ea043; --monitor:#d4a017; --action:#e8780c; --critical:#d1342f; --severe:#8c1aa8; --none:#8a948e;
  --shadow:0 1px 2px rgba(20,40,30,.06),0 4px 16px rgba(20,40,30,.06);
}
@media (prefers-color-scheme: dark){
  :root{ --bg:#0f1512; --panel:#17201b; --ink:#e4ece6; --muted:#9aaba0; --line:#26332c;
         --brand:#4fb57a; --brand-ink:#0b130e; --soft:#1d2b23; --shadow:none; }
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,-apple-system,sans-serif}
header{background:linear-gradient(110deg,#0f2a1c,#1f5a39 60%,#2e7d4f);color:#fff;padding:22px 24px}
header .wrap{max-width:1240px;margin:0 auto;display:flex;align-items:center;gap:14px}
header .logo{width:40px;height:40px;border-radius:10px;background:rgba(255,255,255,.14);display:grid;place-items:center;font-size:15px;font-weight:700;letter-spacing:.5px}
header h1{margin:0;font-size:20px;font-weight:700;letter-spacing:.2px}
header p{margin:0;opacity:.8;font-size:13px}
main{max-width:1240px;margin:0 auto;padding:20px 16px 48px;display:grid;grid-template-columns:350px 1fr;gap:20px;align-items:start}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);padding:16px}
.card h2{margin:0 0 10px;font-size:14px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted)}
.seg{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.seg button{border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:10px;padding:8px 6px;font-family:inherit;font-weight:600;font-size:13px;cursor:pointer;line-height:1.25}
.seg button small{display:block;font-weight:400;font-size:11.5px;color:var(--muted)}
.seg button.on{border-color:var(--brand);background:var(--soft);box-shadow:inset 0 0 0 1px var(--brand)}
.drop{border:2px dashed var(--line);border-radius:12px;padding:20px 14px;text-align:center;cursor:pointer;transition:.15s;margin-top:12px}
.drop:hover,.drop.over{border-color:var(--brand);background:var(--soft)}
.drop b{display:block;font-size:15px;margin-bottom:2px}
.drop small{color:var(--muted)}
.thumbs{display:flex;gap:6px;flex-wrap:wrap;justify-content:center;margin-top:10px}
.thumbs img{height:70px;border-radius:6px}
label.field{display:block;margin:12px 0 4px;font-size:13px;color:var(--muted)}
input[type=number],select{width:100%;padding:9px 10px;border-radius:8px;border:1px solid var(--line);background:var(--panel);color:var(--ink);font:inherit}
.opt{display:none}.opt.show{display:block}
button.go{width:100%;margin-top:14px;padding:12px;border:0;border-radius:10px;background:var(--brand);color:var(--brand-ink);font-family:inherit;font-weight:600;font-size:15px;cursor:pointer}
button.go:disabled{opacity:.55;cursor:progress}
.hint{font-size:12px;color:var(--muted);margin:8px 0 0}
.samples{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:4px}
.sample{border:1px solid var(--line);border-radius:10px;overflow:hidden;cursor:pointer;background:var(--panel);text-align:left;padding:0;color:inherit;font:inherit}
.sample:hover{border-color:var(--brand)}
.sample img{width:100%;height:82px;object-fit:cover;display:block}
.sample div{padding:6px 8px;font-size:12px;line-height:1.3}
.sample div b{display:block;font-size:12.5px}
.sample div span{color:var(--muted)}
.tag{display:inline-block;font-size:10.5px;padding:0 6px;border-radius:999px;background:var(--soft);color:var(--brand);margin-top:3px;font-weight:600}
.empty{text-align:center;color:var(--muted);padding:70px 20px}
.empty .big{font-size:40px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px}
@media (max-width:700px){.stats{grid-template-columns:1fr 1fr}}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.stat .k{font-size:12px;color:var(--muted)}
.stat .v{font-size:22px;font-weight:700;line-height:1.25}
.bar{height:6px;border-radius:4px;background:var(--line);margin-top:6px;overflow:hidden}
.bar i{display:block;height:100%}
.tabs{display:flex;gap:6px;margin-bottom:10px;flex-wrap:wrap}
.tab{border:1px solid var(--line);background:var(--panel);color:var(--ink);padding:7px 12px;border-radius:999px;cursor:pointer;font:inherit;font-size:13px}
.tab.on{background:var(--brand);color:var(--brand-ink);border-color:var(--brand)}
.viewer img{width:100%;border-radius:10px;display:block}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin-top:8px}
.legend span::before{content:"";display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;vertical-align:-1px;background:var(--c)}
.grid2{display:grid;grid-template-columns:1.1fr .9fr;gap:16px;margin-top:16px}
@media (max-width:1100px){.grid2{grid-template-columns:1fr}}
.item{display:flex;gap:12px;padding:11px 0;border-bottom:1px solid var(--line)}
.item:last-child{border-bottom:0}
.num{flex:0 0 30px;height:30px;border-radius:50%;display:grid;place-items:center;font-weight:700;color:#fff;background:var(--c)}
.item h3{margin:0;font-size:14.5px}
.item p,.panel p{margin:3px 0 0;font-size:13px;color:var(--muted)}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11.5px;font-weight:600;color:#fff;background:var(--c);margin-left:6px;vertical-align:1px;white-space:nowrap}
td .pill{margin:0}
.ok{padding:14px;border-radius:10px;background:var(--soft);font-size:14px}
.decision{padding:12px 14px;border-radius:10px;background:var(--soft);font-weight:600;margin-bottom:6px}
.decision.urgent{background:#fdecea;color:#8c1d18}
table{width:100%;border-collapse:collapse;font-size:13px}
td,th{padding:6px 4px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--muted);font-weight:600}
pre{white-space:pre-wrap;font:12px/1.5 Consolas,ui-monospace,monospace;background:var(--soft);border-radius:10px;padding:12px;max-height:340px;overflow:auto;margin:0}
.row{display:flex;justify-content:space-between;align-items:center;gap:10px}
a.dl{font-size:13px;color:var(--brand);text-decoration:none;font-weight:600}
.err{background:#fde8e7;color:#8c1d18;border-radius:10px;padding:10px 12px;margin-top:12px;display:none}
.warn{background:#fff4d6;color:#6b4e00;border:1px solid #f0d58a;border-radius:10px;padding:10px 12px;margin-bottom:14px;font-size:13.5px}
.spin{display:inline-block;width:14px;height:14px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:s .8s linear infinite;vertical-align:-2px;margin-right:8px}
@keyframes s{to{transform:rotate(360deg)}}
.note{font-size:12px;color:var(--muted);margin-top:12px}
</style>
</head>
<body>
<header><div class="wrap">
  <div class="logo">LG</div>
  <div><h1>LEAF Guardian | Site Analyzer</h1>
  <p>Upload drone or phone photos to find plants that need care</p></div>
</div></header>

<main>
  <aside>
    <div class="card">
      <h2>1 | What are you checking?</h2>
      <div class="seg" id="kind">
        <button class="on" data-k="site">Site / drone survey<small>many plants</small></button>
        <button data-k="closeup">Close-up<small>one plant fills the photo</small></button>
        <button data-k="orchard">Orchard trees<small>per-tree dieback (Eutypa)</small></button>
        <button data-k="covercrop">Cover crop<small>when to terminate</small></button>
      </div>
      <p class="hint" id="hint"></p>

      <div class="drop" id="drop">
        <b id="dropTitle">Drop an image here</b><small id="dropSub">or click to choose (JPG / PNG)</small>
        <div class="thumbs" id="thumbs"></div>
      </div>
      <input type="file" id="file" accept="image/*" hidden>

      <div class="opt show" data-for="site closeup orchard">
        <label class="field" for="gsd">Drone resolution, cm per pixel (optional)</label>
        <input type="number" id="gsd" min="0.05" step="0.05" placeholder="e.g. 0.5">
      </div>
      <div class="opt" data-for="orchard">
        <label class="field" for="crown">Typical crown diameter, meters (optional, needs resolution)</label>
        <input type="number" id="crown" min="0.5" step="0.5" placeholder="e.g. 4 for apricot">
      </div>
      <div class="opt" data-for="covercrop">
        <label class="field" for="crop">Cover crop type</label>
        <select id="crop"><option value="mix">Mix (cereals + brassicas)</option><option value="cereal">Cereal grains</option>
          <option value="brassica">Brassicas</option></select>
      </div>
      <button class="go" id="go" disabled>Analyze</button>
      <div class="err" id="err"></div>
    </div>
    <div class="card" style="margin-top:16px">
      <h2>Or try a sample</h2>
      <div class="samples" id="samples"></div>
    </div>
  </aside>

  <section>
    <div class="card empty" id="empty">      <p><b>No analysis yet.</b><br>Choose what you're checking, then upload an image or pick a sample.</p></div>
    <div id="result" hidden>
      <div class="warn" id="warn" hidden></div>
      <div class="stats" id="stats"></div>
      <div class="card viewer">
        <div class="tabs" id="tabs"></div>
        <img id="view" alt="Analysis image">
        <div class="legend" id="legend"></div>
      </div>
      <div class="grid2" id="panels"></div>
      <div class="card" style="margin-top:16px">
        <div class="row"><h2 style="margin:0">Full report</h2><a class="dl" id="dl" download>Download .txt</a></div>
        <pre id="report" style="margin-top:10px"></pre>
        <p class="note">Visible-light model trained on crops plus California natives from iNaturalist. Treat results as a
        guide and confirm flagged plants on the ground. Orchard dieback flags are screening, not a diagnosis.</p>
      </div>
    </div>
  </section>
</main>

<script>
const $ = id => document.getElementById(id);
const HINTS = {
  site: 'Finds plants and outlines problem areas. Best with an overhead drone photo or stitched site image.',
  closeup: 'For a photo where one plant fills the frame (e.g. a phone photo).',
  orchard: 'Finds each tree crown and checks for dead or stressed limbs. One-sided damage is flagged as Eutypa-like limb dieback. Fly in summer or winter.',
  covercrop: 'Measures green cover, greenness, flowering and drying. Upload several photos of the same plot from different dates to track growth.'
};
let files = [], sample = null, views = [], kind = 'site';

function setKind(k){
  kind = k;
  document.querySelectorAll('#kind button').forEach(b => b.classList.toggle('on', b.dataset.k === k));
  document.querySelectorAll('.opt').forEach(o => o.classList.toggle('show', o.dataset.for.split(' ').includes(k)));
  $('hint').textContent = HINTS[k];
  $('file').multiple = k === 'covercrop';
  $('dropTitle').textContent = files.length ? files.map(f => f.name).join(', ') : (k === 'covercrop' ? 'Drop one or more images' : 'Drop an image here');
  $('dropSub').textContent = k === 'covercrop' ? 'same plot, different dates (dates read from the photos)' : 'or click to choose (JPG / PNG)';
}
document.querySelectorAll('#kind button').forEach(b => b.onclick = () => setKind(b.dataset.k));
setKind('site');

fetch('/samples').then(r => r.json()).then(list => {
  const NAMES = {site:'Site', closeup:'Close-up', orchard:'Orchard', covercrop:'Cover crop'};
  $('samples').innerHTML = list.map(s =>
    `<button class="sample" data-id="${s.id}" data-kind="${s.kind}"><img src="/sample_thumb/${s.id}" alt="" loading="lazy">
     <div><b>${s.title}</b><span>${s.subtitle}</span><br><span class="tag">${NAMES[s.kind]}</span></div></button>`).join('');
  document.querySelectorAll('.sample').forEach(b => b.onclick = () => {
    sample = b.dataset.id; files = []; $('thumbs').innerHTML = ''; setKind(b.dataset.kind); run();
  });
});

const drop = $('drop');
drop.onclick = () => $('file').click();
$('file').onchange = e => pick([...e.target.files]);
['dragover','dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave','drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => pick([...e.dataTransfer.files]));
function pick(list){
  list = list.filter(f => f.type.startsWith('image/') || /\.(jpe?g|png)$/i.test(f.name));
  if(!list.length) return;
  files = kind === 'covercrop' ? list.slice(0, 20) : list.slice(0, 1); sample = null;
  $('thumbs').innerHTML = files.map(f => `<img src="${URL.createObjectURL(f)}" alt="">`).join('');
  setKind(kind); $('go').disabled = false;
}
$('go').onclick = run;

async function run(){
  const go = $('go'); const fd = new FormData();
  if(files.length) files.forEach(f => fd.append('image', f)); else if(sample) fd.append('sample', sample); else return;
  fd.append('kind', kind); fd.append('crop', $('crop').value);
  if($('gsd').value) fd.append('gsd', $('gsd').value);
  if($('crown').value) fd.append('crown_m', $('crown').value);
  $('err').style.display = 'none';
  go.disabled = true; go.innerHTML = '<span class="spin"></span>Analyzing...';
  try{
    const r = await fetch('/analyze', {method:'POST', body:fd});
    const d = await r.json();
    if(!r.ok) throw new Error(d.error || 'Analysis failed');
    show(d);
  }catch(e){ $('err').textContent = e.message; $('err').style.display = 'block'; }
  finally{ go.disabled = !files.length; go.textContent = 'Analyze'; }
}

function show(d){
  $('empty').hidden = true; $('result').hidden = false;
  $('warn').hidden = !d.warning; $('warn').textContent = d.warning ? d.warning : '';
  $('stats').innerHTML = d.stats.map(s => `<div class="stat"><div class="k">${s.label}</div>
    <div class="v" style="${s.color ? `color:var(${s.color})` : ''}">${s.value}</div>
    ${s.bar != null ? `<div class="bar"><i style="width:${Math.max(0, Math.min(1, s.bar)) * 100}%;background:var(${s.color || '--brand'})"></i></div>` : ''}
    ${s.sub ? `<div class="k">${s.sub}</div>` : ''}</div>`).join('');
  views = d.views;
  $('tabs').innerHTML = views.map((v, i) => `<button class="tab" data-i="${i}">${v.label}</button>`).join('');
  document.querySelectorAll('.tab').forEach(t => t.onclick = () => setView(+t.dataset.i));
  setView(0);
  $('panels').innerHTML = d.panels.map(p => `<div class="card panel"><h2>${p.title}</h2>${p.html}</div>`).join('');
  $('report').textContent = d.report + `\n\n(analyzed in ${d.seconds}s)`;
  $('dl').href = URL.createObjectURL(new Blob([d.report], {type:'text/plain'}));
  $('dl').download = `leaf_guardian_${d.mode}_${d.site}.txt`;
  $('result').scrollIntoView({behavior:'smooth', block:'start'});
}
function setView(i){
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', +t.dataset.i === i));
  $('view').src = views[i].src; $('legend').innerHTML = views[i].legend;
}
</script>
</body>
</html>'''


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=7860, debug=False, threaded=True)
