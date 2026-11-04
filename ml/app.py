"""
LEAF Guardian Site Analyzer: a local web app for testing the plant-health model.

Upload one image (a single drone photo or a stitched site composite) and the app runs the
area analysis from analyze_areas.py: health heatmap, individual plants, ranked problem
areas with locations and actions, and the full text report.

Run from the repo root, then open http://127.0.0.1:7860 in a browser:
    .venv/Scripts/python ml/app.py
"""

import base64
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
from health_model import load_model   # noqa: E402
from stitch_grid import scan_grid_folder, stitch_composite   # noqa: E402

RUN = os.environ.get('LEAF_RUN', 'health_v2')
MAX_UPLOAD_MB = 40

# One-click examples: (id, title, subtitle, image file or row.col.jpg folder, image kind)
SAMPLES = [
    ('real_overhead', 'Real overhead photos', 'Rose bed + walkway, 2×2 stitched', 'data/drone_imagery/grid_test', 'site'),
    ('site_A', 'Mock site A', 'Wilting block upper-left + one tile lower-right', 'ml/test_samples/sites/site_A_cluster.jpg', 'site'),
    ('site_B', 'Mock site B', 'All healthy (checks false alarms)', 'ml/test_samples/sites/site_B_all_healthy.jpg', 'site'),
    ('site_C', 'Mock site C', 'Diagonal band of stressed plants', 'ml/test_samples/sites/site_C_band.jpg', 'site'),
    ('healthy_photo', 'Healthy plant close-up', 'Single phone photo of one plant', 'data/drone_imagery/test/healthy_image.jpg', 'closeup'),
]

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024
print(f'Loading model {RUN} ...')
MODEL, META = load_model(os.path.join('ml', 'runs', RUN, 'best.pt'))
print(f"Model ready on {META['device']}")
GPU_LOCK = threading.Lock()


def load_sample(path):
    if os.path.isdir(path):
        tiles, r, c = scan_grid_folder(path)
        return stitch_composite(tiles, r, c)[0]
    return cv2.imread(path)


def read_upload(file_storage):
    """Decode an uploaded image, honoring phone EXIF rotation."""
    img = Image.open(io.BytesIO(file_storage.read()))
    img = ImageOps.exif_transpose(img).convert('RGB')
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def to_b64(bgr, quality=88):
    ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()


@app.get('/')
def index():
    return PAGE


@app.get('/samples')
def samples():
    return jsonify([{'id': i, 'title': t, 'subtitle': s} for i, t, s, _, _ in SAMPLES])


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
    gsd = request.form.get('gsd', type=float) or None
    kind = 'closeup' if request.form.get('kind') == 'closeup' else 'site'
    if 'image' in request.files and request.files['image'].filename:
        f = request.files['image']
        label = os.path.splitext(os.path.basename(f.filename))[0] or 'upload'
        try:
            bgr = read_upload(f)
        except Exception:
            return jsonify(error='Could not read that file as an image (try JPG or PNG).'), 400
    else:
        sid = request.form.get('sample')
        path = next((p for i, _, _, p, _ in SAMPLES if i == sid), None)
        if not path:
            return jsonify(error='Choose an image or a sample first.'), 400
        bgr, label = load_sample(path), sid
        kind = next(k for i, _, _, _, k in SAMPLES if i == sid)   # samples know their kind
    if bgr is None or min(bgr.shape[:2]) < 64:
        return jsonify(error='Image is too small to analyze.'), 400

    warning = None
    if max(bgr.shape[:2]) < 1000:
        warning = (f'Low resolution ({bgr.shape[1]}×{bgr.shape[0]} px). The model needs leaf-level detail, so '
                   'results on small images are less reliable. Use the original photo if you can.')
    t = time.time()
    with GPU_LOCK:
        r = analyze(bgr, MODEL, META, label, gsd, kind)
    return jsonify(
        summary=r['summary'], report=r['report'], seconds=round(time.time() - t, 1), warning=warning,
        images={'map': to_b64(r['map_img']), 'heat': to_b64(r['heat_img']), 'original': to_b64(r['work'])},
    )


@app.errorhandler(413)
def too_big(_):
    return jsonify(error=f'File is larger than {MAX_UPLOAD_MB} MB.'), 413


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
  --healthy:#2ea043; --monitor:#d4a017; --action:#e8780c; --critical:#d1342f; --none:#8a948e;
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
header .logo{width:40px;height:40px;border-radius:10px;background:rgba(255,255,255,.14);display:grid;place-items:center;font-size:22px}
header h1{margin:0;font-size:20px;font-weight:700;letter-spacing:.2px}
header p{margin:0;opacity:.8;font-size:13px}
main{max-width:1240px;margin:0 auto;padding:20px 16px 48px;display:grid;grid-template-columns:340px 1fr;gap:20px;align-items:start}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);padding:16px}
.card h2{margin:0 0 10px;font-size:14px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted)}
.drop{border:2px dashed var(--line);border-radius:12px;padding:22px 14px;text-align:center;cursor:pointer;transition:.15s}
.drop:hover,.drop.over{border-color:var(--brand);background:var(--soft)}
.drop b{display:block;font-size:15px;margin-bottom:2px}
.drop small{color:var(--muted)}
.drop img{max-width:100%;max-height:170px;border-radius:8px;margin:10px auto 0;display:none}
label.field{display:block;margin:14px 0 4px;font-size:13px;color:var(--muted)}
input[type=number]{width:100%;padding:9px 10px;border-radius:8px;border:1px solid var(--line);background:var(--panel);color:var(--ink);font:inherit}
button.go{width:100%;margin-top:14px;padding:12px;border:0;border-radius:10px;background:var(--brand);color:var(--brand-ink);font-family:inherit;font-weight:600;font-size:15px;cursor:pointer}
button.go:disabled{opacity:.55;cursor:progress}
.samples{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:4px}
.sample{border:1px solid var(--line);border-radius:10px;overflow:hidden;cursor:pointer;background:var(--panel);text-align:left;padding:0;color:inherit;font:inherit}
.sample:hover{border-color:var(--brand)}
.sample img{width:100%;height:82px;object-fit:cover;display:block}
.sample div{padding:6px 8px;font-size:12px;line-height:1.3}
.sample div b{display:block;font-size:12.5px}
.sample div span{color:var(--muted)}
.empty{text-align:center;color:var(--muted);padding:70px 20px}
.empty .big{font-size:40px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px}
@media (max-width:700px){.stats{grid-template-columns:1fr 1fr}}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.stat .k{font-size:12px;color:var(--muted)}
.stat .v{font-size:24px;font-weight:700}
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
.area{display:flex;gap:12px;padding:11px 0;border-bottom:1px solid var(--line)}
.area:last-child{border-bottom:0}
.num{flex:0 0 30px;height:30px;border-radius:50%;display:grid;place-items:center;font-weight:700;color:#fff;background:var(--c)}
.area h3{margin:0;font-size:14.5px}
.area p{margin:2px 0 0;font-size:13px;color:var(--muted)}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11.5px;font-weight:600;color:#fff;background:var(--c);margin-left:6px;vertical-align:1px}
.ok{padding:14px;border-radius:10px;background:var(--soft);font-size:14px}
table{width:100%;border-collapse:collapse;font-size:13px}
td,th{padding:6px 4px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--muted);font-weight:600}
pre{white-space:pre-wrap;font:12px/1.5 Consolas,ui-monospace,monospace;background:var(--soft);border-radius:10px;padding:12px;max-height:340px;overflow:auto;margin:0}
.row{display:flex;justify-content:space-between;align-items:center;gap:10px}
a.dl{font-size:13px;color:var(--brand);text-decoration:none;font-weight:600}
.err{background:#fde8e7;color:#8c1d18;border-radius:10px;padding:10px 12px;margin-top:12px;display:none}
.spin{display:inline-block;width:14px;height:14px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:s .8s linear infinite;vertical-align:-2px;margin-right:8px}
@keyframes s{to{transform:rotate(360deg)}}
.note{font-size:12px;color:var(--muted);margin-top:12px}
.warn{background:#fff4d6;color:#6b4e00;border:1px solid #f0d58a;border-radius:10px;padding:10px 12px;margin-bottom:14px;font-size:13.5px}
.seg{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.seg button{border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:10px;padding:8px 6px;font-family:inherit;font-weight:600;font-size:13px;cursor:pointer;line-height:1.25}
.seg button small{display:block;font-weight:400;font-size:11.5px;color:var(--muted)}
.seg button.on{border-color:var(--brand);background:var(--soft);box-shadow:inset 0 0 0 1px var(--brand)}
</style>
</head>
<body>
<header><div class="wrap">
  <div class="logo">🍃</div>
  <div><h1>LEAF Guardian · Site Analyzer</h1>
  <p>Upload a drone photo or stitched site image to find plants that need care</p></div>
</div></header>

<main>
  <aside>
    <div class="card">
      <h2>1 · Image</h2>
      <div class="drop" id="drop">
        <b>Drop an image here</b><small>or click to choose (JPG / PNG, up to 40 MB)</small>
        <img id="preview" alt="">
      </div>
      <input type="file" id="file" accept="image/*" hidden>
      <label class="field">What kind of image?</label>
      <div class="seg" id="kind">
        <button class="on" data-k="site">Site / drone survey<small>many plants</small></button>
        <button data-k="closeup">Close-up<small>one plant fills the photo</small></button>
      </div>
      <label class="field" for="gsd">Drone resolution, cm per pixel (optional, gives areas in m²)</label>
      <input type="number" id="gsd" min="0.05" step="0.05" placeholder="e.g. 0.5">
      <button class="go" id="go" disabled>Analyze</button>
      <div class="err" id="err"></div>
    </div>
    <div class="card" style="margin-top:16px">
      <h2>Or try a sample</h2>
      <div class="samples" id="samples"></div>
    </div>
  </aside>

  <section id="out">
    <div class="card empty" id="empty"><div class="big">🌱</div>
      <p><b>No analysis yet.</b><br>Upload an image or pick a sample on the left.</p></div>
    <div id="result" hidden>
      <div class="warn" id="warn" hidden></div>
      <div class="stats" id="stats"></div>
      <div class="card viewer">
        <div class="tabs" id="tabs">
          <button class="tab on" data-k="map">Problem areas</button>
          <button class="tab" data-k="heat">Health heatmap</button>
          <button class="tab" data-k="original">Original</button>
        </div>
        <img id="view" alt="Analysis image">
        <div class="legend" id="legend"></div>
      </div>
      <div class="grid2">
        <div class="card"><h2>Where to focus</h2><div id="areas"></div></div>
        <div class="card"><h2>Plants found</h2><div id="plants"></div></div>
      </div>
      <div class="card" style="margin-top:16px">
        <div class="row"><h2 style="margin:0">Full report</h2><a class="dl" id="dl" download>Download .txt</a></div>
        <pre id="report" style="margin-top:10px"></pre>
        <p class="note">Visible-light model trained on crops plus California natives from iNaturalist. Treat results as a guide and confirm flagged areas on the ground.</p>
      </div>
    </div>
  </section>
</main>

<script>
const TIER = {'Healthy':'var(--healthy)','Monitor':'var(--monitor)','Action Needed':'var(--action)','Critical':'var(--critical)'};
const $ = id => document.getElementById(id);
let file = null, sample = null, images = {}, kind = 'site';
document.querySelectorAll('#kind button').forEach(b => b.onclick = () => {
  kind = b.dataset.k; document.querySelectorAll('#kind button').forEach(x => x.classList.toggle('on', x === b));
});

fetch('/samples').then(r => r.json()).then(list => {
  $('samples').innerHTML = list.map(s =>
    `<button class="sample" data-id="${s.id}"><img src="/sample_thumb/${s.id}" alt="" loading="lazy">
     <div><b>${s.title}</b><span>${s.subtitle}</span></div></button>`).join('');
  document.querySelectorAll('.sample').forEach(b => b.onclick = () => { sample = b.dataset.id; file = null; run(); });
});

const drop = $('drop');
drop.onclick = () => $('file').click();
$('file').onchange = e => pick(e.target.files[0]);
['dragover','dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave','drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => pick(e.dataTransfer.files[0]));
function pick(f){
  if(!f) return;
  file = f; sample = null;
  const p = $('preview'); p.src = URL.createObjectURL(f); p.style.display = 'block';
  drop.querySelector('b').textContent = f.name;
  $('go').disabled = false;
}
$('go').onclick = run;

async function run(){
  const go = $('go'); const fd = new FormData();
  if(file) fd.append('image', file); else if(sample) fd.append('sample', sample); else return;
  if($('gsd').value) fd.append('gsd', $('gsd').value);
  fd.append('kind', kind);
  $('err').style.display = 'none';
  go.disabled = true; go.innerHTML = '<span class="spin"></span>Analyzing…';
  try{
    const r = await fetch('/analyze', {method:'POST', body:fd});
    const d = await r.json();
    if(!r.ok) throw new Error(d.error || 'Analysis failed');
    show(d);
  }catch(e){ $('err').textContent = e.message; $('err').style.display = 'block'; }
  finally{ go.disabled = !file; go.textContent = 'Analyze'; }
}

function pct(x){ return Math.round(x*100) + '%'; }
function show(d){
  const s = d.summary; images = d.images;
  $('empty').hidden = true; $('result').hidden = false;
  $('warn').hidden = !d.warning; $('warn').textContent = d.warning ? '⚠️ ' + d.warning : '';
  const h = s.overall_health, hc = h == null ? 'var(--none)' : h >= .65 ? TIER.Healthy : h >= .4 ? TIER.Monitor : h >= .2 ? TIER['Action Needed'] : TIER.Critical;
  const nPlants = s.plants.length, nAreas = s.problem_areas.length;
  $('stats').innerHTML = `
    <div class="stat"><div class="k">Overall plant health</div><div class="v" style="color:${hc}">${h == null ? '—' : h.toFixed(2)}</div>
      <div class="bar"><i style="width:${(h||0)*100}%;background:${hc}"></i></div></div>
    <div class="stat"><div class="k">Plant cover</div><div class="v">${pct(s.plant_cover)}</div>
      <div class="bar"><i style="width:${s.plant_cover*100}%;background:var(--brand)"></i></div></div>
    <div class="stat"><div class="k">Plants / patches</div><div class="v">${nPlants}</div>
      <div class="k">${Object.entries(s.tier_counts).filter(([,n])=>n).map(([t,n])=>`<span style="color:${TIER[t]}">●</span> ${n} ${t}`).join('&nbsp; ')}</div></div>
    <div class="stat"><div class="k">Problem areas</div><div class="v" style="color:${nAreas ? TIER.Critical : TIER.Healthy}">${nAreas}</div>
      <div class="k">analyzed in ${d.seconds}s</div></div>`;
  $('areas').innerHTML = nAreas ? s.problem_areas.map(a => `
    <div class="area"><div class="num" style="--c:${TIER[a.tier]}">${a.rank}</div>
      <div><h3>${a.location.replace(/^./, c => c.toUpperCase())}<span class="pill" style="--c:${TIER[a.tier]}">${a.tier}</span></h3>
      <p>Health ${a.score.toFixed(2)} · ${a.size}</p><p>${action(a.tier)}</p></div></div>`).join('')
    : '<div class="ok">✅ No Action Needed or Critical areas found. Keep the regular monitoring schedule.</div>';
  $('plants').innerHTML = nPlants ? `<table><tr><th>#</th><th>Location</th><th>Health</th><th>Tier</th><th>Size</th></tr>` +
    s.plants.slice(0, 25).map(p => `<tr><td>${p.id}</td><td>${p.location}</td><td>${p.score.toFixed(2)}</td>
      <td><span class="pill" style="--c:${TIER[p.tier]};margin:0">${p.tier}</span></td><td>${p.size.split(',')[0]}</td></tr>`).join('') +
    '</table>' + (nPlants > 25 ? `<p class="note">…and ${nPlants-25} more in the report.</p>` : '')
    : '<p class="note">No vegetation detected in this image.</p>';
  $('report').textContent = d.report;
  $('dl').href = URL.createObjectURL(new Blob([d.report], {type:'text/plain'}));
  $('dl').download = `leaf_guardian_report_${s.site}.txt`;
  setTab('map');
  $('result').scrollIntoView({behavior:'smooth', block:'start'});
}
function action(t){
  return {'Healthy':'No intervention required','Monitor':'Schedule visual inspection within 2 weeks',
    'Action Needed':'Prioritize irrigation and inspect for pests or disease within 1 week',
    'Critical':'Immediate intervention required: likely plant loss without action within 48 hours'}[t];
}
const LEG = {
  map: Object.entries(TIER).map(([t,c]) => `<span style="--c:${c}">${t}</span>`).join('') + '<span style="--c:var(--none)">No plants (dimmed)</span><span style="--c:#fff">Numbered outline = problem area</span>',
  heat: '<span style="--c:#c0392b">Unhealthy</span><span style="--c:#f1c40f">Uncertain</span><span style="--c:#2c3e9e">Healthy</span><span style="--c:var(--none)">No plants (dimmed)</span>',
  original: ''};
function setTab(k){
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.dataset.k === k));
  $('view').src = images[k]; $('legend').innerHTML = LEG[k];
}
document.querySelectorAll('.tab').forEach(t => t.onclick = () => setTab(t.dataset.k));
</script>
</body>
</html>'''


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=7860, debug=False, threaded=True)
