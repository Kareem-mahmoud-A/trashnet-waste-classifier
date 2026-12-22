"""Build the static demo page: a sprite of held-out test thumbnails + inline metadata.

Output: index.html (self-contained, no external requests).
Run: python build_demo.py --per-class 30
"""
import argparse, base64, io, json
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--per-class", type=int, default=30, help="thumbnails kept per true class")
ap.add_argument("--cols", type=int, default=10)
ap.add_argument("--thumb", type=int, default=96)
a = ap.parse_args()

d = np.load("test.npz")
pred = json.load(open("predictions.json"))
classes = pred["classes"]
items = pred["items"]

keep, per = [], {c: 0 for c in classes}
for it in items:
    if per[it["true"]] < a.per_class:
        per[it["true"]] += 1
        keep.append(it)
n = len(keep)
rows = (n + a.cols - 1) // a.cols

sprite = Image.new("RGB", (a.cols * a.thumb, rows * a.thumb), (255, 255, 255))
for k, it in enumerate(keep):
    im = Image.fromarray(d["x"][it["i"]]).resize((a.thumb, a.thumb), Image.BILINEAR)
    sprite.paste(im, ((k % a.cols) * a.thumb, (k // a.cols) * a.thumb))
buf = io.BytesIO()
sprite.save(buf, "JPEG", quality=62, optimize=True)
sprite_b64 = base64.b64encode(buf.getvalue()).decode()

meta = [dict(it, cell=k) for k, it in enumerate(keep)]
m = json.load(open("cnn_metrics.json"))
b = json.load(open("baseline_metrics.json"))

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;padding:32px 20px 60px;background:#fafaf8;color:#1a1a1a}
main{max-width:1080px;margin:0 auto}
h1{font-size:26px;margin:0 0 6px}
p.lead{margin:0 0 18px;color:#444;line-height:1.5;max-width:70ch}
.stats{display:flex;gap:26px;flex-wrap:wrap;margin:0 0 22px;padding:14px 0;border-top:1px solid #e3e3de;border-bottom:1px solid #e3e3de}
.stat b{display:block;font-size:20px}
.stat span{font-size:12px;color:#666}
.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:14px;font-size:13px}
select,button{font:inherit;font-size:13px;padding:6px 8px;border:1px solid #ccc;border-radius:6px;background:#fff}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px}
.card{background:#fff;border:1px solid #e6e6e1;border-radius:8px;overflow:hidden}
.meta{padding:7px 8px;font-size:11.5px;line-height:1.45}
.t{color:#333}
.p{font-weight:600}
.ok .p{color:#1a7f37}
.bad .p{color:#c2410c}
.cf{color:#777}
"""

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TrashNet: where the classifier is wrong</title>
<style>{CSS}
.thumb{{width:100%;aspect-ratio:1;background-repeat:no-repeat;background-size:{a.cols * 100}% {rows * 100}%}}
</style></head><body><main>
<h1>Where the recycling classifier is wrong</h1>
<p class="lead">These {n} photos are held out - none were seen in training. Each card shows the true class, what the CNN predicted, its confidence and the rest of its top 3. Tick "only mistakes" to see what it confuses.</p>
<div class="stats">
<div class="stat"><b>{m['accuracy'] * 100:.1f}%</b><span>test accuracy ({m['test_n']} photos)</span></div>
<div class="stat"><b>{m['macro_f1']:.3f}</b><span>macro-F1</span></div>
<div class="stat"><b>{m['top3_accuracy'] * 100:.1f}%</b><span>top-3 accuracy</span></div>
<div class="stat"><b>{b['accuracy'] * 100:.1f}% / {b['macro_f1']:.3f}</b><span>pixel baseline: acc / macro-F1</span></div>
</div>
<div class="controls">
<label>true class <select id="ft"><option value="all">all</option>{''.join(f'<option>{c}</option>' for c in classes)}</select></label>
<label>predicted <select id="fp"><option value="all">all</option>{''.join(f'<option>{c}</option>' for c in classes)}</select></label>
<label><input type="checkbox" id="only"> only mistakes</label>
<button id="shuffle">shuffle</button>
<span id="count"></span>
</div>
<div class="grid" id="grid"></div>
</main>
<script>
const META = {json.dumps(meta)}, CLASSES = {json.dumps(classes)};
const SPRITE = "data:image/jpeg;base64,{sprite_b64}";
const COLS = {a.cols}, ROWS = {rows};
const grid = document.getElementById('grid'), count = document.getElementById('count');
function render() {{
  const ft = document.getElementById('ft').value, fp = document.getElementById('fp').value,
        only = document.getElementById('only').checked;
  const rows = META.filter(m => (ft === 'all' || m.true === ft) && (fp === 'all' || m.pred === fp)
                                && (!only || m.true !== m.pred));
  count.textContent = rows.length + ' photos match, ' + rows.filter(m => m.true !== m.pred).length + ' of them wrong';
  grid.innerHTML = rows.map(m => {{
    const x = COLS > 1 ? (m.cell % COLS) / (COLS - 1) * 100 : 0;
    const y = ROWS > 1 ? Math.floor(m.cell / COLS) / (ROWS - 1) * 100 : 0;
    const cls = m.true === m.pred ? 'ok' : 'bad';
    return `<div class="card ${{cls}}"><div class="thumb" style="background-image:url(${{SPRITE}});background-position:${{x}}% ${{y}}%"></div>` +
      `<div class="meta"><span class="t">true <b>${{m.true}}</b></span><br><span class="p">predicted ${{m.pred}}</span>` +
      `<br><span class="cf">conf ${{(m.conf * 100).toFixed(1)}}% · top3 ${{m.top3.slice(1).join(', ')}}</span></div></div>`;
  }}).join('');
}}
for (const id of ['ft', 'fp', 'only']) document.getElementById(id).addEventListener('change', render);
document.getElementById('shuffle').addEventListener('click', () => {{ META.sort(() => Math.random() - 0.5); render(); }});
render();
</script></body></html>
"""
open("index.html", "w").write(html)
print("kept", n, "photos; sprite", len(buf.getvalue()), "bytes; html", len(html), "bytes")
