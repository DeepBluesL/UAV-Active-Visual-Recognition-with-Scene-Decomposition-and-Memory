"""Build a self-contained offline comparison of the 16 native systems."""
import argparse
import json
from .common import PAPER, OUT, MODELS, require
from .tables import NAMES
from .verify import dataset

HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>UEVAVD · Explore the fixed paths</title>
<style>
*{box-sizing:border-box}
body{font:16px/1.45 system-ui,sans-serif;margin:0;color:#19384a;background:#eff4f5}
main{max-width:1110px;margin:0 auto;padding:32px 24px 48px}
header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:end;gap:12px}
small,.note{color:#476370;font-size:14px}
h1,h2{margin:5px 0 9px;font:700 32px/1.2 Georgia,serif}
h2{font-size:23px}
p{margin:9px 0 14px}
.eyebrow{letter-spacing:1.7px;font-size:12px;font-weight:750;color:#00695e}
section{background:white;border:1px solid #d2e1e3;border-radius:12px;margin-top:17px;padding:20px 24px}
select,button{font:inherit;cursor:pointer;color:inherit;border:1px solid #9db8c0;border-radius:6px;padding:8px}
select{background:white;margin:6px 0}
label{display:flex;flex-direction:column;font-size:14px;font-weight:650}
.scroller{overflow-x:auto}
table{font-size:15px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:9px 11px;text-align:right;white-space:nowrap;border-bottom:1px solid #dce6e9}
th{font-size:13px;color:#405e6e}
th:first-child,td:first-child{text-align:left}
td button{width:100%;padding:8px 17px;background:#e1f2ed;border:2px solid transparent;font-weight:650}
td button[aria-pressed=true]{background:#00695e;color:white}
button:hover{border-color:#3767a4}
:focus-visible{outline:3px solid #d1843d;outline-offset:2px}
.matrix td{padding:5px 6px}
.pair{display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap}
.bar{display:inline-block;vertical-align:middle;width:100px;margin-right:8px;background:#eaf0f3}
i{display:block;height:7px;background:#36699d}
.green i{background:#00786d}
.positive{color:#00665a;font-weight:650}
.negative{color:#a24421;font-weight:650}
#context{margin:10px 0 0}
@media(max-width:740px){main{padding:16px 10px}section{padding:14px}h1{font-size:27px}h2{font-size:20px}.bar{display:none}}
</style>
<main>
<header><div><div class="eyebrow">UEVAVD &nbsp; / &nbsp; PAIRED EVALUATION</div>
<h1>Where does accuracy change?</h1>
<small>Common upstream training · Active18 paths · 40 m budget · Seeds 42–44</small></div>
<label>Evaluation population<select id="pop"></select></label></header>
<section>
<h2>1. Choose a classifier and a verifier</h2>
<p>Cells show clean terminal accuracy (%) with two proposed labels and unit fusion. Select a cell to inspect its five-class readouts below.</p>
<div class="scroller"><table class="matrix" id="grid"></table></div>
<p class="note" id="context"></p>
</section>
<section>
<div class="pair"><h2>2. Keep the paths and use five labels</h2>
<strong id="pair" aria-live="polite"></strong></div>
<p>Both branches receive the same image intervention. Only the verifier head changes between the two score columns. Each combines verifier logits with upstream log probabilities.</p>
<div class="scroller"><table><thead><tr><th>Both inputs</th><th>Clean-fit head (%)</th><th>Mixed-detail head (%)</th><th>Change (pp)</th><th>Paired 95% interval</th></tr></thead>
<tbody id="rates"></tbody></table></div>
<p class="note">The mixed-detail head used 128, 32 and 8 pixels per side. Training excluded the 64 and 16 levels and both masks. Bar lengths run from 0 to 100%. A colored difference has a paired interval excluding zero.</p>
</section>
<p class="note">Exploratory comparisons on previously inspected scenes. Intervals resample background groups 10,000 times and condition on trained seeds. The DINOv2 upstream model fit poorly with the common learning rate. The report gives the matched follow-up. The paths are fixed across all cells.</p>
</main>
<script>
const data = __PAYLOAD__;
const $ = id => document.getElementById(id);
const names = data.names, options = data.samples;
let selected = [2, 1];
const number = v => v.toFixed(2);
const signed = v => (v > 0 ? '+' : '') + number(v);
function display() {
  const pop = $('pop').value;
  const tab = data.rows[pop], [i,j] = selected, entry = tab[i][j];
  $('grid').innerHTML = '<thead><tr><th>Upstream / Verifier</th>' +
    names.map(n => '<th scope="col">'+n+'</th>').join('') + '</tr></thead><tbody>' +
    tab.map((row,a) => '<tr><th scope="row">'+names[a]+'</th>' +
      row.map((z,b) => '<td><button type="button" data-pair="'+a+','+b+'" aria-label="'+
        names[a]+' upstream, '+names[b]+' verifier, '+number(z[0])+' percent" aria-pressed="'+
        (a===i && b===j)+'">'+number(z[0])+'</button></td>').join('') + '</tr>').join('') + '</tbody>';
  $('context').textContent = names[i]+' proposed the true class on '+number(entry[1])+
    '% of '+entry[2].toLocaleString('en-US')+' path records. This bounds any choice among visited top labels.';
  $('pair').textContent = names[i]+' → '+names[j];
  const bar = (x, cls) => '<td class="'+cls+'"><span class="bar"><i style="width:'+x+'%"></i></span>'+number(x)+'</td>';
  $('rates').innerHTML = entry[3].map(([a,b,d,l,h],k) => '<tr><th scope="row">'+data.levels[k]+'</th>'+
      bar(a,'')+bar(b,'green')+'<td class="'+(l>0?'positive':h<0?'negative':'')+'">'+signed(d)+'</td><td>['+
      signed(l)+', '+signed(h)+']</td></tr>').join('');
}
$('pop').innerHTML=Object.keys(options).map(k => '<option value="'+k+'">'+options[k]+'</option>').join('');
$('pop').addEventListener('change',display);
$('grid').addEventListener('click',e=>{
  const id = e.target.dataset.pair;
  if (id) {
    selected = id.split(',').map(Number);
    display();
    document.querySelector('button[aria-pressed=true]').focus({preventScroll:true});
  }
});
display();
</script>
</html>
"""


def build(folder):
    scores = dataset(folder, 'resolution')
    cross = dataset(folder, 'crossed')['common']
    samples = dict(hard_no_hatch='Hard excluding Hatchback', hard_all='Hard, all five classes',
                   simple_no_hatch='Simple excluding Hatchback', simple_all='Simple, all five classes')
    levels = dict(clean='Clean (128)', both_64='64 pixels', both_32='32 pixels', both_16='16 pixels',
                  both_8='8 pixels', both_center='Center mask', both_corners='Corner masks')

    def pair(t, v, pop):
        z = cross[t]['active18'][pop]
        entries = []
        for key in levels:
            item = scores[t][v][key][pop]
            x = item['accuracy']
            d = item['delta']['augmented_vs_original']
            require(abs(x['augmented'] - x['original'] - d['pct']) < 1.e-9, 'Explorer contrast mismatch')
            entries.append([x['original'], x['augmented'], d['pct'], *d['ci']])
        return [z[v]['clean']['unit'], z['path']['ceiling'], z['path']['n'], entries]

    payload = dict(names=[NAMES[k] for k in MODELS], samples=samples, levels=list(levels.values()),
                   rows={p: [[pair(t, v, p) for v in MODELS] for t in MODELS] for p in samples})
    return HTML.replace('__PAYLOAD__', json.dumps(payload, allow_nan=False, separators=(',', ':'))).encode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', action='store_true')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    folder = OUT if args.local else PAPER
    path = folder / 'explorer.html'
    content = build(folder)
    if args.write or args.local:
        path.write_bytes(content)
    else:
        require(path.read_bytes() == content, 'Explorer is stale')
    print('Checked 64 system panels and 448 matched contrasts')
