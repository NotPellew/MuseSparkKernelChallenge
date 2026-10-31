"""Step 3 of the visuals: data/model.json -> index.html, timeline.html, kernels.html, lifecycle.html, README.md.

Self-contained HTML (inline CSS / JS / SVG, the model embedded as JSON; no CDN, works offline from file://).
No number is typed here: the pages render data/model.json, which model.py built from the measured files.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIS = HERE.parent
REPO = VIS.parents[2]
NOTE_PATH = "dev/research/d32_sliding_why_and_prepare_hardening_2026-10-31.md"

CSS = r"""
:root{color-scheme:light;--bg:#fcfcfb;--panel:#f3f2ef;--ink:#0b0b0b;--ink2:#52514e;--ink3:#7a7974;--rule:#dddbd5;--grid:#ecebe7;
--qkv:#2a78d6;--attention:#eb6834;--o:#1baf7a;--pooler:#eda100;--experts:#6250d6;--unpooler:#008300;--glue:#8a8984;
--idle:#e34948;--pdl:#2a78d6;--timed:#e34948;--ours:#2a78d6;--harness:#8a8984;--magenta:#e87ba4;}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--bg:#1a1a19;--panel:#242422;--ink:#f0efec;
--ink2:#c3c2b7;--ink3:#97968e;--rule:#3a3936;--grid:#2c2c2a;--qkv:#3987e5;--attention:#d95926;--o:#199e70;--pooler:#c98500;
--experts:#9085e9;--unpooler:#008300;--glue:#8f8e88;--idle:#e66767;--pdl:#3987e5;--timed:#e66767;--ours:#3987e5;--harness:#8f8e88;--magenta:#d55181;}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#1a1a19;--panel:#242422;--ink:#f0efec;--ink2:#c3c2b7;--ink3:#97968e;--rule:#3a3936;
--grid:#2c2c2a;--qkv:#3987e5;--attention:#d95926;--o:#199e70;--pooler:#c98500;--experts:#9085e9;--unpooler:#008300;--glue:#8f8e88;
--idle:#e66767;--pdl:#3987e5;--timed:#e66767;--ours:#3987e5;--harness:#8f8e88;--magenta:#d55181;}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;gap:18px;align-items:baseline;padding:12px 22px;border-bottom:1px solid var(--rule);position:sticky;top:0;background:var(--bg);z-index:5}
header b{font-size:15px}header a{color:var(--ink2);text-decoration:none}header a.on{color:var(--ink);font-weight:600;border-bottom:2px solid var(--ink)}
header .sp{flex:1}button.theme{background:none;border:1px solid var(--rule);color:var(--ink2);border-radius:6px;padding:2px 8px;cursor:pointer}
main{padding:16px 22px 60px;max-width:1500px}h1{font-size:20px;margin:6px 0 4px}h2{font-size:16px;margin:26px 0 6px}h3{font-size:14px;margin:16px 0 4px}
p,li{color:var(--ink2);max-width:1100px}.muted{color:var(--ink3)}code{font-size:12.5px;background:var(--panel);padding:1px 4px;border-radius:4px}
.ctl{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0}.ctl label{color:var(--ink2);font-size:13px}
.seg button,.ctl select{background:var(--panel);color:var(--ink);border:1px solid var(--rule);padding:4px 9px;cursor:pointer;font:inherit;font-size:13px}
.seg button{border-radius:0;margin-right:-1px}.seg button:first-child{border-radius:6px 0 0 6px}.seg button:last-child{border-radius:0 6px 6px 0}
.seg button.on{background:var(--ink);color:var(--bg)}.ctl select{border-radius:6px}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0}th,td{padding:4px 7px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
th{color:var(--ink2);font-weight:600;background:var(--bg);cursor:default}th.s{cursor:pointer}td.n{text-align:right;font-variant-numeric:tabular-nums}
tr.k{cursor:pointer}tr.k:hover td{background:var(--panel)}tr.det td{background:var(--panel)}
.tag{display:inline-block;font-size:10.5px;padding:0 5px;border-radius:8px;border:1px solid var(--rule);color:var(--ink2);margin-right:5px;white-space:nowrap}
.tag.trace{border-color:var(--qkv);color:var(--ink)}.tag.stamps{border-color:var(--o)}.tag.source{border-color:var(--experts)}
.tag.computed{border-color:var(--ink3)}.tag.judge,.tag.log{border-color:var(--unpooler)}.tag.inference{border-style:dashed;border-color:var(--attention)}
.tag.hypothesis,.tag.mechanism{border-style:dotted;border-color:var(--pooler)}.tag.notmeasured{border-color:var(--idle);border-style:dashed}
.sw{display:inline-block;width:11px;height:11px;border-radius:3px;vertical-align:-1px;margin-right:4px}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:12.5px;color:var(--ink2);margin:6px 0}
.cards{display:flex;flex-wrap:wrap;gap:12px}.card{background:var(--panel);border-radius:10px;padding:12px 14px;min-width:220px;flex:1}
.card .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.card .l{color:var(--ink2);font-size:12.5px}
.causes{display:grid;grid-template-columns:repeat(3,minmax(260px,1fr));gap:14px;padding:6px 2px}.causes h4{margin:2px 0 4px;font-size:12.5px}
.causes ul{margin:0;padding-left:16px}.causes li{margin:0 0 4px;font-size:12.5px;color:var(--ink)}
#tip{position:fixed;pointer-events:none;background:var(--bg);border:1px solid var(--rule);border-radius:8px;padding:8px 10px;font-size:12px;
max-width:440px;box-shadow:0 4px 16px rgba(0,0,0,.18);display:none;z-index:20}#tip b{font-size:12.5px}
svg text{fill:var(--ink);font:11px system-ui,sans-serif}svg .t2{fill:var(--ink2)}svg .t3{fill:var(--ink3)}
.scroll{overflow-x:auto;border:1px solid var(--rule);border-radius:8px;background:var(--bg)}
.boxlink{display:block;padding:14px;border:1px solid var(--rule);border-radius:10px;text-decoration:none;color:var(--ink);background:var(--panel)}
.boxlink:hover{border-color:var(--ink3)}.boxlink b{font-size:15px}.boxlink span{display:block;color:var(--ink2);margin-top:4px}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
"""

JS_COMMON = r"""
const M = JSON.parse(document.getElementById('model').textContent);
const FILES = ['stack10', 'v2bw4'];
const ROLES = ['qkv', 'attention', 'o', 'pooler+router', 'pooler', 'router', 'experts', 'unpooler', 'glue'];
const RVAR = {'qkv':'--qkv','attention':'--attention','o':'--o','pooler+router':'--pooler','pooler':'--pooler','router':'--pooler',
              'experts':'--experts','unpooler':'--unpooler','glue':'--glue'};
const cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const rc = r => `var(${RVAR[r] || '--glue'})`;
const f = (x, d=2) => (x === null || x === undefined || Number.isNaN(x)) ? '–' : Number(x).toFixed(d);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const TAGTXT = {trace:'from trace', stamps:'from stamps', source:'from source', computed:'computed', judge:'judge', log:'log',
                inference:'inference', hypothesis:'hypothesis', mechanism:'mechanism, not cause', notmeasured:'not measured'};
const tag = t => `<span class="tag ${t}">${TAGTXT[t] || t}</span>`;
function causeList(cs){ return '<ul>' + cs.map(c => `<li>${tag(c.tag)}${esc(c.text)}</li>`).join('') + '</ul>'; }
function causeGrid(k){
  return `<div class="causes"><div><h4>Wait before: ${f(k.wait_before)} µs <span class="muted">(${k.wait_before_kind})</span></h4>${causeList(k.causes.before)}</div>
  <div><h4>Wait after: ${k.wait_after === null ? 'end of replay' : f(k.wait_after) + ' µs idle'}</h4>${causeList(k.causes.after)}</div>
  <div><h4>Exec ${f(k.exA)} µs vs floor ${k.floor.nom ? f(k.floor.nom) + ' µs (' + k.floor.bind + ')' : 'no floor'}</h4>${causeList(k.causes.exec)}</div></div>`;
}
const tip = document.getElementById('tip');
function showTip(e, html){ tip.innerHTML = html; tip.style.display = 'block'; moveTip(e); }
function moveTip(e){ const w = tip.offsetWidth, h = tip.offsetHeight; let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14; if (y + h > innerHeight - 8) y = e.clientY - h - 14; tip.style.left = x + 'px'; tip.style.top = y + 'px'; }
function hideTip(){ tip.style.display = 'none'; }
function legendRoles(){ return '<div class="legend">' + ['qkv','attention','o','pooler+router','experts','unpooler','glue'].map(r =>
  `<span><span class="sw" style="background:${rc(r)}"></span>${r === 'pooler+router' ? 'pooler + router (router alone at d32: same colour, labelled)' : r}</span>`).join('') + '</div>'; }
document.querySelector('button.theme').onclick = () => { const r = document.documentElement;
  const dark = r.dataset.theme ? r.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  r.dataset.theme = dark ? 'light' : 'dark'; if (window.redraw) window.redraw(); };
function seg(el, opts, cur, cb){ el.innerHTML = opts.map(([v, t]) => `<button data-v="${v}" class="${v == cur ? 'on' : ''}">${t}</button>`).join('');
  el.querySelectorAll('button').forEach(b => b.onclick = () => { el.querySelectorAll('button').forEach(x => x.classList.remove('on')); b.classList.add('on'); cb(b.dataset.v); }); }
function niceStep(range, px){ const raw = range / Math.max(1, px / 70); const p = Math.pow(10, Math.floor(Math.log10(raw)));
  for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p; return 10 * p; }
"""

JS_TIMELINE = r"""
let S = {shape: +(new URLSearchParams(location.search).get('shape') || 0), mode: 'compare', zoom: 1, sel: null};
const shapes = M.shapes;
seg(document.getElementById('shapeSeg'), shapes.map(s => [s.idx, s.tag]), S.shape, v => { S.shape = +v; S.sel = null; redraw(); });
seg(document.getElementById('modeSeg'), [['compare','compare (shared axis)'],['stack10','stack10 only'],['v2bw4','v2bw4 only']], S.mode, v => { S.mode = v; S.sel = null; redraw(); });
seg(document.getElementById('zoomSeg'), [[1,'fit'],[2,'2x'],[4,'4x'],[8,'8x']], 1, v => { S.zoom = +v; redraw(); });

function block(svg, F, sh, y0, X, W, LEFT){
  const d = sh.files[F], ks = d.kernels, out = [];
  const host = d.host, head = host.head_us;
  const hdr = `${F} · nsys span ${f(d.span)} µs (p10 ${f(d.span_p10)}, p90 ${f(d.span_p90)}) · clean P1 ${f(d.clean_us)} µs · judge median ${d.judge ? f(d.judge.median_us) : '–'} µs · SOL ${f(d.sol_us)} µs · Σ kernel floors ${f(d.floor_sum)} µs`;
  out.push(`<text x="8" y="${y0 + 14}" style="font-weight:600;font-size:12.5px">${esc(hdr)}</text>`);
  const yH = y0 + 26, yF = y0 + 48, yS = y0 + 72, rowH = 26, gapR = 4;
  // lane labels + wires
  const lanes = [[yH, 'host: cudaGraphLaunch'], [yF, 'FT-1 L2 flush kernel'], [yS + rowH + gapR / 2, `GPU stream ${d.streams.join(',')}: graph`]];
  for (const [y, t] of lanes){ out.push(`<text x="8" y="${y + 4}" class="t2">${t}</text>`);
    out.push(`<line x1="${LEFT}" x2="${W - 8}" y1="${y}" y2="${y}" stroke="var(--rule)" stroke-dasharray="${y === lanes[2][0] ? '' : '3 3'}"/>`); }
  // host lane: the launch is far off-axis to the left
  out.push(`<g class="hv" data-tip="${esc(`<b>Host enqueue</b><br>cudaGraphLaunch for this replay returned a median ${f(host.host_lead_us,0)} µs (min ${f(host.host_lead_min_us,0)} µs) before the GPU started it; API call ${f(host.graph_launch_api_us)} µs. The FT-1 driver enqueues all replays ahead and syncs at the end, so the GPU never waits for the host here. ${tag('trace')}`)}">
    <path d="M${LEFT + 4} ${yH} l8 -5 v10 z" fill="var(--ink3)"/><text x="${LEFT + 16}" y="${yH + 4}" class="t3">enqueued ${f(host.host_lead_min_us,0)}–${f(host.host_lead_us,0)} µs earlier (off-axis, not to scale)</text>
    <rect x="${LEFT}" y="${yH - 8}" width="300" height="16" fill="transparent"/></g>`);
  // flush: only its tail fits; draw from max(axis start, -head-flush) to -head
  const fx1 = X(-head), fx0 = Math.max(LEFT, X(-head - host.flush_us));
  out.push(`<g class="hv" data-tip="${esc(`<b>_replica_flush</b> (FT-1 driver, before every replay)<br>${f(host.flush_us)} µs; the judge's own equivalent is its cold-L2 read before each timed replay. Not part of our kernels. ${tag('trace')}`)}">
    <rect x="${fx0}" y="${yF - 8}" width="${Math.max(2, fx1 - fx0)}" height="16" rx="3" fill="var(--harness)" opacity=".45"/>
    <text x="${fx0 + 4}" y="${yF + 4}" class="t2">flush ${f(host.flush_us,1)} µs (cut)</text></g>`);
  // head gap
  out.push(`<g class="hv" data-tip="${esc(`<b>Graph head</b>: ${f(head)} µs idle (p10 ${f(host.head_p10)}, p90 ${f(host.head_p90)}) between the flush end and the first kernel. ${tag('trace')}<br>GPU front end starting the graph. ${tag('inference')}`)}">
    <rect x="${X(-head)}" y="${yS - 4}" width="${X(0) - X(-head)}" height="${2 * rowH + gapR + 8}" fill="var(--idle)" opacity=".13"/>
    <text x="${(X(-head) + X(0)) / 2}" y="${yS - 7}" text-anchor="middle" style="fill:var(--idle)">${f(head,1)}</text></g>`);
  ks.forEach((k, i) => {
    const row = i % 2, y = yS + row * (rowH + gapR);
    const prevEnd = i ? ks[i - 1].end : 0, ex0 = Math.max(k.start, prevEnd);
    const x0 = X(k.start), xe = X(ex0), x1 = X(k.end), sel = S.sel && S.sel.f === F && S.sel.pos === k.pos;
    const col = rc(k.role);
    const ttxt = `<b>#${k.pos} ${esc(k.short)}</b> · ${k.role}<br>start ${f(k.start)} µs · node ${f(k.dur)} µs (p10 ${f(k.dur_p10)}, p90 ${f(k.dur_p90)})<br>
      exec (rule A) <b>${f(k.exA)} µs</b> · floor ${k.floor.nom ? f(k.floor.nom) + ' µs ' + k.floor.bind : 'no floor'} · exec/floor ${k.ratio ? f(k.ratio) + 'x' : '–'}<br>
      wait before ${f(k.wait_before)} µs (${k.wait_before_kind}) · wait after ${k.wait_after === null ? 'end' : f(k.wait_after) + ' µs'}
      ${k.stamps ? `<br>stamps: PDL wait ${f(k.stamps.pdl_wait,3)} µs, tail ${f(k.stamps.tail,3)} µs ${tag('stamps')}` : ''}<br><span class="muted">click for causes</span>`;
    let g = `<g class="hv k" data-f="${F}" data-pos="${k.pos}" data-tip="${esc(ttxt)}" style="cursor:pointer">`;
    if (xe > x0 + 0.5) g += `<rect x="${x0}" y="${y}" width="${xe - x0}" height="${rowH}" rx="3" fill="url(#hatch-${k.role.replace('+','')})" stroke="${col}" stroke-width="1"/>`;
    g += `<rect x="${xe}" y="${y}" width="${Math.max(1.5, x1 - xe)}" height="${rowH}" rx="3" fill="${col}" stroke="${sel ? 'var(--ink)' : 'var(--bg)'}" stroke-width="${sel ? 2 : 1}"/>`;
    if (k.stamps){ const xw = X(k.start + k.stamps.pdl_wait); g += `<line x1="${xw}" x2="${xw}" y1="${y - 3}" y2="${y + rowH + 3}" stroke="var(--ink)" stroke-width="1.5"/>`;
      if (k.stamps.tail){ const xt = X(k.end - k.stamps.tail); g += `<rect x="${xt}" y="${y + rowH - 5}" width="${x1 - xt}" height="5" fill="var(--bg)" opacity=".75"/>`; } }
    const lab = `#${k.pos} ${k.short.replace('okc::','').replace(/_sm90_\S+/, '')}`, w = x1 - xe;
    if (w > lab.length * 6.2 + 8) g += `<text x="${xe + 4}" y="${y + 11}" style="fill:#fff;font-size:10.5px">${esc(lab)}</text><text x="${xe + 4}" y="${y + 22}" style="fill:#fff;font-size:10.5px">${f(k.exA)} µs</text>`;
    else if (w > 16) g += `<text x="${xe + 3}" y="${y + 17}" style="fill:#fff;font-size:10px">${k.pos}</text>`;
    g += '</g>';
    out.push(g);
    // connectors
    if (i){ const pr = ks[i - 1], py = yS + ((i - 1) % 2) * (rowH + gapR);
      if (k.ovl > 0){ const xc = X(prevEnd);
        out.push(`<g class="hv" data-tip="${esc(`<b>PDL dependency</b> #${pr.pos} → #${k.pos}: #${k.pos} launched ${f(k.ovl)} µs before #${pr.pos} ended (hatched = its pre-wait window), and can read #${pr.pos}'s output only after this line. ${tag('trace')}`)}">
          <line x1="${xc}" x2="${xc}" y1="${Math.min(py, y) + rowH / 2}" y2="${Math.max(py, y) + rowH / 2}" stroke="var(--ink)" stroke-width="1.2"/>
          <circle cx="${xc}" cy="${py + rowH / 2}" r="2.6" fill="var(--ink)"/><circle cx="${xc}" cy="${y + rowH / 2}" r="2.6" fill="var(--bg)" stroke="var(--ink)"/>
          <rect x="${xc - 4}" y="${Math.min(py, y)}" width="8" height="${2 * rowH + gapR}" fill="transparent"/></g>`); }
      else if (k.gap > 0){ const xa = X(pr.end), xb = X(k.start);
        out.push(`<g class="hv" data-tip="${esc(`<b>Idle ${f(k.gap)} µs</b> between #${pr.pos} and #${k.pos}: no kernel resident. ${tag('trace')} No PDL at T = ${sh.T} (PDL_MAX_T = 32). ${tag('source')} PDL on at these boundaries was tested: NOISE, no measurable gain (KB D-RF-PDLX: −0.10 / −0.04 / +0.09 % vs A/A +0.10 %).`)}">
          <rect x="${xa}" y="${yS - 4}" width="${Math.max(2, xb - xa)}" height="${2 * rowH + gapR + 8}" fill="var(--idle)" opacity=".22"/>
          <line x1="${(xa + xb) / 2}" x2="${(xa + xb) / 2}" y1="${py + rowH / 2}" y2="${y + rowH / 2}" stroke="var(--idle)" stroke-width="1.2" stroke-dasharray="2 2"/>
          <text x="${(xa + xb) / 2}" y="${yS - 7}" text-anchor="middle" style="fill:var(--idle);font-size:10px">${f(k.gap,2)}</text>
          <rect x="${(xa + xb) / 2 - 5}" y="${yS - 16}" width="10" height="${2 * rowH + gapR + 20}" fill="transparent"/></g>`); } }
  });
  return {svg: out.join(''), h: yS + 2 * rowH + gapR + 14 - y0};
}

function redraw(){
  const sh = shapes[S.shape], files = S.mode === 'compare' ? FILES : [S.mode];
  const LEFT = 190, baseW = Math.max(900, document.querySelector('main').clientWidth - 30), W = baseW * S.zoom;
  const tMin = -Math.max(...files.map(F => sh.files[F].host.head_us)) - 8, tMax = Math.max(...files.map(F => sh.files[F].span)) + 4;
  const X = t => LEFT + (t - tMin) / (tMax - tMin) * (W - LEFT - 12);
  let parts = [], y = 8;
  const defs = ['qkv','attention','o','pooler+router','pooler','router','experts','unpooler','glue'].map(r => `<pattern id="hatch-${r.replace('+','')}" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" fill="var(--bg)"/><line x1="0" y1="0" x2="0" y2="5" stroke="${rc(r)}" stroke-width="2"/></pattern>`).join('');
  for (const F of files){ const b = block(null, F, sh, y, X, W, LEFT); parts.push(b.svg); y += b.h + 10; }
  // axis
  const step = niceStep(tMax - tMin, W - LEFT), ax = [];
  for (let t = Math.ceil(tMin / step) * step; t <= tMax; t += step){ const x = X(t);
    ax.push(`<line x1="${x}" x2="${x}" y1="4" y2="${y}" stroke="var(--grid)"/><text x="${x}" y="${y + 13}" text-anchor="middle" class="t3">${+t.toFixed(3)}</text>`); }
  ax.push(`<text x="${W - 12}" y="${y + 26}" text-anchor="end" class="t3">µs from the first kernel start (median of 24 replays, FT-1 P2 nsys, SM ${M.ft1_clock['p2/clk_nsys_cand.csv'].sm_median} MHz)</text>`);
  document.getElementById('tl').innerHTML = `<svg width="${W}" height="${y + 34}"><defs>${defs}</defs>${ax.join('')}${parts.join('')}</svg>`;
  document.querySelectorAll('#tl .hv').forEach(g => { g.onmouseenter = e => showTip(e, g.dataset.tip); g.onmousemove = moveTip; g.onmouseleave = hideTip; });
  document.querySelectorAll('#tl g.k').forEach(g => g.onclick = () => { S.sel = {f: g.dataset.f, pos: +g.dataset.pos}; redraw();
    document.getElementById('det-' + g.dataset.f + '-' + g.dataset.pos)?.scrollIntoView({block: 'center'}); });
  tables(sh, files); summary(sh);
}

function tables(sh, files){
  let h = '';
  for (const F of files){ const d = sh.files[F];
    h += `<h3>${F}: ${d.kernels.length} kernels in graph order</h3><table><tr><th>#</th><th>kernel</th><th>role</th><th>start µs</th><th>wait before µs</th><th>kind</th>
      <th>exec µs (rule A)</th><th>node µs</th><th>wait after µs</th><th>floor µs</th><th>bound</th><th>exec / floor</th><th>µs above floor</th><th>grid × block</th></tr>`;
    for (const k of d.kernels){ const open = S.sel && S.sel.f === F && S.sel.pos === k.pos;
      h += `<tr class="k" data-f="${F}" data-pos="${k.pos}"><td>${k.pos}</td><td title="${esc(k.name)}">${esc(k.short)}</td><td><span class="sw" style="background:${rc(k.role)}"></span>${k.role}</td>
      <td class="n">${f(k.start)}</td><td class="n">${f(k.wait_before)}</td><td>${k.wait_before_kind}</td><td class="n"><b>${f(k.exA)}</b></td><td class="n">${f(k.dur)}</td>
      <td class="n">${k.wait_after === null ? 'end' : f(k.wait_after)}</td><td class="n">${k.floor.nom ? f(k.floor.nom) : 'no floor'}</td><td>${k.floor.bind}</td>
      <td class="n">${k.ratio ? f(k.ratio) + 'x' : '–'}</td><td class="n">${f(k.above_floor)}</td><td>${k.ctas} × ${k.threads}</td></tr>`;
      if (open) h += `<tr class="det" id="det-${F}-${k.pos}"><td colspan="14">${causeGrid(k)}</td></tr>`; }
    h += `<tr><td></td><td colspan="5" class="muted">idle total ${f(d.idle_total)} µs · PDL overlap total ${f(d.overlap_total)} µs · graph head ${f(d.host.head_us)} µs</td><td class="n"><b>${f(d.kernels.reduce((a, k) => a + k.exA, 0))}</b></td><td colspan="2" class="muted">Σ of per-kernel medians (per replay Σ exec + Σ idle = span exactly; medians do not add exactly: span median ${f(d.span)})</td><td class="n">${f(d.floor_sum)}</td><td colspan="4"></td></tr></table>`; }
  const el = document.getElementById('tables'); el.innerHTML = h;
  el.querySelectorAll('tr.k').forEach(r => r.onclick = () => { const same = S.sel && S.sel.f === r.dataset.f && S.sel.pos === +r.dataset.pos;
    S.sel = same ? null : {f: r.dataset.f, pos: +r.dataset.pos}; redraw(); });
}

function summary(sh){
  const el = document.getElementById('cmp');
  if (S.mode !== 'compare'){ el.innerHTML = ''; return; }
  const a = sh.files.stack10, b = sh.files.v2bw4, roles = ROLES.filter(r => (a.exec_by_role[r] || b.exec_by_role[r]));
  let h = `<h3>stack10 − v2bw4 at ${sh.tag}, exec by role (rule A, µs; negative = stack10 faster)</h3><table><tr><th>role</th><th>stack10</th><th>v2bw4</th><th>Δ</th></tr>`;
  for (const r of roles){ const x = a.exec_by_role[r] || 0, y = b.exec_by_role[r] || 0;
    h += `<tr><td><span class="sw" style="background:${rc(r)}"></span>${r}</td><td class="n">${f(x)}</td><td class="n">${f(y)}</td><td class="n"><b>${(x - y >= 0 ? '+' : '') + f(x - y)}</b></td></tr>`; }
  h += `<tr><td>idle gaps</td><td class="n">${f(a.idle_total)}</td><td class="n">${f(b.idle_total)}</td><td class="n">${f(a.idle_total - b.idle_total)}</td></tr>
    <tr><td><b>nsys span</b></td><td class="n">${f(a.span)}</td><td class="n">${f(b.span)}</td><td class="n"><b>${(a.span - b.span >= 0 ? '+' : '') + f(a.span - b.span)}</b></td></tr>
    <tr><td>clean P1 (CUDA events)</td><td class="n">${f(a.clean_us)}</td><td class="n">${f(b.clean_us)}</td><td class="n">${f(a.clean_us - b.clean_us)}</td></tr>
    <tr><td>judge median (different runs)</td><td class="n">${a.judge ? f(a.judge.median_us) : '–'}</td><td class="n">${b.judge ? f(b.judge.median_us) : '–'}</td><td class="n">${a.judge && b.judge ? f(a.judge.median_us - b.judge.median_us) : '–'}</td></tr></table>
    <p class="muted">This trace is one profiled process per file (24 replays per shape): differences here are descriptive; a board decision needs the A/B tooling and its noise bands.</p>`;
  el.innerHTML = h;
}
document.getElementById('leg').innerHTML = legendRoles();
window.redraw = redraw; redraw(); addEventListener('resize', () => redraw());
"""

JS_KERNELS = r"""
let K = {file: 'both', shape: 'all', role: 'all', sort: 'above_floor', dir: -1, open: null};
const rows = [];
M.shapes.forEach(s => FILES.forEach(F => s.files[F].kernels.forEach(k => rows.push({s, F, k}))));
seg(document.getElementById('fileSeg'), [['both','both'],['stack10','stack10'],['v2bw4','v2bw4']], 'both', v => { K.file = v; draw(); });
const shSel = document.getElementById('shapeSel'), roSel = document.getElementById('roleSel');
shSel.innerHTML = '<option value="all">all 12 shapes</option>' + M.shapes.map(s => `<option value="${s.idx}">${s.tag} · ${esc(s.load)} · ${s.text.match(/layer (\w+)/)[1]}</option>`).join('');
roSel.innerHTML = '<option value="all">all roles</option>' + ['qkv','attention','o','pooler+router','pooler','router','experts','unpooler','glue'].map(r => `<option>${r}</option>`).join('');
shSel.onchange = () => { K.shape = shSel.value; draw(); }; roSel.onchange = () => { K.role = roSel.value; draw(); };
const COLS = [['shape','shape',r => r.s.tag, 0],['file','file',r => r.F, 0],['pos','#',r => r.k.pos, 1],['kernel','kernel',r => r.k.short, 0],['role','role',r => r.k.role, 0],
  ['wait_before','wait before µs',r => r.k.wait_before, 1],['kind','kind',r => r.k.wait_before_kind, 0],['exA','exec µs',r => r.k.exA, 1],['wait_after','wait after µs',r => r.k.wait_after, 1],
  ['floor','floor µs',r => r.k.floor.nom, 1],['bind','bound',r => r.k.floor.bind, 0],['ratio','exec/floor',r => r.k.ratio, 1],['above_floor','µs above floor',r => r.k.above_floor, 1],
  ['ach','achievable floor µs',r => r.k.floor.ach, 1],['eff','min-bytes rate TB/s',r => r.k.eff_tbps, 1],['weight','shape weight',r => r.s.weight, 1]];
function bullet(){
  const el = document.getElementById('bullet');
  if (K.shape === 'all'){ el.innerHTML = '<p class="muted">Pick one shape to see the exec-vs-floor bars.</p>'; return; }
  const s = M.shapes[+K.shape], files = K.file === 'both' ? FILES : [K.file];
  const items = []; files.forEach(F => s.files[F].kernels.forEach(k => items.push({F, k})));
  const W = Math.min(1200, document.querySelector('main').clientWidth - 20), L = 290, rowH = 22;
  const mx = Math.max(...items.map(i => Math.max(i.k.exA, i.k.floor.ach || 0, i.k.floor.nom || 0))) * 1.05;
  const X = v => L + v / mx * (W - L - 70);
  let h = '', y = 18;
  items.forEach(({F, k}) => {
    const tipx = `<b>${F} #${k.pos} ${esc(k.short)}</b><br>exec ${f(k.exA)} µs · floor ${k.floor.nom ? f(k.floor.nom) : 'none'} µs (${k.floor.bind}) · achievable ${f(k.floor.ach)} µs<br>exec/floor ${k.ratio ? f(k.ratio) + 'x' : '–'} · ${f(k.above_floor)} µs above`;
    h += `<g class="hv" data-tip="${esc(tipx)}"><text x="${L - 8}" y="${y + 14}" text-anchor="end" class="t2">${F} #${k.pos} ${esc(k.short.replace('okc::',''))}</text>
      <rect x="${L}" y="${y + 4}" width="${Math.max(1, X(k.exA) - L)}" height="${rowH - 8}" rx="3" fill="${rc(k.role)}"/>
      ${k.floor.ach ? `<line x1="${X(k.floor.ach)}" x2="${X(k.floor.ach)}" y1="${y + 1}" y2="${y + rowH - 1}" stroke="var(--ink3)" stroke-width="2" stroke-dasharray="2 2"/>` : ''}
      ${k.floor.nom ? `<line x1="${X(k.floor.nom)}" x2="${X(k.floor.nom)}" y1="${y + 1}" y2="${y + rowH - 1}" stroke="var(--ink)" stroke-width="2.5"/>` : ''}
      <text x="${X(k.exA) + 6}" y="${y + 14}" class="t2">${f(k.exA)}${k.ratio ? ' · ' + f(k.ratio) + 'x' : ''}</text><rect x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent"/></g>`;
    y += rowH; });
  el.innerHTML = `<svg width="${W}" height="${y + 10}">${h}</svg><div class="legend"><span>bar = exec (rule A)</span><span>solid tick = floor (4.8 TB/s, 989 TFLOP/s)</span><span>dashed tick = achievable floor (measured stream curve)</span></div>`;
  el.querySelectorAll('.hv').forEach(g => { g.onmouseenter = e => showTip(e, g.dataset.tip); g.onmousemove = moveTip; g.onmouseleave = hideTip; });
}
function draw(){
  let R = rows.filter(r => (K.file === 'both' || r.F === K.file) && (K.shape === 'all' || r.s.idx === +K.shape) && (K.role === 'all' || r.k.role === K.role));
  const c = COLS.find(c => c[0] === K.sort);
  R.sort((a, b) => { const x = c[2](a), y = c[2](b); if (x === null || x === undefined) return 1; if (y === null || y === undefined) return -1; return (x > y ? 1 : x < y ? -1 : 0) * K.dir; });
  let h = '<table><tr>' + COLS.map(c => `<th class="s" data-c="${c[0]}">${c[1]}${K.sort === c[0] ? (K.dir > 0 ? ' ▲' : ' ▼') : ''}</th>`).join('') + '</tr>';
  for (const r of R){ const id = `${r.s.idx}-${r.F}-${r.k.pos}`;
    h += `<tr class="k" data-id="${id}">` + COLS.map(c => { const v = c[2](r); return c[3] ? `<td class="n">${typeof v === 'number' ? f(v, c[0] === 'pos' || c[0] === 'weight' ? 0 : 2) : (v ?? '–')}</td>` :
      c[0] === 'role' ? `<td><span class="sw" style="background:${rc(v)}"></span>${v}</td>` : `<td>${esc(v ?? '–')}</td>`; }).join('') + '</tr>';
    if (K.open === id) h += `<tr class="det"><td colspan="${COLS.length}">${causeGrid(r.k)}<p class="muted">full name: <code>${esc(r.k.name)}</code> · ${r.k.regs} regs · ${f(r.k.smem / 1024, 0)} KiB smem · evidence: ${esc(r.k.evidence)}</p></td></tr>`; }
  document.getElementById('ktab').innerHTML = h + '</table>';
  document.getElementById('count').textContent = `${R.length} kernel rows`;
  document.querySelectorAll('#ktab th.s').forEach(t => t.onclick = () => { if (K.sort === t.dataset.c) K.dir = -K.dir; else { K.sort = t.dataset.c; K.dir = -1; } draw(); });
  document.querySelectorAll('#ktab tr.k').forEach(t => t.onclick = () => { K.open = K.open === t.dataset.id ? null : t.dataset.id; draw(); });
  bullet();
}
window.redraw = draw; draw();
"""

JS_LIFE = r"""
const P = M.prepare;
const RUNS = ['judge_stack10', 'judge_v2bw4', 'winC_s10on', 'winB_s10on', 'ft1_cand', 'ft1_board'];
const CATS = ['build (nvcc JIT, 5 extensions in parallel threads)', 'repack + bf16_proj prepare', 'MoE coop-mode sweep', 'FA3 import + Marlin bank',
  'self-check', 'warm-up', 'attention self-test + guard check (derived)', 'v18 prepare', 'v18 check + warm', 'remainder (derived)'];
const CCOL = ['--qkv', '--attention', '--o', '--pooler', '--magenta', '--unpooler', '--glue', '--experts', '--experts', '--harness'];
function segsOf(p){
  const s = p.steps.map(x => ({label: x.label, cat: x.cat, dur: x.dur, tag: 'log'}));
  if (p.selftest_derived !== undefined) s.push({label: 'attention self-test + _check_guards', cat: CATS[6], dur: p.selftest_derived, tag: 'computed'});
  if (p.np2){ s.push({label: '_np2_v18_prepare: v18 prepare', cat: CATS[7], dur: p.np2.v18, tag: 'log'}); s.push({label: 'v18 check + warm', cat: CATS[8], dur: p.np2.check_warm, tag: 'log'}); }
  if (p.remainder_derived !== undefined) s.push({label: 'driver prepare − logged total: pre-t0 weight copies / NVFP4 repack + [gld] pinned cuBLASLt plans (not separable)', cat: CATS[9], dur: p.remainder_derived, tag: 'computed'});
  return s;
}
function drawPrep(){
  const W = Math.min(1250, document.querySelector('main').clientWidth - 20), L = 300;
  const tot = RUNS.map(r => segsOf(P[r]).reduce((a, s) => a + Math.max(0, s.dur), 0));
  const mx = Math.max(300, ...tot) * 1.45, X = v => L + v / mx * (W - L - 20);
  let h = '', y = 10;
  const grid = []; for (let t = 0; t <= mx; t += mx > 400 ? 100 : 50) grid.push(`<line x1="${X(t)}" x2="${X(t)}" y1="0" y2="${RUNS.length * 46 + 10}" stroke="var(--grid)"/><text x="${X(t)}" y="${RUNS.length * 46 + 24}" text-anchor="middle" class="t3">${t} s</text>`);
  RUNS.forEach((r, i) => { const p = P[r]; let t = 0;
    h += `<text x="${L - 8}" y="${y + 15}" text-anchor="end" style="font-weight:600">${esc(r)}</text><text x="${L - 8}" y="${y + 29}" text-anchor="end" class="t3">${esc(p.title.slice(0, 48))}</text>`;
    for (const s of segsOf(p)){ if (s.dur <= 0){ continue; } const ci = Math.max(0, CATS.indexOf(s.cat)), x0 = X(t), x1 = X(t + s.dur);
      h += `<g class="hv" data-tip="${esc(`<b>${s.label}</b><br>${f(s.dur,1)} s (t ${f(t,1)} → ${f(t + s.dur,1)} s) ${tag(s.tag)}<br><span class="muted">${p.path}</span>`)}">
        <rect x="${x0}" y="${y + 4}" width="${Math.max(1.5, x1 - x0 - 1)}" height="26" rx="3" fill="var(${CCOL[ci]})"/>${x1 - x0 > 42 ? `<text x="${x0 + 4}" y="${y + 21}" style="fill:#fff;font-size:10.5px">${f(s.dur,1)} s</text>` : ''}</g>`;
      t += s.dur; }
    const extra = p.np2_skipped ? ` · v18 SKIPPED at ${p.np2_skipped.at} s (deadline ${p.np2_skipped.deadline} s)` : '';
    const drv = p.driver_prepare !== undefined ? ` · driver: prepare ${p.driver_prepare} s` : ' · judge: no driver total in the log';
    h += `<text x="${X(t) + 6}" y="${y + 21}" class="t2">${f(t,1)} s${drv}${extra}</text>`;
    y += 46; });
  const lim = X(300);
  h += `<line x1="${lim}" x2="${lim}" y1="0" y2="${y}" stroke="var(--timed)" stroke-width="2" stroke-dasharray="5 3"/><text x="${lim - 4}" y="10" text-anchor="end" style="fill:var(--timed)">prepare limit 300 s (TASK.md:${M.task.prepare_limit[0]})</text>`;
  document.getElementById('prep').innerHTML = `<svg width="${W}" height="${y + 34}">${grid.join('')}${h}</svg>` +
    '<div class="legend">' + CATS.map((c, i) => `<span><span class="sw" style="background:var(${CCOL[i]})"></span>${c}</span>`).join('') + '</div>';
  document.querySelectorAll('#prep .hv').forEach(g => { g.onmouseenter = e => showTip(e, g.dataset.tip); g.onmousemove = moveTip; g.onmouseleave = hideTip; });
}
function drawFlow(){
  // schematic lanes (not to scale): who runs what, durations from the measured logs or 'not measured'
  const j = M.judge, sh0 = M.shapes[0].files;
  const sumTimed = F => M.shapes.reduce((a, s) => a + (s.files[F].judge ? s.files[F].judge.sum_runs_us : 0), 0);
  const rr = M.shapes.map(s => s.files.stack10.judge.runs), rs = M.shapes.map(s => s.files.stack10.judge.sglang_runs);
  const runTxt = Math.min(...rr) === Math.max(...rr) ? `${rr[0]}` : `${Math.min(...rr)}–${Math.max(...rr)} (${M.shapes.filter(s => s.files.stack10.judge.runs === Math.max(...rr)).map(s => s.tag).join(', ')}: ${Math.max(...rr)})`;
  const sgTxt = Math.min(...rs) === Math.max(...rs) ? `${rs[0]}` : `${Math.min(...rs)}–${Math.max(...rs)}`;
  const pj = P.judge_stack10, pv = P.judge_v2bw4;
  const stages = [
    {lane: 0, b: 'start process, import', t: 'start process, import submission', d: 'not measured on the judge', tg: 'notmeasured'},
    {lane: 0, b: 'make weights, call prepare()', t: 'make weights, call prepare(weights)', d: 'harness side: not measured', tg: 'notmeasured'},
    {lane: 1, b: 'prepare(): copies + NVFP4 repack', t: 'prepare(): weight copies + NVFP4 repack (before _np_t0)', d: 'not measured (not logged)', tg: 'notmeasured'},
    {lane: 1, b: 'prepare(): builds → checks → warm-up → v18', t: 'prepare(): builds → checks → warm-up → self-test → v18 (logged steps)', d: `stack10 ${pj.np2.total} s · v2bw4 ${pv.np2.total} s (judge logs)`, tg: 'log', link: '#prep'},
    {lane: 1, b: 'prepare(): [gld] cuBLASLt plans', t: 'prepare(): [gld] pinned cuBLASLt plans', d: 'not measured on the judge (no timestamp)', tg: 'notmeasured'},
    {lane: 0, b: `tests: ${j.stack10.summary.tests_passed}/${j.stack10.summary.tests}`, t: `tests: ${j.stack10.summary.tests_passed}/${j.stack10.summary.tests} checked vs reference`, d: 'duration not measured', tg: 'notmeasured'},
    {lane: 2, b: 'per shape: capture kernel_fn as a CUDA graph', t: 'per shape: capture kernel_fn as a CUDA graph (our Python launches once, recorded)', d: 'not measured', tg: 'notmeasured'},
    {lane: 3, b: `per shape: ${runTxt.split(' (')[0]} timed replays (+ SGLang)`, t: `per shape: ${runTxt} timed replays of ours + ${sgTxt} of SGLang, taking turns; each after a cold-L2 read`, d: `Σ over 12 shapes of our timed replays: stack10 ${f(sumTimed('stack10') / 1e3, 2)} ms · v2bw4 ${f(sumTimed('v2bw4') / 1e3, 2)} ms`, tg: 'judge', timed: true, link: 'timeline.html'},
  ];
  const lanes = ['judge harness (not ours)', 'our code: prepare()', 'our code: kernel_fn (host, capture)', 'GPU: graph replays'];
  const W = Math.min(1250, document.querySelector('main').clientWidth - 20), L = 210, bw = (W - L - 20) / stages.length, lh = 74;
  let h = '';
  lanes.forEach((t, i) => { h += `<text x="8" y="${30 + i * lh + 4}" class="t2" style="font-weight:600">${t}</text><line x1="${L}" x2="${W - 10}" y1="${30 + i * lh}" y2="${30 + i * lh}" stroke="var(--rule)"/>`; });
  stages.forEach((s, i) => { const x = L + i * bw + 4, y = 30 + s.lane * lh - 20, ours = s.lane === 1 || s.lane === 2 || s.lane === 3;
    if (i) { const p = stages[i - 1]; h += `<path d="M${L + (i - 1) * bw + bw - 4} ${30 + p.lane * lh} C ${x - 2} ${30 + p.lane * lh}, ${x - 8} ${30 + s.lane * lh}, ${x} ${30 + s.lane * lh}" fill="none" stroke="var(--ink3)" stroke-width="1.2"/>`; }
    h += `<g class="hv" data-tip="${esc(`<b>${s.t}</b><br>${s.d} ${tag(s.tg)}${s.timed ? '<br><b>Inside the judge\'s timed boundary.</b> TASK.md: ' + M.task.timed.map(x => esc(x[1].replace(/^- /, ''))).join(' ') : '<br>Untimed (counts against the run time limit).'}`)}" ${s.link ? `onclick="location.href='${s.link}'" style="cursor:pointer"` : ''}>
      <rect x="${x}" y="${y - 8}" width="${bw - 10}" height="58" rx="6" fill="${ours ? 'var(--ours)' : 'var(--panel)'}" fill-opacity="${ours ? .16 : 1}" stroke="${ours ? 'var(--ours)' : 'var(--harness)'}" stroke-width="1.3"/>
      <foreignObject x="${x + 4}" y="${y - 6}" width="${bw - 18}" height="56"><div xmlns="http://www.w3.org/1999/xhtml" style="font-size:10.5px;line-height:1.2;color:var(--ink)">${esc(s.b)}</div></foreignObject></g>`;
    if (s.timed){ h += `<rect x="${x - 5}" y="${y - 14}" width="${bw}" height="70" rx="8" fill="none" stroke="var(--timed)" stroke-width="2" stroke-dasharray="6 3"/><text x="${x + bw / 2 - 5}" y="${y + 70}" text-anchor="middle" style="fill:var(--timed);font-weight:600">timed boundary</text>`; }
    h += `<text x="${x + (bw - 10) / 2}" y="${30 + 3 * lh + 52}" text-anchor="middle" class="t3" style="font-size:10px">${i + 1}</text>`; });
  document.getElementById('flow').innerHTML = `<svg width="${W}" height="${30 + 3 * lh + 62}">${h}</svg>`;
  document.querySelectorAll('#flow .hv').forEach(g => { g.onmouseenter = e => showTip(e, g.dataset.tip); g.onmousemove = moveTip; g.onmouseleave = hideTip; });
  let t = `<table><tr><th>#</th><th>stage</th><th>who</th><th>duration</th><th>basis</th><th>timed?</th></tr>`;
  stages.forEach((s, i) => { t += `<tr><td>${i + 1}</td><td>${esc(s.t)}</td><td>${['harness','ours','ours','ours (GPU)'][s.lane]}</td><td>${esc(s.d)}</td><td>${tag(s.tg)}</td><td>${s.timed ? '<b>yes</b>' : 'no'}</td></tr>`; });
  document.getElementById('flowtab').innerHTML = t + '</table>';
  // one replay
  let r = `<table><tr><th>shape</th><th>weight</th><th>file</th><th>judge median µs</th><th>runs</th><th>Σ timed replays µs</th><th>SGLang median µs</th><th>speedup</th><th>replay overhead subtracted µs</th><th>one_ns / two_ns µs</th><th>gate_ns µs</th></tr>`;
  M.shapes.forEach(s => FILES.forEach(F => { const q = s.files[F].judge; if (!q) return;
    r += `<tr><td>${s.tag}</td><td class="n">${s.weight}</td><td>${F}</td><td class="n">${f(q.median_us)}</td><td class="n">${q.runs}</td><td class="n">${f(q.sum_runs_us, 0)}</td><td class="n">${f(q.sglang_us)}</td><td class="n">${f(q.speedup, 3)}</td><td class="n">${f(q.overhead_us)}</td><td class="n">${f(q.one_us)} / ${f(q.two_us)}</td><td class="n">${f(q.gate_us, 1)}</td></tr>`; }));
  document.getElementById('replays').innerHTML = r + '</table>';
}
window.redraw = () => { drawPrep(); drawFlow(); }; window.redraw(); addEventListener('resize', () => window.redraw());
"""


def page(title, active, body, js, model_json):
    nav = "".join(f'<a href="{h}" class="{"on" if h == active else ""}">{t}</a>' for h, t in
                  (("index.html", "Overview"), ("timeline.html", "Timeline (per decode step)"), ("kernels.html", "Per kernel"),
                   ("lifecycle.html", "Lifecycle incl. prepare()")))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{CSS}</style></head><body><header><b>NotPellew decode layer · visuals</b>{nav}<span class="sp"></span>
<button class="theme" title="toggle light / dark">◐</button></header><main>{body}</main><div id="tip"></div>
<script type="application/json" id="model">{model_json}</script><script>{JS_COMMON}{js}</script></body></html>"""


TAGS_HTML = """<div class="legend"><span><span class="tag trace">from trace</span>nsys CUPTI kernel / runtime records</span>
<span><span class="tag stamps">from stamps</span>in-graph globaltimer stamps (stack10 stamp copy)</span>
<span><span class="tag source">from source</span>candidate file, line cited</span><span><span class="tag computed">computed</span>arithmetic on measured numbers</span>
<span><span class="tag judge">judge</span><span class="tag log">log</span>okc profile / prepare log</span>
<span><span class="tag inference">inference</span>my reading, not measured</span><span><span class="tag hypothesis">hypothesis</span>KB 'why', untested</span>
<span><span class="tag mechanism">mechanism, not cause</span>ncu / gpu-metrics</span><span><span class="tag notmeasured">not measured</span></span></div>"""


def index_body(m):
    s0 = m["shapes"]
    rows = "".join(
        f"<tr><td><a href='timeline.html?shape={s['idx']}'>{s['tag']}</a></td><td>{s['load']}</td><td>{re.search(r'layer (\w+)', s['text']).group(1)}</td>"
        f"<td class='n'>{s['T']}</td><td class='n'>{s['weight']}</td>"
        + "".join(f"<td class='n'>{s['files'][F]['span']:.2f}</td><td class='n'>{s['files'][F]['clean_us']:.2f}</td>" for F in ("stack10", "v2bw4"))
        + f"<td class='n'>{s['files']['stack10']['sol_us']:.2f}</td>"
        + "".join(f"<td class='n'>{s['files'][F]['idle_total']:.2f}</td><td class='n'>{s['files'][F]['overlap_total']:.2f}</td>" for F in ("stack10", "v2bw4"))
        + "</tr>" for s in s0)
    clk = m["ft1_clock"]
    gaps = [k["gap"] for s in s0 if s["T"] > 32 for F in s["files"] for k in s["files"][F]["kernels"] if k["pos"] > 0]
    assert all(g > 0 for g in gaps) and all(k["gap"] == 0 for s in s0 if s["T"] <= 32 for F in s["files"] for k in s["files"][F]["kernels"])
    gmin, gmax = min(gaps), max(gaps)
    tl = sorted({s["tag"][:-1] for s in s0 if s["T"] <= 32}, key=lambda x: (x[0], int(x[1:])))
    th = sorted({s["tag"][:-1] for s in s0 if s["T"] > 32}, key=lambda x: (x[0], int(x[1:])))
    tbig = sorted({s["T"] for s in s0 if s["T"] > 32})
    return f"""<h1>How our decode layer executes, kernel by kernel</h1>
<p>Built by script from the measured FT-1 run of 2026-10-31 (window B, H200) and the judge / box prepare logs. Files: <b>stack10</b>
(<code>{m['sources']['src']['stack10']}</code>) and the board file <b>v2bw4</b> (<code>{m['sources']['src']['v2bw4']}</code>). Every number on these pages
comes from <code>data/model.json</code>, which the scripts in <code>build/</code> computed from the inputs listed in <code>README.md</code>.</p>
<div class="grid3">
<a class="boxlink" href="timeline.html"><b>1 · Timeline per decode step</b><span>Circuit-style lane diagram of one CUDA-graph replay per scored shape: host enqueue, the L2 flush, the graph's kernels on the GPU stream, PDL dependencies, idle gaps in µs. Compare stack10 and v2bw4 on one time axis.</span></a>
<a class="boxlink" href="kernels.html"><b>2 · Per kernel</b><span>All 204 kernel rows (12 shapes × 2 files): exec, wait before, wait after, each with its cause and a label saying whether it is from the trace or an inference; exec vs the H200 floor with the bound type.</span></a>
<a class="boxlink" href="lifecycle.html"><b>3 · Lifecycle incl. prepare()</b><span>Harness → prepare() (builds, repack, checks, warm-up) → graph capture → timed replays. The judge's timed boundary, ours vs harness, measured prepare() steps of 6 runs.</span></a></div>
<h2>Three facts the trace shows first</h2><ul>
<li>{'Every timed replay runs on <b>one CUDA stream</b> (stream ' + ', '.join(str(x) for x in sorted({st for s in s0 for F in s['files'] for st in s['files'][F]['streams']})) + ')'}: there are no cross-stream event waits in the decode graph. The "waits" are programmatic-dependent-launch (PDL) overlaps and launch gaps. <span class="tag trace">from trace</span></li>
<li>At T ≤ 32 tokens ({', '.join(tl)}) the chain has <b>no idle time</b>: each kernel launches early and overlaps its predecessor. At T = {' / '.join(map(str, tbig))} ({', '.join(th)}) PDL is off by design (<code>PDL_MAX_T = 32</code>) and every kernel follows a {gmin:.2f}–{gmax:.2f} µs idle gap (median per position). <span class="tag trace">from trace</span><span class="tag source">from source</span> Turning PDL on at these boundaries (glue / MoE / split-K, T ≥ 128) was tested and measured as <b>noise</b>: −0.10 / −0.04 / +0.09 % vs A/A +0.10 %, rejected, no measurable gain (KB <code>dev/kb/decode_layer.md</code> row D-RF-PDLX). The gaps are not a measured saving.</li>
<li>The host enqueues each replay ≥ {min(s['files'][F]['host']['host_lead_min_us'] for s in s0 for F in s['files']):.0f} µs before the GPU starts it, so the GPU never waits for the host in this run. <span class="tag trace">from trace</span></li></ul>
<h2>Shapes (µs; click a tag for its timeline)</h2>
<table><tr><th rowspan="2">tag</th><th rowspan="2">load</th><th rowspan="2">layer</th><th rowspan="2">T</th><th rowspan="2">weight</th><th colspan="2">stack10</th><th colspan="2">v2bw4</th><th rowspan="2">SOL</th><th colspan="2">stack10</th><th colspan="2">v2bw4</th></tr>
<tr><th>nsys span</th><th>clean P1</th><th>nsys span</th><th>clean P1</th><th>idle</th><th>PDL overlap</th><th>idle</th><th>PDL overlap</th></tr>{rows}</table>
<p class="muted">nsys span = first kernel start → last kernel end, median of 24 replays (FT-1 P2, SM {clk['p2/clk_nsys_cand.csv']['sm_median']:.0f} MHz). clean P1 = CUDA-event graph replay minus the replay overhead, no profiler (FT-1 P1, SM {clk['p1/clk_main.csv']['sm_median']:.0f} MHz). SOL = the reference's speed_of_light_ns. The judge box ran at {m['hw']['judge_sm_clock_mhz']} MHz (<code>{m['hw']['src']}</code>).</p>
<h2>Labels used everywhere</h2>{TAGS_HTML}
<h2>Definitions</h2><ul>
<li><b>exec</b> = rule-A exclusive time: from max(own start, predecessor end) to own end. PDL overlap is credited to the earlier kernel; Σ exec + Σ idle = replay span exactly (FT-1's <code>ft1_trace.attribute</code>).</li>
<li><b>wait before</b>: first kernel = graph head (flush end → first start); otherwise idle gap if the GPU was empty, else the PDL pre-wait window (time resident before the predecessor ended).</li>
<li><b>wait after</b> = idle GPU time until the next kernel starts (0 under PDL; the overlapped successor is named).</li>
<li><b>floor</b> = max(min bytes / 4.8 TB/s, FLOPs / 989 TFLOP/s) from the reference formula (<code>dev/research/timing_table</code> pipeline with the window-B final config; identical to the final tables on their 5 shapes, extended here to 12). Bound type = which term wins. "Achievable" = the same bytes at the measured single-kernel stream curve.</li></ul>"""


def timeline_body():
    return f"""<h1>One decode step as a lane diagram</h1>
<p>One CUDA-graph replay per scored shape, median kernel start / end over 24 replays (FT-1 P2 nsys). Boxes sit on the GPU stream lane in two
staggered rows so overlaps stay visible: <b>hatched</b> = the kernel is resident but its predecessor has not finished (PDL pre-wait window),
<b>solid</b> = exec (rule A). Black vertical connector = PDL dependency resolved (predecessor end); red band = GPU idle, labelled in µs.
A black tick inside a box = median CTA returned from griddepcontrol.wait (stamps); a pale strip at a box's end = the CTA tail (stamps).
Hover anything; click a kernel for its causes.</p>
<div class="ctl"><label>shape</label><span class="seg" id="shapeSeg"></span></div>
<div class="ctl"><label>view</label><span class="seg" id="modeSeg"></span><label style="margin-left:14px">zoom</label><span class="seg" id="zoomSeg"></span></div>
<div id="leg"></div>{TAGS_HTML}<div class="scroll" id="tl"></div><div id="cmp"></div><div id="tables"></div>"""


def kernels_body():
    return f"""<h1>Per kernel: wait before, exec, wait after, and why</h1>
<p>Every kernel of every scored shape for both files. Sort by any column; click a row for the cause of each wait and the exec-vs-floor
explanation, each line labelled. The bar chart shows exec against the floor for one shape.</p>
<div class="ctl"><label>file</label><span class="seg" id="fileSeg"></span><label>shape</label><select id="shapeSel"></select><label>role</label><select id="roleSel"></select><span class="muted" id="count"></span></div>
{TAGS_HTML}<div id="bullet"></div><div class="scroll" id="ktab"></div>"""


def lifecycle_body(m, note):
    pj = m["prepare"]["judge_stack10"]
    wc = m["prepare"]["winC_s10on"]
    wk = [m["prepare"][r] for r in ("winB_s10on", "ft1_cand", "ft1_board")]
    warm = [p["np2"]["total"] for p in wk]
    bigs = {max(p["steps"], key=lambda x: x["dur"])["label"] for p in wk}
    assert len(bigs) == 1
    warm_big = bigs.pop()
    return f"""<h1>Lifecycle of a judge run, including prepare()</h1>
<p>Left to right: what happens in one judge run, who runs it (harness vs our code), and where the judge's timed boundary is. The diagram is a
schematic (not to scale); the bars below are to scale and come from the logged <code>[np1b] t=</code> stamps. Hover for sources.</p>
<div class="legend"><span><span class="sw" style="background:var(--panel);border:1px solid var(--harness)"></span>judge harness / driver</span>
<span><span class="sw" style="background:var(--ours);opacity:.35"></span>our code</span><span style="color:var(--timed)">- - - timed boundary</span></div>
<div class="scroll" id="flow"></div><div id="flowtab"></div>
<p class="muted">Limits (TASK.md): prepare "{esc_(m['task']['prepare_limit'][1].split('returned: ')[1].split('.')[0])}" (line {m['task']['prepare_limit'][0]}); "{esc_(m['task']['run_limit'][1])}" (line {m['task']['run_limit'][0]}).</p>
<h2>prepare() step by step, 6 measured runs (seconds, to scale)</h2>
<p>Step durations are differences of consecutive <code>[np1b] t=</code> lines (each line = seconds since prepare's own t0, printed at the end of
that step). "derived" segments are differences of two logged totals. Work before t0 (weight copies, NVFP4 repack) and the <code>[gld]</code> plans
have no timestamp: on the judge they are <span class="tag notmeasured">not measured</span>; on the box runs they sit inside the derived remainder.</p>
<div class="scroll" id="prep"></div>
<h3>What the bars say</h3><ul>
<li>Judge (cold box): builds {pj['steps'][0]['dur']} s (nvcc JIT) and repack + bf16_proj {pj['steps'][1]['dur']} s dominate; v18 prepare adds {pj['np2']['v18']} s; logged total {pj['np2']['total']} s. <span class="tag log">log</span></li>
<li>Window C cold s10on: "{esc_(next(s['label'] for s in wc['steps'] if s['dur'] == max(x['dur'] for x in wc['steps'])))}" took {max(x['dur'] for x in wc['steps'])} s; v18 was skipped at {wc['np2_skipped']['at']:.0f} s (deadline {wc['np2_skipped']['deadline']:.0f} s), prepare {wc['np1b_total']} s. <span class="tag log">log</span>
 Repo note ({note[0]}:{note[1]}): "{esc_(note[2])}" <span class="tag inference">inference</span></li>
<li>Warm runs (window B, FT-1): {min(warm):.1f}–{max(warm):.1f} s, of which "{warm_big}" is the largest step in each. <span class="tag log">log</span></li></ul>
<h2>The timed part: replays per shape (judge profiles)</h2>
<p>Inside the boundary only the graph replays of <code>kernel_fn</code> count. The judge subtracts the replay overhead it measures
(<code>overhead_ns</code>) from both sides; <code>one_ns</code>, <code>two_ns</code>, <code>gate_ns</code> are shown as the judge reports them
(their exact definitions are not documented in TASK.md). One replay's inside is the <a href="timeline.html">timeline</a>. <span class="tag judge">judge</span></p>
<div class="scroll" id="replays"></div>"""


def esc_(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def readme(m, outputs):
    ck = json.loads((VIS / "data/check_final_tables.json").read_text())
    chk = "; ".join(f"{c['file']}: {c['rows']} kernel rows on {c['shapes']} shapes x {c['cols']} shared columns, {len(c['diffs'])} differences"
                    for c in ck)
    inp = "\n".join(f"| `{i['path']}` | `{i['md5']}` | {i['bytes']} |" for i in m["inputs"])
    out = "\n".join(f"| `{p}` | `{h}` | {n} |" for p, h, n in outputs)
    return f"""# Decode-layer visuals (stack10 vs v2bw4)

Open `index.html` (offline; no CDN). Pages: `timeline.html` (lane diagram per decode step, compare mode), `kernels.html`
(every kernel: exec, wait before / after, causes, exec vs floor), `lifecycle.html` (harness → prepare() → capture → timed replays).

## Rebuild (CPU only)
```bash
OKC_NOLOCK=1 dev/gpurun python3 -B dev/research/visuals/build/extract.py      # sqlite -> data/trace_*.json; floors via timing_table/build_table.py
OKC_NOLOCK=1 dev/gpurun python3 -B dev/research/visuals/build/model.py        # + FT-1 rows, stamps, judge profiles, prepare logs -> data/model.json
python3 -B dev/research/visuals/build/build_pages.py                          # -> *.html + this README
```

## How the numbers are made
- Kernel start / end per replay: `CUPTI_ACTIVITY_KIND_KERNEL` of the FT-1 P2 nsys sqlite, cut into shapes by the `_ft1_marker` kernels of
  the plan JSON and into replays by `_replica_flush`; medians over the replays with the modal kernel sequence (24 / 24 kept per shape).
  Read with FT-1's own `h200/spec/ft1/ft1_report.nsys_side` / `ft1_trace.attribute` (unchanged). Launch config and stream id: same table.
  Host lane: `CUPTI_ACTIVITY_KIND_RUNTIME` `cudaGraphLaunch` joined by correlationId.
- Floors: the window-B FINAL config (`dev/research/windowB_results_2026-10-31/configs/final/windowB_ft1/decode_*.json`) run through
  `dev/research/timing_table/build_table.py` with an `ft_nsys` bridge of all 12 shapes (`data/bridge/`, written in `ft1_phase_split.write_bridge`'s
  format). Check (`data/check_final_tables.json`, written by `extract.py`): {chk}.
- Causes: generated in `build/model.py`; every line carries a tag (from trace / from stamps / from source / computed / judge / log / inference /
  hypothesis / mechanism, not cause / not measured). Hypothesis and mechanism lines are copied from `h200/results/ft1/decode/ft1_decode.csv`.
- Durations in the lifecycle view: only from the logs below; anything without a log line is labelled "not measured".

## Inputs (md5)
| path | md5 | bytes |
|---|---|---|
{inp}

## Outputs (md5)
| path | md5 | bytes |
|---|---|---|
{out}
"""


def main():
    m = json.loads((VIS / "data/model.json").read_text())
    mj = json.dumps(m, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    note_lines = (REPO / NOTE_PATH).read_text().splitlines()
    i = next(n for n, ln in enumerate(note_lines, 1) if "On the cold box run" in ln)
    note = (NOTE_PATH, i, note_lines[i - 1].lstrip("- ").strip())
    pages = {
        "index.html": page("Decode visuals · overview", "index.html", index_body(m), "", "{}"),
        "timeline.html": page("Decode visuals · timeline", "timeline.html", timeline_body(), JS_TIMELINE, mj),
        "kernels.html": page("Decode visuals · per kernel", "kernels.html", kernels_body(), JS_KERNELS, mj),
        "lifecycle.html": page("Decode visuals · lifecycle", "lifecycle.html", lifecycle_body(m, note), JS_LIFE, mj),
    }
    outs = []
    for name, html in pages.items():
        (VIS / name).write_text(html)
    m["inputs"].append(dict(path=NOTE_PATH, md5=hashlib.md5((REPO / NOTE_PATH).read_bytes()).hexdigest(),
                            bytes=(REPO / NOTE_PATH).stat().st_size))
    for p in sorted(list(VIS.glob("*.html")) + list((VIS / "data").glob("*.json")) + list((VIS / "build").glob("*.py"))):
        outs.append((str(p.relative_to(VIS)), hashlib.md5(p.read_bytes()).hexdigest(), p.stat().st_size))
    (VIS / "README.md").write_text(readme(m, outs))
    for name in pages:
        print(name, (VIS / name).stat().st_size)


if __name__ == "__main__":
    main()
