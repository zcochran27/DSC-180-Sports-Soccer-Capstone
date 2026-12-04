"""HTML viewer of the archetypes for naming them (user, 2026-12-03). One self-contained file, no server.

Pick a gender x group x dimension; every archetype of it is shown side by side:
    volume       per 90 of each event type in the dimension vs the group average
    pitches      one per cluster block (duels, shots, aerials, passes): a dot per cluster at its mean location,
                 size = the archetype's share of that event type, colour = difference from the group
                 (red = more, blue = less); passes are arrows from start to end. Hover for the words.
    clusters     the clusters most above / below the group (percentage points), in words
    pass style   progressive / backward / sideways / switch / cross / from flank vs the group (passing only)
    examples     the most confident fit rows (name, season, minutes in the group)
    name box     prefilled from archetype_names.csv; "Download CSV" saves every name (edits are also kept in
                 the browser between visits). Put the file back as player_archetypes/archetype_names.csv.
Pitch: Wyscout 0-100, attacking left to right, strong side (the player's own flank after mirroring) on top.

    path = viewer.build(refs, data, words)      # -> results/archetype_viewer.html
"""
import json

import numpy as np
import pandas as pd

from player_archetypes import cluster_dictionary, features, naming, player_data

VIEWER_PATH = player_data.RESULTS_DIR / "archetype_viewer.html"
N_EXAMPLES = 6
BLOCK_TITLES = {"offensive_duel": "Offensive duels", "defensive_duel": "Defensive duels", "shot": "Shots",
                "aerial_def": "Aerial duels (outside the opposition box)", "pass": "Passes"}
VOLUME_TITLES = {"volume:off_duel": "Offensive duels", "volume:def_duel": "Defensive duels", "volume:shot": "Shots",
                 "volume:aerial_off": "Aerials in opposition box", "volume:aerial_def": "Other aerials",
                 "volume:pass": "Passes"}


def _cluster_places(definitions, locations, gender, group):
    """column name -> (x, y, end_x, end_y) mean location of the cluster's events for this gender."""
    d = definitions[definitions["position_group"] == group]
    loc = locations[locations["gender"] == gender].set_index("cluster_id")
    out = {}
    for _, r in d.iterrows():
        if r["cluster_id"] in loc.index:
            l = loc.loc[r["cluster_id"]]
            out[features.cluster_column(r["event_type"], int(r["cluster_number"]))] = [
                None if pd.isna(v) else round(float(v), 1) for v in (l["x"], l["y"], l["end_x"], l["end_y"])]
    return out


def _panel(ref, words, places, names, players):
    X, blocks, d = ref["X"], ref["blocks"], ref["dimension"]
    labels = ref["fit_rows"]["archetype"].to_numpy()
    avg = X.mean()
    vol = blocks["volume"]
    style = None
    if d == "passing":
        by_arch, style_avg, _ = cluster_dictionary.style_summary(X, labels, ref["group"])
        style = {"names": list(style_avg.index), "avg": [float(v) for v in style_avg]}
    examples = ref["fit_rows"].merge(players[["player_id", "name"]], on="player_id", how="left")
    archetypes = []
    for a in range(ref["k"]):
        m = X[labels == a].mean()
        key = (ref["gender"], ref["group"], d, a)
        row = names.get(key, {})
        arch = {
            "id": a, "share": float(np.mean(labels == a)), "n": int(np.sum(labels == a)),
            "name": row.get("name", ""), "draft": row.get("draft_name", ""), "description": row.get("description", ""),
            "volume": [{"label": VOLUME_TITLES.get(c, c), "value": round(float(m[c]), 2),
                        "avg": round(float(avg[c]), 2)} for c in vol],
            "blocks": [],
        }
        for block, cols in blocks.items():
            if block == "volume":
                continue
            arch["blocks"].append({"title": BLOCK_TITLES.get(block, block), "pass": block == "pass", "clusters": [
                {"col": c, "word": naming.strong_weak(str(words.get(c, c))), "share": round(float(m[c]) * 100, 1),
                 "avg": round(float(avg[c]) * 100, 1), "diff": round(float(m[c] - avg[c]) * 100, 1),
                 "place": places.get(c)} for c in cols]})
        if style is not None:
            arch["style"] = [float(v) for v in by_arch.loc[a, style["names"]]]
        ex = examples[examples["archetype"] == a].sort_values("confidence", ascending=False).head(N_EXAMPLES)
        arch["examples"] = [{"name": str(r["name"]) if pd.notna(r["name"]) else str(r["player_id"]),
                             "year": int(r["year"]), "minutes": int(round(r["minutes"])),
                             "confidence": round(float(r["confidence"]), 2)} for _, r in ex.iterrows()]
        archetypes.append(arch)
    return {"gender": ref["gender"], "group": ref["group"], "dimension": d, "rows": int(len(labels)),
            "style": style, "archetypes": archetypes}


def build(refs, data, words, path=VIEWER_PATH):
    """Write the viewer. words: {(gender, group): Series column -> plain words} (cluster_dictionary)."""
    table = naming.load_names()
    names = {(r["gender"], r["group"], r["dimension"], int(r["archetype_id"])): r for _, r in table.iterrows()}
    csv_columns = list(table.columns)
    panels = []
    for (g, grp, d), ref in refs.items():
        places = _cluster_places(data["cluster_definitions"], data["cluster_locations"], g, grp)
        panels.append(_panel(ref, words[(g, grp)], places, names, data["players"]))
    payload = {"panels": panels, "csv_columns": csv_columns,
               "csv_rows": json.loads(table.to_json(orient="records"))}
    html = TEMPLATE.replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Archetype viewer</title>
<style>
  :root { --ink:#1d2433; --muted:#5f6b7a; --line:#dde2e8; --bg:#f6f7f9; --card:#fff; --more:#c8423b; --less:#2f6db5;
          --accent:#1f5f99; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:var(--bg); }
  header { position:sticky; top:0; z-index:5; background:var(--card); border-bottom:1px solid var(--line);
           padding:12px 20px; display:flex; flex-wrap:wrap; gap:12px 20px; align-items:center; }
  h1 { font-size:17px; margin:0 12px 0 0; }
  label { color:var(--muted); font-size:13px; }
  select, button { font:inherit; padding:5px 8px; border:1px solid var(--line); border-radius:6px; background:#fff; }
  button { cursor:pointer; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  .progress { color:var(--muted); font-size:13px; margin-left:auto; }
  main { padding:16px 20px 40px; }
  .intro { color:var(--muted); max-width:1100px; margin:0 0 14px; }
  .legend { display:inline-flex; gap:14px; align-items:center; margin-left:6px; }
  .sw { display:inline-block; width:10px; height:10px; border-radius:50%; vertical-align:middle; margin-right:4px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(360px, 1fr)); gap:14px; align-items:start; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }
  .card h2 { font-size:15px; margin:0; display:flex; justify-content:space-between; gap:8px; }
  .meta { color:var(--muted); font-size:12.5px; margin:2px 0 8px; }
  .name { width:100%; font:inherit; font-weight:600; padding:7px 9px; border:1px solid #b9c3cf; border-radius:6px; }
  .name.edited { border-color:var(--accent); background:#f1f6fb; }
  .draft { color:var(--muted); font-size:12px; margin:4px 0 0; }
  h3 { font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin:14px 0 6px; }
  .vol { display:grid; grid-template-columns:150px 1fr 92px; gap:6px; align-items:center; font-size:13px; margin:3px 0; }
  .bar { position:relative; height:12px; background:#eef1f4; border-radius:3px; }
  .bar span { position:absolute; left:0; top:0; bottom:0; border-radius:3px; background:#7f8ea3; }
  .bar i { position:absolute; top:-3px; bottom:-3px; width:2px; background:var(--ink); }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .pos { color:var(--more); } .neg { color:var(--less); }
  svg.pitch { width:100%; height:auto; display:block; background:#f3f7f1; border-radius:6px; }
  .pitch-title { font-size:12.5px; margin:8px 0 3px; }
  ul.top { margin:4px 0 0; padding-left:18px; font-size:13px; }
  ul.top li { margin:1px 0; }
  table.ex, table.style { width:100%; border-collapse:collapse; font-size:12.5px; }
  table.ex td, table.style td, table.style th { padding:2px 4px; border-bottom:1px solid #eef1f4; }
  table.style th { text-align:left; color:var(--muted); font-weight:500; }
  .tip { position:fixed; pointer-events:none; background:#1d2433; color:#fff; font-size:12px; padding:6px 8px;
         border-radius:5px; max-width:300px; display:none; z-index:10; }
  details { margin-top:8px; font-size:12.5px; color:var(--muted); }
</style>
</head>
<body>
<header>
  <h1>Archetype viewer</h1>
  <label>Gender <select id="gender"></select></label>
  <label>Group <select id="group"></select></label>
  <label>Dimension <select id="dimension"></select></label>
  <button id="prev">&larr;</button><button id="next">&rarr;</button>
  <span class="progress" id="progress"></span>
  <button class="primary" id="download">Download CSV</button>
</header>
<main>
  <p class="intro">Every archetype of one gender &times; group &times; dimension, fit on 2021-2025 seasons with &ge; 270 minutes in the group.
    Pitches: attacking left to right, <b>strong side</b> (the player's own flank) on top. Dot size = the archetype's share of that event type;
    <span class="legend"><span><span class="sw" style="background:var(--more)"></span>more than the group</span>
    <span><span class="sw" style="background:var(--less)"></span>less than the group</span></span>.
    Hover a dot for its words. Names you type are kept in this browser; <b>Download CSV</b> saves them as <code>archetype_names.csv</code>.</p>
  <div class="grid" id="grid"></div>
</main>
<div class="tip" id="tip"></div>
<script>
const DATA = __DATA__;
const STORE = "archetype-names-v1";
const edits = JSON.parse(localStorage.getItem(STORE) || "{}");
const key = (p, a) => [p.gender, p.group, p.dimension, a.id].join("|");
const $ = id => document.getElementById(id);
const uniq = xs => [...new Set(xs)];
const GENDERS = uniq(DATA.panels.map(p => p.gender));
const GROUPS = uniq(DATA.panels.map(p => p.group)).sort();
const DIMS = ["offense", "defense", "passing"];
function fill(sel, values, label) { sel.innerHTML = values.map(v => `<option value="${v}">${label ? label(v) : v}</option>`).join(""); }
fill($("gender"), GENDERS, g => g === "female" ? "Women" : "Men");
fill($("group"), GROUPS);
fill($("dimension"), DIMS);
const order = [];
GENDERS.forEach(g => GROUPS.forEach(gr => DIMS.forEach(d => order.push([g, gr, d]))));

function esc(s) { return String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function color(diff) {
  const t = Math.max(-1, Math.min(1, diff / 12));
  const base = [226, 229, 233], more = [200, 66, 59], less = [47, 109, 181];
  const to = t >= 0 ? more : less, a = Math.abs(t);
  return `rgb(${base.map((b, i) => Math.round(b + (to[i] - b) * a)).join(",")})`;
}
function pitch(block) {
  const W = 315, H = 204, sx = x => x * W / 100, sy = y => y * H / 100;
  let s = `<svg class="pitch" viewBox="-4 -4 ${W + 8} ${H + 8}"><defs>` +
    `<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">` +
    `<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>` +
    `<g fill="none" stroke="#b8c7b4" stroke-width="1.2"><rect x="0" y="0" width="${W}" height="${H}"/>` +
    `<line x1="${W/2}" y1="0" x2="${W/2}" y2="${H}"/><circle cx="${W/2}" cy="${H/2}" r="${sy(13.4)}"/>` +
    `<rect x="0" y="${sy(19)}" width="${sx(16)}" height="${sy(62)}"/><rect x="${W - sx(16)}" y="${sy(19)}" width="${sx(16)}" height="${sy(62)}"/>` +
    `<rect x="0" y="${sy(37)}" width="${sx(6)}" height="${sy(26)}"/><rect x="${W - sx(6)}" y="${sy(37)}" width="${sx(6)}" height="${sy(26)}"/></g>` +
    `<text x="4" y="11" font-size="9" fill="#7d8b79">strong side</text><text x="4" y="${H - 4}" font-size="9" fill="#7d8b79">weak side</text>` +
    `<text x="${W - 4}" y="${H / 2 + 3}" font-size="9" fill="#7d8b79" text-anchor="end">attack &rarr;</text>`;
  const cl = block.clusters.filter(c => c.place).slice().sort((a, b) => Math.abs(a.diff) - Math.abs(b.diff));
  for (const c of cl) {
    const [x, y, ex, ey] = c.place, col = color(c.diff), r = 3 + Math.sqrt(c.share) * 2.6;
    const tip = esc(`${c.word}\n${c.share}% of the archetype's events (group ${c.avg}%), ${c.diff > 0 ? "+" : ""}${c.diff} pp`);
    if (block.pass && ex != null) {
      s += `<g data-tip="${tip}"><line x1="${sx(x)}" y1="${sy(y)}" x2="${sx(ex)}" y2="${sy(ey)}" stroke="${col}" ` +
           `stroke-width="${1 + c.share / 6}" marker-end="url(#ah)" opacity=".95"/>` +
           `<circle cx="${sx(x)}" cy="${sy(y)}" r="${Math.max(2.5, r / 2)}" fill="${col}" stroke="#fff"/></g>`;
    } else {
      s += `<circle data-tip="${tip}" cx="${sx(x)}" cy="${sy(y)}" r="${r}" fill="${col}" stroke="#fff" stroke-width="1"/>`;
    }
  }
  return s + "</svg>";
}
function volume(v) {
  const max = Math.max(v.value, v.avg) * 1.25 || 1, diff = v.avg ? (v.value / v.avg - 1) * 100 : 0;
  return `<div class="vol"><span>${esc(v.label)}</span><div class="bar"><span style="width:${v.value / max * 100}%"></span>` +
    `<i style="left:${v.avg / max * 100}%" title="group average ${v.avg}"></i></div>` +
    `<span class="num">${v.value.toFixed(1)}/90 <b class="${diff >= 0 ? "pos" : "neg"}">${diff >= 0 ? "+" : ""}${diff.toFixed(0)}%</b></span></div>`;
}
function topList(arch) {
  const all = arch.blocks.flatMap(b => b.clusters.map(c => ({...c, block: b.title})));
  const more = all.filter(c => c.diff > 0).sort((a, b) => b.diff - a.diff).slice(0, 4);
  const less = all.filter(c => c.diff < 0).sort((a, b) => a.diff - b.diff).slice(0, 3);
  const li = c => `<li><b class="${c.diff > 0 ? "pos" : "neg"}">${c.diff > 0 ? "+" : ""}${c.diff} pp</b> ${esc(c.word)} <span style="color:var(--muted)">(${esc(c.block.toLowerCase())})</span></li>`;
  return `<h3>Most above the group</h3><ul class="top">${more.map(li).join("") || "<li>nothing stands out</li>"}</ul>` +
         `<h3>Most below the group</h3><ul class="top">${less.map(li).join("")}</ul>`;
}
function styleTable(panel, arch) {
  if (!panel.style) return "";
  const rows = panel.style.names.map((n, i) => {
    const d = arch.style[i] - panel.style.avg[i];
    return `<tr><td>${esc(n)}</td><td class="num">${arch.style[i].toFixed(1)}%</td><td class="num">${panel.style.avg[i].toFixed(1)}%</td>` +
           `<td class="num ${d >= 0 ? "pos" : "neg"}">${d >= 0 ? "+" : ""}${d.toFixed(1)}</td></tr>`;
  }).join("");
  return `<h3>Pass style</h3><table class="style"><tr><th>style</th><th class="num">archetype</th><th class="num">group</th><th class="num">pp</th></tr>${rows}</table>`;
}
function render() {
  const g = $("gender").value, gr = $("group").value, d = $("dimension").value;
  const panel = DATA.panels.find(p => p.gender === g && p.group === gr && p.dimension === d);
  const idx = order.findIndex(o => o[0] === g && o[1] === gr && o[2] === d);
  $("progress").textContent = `${idx + 1} / ${order.length} · ${panel.rows.toLocaleString()} fit rows · ${Object.keys(edits).length} names edited`;
  $("grid").innerHTML = panel.archetypes.map(a => {
    const k = key(panel, a), val = edits[k] ?? a.name;
    return `<div class="card"><h2><span>Archetype ${a.id}</span><span style="color:var(--muted);font-weight:500">${(a.share * 100).toFixed(0)}% · ${a.n.toLocaleString()} rows</span></h2>` +
      `<input class="name ${edits[k] != null ? "edited" : ""}" data-key="${esc(k)}" value="${esc(val)}" placeholder="Name this archetype">` +
      `<p class="draft">Draft: ${esc(a.draft)}</p>` +
      `<h3>Per 90 vs group (line = group average)</h3>${a.volume.map(volume).join("")}` +
      a.blocks.map(b => `<div class="pitch-title">${esc(b.title)}</div>${pitch(b)}`).join("") +
      styleTable(panel, a) + topList(a) +
      `<h3>Most typical players</h3><table class="ex">${a.examples.map(e =>
        `<tr><td>${esc(e.name)}</td><td>${e.year}</td><td class="num">${e.minutes} min</td><td class="num">${e.confidence}</td></tr>`).join("")}</table>` +
      `<details><summary>Draft description</summary>${esc(a.description)}</details></div>`;
  }).join("");
}
$("grid").addEventListener("input", e => {
  if (!e.target.classList.contains("name")) return;
  edits[e.target.dataset.key] = e.target.value;
  e.target.classList.add("edited");
  localStorage.setItem(STORE, JSON.stringify(edits));
});
$("grid").addEventListener("change", render);
const tip = $("tip");
document.addEventListener("mousemove", e => {
  const t = e.target.closest && e.target.closest("[data-tip]");
  if (!t) { tip.style.display = "none"; return; }
  tip.innerHTML = esc(t.dataset.tip).replace(/\n/g, "<br>");
  tip.style.display = "block";
  tip.style.left = Math.min(e.clientX + 14, innerWidth - 320) + "px";
  tip.style.top = (e.clientY + 14) + "px";
});
["gender", "group", "dimension"].forEach(id => $(id).addEventListener("change", render));
function step(n) {
  const i = order.findIndex(o => o[0] === $("gender").value && o[1] === $("group").value && o[2] === $("dimension").value);
  const [g, gr, d] = order[(i + n + order.length) % order.length];
  $("gender").value = g; $("group").value = gr; $("dimension").value = d; render(); scrollTo(0, 0);
}
$("prev").onclick = () => step(-1); $("next").onclick = () => step(1);
$("download").onclick = () => {
  const cols = DATA.csv_columns;
  const cell = v => { v = v == null ? "" : String(v); return /[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v; };
  const lines = [cols.join(",")].concat(DATA.csv_rows.map(r => {
    const k = [r.gender, r.group, r.dimension, r.archetype_id].join("|");
    const row = {...r, name: edits[k] ?? r.name};
    return cols.map(c => cell(row[c])).join(",");
  }));
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], {type: "text/csv"}));
  const a = document.createElement("a"); a.href = url; a.download = "archetype_names.csv"; a.click();
  URL.revokeObjectURL(url);
};
render();
</script>
</body>
</html>
"""
