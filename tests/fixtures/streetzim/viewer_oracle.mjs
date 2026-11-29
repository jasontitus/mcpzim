// Oracle half of search_generate.py: runs streetzim's OWN map-viewer search
// code (resources/viewer/src/index/300-search.js) under Node and prints what
// it computes, so mcpzim's parity tables come from the reader streetzim ships
// rather than from a re-implementation.
//
// Needs a streetzim checkout (STREETZIM env, default
// /home/user/jasontitus/streetzim) and Node >= 18. Not used by any test:
// search_generate.py calls it and embeds the answers as literal tables.
//
//   node viewer_oracle.mjs < request.json > answer.json
//
// request: {"names": [...], "fixtures": {id: {"files": {path: text}},
//           "queries": [...]}}
import fs from 'node:fs';

const SZ = process.env.STREETZIM || '/home/user/jasontitus/streetzim';
const REAL_SRC = fs.readFileSync(`${SZ}/resources/viewer/src/index/300-search.js`, 'utf8');
// mcpzim deliberately resolves a character leaf whose hash split went two
// levels deep (`ca~r~e~s-3-a`, no `ca~r~e~s-3` chunk): the viewer's
// _hashParents registers only a chunk's immediate parent, so its
// resolveLeaf finds nothing there. The tables use this patched viewer (every
// ancestor registered) and record where the real one reads less
// (`realLeaves` / `realResults`).
const DEEP_FROM = "var cut = k.lastIndexOf('-');\n        if (cut > 0) parents[k.slice(0, cut)] = 1;";
const DEEP_TO = "for (var cut = k.indexOf('-'); cut > 0; cut = k.indexOf('-', cut + 1)) parents[k.slice(0, cut)] = 1;";
if (!REAL_SRC.includes(DEEP_FROM)) throw new Error('viewer _hashParents changed: revisit the deep-hash patch');
const PATCHED_SRC = REAL_SRC.replace(DEEP_FROM, DEEP_TO);
let SRC = PATCHED_SRC;
const CHIP_SRC = fs.readFileSync(`${SZ}/resources/viewer/src/index/230-chip-shards.js`, 'utf8');

function block(name, src = SRC) {
  const a = src.indexOf(`// BEGIN ${name}`);
  const b = src.indexOf(`// END ${name}`);
  if (a < 0 || b < a) throw new Error(`no ${name} block`);
  return src.slice(a, b);
}

// The source text of a function nested in initSearch (getPrefixes,
// scoreResults), by brace matching. Their bodies hold no braces inside
// strings or regex literals, which the counter would miscount; the
// generator checks the extracted text compiles.
function nested(name) {
  const head = `function ${name}(`;
  const a = SRC.indexOf(head);
  if (a < 0) throw new Error(`no ${name} in 300-search.js`);
  let i = SRC.indexOf('{', a), depth = 0;
  for (; i < SRC.length; i++) {
    const c = SRC[i];
    if (c === '/' && SRC[i + 1] === '/') { i = SRC.indexOf('\n', i); continue; }
    if (c === "'" || c === '"') { const q = c; i++; while (SRC[i] !== q) { if (SRC[i] === '\\') i++; i++; } continue; }
    if (c === '{') depth++;
    else if (c === '}' && --depth === 0) return SRC.slice(a, i + 1);
  }
  throw new Error(`unbalanced ${name}`);
}

function bodyOf() { return [
  // Globals the blocks touch: a visitor who reads no language of `ln`
  // (mcpzim answers an LLM, not a browser), and a Math whose exp() is 1 so
  // scoreResults' proximity factor is the same 10x for every record -- the
  // geocoder has no map view, so only the text score orders results.
  'var navigator = { languages: [] };',
  'var SZ_LANG2, SZ_UI_LANG, SZ_UI_ASKED;',
  'function szT(k, d) { return d; } function szLtr(s) { return s; }',
  'var Math = Object.create(globalThis.Math); Math.exp = function () { return 1; };',
  block('proximity-label'),
  block('admin-search'),
  block('search-shards'),
  'var manifest = null; var normalizeText = SEARCH_SHARDS.fold;',
  'var map = { getCenter: function () { return { lat: 0, lng: 0 }; },',
  '            getBounds: function () { return { getNorth: function () { return 1; }, getSouth: function () { return 0; },',
  '                                              getEast: function () { return 1; }, getWest: function () { return 0; } }; } };',
  nested('getPrefixes'),
  nested('scoreResults'),
  // keyFor is local to getPrefixes; expose the same text on its own.
  nested('keyFor'),
  'return { S: SEARCH_SHARDS, keyFor: keyFor, getPrefixes: getPrefixes, scoreResults: scoreResults,',
  '  formsContain: _szFormsContain, setManifest: function (m) { manifest = m; } };',
].join('\n'); }
const V = new Function(bodyOf())();
SRC = REAL_SRC;
const VR = new Function(bodyOf())();
SRC = PATCHED_SRC;

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = { names: [], fixtures: {} };

for (const n of req.names) {
  const f = V.S.fold(n);
  const row = { n, fold: f, words1: V.S.words(f, null), words2: V.S.words(f, { word_rule: 2 }) };
  row.whole = V.keyFor(f.replace(/\s/g, '_'));
  row.keys2 = Array.from(new Set(row.words2.map(V.keyFor).concat([row.whole]))).sort();
  out.names.push(row);
}

// streamFilterChunks without the network: leaves read in order, the same
// per-record filter (addresses only for a query with a digit).
function stream(files, leaves, query, V) {
  const qNorm = V.S.fold(query || '');
  const includeAddrs = /\d/.test(qNorm);
  const got = [];
  for (const leaf of leaves) {
    const text = files[`search-data/${leaf}.json`];
    if (text === undefined) continue;
    for (const rec of JSON.parse(text)) {
      if (!rec || !rec.n) continue;
      if (!includeAddrs && rec.t === 'addr') continue;
      if (qNorm && !V.formsContain(rec, qNorm, V.S.fold)) continue;
      got.push(rec);
    }
  }
  return got;
}

// doSearchWords: the targeted leaves, and the whole prefixes when they give
// fewer than 5 results.
function search(V, files, q) {
  const targeted = V.getPrefixes(q);
  const whole = V.getPrefixes(q, { noTargeting: true });
  // doSearchWords renders "no results" at once when getPrefixes names no
  // leaf at all (a typed path no declared path covers): no re-read.
  let scored = targeted.length ? V.scoreResults(stream(files, targeted, q, V), q) : [];
  let fellBack = false;
  if (targeted.length && scored.length < 5 && targeted.targeted) {
    scored = V.scoreResults(stream(files, whole, q, V), q);
    fellBack = true;
  }
  return {
    targeted: targeted.targeted, leaves: Array.from(targeted), wholeLeaves: Array.from(whole), fellBack,
    results: scored.map((m) => [m.item.n, m.item.t, m.item.a, m.item.o, Math.round(m.score / 10)]),
  };
}

for (const [id, fx] of Object.entries(req.fixtures)) {
  const files = fx.files;
  const rows = [];
  for (const q of fx.queries) {
    // A fresh manifest object per viewer and query (the viewer caches
    // _hashParents on it); records are re-parsed per query (they cache
    // their forms).
    V.setManifest(JSON.parse(files['search-data/manifest.json']));
    const row = Object.assign({ q }, search(V, files, q));
    VR.setManifest(JSON.parse(files['search-data/manifest.json']));
    const real = search(VR, files, q);
    if (JSON.stringify(real.leaves) !== JSON.stringify(row.leaves)
        || JSON.stringify(real.results) !== JSON.stringify(row.results)) {
      row.realLeaves = real.leaves;
      row.realResults = real.results;
    }
    rows.push(row);
  }
  out.fixtures[id] = rows;
}

// Find chips and sharded categories (CHIP_SHARDS, 230-chip-shards.js): for
// a point and radius, the geo shards whose great-circle lower bound is
// within the radius, and the records of the whole chip within it.
const CS = new Function(block('chip-shards', CHIP_SRC) + '; return CHIP_SHARDS;')();
out.chips = [];
if (req.chips) {
  const files = req.chips.files;
  const cat = JSON.parse(files['category-index/manifest.json']);
  const entries = [];
  for (const [id, meta] of Object.entries(cat.chips || {})) entries.push(['chip-' + id, meta]);
  for (const [slug, meta] of Object.entries(cat.category_shards || {})) entries.push([slug, meta]);
  for (const [lat, lon, km] of req.chips.cases) {
    const row = { lat, lon, km, entries: {} };
    for (const [base, meta] of entries) {
      let shards = null;
      let paths;
      if (CS.isGeo(meta)) {
        shards = [];
        meta.shards.forEach((r, i) => {
          if (r[0] === null) return;
          if (CS._test.boxLowerBoundKm(lat, lon, r[0], r[1], r[2], r[3]) <= km) shards.push(meta.sub_chunks[i]);
        });
        paths = meta.sub_chunks.map((x) => `category-index/${base}-${x}.json`);
      } else if (Array.isArray(meta.sub_chunks) && meta.sub_chunks.length) {
        paths = meta.sub_chunks.map((x) => `category-index/${base}-${x}.json`);
      } else {
        paths = [`category-index/${base}.json`];
      }
      const near = [];
      for (const p of paths) {
        for (const r of JSON.parse(files[p] || '[]')) {
          if (typeof r.a === 'number' && typeof r.o === 'number' && CS.distKm(lat, lon, r.a, r.o) <= km) near.push(r.n);
        }
      }
      row.entries[base] = { shards, near: near.sort() };
    }
    out.chips.push(row);
  }
}
process.stdout.write(JSON.stringify(out));
