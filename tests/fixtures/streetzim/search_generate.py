#!/usr/bin/env python3
"""Regenerate mcpzim's streetzim search parity tables.

NEEDS A STREETZIM CHECKOUT. Not imported by any test: it writes two data
modules that the tests read as literal tables,

  tests/streetzim_search_parity_data.py
  swift/Tests/MCPZimKitTests/StreetzimSearchParityData.swift

Everything in them comes from streetzim itself:

* the writer (``cloud/search_shards.py``: ``norm``, ``words``,
  ``prefixes_for``, ``prefix_key``, ``sub_bucket_for_name``,
  ``split_records_recursive``; ``streetzim/zim_writer.py``: search pass 1
  ``_search_bucket`` and pass 2 ``_search_emit_chunks``) gives the fold, the
  words, the keys a name is filed under, the FNV buckets, and real
  ``search-data/`` files (manifest and leaves) for a small fixture region;
* the map viewer's own search code (``resources/viewer/src/index/
  300-search.js``, run under Node by ``viewer_oracle.mjs``) gives the leaves
  it reads for each query (``getPrefixes``, targeted and whole-prefix) and
  the results it ranks (``_szFormsContain``, ``scoreResults``), with the
  proximity factor held constant because a geocoder has no map view.

Run (paths are examples; STREETZIM defaults to /home/user/jasontitus/streetzim)::

    STREETZIM=/path/to/streetzim PYTHONPATH=/path/to/streetzim \\
        /path/to/venv-with-osmium/bin/python tests/fixtures/streetzim/search_generate.py

It needs streetzim's Python dependencies (``streetzim.zim_writer`` imports
osmium/numpy) and Node >= 18 on PATH (or NODE=...). It refuses to write when
the viewer and the writer disagree on a fold or a key, since the tables would
then have no single right answer.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STREETZIM = Path(os.environ.get("STREETZIM", "/home/user/jasontitus/streetzim"))
sys.path.insert(0, str(STREETZIM))

from cloud.search_shards import (  # noqa: E402
    WORD_RULES, norm, prefix_key, prefixes_for, record_names,
    split_records_recursive, sub_bucket_for_name, words)

# --------------------------------------------------------------------------
# Names: keys, fold, words, buckets
# --------------------------------------------------------------------------

NAMES = [
    # ASCII, digits, punctuation, short and empty
    "New York", "a", "", "x", "45 Broadway", "42nd Street", "7-Eleven", "_private",
    "St. Mary's Church", "O'Hare International Airport", "Washington National Cathedral",
    "The White House", "A Coruña", "L'Aquila", "I-95", "US 101", "(Old) Town", "#1 Cafe",
    "Rue de l'Église", "Mc Donald's",
    # leading whitespace and odd spaces
    " Leading Space", "  two spaces", " Nbsp Lead", "Tab\tName", "Name　Wide",
    # Latin-1 / accented / extended Latin
    "Zürich", "École Polytechnique", "Café São Paulo", "Montréal", "Ærøskøbing", "Łódź",
    "Straße", "Ñuñoa", "Øresund", "Đà Nẵng", "Hà Nội", "Ålesund", "Île-de-France",
    "Çanakkale", "Şanlıurfa", "Ǆemal", "ǅ", "ﬁnca", "Ｔｏｋｙｏ", "Kelvin",
    # decomposed input
    "Écouen", "Aéroport", "Ålesund", "Zürich",
    "Ửy ban nhân dân",
    # Turkish
    "İstanbul", "İzmir", "IĞDIR", "ısparta",
    # Greek
    "Αθήνα", "Ώρα", "ΟΔΟΣ ΕΡΜΟΥ", "Θεσσαλονίκη", "Ήπειρος", "άγιος",
    # Cyrillic
    "Москва", "Йошкар-Ола", "Ёлки", "Київ", "Ґрунт", "Подвесной мост",
    # CJK, kana, Hangul, compatibility forms
    "東京", "東京タワー", "北京大学", "ガソリンスタンド", "ぎんざ", "ｶﾞｿﾘﾝ", "パン屋",
    "서울특별시", "빌딩", "①番地", "Ⅻ",
    # Arabic, Persian, Hebrew
    "ابوظبي", "أحمد", "إمارة", "آمل", "القَاهِرَة", "شارع الملك فهد", "مَكَّة",
    "יְרוּשָׁלַיִם", "תל אביב",
    # marks of class 0 (word rule 1 vs 2)
    "कोलकाता", "เชียงใหม่", "พัทยา", "ที่10", "กรุงเทพ",
    # emoji
    "🍕 Pizza", "Pizza 🍕", "☕ Café", "🇺🇸 Embassy",
]


def name_rows() -> list[dict]:
    rows = []
    for n in NAMES:
        nn = norm(n)
        rows.append({
            "n": n,
            "fold": nn,
            "whole": prefix_key(nn[:2]),
            "words1": words(nn, 1),
            "words2": words(nn, 2),
            "keys1": sorted(prefixes_for(n, 1)),
            "keys2": sorted(prefixes_for(n, 2)),
            "fnv16": sub_bucket_for_name(n, 16),
            "fnv32": sub_bucket_for_name(n, 2 ** 32),
        })
    return rows


# --------------------------------------------------------------------------
# Fold over every code point Unicode 3.2 assigned, hashed per 256-block
# --------------------------------------------------------------------------

def fnv(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def fold_blocks() -> list[list[int]]:
    """[[block, count, fnv]]: per 256-code-point block, the FNV-1a of the
    folds (each followed by NUL) of the code points Unicode 3.2 assigned
    (stable across every engine since: decompositions, combining classes and
    case mappings of assigned characters do not change), skipping private
    use, surrogates and blocks whose every fold is the character itself."""
    old = unicodedata.ucd_3_2_0
    out = []
    for block in range(0x2FA00 >> 8):
        acc = bytearray()
        count = 0
        changed = False
        for c in range(block << 8, (block + 1) << 8):
            cat = old.category(chr(c))
            if cat in ("Cn", "Cs", "Co"):
                continue
            f = norm(chr(c))
            changed |= f != chr(c)
            acc += f.encode("utf-8") + b"\0"
            count += 1
        if count and changed:
            out.append([block, count, fnv(bytes(acc))])
    return out


# --------------------------------------------------------------------------
# A fixture region written by streetzim's own search passes
# --------------------------------------------------------------------------

def feat(name, t, lat, lon, s="", loc="", **kw):
    f = {"name": name, "type": t, "subtype": s, "lat": lat, "lon": lon, "location": loc}
    f.update(kw)
    return f


def features() -> list[dict]:
    F = []
    # A hot "ca": a city among POIs, streets and addresses of the same start.
    F += [feat("Caracas", "place", 10.48060, -66.90360, "city", "Distrito Capital"),
          feat("Caracas", "poi", 10.50000, -66.91000, "restaurant", "Chacao"),
          feat("Caracas Grill", "poi", 10.49000, -66.85000, "restaurant", "Chacao"),
          feat("Cara Mia", "poi", 10.47000, -66.88000, "cafe", "Chacao"),
          feat("Carabobo", "place", 10.16000, -68.00000, "town", "Carabobo"),
          feat("Café Caracas", "poi", 10.46000, -66.87000, "cafe", "Chacao"),
          feat("Casa Natal", "poi", 10.50500, -66.91400, "museum", "Caracas"),
          feat("Casa Cara", "poi", 10.50600, -66.91500, "hotel", "Caracas"),
          feat("Catedral de Caracas", "poi", 10.50630, -66.91450, "place_of_worship", "Caracas"),
          feat("Calle Real", "street", 10.49500, -66.85600, "residential", "Sabana Grande"),
          feat("Calle Caracas", "street", 10.40000, -66.80000, "residential", "Petare"),
          feat("Carrera 7", "street", 4.60000, -74.07000, "primary", "Bogotá"),
          feat("Caiçara", "place", -8.32000, -36.00000, "village", "Pernambuco"),
          feat("Ca", "poi", 10.11111, -66.11111, "shop", "Somewhere")]
    F += [feat(f"Carrera 7 # {n}-{n + 3}", "addr", 4.6 + n / 1000, -74.07, "", "Bogotá")
          for n in range(10, 40)]
    F += [feat(f"Calle {n}", "street", 10.3 + n / 1000, -66.8, "residential", "Petare")
          for n in range(1, 13)]
    F += [feat(f"Café {w}", "poi", 10.2 + i / 1000, -66.7, "cafe", "Chacao")
          for i, w in enumerate(["Amarillo", "Blanco", "Negro", "Rojo", "Verde",
                                 "Azul", "Gris", "Dorado"])]
    # A hot "st": hash-identical names, a university, streets, a station.
    F += [feat("Stanford University", "poi", 37.42750, -122.16970, "university", "Stanford"),
          feat("Stanford", "place", 37.42410, -122.16610, "town", "California"),
          feat("Stanford Shopping Center", "poi", 37.44330, -122.17130, "mall", "Palo Alto"),
          feat("Station Road", "street", 51.50000, -0.10000, "residential", "London"),
          feat("Stone Street", "street", 40.70420, -74.01040, "residential", "New York"),
          feat("St. Mary's Church", "poi", 51.51000, -0.11000, "place_of_worship", "London"),
          feat("Union Station", "poi", 38.89760, -77.00640, "station", "Washington"),
          feat("Washington National Cathedral", "poi", 38.93060, -77.07080,
               "place_of_worship", "Washington")]
    F += [feat("Starbucks", "poi", 37.40 + i / 100, -122.10 - i / 100, "cafe", "Palo Alto")
          for i in range(6)]
    F += [feat(f"Stevens Creek Trail {i}", "street", 37.38 + i / 100, -122.06, "path", "Mountain View")
          for i in range(10)]
    # Administrative areas and the place at an area's point.
    F += [feat("Arlington", "admin", 38.87900, -77.10680, "county", "Virginia",
               admin_level=6, alt=["Arlington County"], bbox=[-77.17, 38.83, -77.03, 38.93]),
          feat("Arlington", "poi", 38.88000, -77.10000, "shop", "Arlington"),
          feat("Alexandria", "admin", 38.80480, -77.04690, "city", "Virginia",
               admin_level=8, bbox=[-77.14, 38.79, -77.03, 38.85]),
          feat("Alexandria", "place", 38.80480, -77.04690, "city", "Virginia"),
          feat("Monaco", "admin", 43.73840, 7.42460, "country", "", admin_level=2),
          feat("Monaco", "place", 43.73840, 7.42460, "city", "Monaco")]
    # Other names: own script (nn), other languages (ln).
    F += [feat("Peking University", "poi", 39.99860, 116.30550, "university", "Beijing",
               name_native="北京大学"),
          feat("Geneva", "place", 46.20440, 6.14320, "city", "Genève", name_native="Genève",
               names={"de": "Genf", "it": "Ginevra", "fr": "Genève"}),
          feat("Glion", "place", 46.43300, 6.92600, "village", "Vaud"),
          feat("Ilanz", "place", 46.77300, 9.20400, "town", "Graubünden",
               names={"rm": "Glion", "de": "Ilanz"})]
    # Accents, decomposed names, scripts.
    F += [feat("Zürich HB", "poi", 47.37800, 8.54000, "station", "Zürich"),
          feat("Zürich", "place", 47.37690, 8.54170, "city", "Zürich"),
          feat("École Polytechnique", "poi", 48.71300, 2.21100, "university", "Palaiseau"),
          feat("Écouen", "place", 49.01900, 2.37800, "town", "Val-d'Oise"),
          feat("Montréal", "place", 45.50190, -73.56740, "city", "Québec"),
          feat("Aéroport de Nice", "airport", 43.66530, 7.21500, "international", "Nice"),
          feat("Ålesund", "place", 62.47220, 6.14950, "town", "Møre og Romsdal"),
          feat("Łódź", "place", 51.75920, 19.45600, "city", "Łódź"),
          feat("İstanbul", "place", 41.00820, 28.97840, "city", "İstanbul"),
          feat("Αθήνα", "place", 37.98380, 23.72750, "city", "Αττική"),
          feat("Йошкар-Ола", "place", 56.63440, 47.89990, "city", "Марий Эл"),
          feat("Москва", "place", 55.75580, 37.61730, "city", "Москва"),
          feat("서울특별시", "place", 37.56650, 126.97800, "city", "서울"),
          feat("ガソリンスタンド", "poi", 35.68000, 139.76000, "fuel", "東京"),
          feat("أحمد شوقي", "street", 30.04000, 31.23000, "residential", "القاهرة"),
          feat("آمل", "place", 36.46900, 52.35000, "city", "مازندران"),
          feat("เชียงใหม่", "place", 18.78830, 98.98530, "city", "เชียงใหม่"),
          feat("🍕 Pizza Place", "poi", 40.73000, -73.99000, "restaurant", "New York"),
          feat("A Coruña", "place", 43.36230, -8.41150, "city", "Galicia"),
          feat("Estadio A Coruña", "poi", 43.36860, -8.41720, "stadium", "A Coruña"),
          feat("45 Broadway", "addr", 40.70590, -74.01280, "", "New York")]
    # A hot ASCII prefix that starts with "u": the writer (and the viewer)
    # path such a prefix from its word's SECOND character, as for a
    # u<hex> prefix (`prefix.startswith("u")`).
    F += [feat(f"Union {w}", "poi", 38.9 + i / 1000, -77.0, "shop", "Washington")
          for i, w in enumerate(["Market", "Bank", "Hall", "Park", "Square", "Hotel",
                                 "Theatre", "Club", "Church", "Bakery", "Garage", "Mill",
                                 "Pier", "Plaza", "Row", "Court", "Gate", "Tower", "Yard",
                                 "Depot", "Forge", "Grove", "Inn", "Lodge"])]
    F += [feat("Unity Temple", "poi", 41.88800, -87.80000, "place_of_worship", "Oak Park"),
          feat("Uni Mensa", "poi", 47.37600, 8.54800, "restaurant", "Zürich")]
    # Food and drink around the antimeridian (Fiji): a chip shard whose
    # box crosses +-180 (w > e).
    F += [feat("Suva Curry House", "poi", -18.14160, 178.44150, "restaurant", "Suva"),
          feat("Taveuni Cafe", "poi", -16.80000, 179.99000, "cafe", "Taveuni"),
          feat("Rabi Kitchen", "poi", -16.80500, -179.98000, "restaurant", "Rabi"),
          feat("Levuka Bakery", "poi", -17.68300, 178.83900, "bakery", "Levuka")]
    # A hot CJK first character: many small siblings (range leaves).
    F += [feat("東京", "place", 35.68950, 139.69170, "city", "東京都"),
          feat("東京駅", "poi", 35.68120, 139.76710, "station", "千代田区"),
          feat("東京タワー", "poi", 35.65860, 139.74540, "attraction", "港区")]
    F += [feat("東" + ch + "公園", "park", 35.6 + i / 1000, 139.7, "park", "東京都")
          for i, ch in enumerate("一二三四五六七八九十山川町村橋")]
    return F


class _Item:
    def __init__(self, path, title, mime, data, compress=True, **_kw):
        self.path, self.data = path, data


class _Creator:
    def __init__(self):
        self.items: dict[str, bytes] = {}

    def add_item(self, it):
        self.items[it.path] = it.data


def written_fixture(split_mb: float, group: bool = True, feats=None) -> dict[str, str]:
    """search-data/ as streetzim writes it for features(): search pass 1
    over a features JSONL, then pass 2 with hot prefixes split at
    ``split_mb`` (tiny, so the fixture has character, tier, range and hash
    leaves)."""
    from streetzim import zim_writer as W
    import cloud.search_shards as SS
    saved = SS.GROUP_BYTES
    # group=False: the layout of every ZIM written before grouped siblings
    # (2026-10): char_split, no range tokens (Aggregator.leaves(group_bytes=0)).
    SS.GROUP_BYTES = saved if group else 0
    try:
        return _written(W, split_mb, feats if feats is not None else features())
    finally:
        SS.GROUP_BYTES = saved


def _written(W, split_mb: float, feats: list[dict]) -> dict[str, str]:
    import cloud.chip_shards as CS
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "search.jsonl"
        path.write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in feats),
                        encoding="utf-8")
        chunks = Path(td) / "chunks"
        chunks.mkdir()
        b = W._search_bucket(search_features_path=str(path), wikidata_data=None,
                             wiki_cross_refs=None, loc_lookup=None, _bundled_set=set(),
                             chunk_tmp=str(chunks), ln_languages=["de", "it", "fr", "rm"])
        c = _Creator()
        W._search_emit_chunks(c, _Item, split_hot_search_chunks_mb=split_mb,
                              chunk_tmp=b.chunk_tmp, chunk_counts=b.chunk_counts,
                              total_features=b.total_features)
        # Pass 2b, the category index and Find chips (--split-find-chips
        # --no-llm-bundle, as every production build), with the shard
        # sizes cut down so the chips and the place category are
        # geographic shards.
        saved = CS.plan_chip.__defaults__
        CS.plan_chip.__defaults__ = (600,)
        try:
            W._search_category_index(c, _Item, split_find_chips=True, no_llm_bundle=True,
                                     wiki_geo=None, cat_chunk_counts=b.cat_chunk_counts,
                                     cat_dir=b.cat_dir, cat_shards=b.cat_shards,
                                     CATEGORY_SHARD_MIN_BYTES=1200)
        finally:
            CS.plan_chip.__defaults__ = saved
    return {k: v.decode("utf-8") for k, v in sorted(c.items.items())
            if k.startswith(("search-data/", "category-index/"))}


def legacy_hash_fixture(tree: bool) -> dict[str, str]:
    """A pre-2026-09-16 hot prefix: FNV-1a name-hash leaves
    (``split_records_recursive``, what repackage_zim wrote) with no
    character paths and no word_rule. ``tree``: the shape 143 united-states
    prefixes shipped, ``sub_chunks[prefix] = []`` with the real fan-out one
    level down (docs/search-prefix-locality.md, "Manifest")."""
    recs = [{"n": f"Street {i}", "t": "street", "s": "residential", "a": 1 + i / 1000,
             "o": 2.0, "l": "Town"} for i in range(40)]
    recs += [{"n": "Stanford University", "t": "poi", "s": "university", "a": 37.4275,
              "o": -122.1697, "l": "Stanford"},
             {"n": "Stanford", "t": "place", "s": "town", "a": 37.4241, "o": -122.1661,
              "l": "California"},
             {"n": "Stone Street", "t": "street", "s": "residential", "a": 40.7042,
              "o": -74.0104, "l": "New York"}]
    leaves = split_records_recursive(recs, "st", threshold_bytes=600, n_buckets=16, max_depth=2)
    files = {f"search-data/{name}.json": data.decode("utf-8") for name, data, _ in leaves}
    chunks = {name: count for name, _, count in leaves}
    chunks["ne"] = 1
    files["search-data/ne.json"] = json.dumps(
        [{"n": "New York", "t": "place", "s": "city", "a": 40.7128, "o": -74.006, "l": "New York"}],
        separators=(",", ":"))
    names = sorted(name for name, _, _ in leaves)
    if tree:
        firsts = sorted({n.rsplit("-", 1)[0] for n in names if n.count("-") == 2})
        sub = {"st": []}
        for f in firsts:
            sub[f] = [n for n in names if n.startswith(f + "-")]
    else:
        sub = {"st": names}
    files["search-data/manifest.json"] = json.dumps(
        {"total": len(recs) + 1, "chunks": chunks, "sub_chunks": sub}, separators=(",", ":"))
    return dict(sorted(files.items()))


def only_keys(files: dict[str, str], keys: set[str]) -> dict[str, str]:
    """``files``' search-data restricted to the leaves of ``keys`` (the
    manifest pruned to match), to keep a writer-built fixture small: the
    queries run on it read no other key."""
    def key_of(leaf: str) -> str:
        return leaf.split("~", 1)[0].split("-", 1)[0]
    m = json.loads(files["search-data/manifest.json"])
    m["chunks"] = {k: v for k, v in m["chunks"].items() if key_of(k) in keys}
    for part in ("sub_chunks", "char_split", "char_ranges"):
        if part in m:
            m[part] = {k: v for k, v in m[part].items() if key_of(k) in keys}
            if not m[part]:
                del m[part]
    out = {"search-data/manifest.json": json.dumps(m, separators=(",", ":"))}
    for k, v in files.items():
        leaf = k[len("search-data/"):-len(".json")] if k.startswith("search-data/") else ""
        if leaf in m["chunks"]:
            out[k] = v
    return dict(sorted(out.items()))


def main_street_features() -> list[dict]:
    """Hundreds of POIs named "Main Street Deli N" and two streets named
    "Main Street": the exact-name streets are in tier s, read after the
    POIs' tier p, and must still rank first."""
    out = [feat(f"Main Street Deli {i}", "poi", 40 + i / 1000, -75.0, "shop", "PA") for i in range(210)]
    out += [feat("Main Street", "street", 41.0, -76.0, "residential", "Springfield"),
            feat("Main Street", "street", 41.5, -76.5, "residential", "Shelbyville")]
    return out


def germain_features() -> list[dict]:
    """Six "Main Street"s and a "Germain Street" among hot "st" names: the
    viewer reads all of "st" for the 2-character word "St" and lists
    Germain Street after the six exact names."""
    out = [feat("Main Street", "street", 41.0 + i / 100, -76.0, "residential", f"Town{i}") for i in range(6)]
    out += [feat("Germain Street", "street", 42.0, -77.0, "residential", "Halifax")]
    out += [feat(f"Stone Road {i}", "street", 40 + i / 1000, -70.0, "residential", "X") for i in range(80)]
    out += [feat(f"Station {i}", "poi", 40 + i / 1000, -71.0, "station", "X") for i in range(80)]
    out += [feat(f"Market {i}", "poi", 40 + i / 1000, -72.0, "shop", "X") for i in range(80)]
    return out


def admin_order_features() -> list[dict]:
    """Places followed by the administrative areas at their name and point,
    the order a real build writes them (admin areas are appended last)."""
    return [feat("Monaco", "place", 43.7384, 7.4246, "city", ""),
            feat("Monaco", "admin", 43.7384, 7.4246, "country", "", admin_level=2),
            feat("Zeta", "place", 1.0, 1.0, "town", "Q"),
            feat("Zeta", "admin", 1.0, 1.0, "city", "Q", admin_level=8),
            feat("Zeta", "admin", 2.0, 2.0, "city", "Q", admin_level=8),
            feat("Zeta", "place", 2.0, 2.0, "town", "Q")]


def arena_features() -> list[dict]:
    """A query ("arac") whose word target finds no records but whose
    whole-prefix re-read finds a mid-word match (Caracas Arena)."""
    out = [feat(f"Arlington {i}", "street", 38 + i / 1000, -77.0, "residential", "VA") for i in range(60)]
    out += [feat(f"Arbor {i}", "poi", 38 + i / 1000, -78.0, "shop", "VA") for i in range(60)]
    out += [feat("Caracas Arena", "poi", 10.5, -66.9, "stadium", "Caracas")]
    out += [feat(f"Cafe {i}", "poi", 10 + i / 1000, -66.0, "cafe", "X") for i in range(60)]
    return out


def rue_features() -> list[dict]:
    """Hundreds of "Rue <x>" streets and one "Rue de la Paix": under a tight
    budget the whole query's group (the most precise) must be read first."""
    import random
    rnd = random.Random(5)
    out = []
    for i in range(400):
        w = "".join(rnd.choice("bcdfghjklmnprstvz") + rnd.choice("aeiou") for _ in range(3))
        out.append(feat(f"Rue {w.capitalize()}", "street", 48 + i / 1e4, 2.3, "residential", "Paris"))
    out += [feat("Rue de la Paix", "street", 48.869, 2.331, "residential", "Paris")]
    return out


def legacy_two_keys() -> dict[str, str]:
    """Old hash fan-outs of two keys ("ma", "st") with "Main Street" in both
    and "Germain Street" only under "st" and its own "ge"."""
    def rec(n, a, o):
        return {"n": n, "t": "street", "s": "residential", "a": a, "o": o, "l": "Town"}
    ma = [rec("Main Street", 41 + i / 100, -76.0) for i in range(6)] + [rec(f"Maple {i}", 1 + i / 1000, 2.0) for i in range(40)]
    st = ([rec("Main Street", 41 + i / 100, -76.0) for i in range(6)] + [rec("Germain Street", 42.0, -77.0)]
          + [rec(f"Stone {i}", 3 + i / 1000, 2.0) for i in range(40)])
    files, chunks, sub = {}, {}, {}
    for key, recs in (("ma", ma), ("st", st)):
        leaves = split_records_recursive(recs, key, threshold_bytes=600, n_buckets=16, max_depth=2)
        for name, data, cnt in leaves:
            files[f"search-data/{name}.json"] = data.decode("utf-8")
            chunks[name] = cnt
        sub[key] = sorted(n for n, _, _ in leaves)
    files["search-data/ge.json"] = json.dumps([rec("Germain Street", 42.0, -77.0)], separators=(",", ":"))
    chunks["ge"] = 1
    files["search-data/manifest.json"] = json.dumps(
        {"total": len(ma) + len(st) - 6, "chunks": chunks, "sub_chunks": sub}, separators=(",", ":"))
    return dict(sorted(files.items()))


def deep_features() -> list[dict]:
    """Enough distinct street names under one character leaf that its hash
    split goes two levels deep (every first-level bucket split again)."""
    return ([feat(f"Carrera Siete {i}", "street", 4 + i / 1000, -74.0, "residential", "Bogotá")
             for i in range(900)]
            + [feat("Casa Grande", "poi", 4.6, -74.1, "shop", "Bogotá")])


def rule1_fixture() -> dict[str, str]:
    """A word-rule-1 ZIM (no ``word_rule``: every ZIM before 2026-10),
    small enough to have no split: Thai/Devanagari names keyed under their
    rule-1 fragments too."""
    recs = [{"n": "เชียงใหม่", "t": "place", "s": "city", "a": 18.7883, "o": 98.9853, "l": ""},
            {"n": "พัทยา", "t": "place", "s": "city", "a": 12.9236, "o": 100.8825, "l": ""},
            {"n": "कोलकाता", "t": "place", "s": "city", "a": 22.5726, "o": 88.3639, "l": ""},
            {"n": "Bangkok", "t": "place", "s": "city", "a": 13.7563, "o": 100.5018, "l": ""}]
    by: dict[str, list] = {}
    for r in recs:
        for k in sorted(prefixes_for(r["n"], 1)):
            by.setdefault(k, []).append(r)
    files = {f"search-data/{k}.json": json.dumps(v, ensure_ascii=False, separators=(",", ":"))
             for k, v in by.items()}
    files["search-data/manifest.json"] = json.dumps(
        {"total": len(recs), "chunks": {k: len(v) for k, v in sorted(by.items())}},
        separators=(",", ":"))
    return dict(sorted(files.items()))


QUERIES = {
    "current": [
        "Union Market", "union", "Unity", "Uni Mensa", "Caracas CA", "Catedral de Caracas",
        "Stanford CA", "St Mary", "Ca",
        "Caracas", "caracas", "CARACAS", "Cara", "Car", "Caiçara", "Caicara", "Casa",
        "Catedral", "Café", "Cafe Negro", "Calle", "Calle 7", "Carrera 7 # 21",
        "Stanford", "Stanford University", "stanford university", "Starbucks",
        "Stevens Creek", "Stone Street", "St. Mary's", "Union Station", "Cathedral",
        "National Cathedral", "Arlington", "Arlington County", "County of Arlington",
        "Alexandria", "City of Alexandria", "Alexandria city", "Monaco",
        "北京大学", "Peking", "Genf", "Ginevra", "Genève", "Geneve", "Glion",
        "Zurich", "Zürich", "zuerich", "Zürich HB", "École", "Ecole Polytechnique",
        "Écouen", "Ecouen", "Montreal", "Aeroport", "Aéroport de Nice", "Alesund",
        "Lodz", "Łódź", "Istanbul", "İstanbul", "ISTANBUL", "Αθήνα", "ΑΘΗΝΑ", "Αθηνα",
        "Йошкар-Ола", "йошкар", "Москва", "서울", "서울특별시", "ガソリン", "ｶﾞｿﾘﾝ",
        "أحمد", "احمد شوقي", "آمل", "امل", "เชียงใหม่", "Pizza", "🍕 Pizza",
        "A Coruña", "Coruña", "45 Broadway", "Broadway", "東京", "東京タワー", "東山公園",
        "東公園", "Nowhere", "Zz",
    ],
    "nogroup": ["Caracas", "Car", "Casa", "Catedral", "Calle 7", "Stanford University",
                "Starbucks", "Cathedral", "東京タワー", "東山公園", "Zz"],
    "legacy_flat": ["Stanford University", "stanford", "Stone Street", "Street 17", "New York"],
    "legacy_tree": ["Stanford University", "stanford", "Stone Street", "Street 17", "New York"],
    "rule1": ["เชียงใหม่", "พัทยา", "कोलकाता", "Bangkok", "ยงใหม"],
    "mainstreet": ["Main Street", "main street", "Main Street Deli 7"],
    "deep": ["Carrera Siete", "Carrera Siete 15", "Casa Grande"],
    "germain": ["Main St", "main st", "Main Street"],
    "adminorder": ["Monaco", "Zeta"],
    "arena": ["arac", "Arac", "carac"],
    "rue": ["Rue de la Paix", "rue de la paix", "Paix"],
    "legacy_two": ["Main Street", "main street", "Germain"],
}


# near_places probes: (lat, lon, radius km). Caracas, Palo Alto, either side
# of the antimeridian in Fiji, Washington, and the open sea.
CHIP_CASES = [[10.48, -66.90, 5.0], [37.43, -122.15, 10.0], [-16.80, 179.995, 20.0],
              [-16.80, -179.99, 5.0], [-18.10, 178.40, 30.0], [38.90, -77.00, 2.0],
              [0.0, 0.0, 50.0]]


def oracle(fixtures: dict[str, dict[str, str]]) -> dict:
    req = {"names": NAMES, "fixtures": {k: {"files": v, "queries": QUERIES[k]}
                                         for k, v in fixtures.items()},
           "chips": {"files": fixtures["current"], "cases": CHIP_CASES}}
    node = os.environ.get("NODE", "node")
    env = dict(os.environ, STREETZIM=str(STREETZIM))
    out = subprocess.run([node, str(HERE / "viewer_oracle.mjs")], input=json.dumps(req),
                         capture_output=True, text=True, env=env, check=True)
    return json.loads(out.stdout)


def check_agreement(rows: list[dict], viewer: list[dict]) -> None:
    """The viewer must fold, split and key exactly as the writer did, or
    the tables would have two answers."""
    bad = []
    for r, v in zip(rows, viewer):
        if r["fold"] != v["fold"]:
            bad.append(f"fold {r['n']!r}: writer {r['fold']!r} viewer {v['fold']!r}")
        if [w for w in r["words2"] if len(w) >= 2] != v["words2"]:
            bad.append(f"words {r['n']!r}: writer {r['words2']} viewer {v['words2']}")
        # The viewer asks for the keys of words of 2+ code points and of the
        # whole query; the writer files under exactly those.
        if r["n"].strip() and r["keys2"] != v["keys2"]:
            bad.append(f"keys {r['n']!r}: writer {r['keys2']} viewer {v['keys2']}")
    if bad:
        raise SystemExit("viewer and writer disagree:\n  " + "\n  ".join(bad))


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

HEADER = ("Generated by tests/fixtures/streetzim/search_generate.py from streetzim "
          "{rev} (writer cloud/search_shards.py + streetzim/zim_writer.py, viewer "
          "resources/viewer/src/index/300-search.js). Do not edit; regenerate.")


def swift_str(s: str) -> str:
    """A Swift string literal; everything non-ASCII or special as \\u{...}
    so the source file stays plain ASCII."""
    out = []
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif 0x20 <= o < 0x7F:
            out.append(ch)
        else:
            out.append("\\u{%x}" % o)
    return '"' + "".join(out) + '"'


def swift_val(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return swift_str(v)
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(swift_val(x) for x in v) + "]"
    raise TypeError(type(v))


def py_str(s: str) -> str:
    return ascii(s)


def py_val(v) -> str:
    """A Python literal, ASCII only (astral characters as \\U escapes)."""
    if isinstance(v, (bool, int, float)):
        return repr(v)
    if isinstance(v, str):
        return ascii(v)
    if isinstance(v, list):
        return "[" + ", ".join(py_val(x) for x in v) + "]"
    raise TypeError(type(v))


def render_python(data: dict) -> str:
    lines = ['"""' + HEADER.format(rev=data["rev"]) + '"""', "", "# fmt: off", ""]
    lines.append("# [name, fold, whole-name key, words rule 1, words rule 2, keys rule 1, keys rule 2, fnv mod 16, fnv 32]")
    lines.append("NAMES = [")
    for r in data["names"]:
        lines.append("    [" + ", ".join(py_val(r[k]) for k in
                                         ("n", "fold", "whole", "words1", "words2", "keys1",
                                          "keys2", "fnv16", "fnv32")) + "],")
    lines.append("]")
    lines.append("")
    lines.append("# [block (code point >> 8), code points, FNV-1a of their NUL-terminated folds]")
    lines.append("FOLD_BLOCKS = [")
    for i in range(0, len(data["blocks"]), 6):
        lines.append("    " + " ".join(py_val(b) + "," for b in data["blocks"][i:i + 6]))
    lines.append("]")
    lines.append("")
    lines.append("# search-data/ files per fixture, as streetzim wrote them")
    lines.append("FIXTURES = {")
    for fid, files in data["fixtures"].items():
        lines.append(f"    {py_str(fid)}: {{")
        for p, text in files.items():
            lines.append(f"        {py_str(p)}: {py_str(text)},")
        lines.append("    },")
    lines.append("}")
    lines.append("")
    lines.append("# per fixture: [query, targeted, leaves read, whole-prefix leaves, fell back,")
    lines.append("#               results [[n, t, a, o, text score], ...],")
    lines.append("#               real viewer's leaves and results where they differ (else None)]")
    lines.append("# from the viewer with every hash ancestor registered (viewer_oracle.mjs)")
    lines.append("QUERIES = {")
    for fid, rows in data["queries"].items():
        lines.append(f"    {py_str(fid)}: [")
        for q in rows:
            lines.append("        [" + ", ".join(py_val(q[k]) for k in
                                                 ("q", "targeted", "leaves", "wholeLeaves",
                                                  "fellBack", "results")) + ", "
                         + ("None" if "realLeaves" not in q else py_val(q["realLeaves"])) + ", "
                         + ("None" if "realResults" not in q else py_val(q["realResults"])) + "],")
        lines.append("    ],")
    lines.append("}")
    lines.append("")
    lines.append("# near_places probes on the current fixture's category-index: [lat, lon, km,")
    lines.append("#   {file base: [geo shards within km (None: not geo-sharded), names within km]}]")
    lines.append("CHIP_CASES = [")
    for c in data["chips"]:
        ents = ", ".join(f"{py_str(k)}: [{'None' if v['shards'] is None else py_val(v['shards'])}, {py_val(v['near'])}]"
                         for k, v in sorted(c["entries"].items()))
        lines.append(f"    [{c['lat']!r}, {c['lon']!r}, {c['km']!r}, {{{ents}}}],")
    lines.append("]")
    lines.append("# fmt: on")
    return "\n".join(lines) + "\n"


def render_swift(data: dict) -> str:
    L = ["// " + HEADER.format(rev=data["rev"]), "// swiftlint:disable all", "",
         "@testable import MCPZimKit", "",
         "enum StreetzimSearchParityData {"]
    L.append("    struct Name { let n, fold, whole: String; let words1, words2, keys1, keys2: [String]; let fnv16: Int; let fnv32: UInt32 }")
    L.append("    struct Query { let q: String; let targeted: Bool; let leaves, wholeLeaves: [String]; let fellBack: Bool; let results: [Result]; var realLeaves: [String]? = nil; var realResults: [Result]? = nil }")
    L.append("    struct Result { let n, t: String; let a, o: Double; let score: Int }")
    L.append("    struct ChipCase { let lat, lon, km: Double; let entries: [String: (shards: [String]?, near: [String])] }")
    L.append("")
    L.append("    static let names: [Name] = [")
    for r in data["names"]:
        L.append("        Name(n: %s, fold: %s, whole: %s, words1: %s, words2: %s, keys1: %s, keys2: %s, fnv16: %d, fnv32: %d)," % (
            swift_val(r["n"]), swift_val(r["fold"]), swift_val(r["whole"]), swift_val(r["words1"]),
            swift_val(r["words2"]), swift_val(r["keys1"]), swift_val(r["keys2"]), r["fnv16"], r["fnv32"]))
    L.append("    ]")
    L.append("")
    L.append("    /// [block (code point >> 8), code points, FNV-1a of their NUL-terminated folds]")
    L.append("    static let foldBlocks: [[UInt32]] = [")
    for i in range(0, len(data["blocks"]), 6):
        L.append("        " + " ".join(swift_val(b) + "," for b in data["blocks"][i:i + 6]))
    L.append("    ]")
    L.append("")
    L.append("    /// search-data/ files per fixture, as streetzim wrote them")
    L.append("    static let fixtures: [String: [String: String]] = [")
    for fid, files in data["fixtures"].items():
        L.append(f"        {swift_str(fid)}: [")
        for p, text in files.items():
            L.append(f"            {swift_str(p)}: {swift_str(text)},")
        L.append("        ],")
    L.append("    ]")
    L.append("")
    L.append("    /// What the viewer reads and ranks for each query")
    L.append("    static let queries: [String: [Query]] = [")
    for fid, rows in data["queries"].items():
        L.append(f"        {swift_str(fid)}: [")
        for q in rows:
            res = ", ".join("Result(n: %s, t: %s, a: %r, o: %r, score: %d)" % (
                swift_str(r[0]), swift_str(r[1]), float(r[2]), float(r[3]), r[4]) for r in q["results"])
            real = ""
            if "realLeaves" in q:
                rres = ", ".join("Result(n: %s, t: %s, a: %r, o: %r, score: %d)" % (
                    swift_str(r[0]), swift_str(r[1]), float(r[2]), float(r[3]), r[4]) for r in q["realResults"])
                real = ", realLeaves: %s, realResults: [%s]" % (swift_val(q["realLeaves"]), rres)
            L.append("            Query(q: %s, targeted: %s, leaves: %s, wholeLeaves: %s, fellBack: %s, results: [%s]%s)," % (
                swift_str(q["q"]), swift_val(q["targeted"]), swift_val(q["leaves"]),
                swift_val(q["wholeLeaves"]), swift_val(q["fellBack"]), res, real))
        L.append("        ],")
    L.append("    ]")
    L.append("")
    L.append("    /// near_places probes on the current fixture's category-index")
    L.append("    static let chipCases: [ChipCase] = [")
    for c in data["chips"]:
        ents = ", ".join("%s: (shards: %s, near: %s)" % (
            swift_str(k), "nil" if v["shards"] is None else swift_val(v["shards"]), swift_val(v["near"]))
            for k, v in sorted(c["entries"].items()))
        L.append("        ChipCase(lat: %r, lon: %r, km: %r, entries: [%s])," % (
            float(c["lat"]), float(c["lon"]), float(c["km"]), ents))
    L.append("    ]")
    L.append("}")
    return "\n".join(L) + "\n"


def main() -> None:
    rev = subprocess.run(["git", "-C", str(STREETZIM), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "unknown"
    assert WORD_RULES == (1, 2), WORD_RULES
    rows = name_rows()
    fixtures = {
        "current": written_fixture(split_mb=0.0015),
        "nogroup": {k: v for k, v in written_fixture(split_mb=0.0015, group=False).items()
                    if k.startswith("search-data/")},
        "legacy_flat": legacy_hash_fixture(tree=False),
        "legacy_tree": legacy_hash_fixture(tree=True),
        "rule1": rule1_fixture(),
        "mainstreet": only_keys(written_fixture(split_mb=0.01, feats=main_street_features()), {"ma", "st"}),
        "deep": only_keys(written_fixture(split_mb=0.004, feats=deep_features()), {"ca"}),
        "germain": only_keys(written_fixture(split_mb=0.004, feats=germain_features()), {"ma", "st"}),
        "adminorder": {k: v for k, v in written_fixture(split_mb=0.004, feats=admin_order_features()).items()
                       if k.startswith("search-data/")},
        "arena": only_keys(written_fixture(split_mb=0.004, feats=arena_features()), {"ar", "ca"}),
        "rue": only_keys(written_fixture(split_mb=0.004, feats=rue_features()), {"ru", "pa", "de", "la"}),
        "legacy_two": legacy_two_keys(),
    }
    ans = oracle(fixtures)
    check_agreement(rows, ans["names"])
    data = {"rev": rev, "names": rows, "blocks": fold_blocks(), "fixtures": fixtures,
            "queries": ans["fixtures"], "chips": ans["chips"]}
    (ROOT / "tests" / "streetzim_search_parity_data.py").write_text(render_python(data), encoding="utf-8")
    (ROOT / "swift" / "Tests" / "MCPZimKitTests" / "StreetzimSearchParityData.swift").write_text(
        render_swift(data), encoding="utf-8")
    deep = [r["q"] for r in ans["fixtures"]["deep"] if "realLeaves" in r]
    if not deep:
        raise SystemExit("the deep fixture no longer shows the viewer's two-level hash gap")
    print("real viewer reads less (two-level hash split) for:", deep,
          "elsewhere:", [(f, r["q"]) for f, rows_ in ans["fixtures"].items() if f != "deep"
                         for r in rows_ if "realLeaves" in r])
    m = json.loads(fixtures["current"]["search-data/manifest.json"])
    print(f"streetzim {rev}: {len(rows)} names, {len(data['blocks'])} fold blocks, "
          f"current fixture {len(fixtures['current'])} files "
          f"(sub_chunks {sorted(m.get('sub_chunks', {}))}, char_split {sorted(m.get('char_split', {}))}, "
          f"char_ranges {sorted(m.get('char_ranges', {}))})")


if __name__ == "__main__":
    main()
