"""Parity with streetzim's search, from tables streetzim itself produced.

``tests/streetzim_search_parity_data.py`` is written by
``tests/fixtures/streetzim/search_generate.py`` (which needs a streetzim
checkout) from the writer (``cloud/search_shards.py``,
``streetzim/zim_writer.py`` search passes) and the map viewer
(``resources/viewer/src/index/300-search.js``). The Swift engine runs the same
tables (``StreetzimSearchParityTests``).
"""

import json
import random
import threading
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest

from mcpzim.geocode import (
    Geocoder,
    SearchManifest,
    SearchQuery,
    fold,
    forms_contain,
    key_for,
    normalize_prefix,
    sub_bucket_for,
    text_score,
    words,
)
from tests.streetzim_search_parity_data import CHIP_CASES, FIXTURES, FOLD_BLOCKS, NAMES, QUERIES


class _Entry:
    def __init__(self, payload):
        self.is_redirect = False
        self._payload = payload

    def get_item(self):
        return SimpleNamespace(content=self._payload)


class _Archive:
    def __init__(self, files):
        self.files = {k: v.encode("utf-8") for k, v in files.items()}
        self.reads: list[str] = []

    def get_entry_by_path(self, path):
        if path not in self.files:
            raise KeyError(path)
        self.reads.append(path)
        return _Entry(self.files[path])


def _zim(fixture):
    return SimpleNamespace(path=Path("/nonexistent") / f"{fixture}.zim", lock=threading.Lock(),
                           archive=_Archive(FIXTURES[fixture]))


@pytest.mark.parametrize("row", NAMES, ids=[ascii(r[0]) for r in NAMES])
def test_fold_words_keys_and_buckets_are_the_writers(row):
    n, folded, whole, words1, words2, keys1, keys2, fnv16, fnv32 = row
    assert fold(n) == folded
    assert words(folded, 1) == words1
    assert words(folded, 2) == words2
    assert normalize_prefix(n) == whole
    for rule, want in ((1, keys1), (2, keys2)):
        keys = {normalize_prefix(n)} | {key_for(w) for w in words(folded, rule) if len(w) >= 2}
        assert sorted(keys) == want, rule
    assert sub_bucket_for(n) == fnv16
    assert sub_bucket_for(n, 2**32) == fnv32


def test_fold_matches_the_writer_on_every_unicode_3_2_code_point():
    old = unicodedata.ucd_3_2_0
    bad = []
    for block, count, want in FOLD_BLOCKS:
        h, n = 0x811C9DC5, 0
        for c in range(block << 8, (block + 1) << 8):
            if old.category(chr(c)) in ("Cn", "Cs", "Co"):
                continue
            for b in fold(chr(c)).encode("utf-8") + b"\0":
                h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
            n += 1
        if (n, h) != (count, want):
            bad.append(f"U+{block << 8:04X}")
    assert bad == []


@pytest.mark.parametrize("fixture", sorted(QUERIES))
def test_leaves_read_per_query_are_the_viewers(fixture):
    m = SearchManifest(json.loads(FIXTURES[fixture]["search-data/manifest.json"]))
    for q, targeted, leaves, whole, _fell_back, _results, *_real in QUERIES[fixture]:
        assert m.plan(q) == (leaves, targeted), q
        assert m.plan(q, no_targeting=True)[0] == whole, q


@pytest.mark.parametrize("fixture", sorted(QUERIES))
def test_geocode_ranks_like_the_viewer(fixture):
    zim = _zim(fixture)
    g = Geocoder()
    for q, _targeted, _leaves, _whole, _fell_back, results, *_real in QUERIES[fixture]:
        got = [[p.name, p.type, p.lat, p.lon] for p in g.search(zim, q, limit=15)]
        assert got == [r[:4] for r in results], q


def _records(fixture):
    recs, seen = [], set()
    for path, text in sorted(FIXTURES[fixture].items()):
        if not path.startswith("search-data/") or path.endswith("manifest.json"):
            continue
        for r in json.loads(text):
            key = (r["n"], r["t"], r["a"], r["o"])
            if key not in seen:
                seen.add(key)
                recs.append(r)
    return recs


@pytest.mark.parametrize("fixture", sorted(QUERIES))
def test_text_scores_are_the_viewers(fixture):
    by_key = {(r["n"], r["t"], r["a"], r["o"]): r for r in _records(fixture)}
    for q, _targeted, _leaves, _whole, _fell_back, results, *_real in QUERIES[fixture]:
        sq = SearchQuery(q)
        for n, t, a, o, score in results:
            rec = by_key[(n, t, a, o)]
            assert forms_contain(rec, sq), (q, n)
            assert text_score(rec, sq) == score, (q, n)


@pytest.mark.parametrize("fixture", sorted(QUERIES))
def test_every_record_is_found_by_each_of_its_names(fixture):
    zim = _zim(fixture)
    g = Geocoder()
    # The deep fixture is 900 near-identical streets behind 256 hash leaves:
    # a sample of them is enough.
    for rec in _records(fixture)[:: {"deep": 45, "rue": 10, "mainstreet": 10}.get(fixture, 1)]:
        names = [rec["n"], rec.get("nn"), rec.get("nl"), *(rec.get("alt") or []),
                 *((rec.get("ln") or {}).values())]
        for name in filter(None, names):
            kinds = ["addr"] if rec["t"] == "addr" else None
            hits = g.search(zim, name, limit=200, kinds=kinds)
            assert any((p.name, p.lat, p.lon) == (rec["n"], rec["a"], rec["o"]) for p in hits), (name, rec["n"])


def test_chip_shard_cases_are_consistent_with_the_fixture():
    # The Python server has no near_places; this only checks the generated
    # table names files that exist (the Swift suite runs the cases).
    files = FIXTURES["current"]
    for _lat, _lon, _km, entries in CHIP_CASES:
        for base, (shards, _near) in entries.items():
            for s in shards or []:
                assert f"category-index/{base}-{s}.json" in files


# ---------------------------------------------------------------------------
# Review regressions: budgets, caps, depth, odd input
# ---------------------------------------------------------------------------


def _viewer(fixture, query):
    return next(r for r in QUERIES[fixture] if r[0] == query)


def test_fallback_merges_with_the_targeted_matches_even_when_its_budget_runs_out():
    # "Catedral" reads one targeted leaf, finds 1 result (< 5), so the viewer
    # re-reads the whole prefix. A budget too small for that re-read used to
    # REPLACE the targeted match with whatever the first sorted leaves held.
    g = Geocoder()
    g.fallback_bytes = 1
    want = [r[:4] for r in _viewer("current", "Catedral")[5]]
    got = [[p.name, p.type, p.lat, p.lon] for p in g.search(_zim("current"), "Catedral", limit=15)]
    assert got == want == [["Catedral de Caracas", "poi", 10.5063, -66.9145]]


def test_no_match_cap_hides_the_exact_name_streets_behind_hundreds_of_pois():
    # 210 "Main Street Deli N" POIs (tier p, read first) and two streets
    # named "Main Street" (tier s): the viewer ranks the streets first.
    want = [r[:2] for r in _viewer("mainstreet", "Main Street")[5][:2]]
    got = [[p.name, p.type] for p in Geocoder().search(_zim("mainstreet"), "Main Street", limit=2)]
    assert got == want == [["Main Street", "street"], ["Main Street", "street"]]


def test_untargetable_words_are_read_like_the_viewer_reads_them():
    # "St" in "Main St" has no third character, so the viewer reads all of
    # "st" and lists Germain Street after the six Main Streets; so must we,
    # even though the targeted "main" leaves alone give 6 results. Likewise
    # every word's hash fan-out on a pre-2026-09-16 ZIM.
    for fixture, query in (("germain", "Main St"), ("legacy_two", "Main Street")):
        got = [(p.name, p.type) for p in Geocoder().search(_zim(fixture), query, limit=15)]
        assert got == [tuple(r[:2]) for r in _viewer(fixture, query)[5]]
        assert got[-1] == ("Germain Street", "street")


def test_a_tight_budget_reads_the_whole_query_group_first():
    # Hundreds of "Rue <x>" streets: the word "rue" targets 29 leaves, the
    # whole query "rue_de_la_paix" one. With room for a single leaf, that
    # leaf is the whole query's, which holds the street.
    zim = _zim("rue")
    g = Geocoder()
    g.first_pass_bytes, g.fallback_bytes = 1, 0
    assert [p.name for p in g.search(zim, "Rue de la Paix", limit=3)] == ["Rue de la Paix"]
    assert zim.archive.reads[1:] == ["search-data/ru~e~_~d~s.json"]


def test_an_admin_area_after_its_place_is_kept():
    # A real build appends admin areas after the places: the place at the
    # area's name and point is dropped and the area listed.
    for q in ("Monaco", "Zeta"):
        got = [(p.name, p.type) for p in Geocoder().search(_zim("adminorder"), q, limit=15)]
        assert got == [tuple(r[:2]) for r in _viewer("adminorder", q)[5]]
    assert [p.type for p in Geocoder().search(_zim("adminorder"), "Zeta", limit=15)] == ["admin", "admin"]


def test_no_leaf_for_what_was_typed_means_no_results():
    # The viewer shows "no results" at once when getPrefixes names no leaf
    # ("arac": no "ar" path continues with "a", "c"), with no re-read.
    assert _viewer("arena", "arac")[2] == [] and _viewer("arena", "arac")[5] == []
    assert Geocoder().search(_zim("arena"), "arac", limit=5) == []
    assert [p.name for p in Geocoder().search(_zim("arena"), "carac", limit=5)] == ["Caracas Arena"]


@pytest.mark.parametrize("seed", range(6))
def test_best_matches_is_the_viewers_score_results_in_any_read_order(seed):
    # Random records (admin areas, places at their points, duplicates across
    # leaves) read leaf by leaf in a random order must rank exactly as the
    # viewer's scoreResults over the leaves in its own order, including its
    # 20,000-match stream cap (scaled down here).
    from mcpzim.geocode import BestMatches, rank

    rnd = random.Random(seed)
    q = SearchQuery("zeta")
    for _ in range(300):
        leaves = [f"L{i}" for i in range(rnd.randint(1, 6))]
        data = {}
        for leaf in leaves:
            data[leaf] = [{"n": rnd.choice(["Zeta", "Zeta Park", "Old Zeta", "Zetaville"]),
                           "t": rnd.choice(["admin", "place", "poi", "street", "place"]),
                           "s": rnd.choice(["city", "town", ""]), "al": rnd.choice([2, 8, 10]),
                           "a": rnd.randint(0, 3), "o": 0}
                          for _ in range(rnd.randint(0, 30))]
        cap = rnd.choice([5, 17, 1000])
        stream = [r for leaf in leaves for r in data[leaf]][:cap]
        limit = rnd.choice([1, 3, 15])
        want = [stream[i] for i, _ in rank(stream, q, limit)]
        bm = BestMatches(q, cap=cap)
        bm.order = {leaf: i for i, leaf in enumerate(leaves)}
        for leaf in rnd.sample(leaves, len(leaves)):
            for i, r in enumerate(data[leaf]):
                bm.add(r, leaf, i)
        assert [id(data[leaf][i]) for leaf, i in bm.ranked(limit)] == [id(r) for r in want]


def test_a_leaf_split_two_levels_deep_is_found():
    # Every first-level bucket of ca~r~r~e~s is split again: there is no
    # ca~r~r~e~s-0 chunk. The real viewer resolves nothing there (and only
    # finds it through its whole-prefix fallback); mcpzim registers every
    # ancestor of a hash leaf.
    row = _viewer("deep", "Carrera Siete")
    assert row[6] == [] and row[2]
    m = SearchManifest(json.loads(FIXTURES["deep"]["search-data/manifest.json"]))
    assert m.plan("Carrera Siete")[0] == row[2]
    g = Geocoder()
    g.fallback_bytes = 0
    hits = g.search(_zim("deep"), "Carrera Siete 15", limit=1)
    assert [p.name for p in hits] == ["Carrera Siete 15"]


def test_a_malformed_sub_chunks_chain_is_cut_not_recursed_to_death():
    sub, k = {}, "ab"
    for _ in range(3000):  # past Python's default recursion limit of 1000
        sub[k] = [k + "-0"]
        k += "-0"
    m = SearchManifest({"chunks": {k: 1}, "sub_chunks": sub})
    assert m.plan("abc") == ([], False)


def test_a_lone_surrogate_in_the_query_does_not_raise():
    assert Geocoder().search(_zim("legacy_flat"), "Stanford\ud800", limit=1) == []
    assert Geocoder().search(_zim("rule1"), "\ud800เ", limit=3) == []


def test_kinds_addr_reads_the_address_tier_without_a_digit():
    # The viewer reads addresses only for a query with a digit; a caller
    # that asks for addresses gets the a tier planned too.
    m = SearchManifest(json.loads(FIXTURES["current"]["search-data/manifest.json"]))
    assert not any("~a-" in leaf or leaf.endswith("~a") for leaf in m.plan("Carrera")[0])
    assert any("~a-" in leaf for leaf in m.plan("Carrera", addresses=True)[0])
    hits = Geocoder().search(_zim("current"), "Carrera", limit=50, kinds=["addr"])
    assert hits and all(p.type == "addr" for p in hits)
    assert "Carrera 7 # 10-13" in {p.name for p in hits}


# ---------------------------------------------------------------------------
# Third review: compact matches, the cap's early stop, read order
# ---------------------------------------------------------------------------


def test_reading_stops_once_the_viewers_match_cap_is_full():
    # The viewer stops fetching after MAX_RESULTS (20,000) matches; once that
    # many are held and every unread leaf comes later in its order, nothing
    # can change the answer. With the cap at 10, "Main Street" reads a
    # handful of its 50 leaves and still gives the viewer's answer for it.
    row = _viewer("mainstreet", "Main Street")
    q = SearchQuery("Main Street")
    stream = [r for leaf in row[2] for r in json.loads(FIXTURES["mainstreet"].get(f"search-data/{leaf}.json", "[]"))
              if r.get("t") != "addr" and forms_contain(r, q)][:10]
    from mcpzim.geocode import rank

    want = [stream[i]["n"] for i, _ in rank(stream, q, 3)]
    zim = _zim("mainstreet")
    g = Geocoder()
    g.match_cap = 10
    assert [p.name for p in g.search(zim, "Main Street", limit=3)] == want
    read = {p for p in zim.archive.reads if p != "search-data/manifest.json"}
    assert len(read) < len(row[2]) // 4


def test_a_tight_budget_reads_the_whole_querys_smallest_leaf_first():
    # "Main Street": the whole query's leaves hold 2 streets (one small leaf)
    # and 200 delis (16 hash leaves). With room for one leaf, the streets'.
    zim = _zim("mainstreet")
    g = Geocoder()
    g.first_pass_bytes, g.fallback_bytes = 1, 0
    assert [p.type for p in g.search(zim, "Main Street", limit=3)] == ["street", "street"]
    assert zim.archive.reads[1:] == ["search-data/ma~i~s.json"]


def test_a_full_match_set_is_compact():
    # The set keeps (score, locator, key), not decoded records.
    import tracemalloc

    from mcpzim.geocode import BestMatches

    q = SearchQuery("Main Street")
    recs = [{"n": f"Main Street Pizza {i}", "t": "poi", "s": "restaurant", "a": 40 + i / 1e5, "o": -75.0,
             "l": "Springfield, Sangamon County, Illinois, United States", "w": f"en:Main_Street_Pizza_{i}",
             "q": f"Q{i}", "ln": {"de": f"Hauptstrasse Pizza {i}"}} for i in range(25_000)]
    tracemalloc.start()
    bm = BestMatches(q)
    bm.order = {"L": 0}
    base = tracemalloc.get_traced_memory()[0]
    for i, r in enumerate(recs):
        bm.add(r, "L", i)
    held = tracemalloc.get_traced_memory()[0] - base
    tracemalloc.stop()
    assert len(bm) == 25_000
    # Names are shared with the records here; on a real scan only the names
    # survive the record. Tuples and floats: ~5 MB, not the records' ~30 MB.
    assert held < 8 * 1024 * 1024
    assert bm.ranked(1) == [("L", 0)]
