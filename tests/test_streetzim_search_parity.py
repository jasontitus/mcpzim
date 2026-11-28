"""Parity with streetzim's search, from tables streetzim itself produced.

``tests/streetzim_search_parity_data.py`` is written by
``tests/fixtures/streetzim/search_generate.py`` (which needs a streetzim
checkout) from the writer (``cloud/search_shards.py``,
``streetzim/zim_writer.py`` search passes) and the map viewer
(``resources/viewer/src/index/300-search.js``). The Swift engine runs the same
tables (``StreetzimSearchParityTests``).
"""

import json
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
    for q, targeted, leaves, whole, _fell_back, _results in QUERIES[fixture]:
        assert m.plan(q) == (leaves, targeted), q
        assert m.plan(q, no_targeting=True)[0] == whole, q


@pytest.mark.parametrize("fixture", sorted(QUERIES))
def test_geocode_ranks_like_the_viewer(fixture):
    zim = _zim(fixture)
    g = Geocoder()
    for q, _targeted, _leaves, _whole, _fell_back, results in QUERIES[fixture]:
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
    for q, _targeted, _leaves, _whole, _fell_back, results in QUERIES[fixture]:
        sq = SearchQuery(q)
        for n, t, a, o, score in results:
            rec = by_key[(n, t, a, o)]
            assert forms_contain(rec, sq), (q, n)
            assert text_score(rec, sq) == score, (q, n)


@pytest.mark.parametrize("fixture", sorted(QUERIES))
def test_every_record_is_found_by_each_of_its_names(fixture):
    zim = _zim(fixture)
    g = Geocoder()
    for rec in _records(fixture):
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
