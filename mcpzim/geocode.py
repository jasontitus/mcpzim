"""Streetzim geocoding: resolve place/address strings to (lat, lon).

StreetZim ZIMs ship a prefix-chunked JSON search index at
``search-data/manifest.json`` + ``search-data/{leaf}.json`` holding places,
POIs, streets, addresses and administrative areas. This module reads it the
way streetzim's own map viewer does, so a local LLM asking "where is 45 Main
St" gets the place the map's search box would show:

* names and queries are folded exactly as streetzim's writer folded them
  (``cloud/search_shards.py`` ``norm``: NFKD, drop combining marks,
  lowercase), and keyed with its ``prefix_key``;
* the leaves read for a query are the viewer's (``getPrefixes`` in
  ``resources/viewer/src/index/300-search.js``): each query word's prefix and
  the whole query's, through character paths and tiers on a split prefix
  (``char_split`` / ``char_ranges``), else every leaf of the prefix
  (``sub_chunks``, hash fan-out, recursive or tree-shaped);
* records match and rank as in the viewer (``_szFormsContain``,
  ``_szTextScore``, ``scoreResults``), without its proximity factor.

The Swift engine (``swift/Sources/MCPZimKit/StreetzimSearch.swift``) is the
same port; ``tests/test_streetzim_search_parity.py`` checks both against
tables generated from streetzim (``tests/fixtures/streetzim/search_generate.py``).
See docs/STREETZIM_CONSUMPTION.md, "Search contract".
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from .library import OpenZim

log = logging.getLogger(__name__)

# Raw leaf bytes kept resident (LRU). Leaves are decoded record by record and
# only matches are kept, so no shard's object graph is ever retained.
_LEAF_CACHE_BYTES = 24 * 1024 * 1024
_LEAF_CACHE_MAX = 64
# Bytes of leaves a geocode's first pass (targeted leaves, plain chunks, the
# whole query's prefix) and its few-results whole-prefix re-read may scan.
_FIRST_PASS_BYTES = 96 * 1024 * 1024
_WHOLE_PREFIX_FALLBACK_BYTES = 48 * 1024 * 1024
# The writer splits at most 5 levels deep; a deeper sub_chunks chain is
# malformed and not followed.
_MAX_EXPAND_DEPTH = 32


@dataclass
class Place:
    name: str
    type: str
    lat: float
    lon: float
    subtype: str = ""
    location: str = ""

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "type": self.type,
            "lat": self.lat,
            "lon": self.lon,
        }
        if self.subtype:
            d["subtype"] = self.subtype
        if self.location:
            d["location"] = self.location
        return d


# ---------------------------------------------------------------------------
# Fold, words, keys (writer cloud/search_shards.py; viewer SEARCH_SHARDS)
# ---------------------------------------------------------------------------


def fold(text: str) -> str:
    """The writer's ``norm``: NFKD, drop characters of canonical combining
    class != 0, lowercase. "Montreal" finds "Montréal", "ΑΘΗΝΑ" "Αθήνα" and
    "ｶﾞｿﾘﾝ" "ガソリン"; "Lodz" does not find "Łódź" (ł has no decomposition),
    exactly as on the map."""
    text = text or ""
    if text.isascii():
        return text.lower()
    s = unicodedata.normalize("NFKD", text)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _is_mark(c: str) -> bool:
    return unicodedata.category(c)[0] == "M"


def words(folded: str, rule: int = 2) -> list[str]:
    """The writer's ``words(folded, rule)``, every length. Rule 1 (manifests
    without ``word_rule``): runs of alphanumerics. Rule 2: marks continue a
    word but never start one."""
    out: list[str] = []
    cur: list[str] = []
    for c in folded:
        if c.isalnum() or (rule == 2 and cur and _is_mark(c)):
            cur.append(c)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def _utf16_len(s: str) -> int:
    # surrogatepass: a query can hold a lone surrogate (it counts as one unit).
    return len(s.encode("utf-16-le", "surrogatepass")) // 2


def query_words(folded: str, rule: int) -> list[str]:
    """The words the viewer keys a query by: 2+ code points (rule 2) or 2+
    UTF-16 units (rule 1, the old split byte for byte)."""
    return [w for w in words(folded, rule) if (len(w) if rule == 2 else _utf16_len(w)) >= 2]


def _ascii_key_char(c: str) -> str:
    return c if c == "_" or "0" <= c <= "9" or "a" <= c <= "z" else "_"


def key_for(folded_word: str) -> str:
    """The chunk key of an already-folded word (viewer ``keyFor``, writer
    ``prefix_key``)."""
    if not folded_word:
        return "__"
    c0 = folded_word[0]
    if ord(c0) >= 128:
        return f"u{ord(c0):x}"
    if len(folded_word) < 2:
        return _ascii_key_char(c0) + "_"
    c1 = folded_word[1]
    return _ascii_key_char(c0) + ("_" if ord(c1) >= 128 else _ascii_key_char(c1))


_JS_SPACE = "\t\n\v\f\r                  　﻿"
_JS_SPACE_RE = re.compile("[" + re.escape(_JS_SPACE) + "]")
_JS_SPACES_RE = re.compile("[" + re.escape(_JS_SPACE) + "]+")


def _underscored(folded: str) -> str:
    return _JS_SPACE_RE.sub("_", folded)


def normalize_prefix(query: str) -> str:
    """The key a name typed from its start is filed under: the writer's
    ``prefix_key(norm(name)[:2])``. "École" is ``ec``, "Zürich" ``zu``,
    "İstanbul" ``is``, "東京" ``u6771``, "서울" ``u1109`` (leading jamo)."""
    return key_for(_underscored(fold(query)))


def prefix_candidates(query: str) -> list[str]:
    """Chunk keys for a whole query: the writer's one. (Every writer keyed
    folded text, so there is no raw-codepoint key to try.)"""
    return [normalize_prefix(query)]


def sub_bucket_for(name: str, n_buckets: int = 16) -> int:
    """FNV-1a 32-bit over UTF-8 bytes, mod ``n_buckets`` — the writer's
    ``sub_bucket_for_name`` (and Swift ``Geocoder.subBucketFor``)."""
    h = 0x811C9DC5
    # surrogatepass: a lone surrogate in a query must hash, not raise (record
    # names never hold one: the writer could not have encoded them).
    for b in name.encode("utf-8", "surrogatepass"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h % n_buckets


def prioritize_leaves(leaves: list[str], prefix: str, query: str, n_buckets: int = 16) -> list[str]:
    """Put the hash-split branch an exact-name match would hash into first.

    A hash split (``{parent}-{h}…``, under a key or under a character leaf)
    hashes the full record name at its first level, so an exact query
    narrows a 256-leaf prefix to one 16-leaf branch. Every leaf stays in the
    list, in original order within each group. Case variants are tried
    because the hash is case-sensitive. ``prefix`` is unused (kept for
    callers): ``-`` only ever starts a hash suffix.
    """
    del prefix
    if len(leaves) <= 1:
        return list(leaves)

    def first_bucket(leaf: str) -> str | None:
        _, dash, rest = leaf.partition("-")
        return rest.split("-", 1)[0] if dash else None

    first: list[str] = []
    seen: set[str] = set()
    variants = dict.fromkeys(v for v in (query, query.title(), query.lower(), query.upper()) if v)
    for variant in variants:
        bucket = f"{sub_bucket_for(variant, n_buckets):x}"
        for leaf in leaves:
            if leaf not in seen and first_bucket(leaf) == bucket:
                seen.add(leaf)
                first.append(leaf)
    return first + [leaf for leaf in leaves if leaf not in seen]


# ---------------------------------------------------------------------------
# Leaf paths and the manifest (viewer SEARCH_SHARDS / getPrefixes)
# ---------------------------------------------------------------------------


def _token_for(c: str) -> str:
    o = ord(c)
    if o >= 128:
        return f"u{o:x}"
    return c if c == "_" or "0" <= c <= "9" or "a" <= c <= "z" else "_"


def path_tokens(prefix: str, word: str) -> list[str]:
    """Tokens of the code points after the prefix; a prefix starting with
    "u" (any, even ASCII "un") consumed one code point, as writer and viewer
    both test the first letter."""
    return [_token_for(c) for c in word[1 if prefix.startswith("u") else 2 :]]


_RANGE_RE = re.compile(r"r([0-9a-f]+)\.([0-9a-f]+)")


def _token_cp(tok: str) -> int | None:
    if len(tok) == 1:
        return ord(tok)
    if tok.startswith("u"):
        try:
            return int(tok[1:], 16)
        except ValueError:
            return None
    return None


def _token_matches(decl: str, typed: str) -> bool:
    if decl == typed:
        return True
    m = _RANGE_RE.fullmatch(decl)
    if not m:
        return False
    c = _token_cp(typed)
    return c is not None and int(m.group(1), 16) <= c <= int(m.group(2), 16)


def _is_prefix(a: list[str], b: list[str], declared_first: bool) -> bool:
    if len(a) > len(b):
        return False
    return all(_token_matches(x, y) if declared_first else _token_matches(y, x) for x, y in zip(a, b))


def paths_for(declared: list[str], typed: list[str]) -> list[str]:
    out = []
    for d in declared:
        p = d.split("~") if d else []
        if _is_prefix(p, typed, True) or _is_prefix(typed, p, False):
            out.append(d)
    return out


def _lists(m: dict, key: str) -> dict[str, list[str]]:
    v = m.get(key)
    if not isinstance(v, dict):
        return {}
    return {k: [x for x in lst if isinstance(x, str)] for k, lst in v.items() if isinstance(lst, list)}


class SearchManifest:
    """``search-data/manifest.json`` with the viewer's leaf resolution."""

    def __init__(self, m: dict) -> None:
        chunks = m.get("chunks")
        self.chunks: dict = chunks if isinstance(chunks, dict) else {}
        self.sub_chunks = _lists(m, "sub_chunks")
        self.char_split = _lists(m, "char_split")
        self.char_ranges = _lists(m, "char_ranges")
        self.word_rule = 2 if m.get("word_rule") == 2 else 1
        # Names in code-point order: the writer's insertion order, which the
        # viewer's scans walk.
        self._chunk_names = sorted(self.chunks)
        self._sub_names = sorted(self.sub_chunks)
        self._hash_parents: set[str] | None = None

    @property
    def is_empty(self) -> bool:
        return not self.chunks and not self.sub_chunks

    @staticmethod
    def _with_prefix(prefix: str, names: list[str]) -> list[str]:
        i = bisect.bisect_left(names, prefix)
        out = []
        while i < len(names) and names[i].startswith(prefix):
            out.append(names[i])
            i += 1
        return out

    def expand(self, k: str, seen: set[str], out: list[str], depth: int = 0) -> None:
        """The viewer's ``expandPrefix`` (depth-capped)."""
        if depth > _MAX_EXPAND_DEPTH or k in seen:
            return
        seen.add(k)
        if k in self.chunks:
            out.append(k)
            return
        direct = self.sub_chunks.get(k)
        if direct:
            for d in direct:
                self.expand(d, seen, out, depth + 1)
            return
        found = False
        for sep in ("-", "~"):
            for sk in self._with_prefix(k + sep, self._sub_names):
                found = True
                self.expand(sk, seen, out, depth + 1)
        if found:
            return
        for sep in ("-", "~"):
            for ck in self._with_prefix(k + sep, self._chunk_names):
                if ck not in seen:
                    seen.add(ck)
                    out.append(ck)

    def resolve_leaf(self, name: str) -> list[str]:
        """The viewer's ``resolveLeaf``: a leaf, or its hash children.

        Every ancestor of a hash leaf is registered, not only its immediate
        parent as in the viewer: a leaf split two levels deep
        (``ca~r~e~s-3-a``, no ``ca~r~e~s-3`` chunk) was otherwise
        unreachable. Deliberately better than the viewer."""
        if name in self.chunks:
            return [name]
        if self._hash_parents is None:
            parents: set[str] = set()
            for k in self._chunk_names:
                # From the last dash back, as deep as a hash split can go.
                i, levels = k.rfind("-"), 0
                while i > 0 and levels < _MAX_EXPAND_DEPTH:
                    parents.add(k[:i])
                    i, levels = k.rfind("-", 0, i), levels + 1
            parents.update(self._sub_names)
            self._hash_parents = parents
        if name not in self._hash_parents:
            return []
        out: list[str] = []
        self.expand(name, set(), out)
        return out

    def leaves_for(self, prefix: str, word: str, query: str, addresses: bool | None = None) -> list[str] | None:
        """``SEARCH_SHARDS.leavesFor``: None when the prefix is not split by
        character, [] when no path holds the typed characters, else the
        covering leaves tier c, p, s (and a: addresses, for a query with a
        digit and 4+ ASCII word characters, or when ``addresses``)."""
        cs = self.char_split.get(prefix) or self.char_ranges.get(prefix)
        if not cs:
            return None
        typed = path_tokens(prefix, word)
        if not typed:
            return None
        paths = paths_for(cs, typed)
        if not paths:
            return []
        tiers = ["c", "p", "s"]
        viewer_rule = re.search(r"[0-9]", query) is not None and len(re.sub(r"[^A-Za-z0-9_]", "", query)) >= 4
        if viewer_rule if addresses is None else addresses:
            tiers.append("a")
        out: list[str] = []
        seen: set[str] = set()
        for t in tiers:
            for p in paths:
                for leaf in self.resolve_leaf(f"{prefix}~{p}~{t}"):
                    if leaf not in seen:
                        seen.add(leaf)
                        out.append(leaf)
        return out

    def groups(self, query: str, *, no_targeting: bool = False, whole_name_only: bool = False,
               addresses: bool | None = None) -> list[dict]:
        """One entry per query word and one for the whole query (``whole``):
        its key, its leaves (expanded on their own) and whether character
        targeting chose them. ``plan`` concatenates them without repeats."""
        q = fold(query)

        def group(word: str, whole: bool) -> dict:
            key = key_for(word)
            leaves = None if no_targeting else self.leaves_for(key, word, q, addresses)
            if leaves is not None:
                return {"key": key, "leaves": leaves, "targeted": True, "whole": whole}
            out: list[str] = []
            self.expand(key, set(), out)
            return {"key": key, "leaves": out, "targeted": False, "whole": whole}

        out = [] if whole_name_only else [group(w, False) for w in query_words(q, self.word_rule)]
        out.append(group(_underscored(q), True))
        return out

    def plan(self, query: str, *, no_targeting: bool = False, whole_name_only: bool = False,
             addresses: bool | None = None) -> tuple[list[str], bool]:
        """The viewer's ``getPrefixes``: (leaves to read in order, whether
        character targeting chose any)."""
        seen: set[str] = set()
        out: list[str] = []
        targeted = False
        for g in self.groups(query, no_targeting=no_targeting, whole_name_only=whole_name_only,
                             addresses=addresses):
            targeted = targeted or g["targeted"]
            for leaf in g["leaves"]:
                if leaf not in seen:
                    seen.add(leaf)
                    out.append(leaf)
        return out, targeted


# ---------------------------------------------------------------------------
# Matching and ranking (viewer _szFormsContain / _szTextScore / scoreResults)
# ---------------------------------------------------------------------------

_ADMIN_CONNECTORS = frozenset({"of", "de", "du", "des", "del", "di", "la", "le", "the"})
_ADMIN_LEVEL_BONUS = {2: 200, 3: 150, 4: 120, 5: 100, 6: 80, 7: 60, 8: 40, 9: 15, 10: 10}
_TYPE_BONUS = {"admin": 25, "place": 20, "airport": 15, "peak": 10, "park": 10, "water": 5, "poi": 5,
               "building": 3, "street": 0}
_PLACE_SUB_BONUS = {"city": 200, "county": 80, "region": 60, "town": 30, "suburb": 10, "village": 8,
                    "neighbourhood": 4}


class SearchQuery:
    """A query folded and split into its whitespace-separated words."""

    def __init__(self, query: str) -> None:
        self.raw = query
        self.folded = fold(query)
        self.words = [w for w in _JS_SPACES_RE.split(self.folded) if w]
        self.has_digit = re.search(r"[0-9]", self.folded) is not None


def _forms(rec: dict) -> list[tuple[str, bool]]:
    """(form, foreign) pairs a record answers to: ``n``, ``nn``, ``nl`` (an
    admin area also ``alt`` and "<name> <type>" / "<type> of <name>"), then
    its ``ln`` names, which are foreign (no exact-match bonus)."""
    admin = rec.get("t") == "admin"
    s = rec.get("s")
    label = fold(s) if admin and isinstance(s, str) and s else ""
    out: list[tuple[str, bool]] = []

    def add(name: object, foreign: bool) -> None:
        h = fold(name if isinstance(name, str) else "")
        if not h:
            return
        if foreign and any(f == h for f, _ in out):
            return
        out.append((h, foreign))
        if label:
            out.append((h + " " + label, foreign))
            out.append((label + " of " + h, foreign))

    add(rec.get("n"), False)
    for k in ("nn", "nl"):
        v = rec.get(k)
        if isinstance(v, str) and v:
            add(v, False)
    if admin and isinstance(rec.get("alt"), list):
        for a in rec["alt"]:
            add(a, False)
    ln = rec.get("ln")
    if isinstance(ln, dict):
        seen: set[str] = set()
        for v in ln.values():
            if isinstance(v, str) and v and v not in seen:
                seen.add(v)
                add(v, True)
    return out


def _words_score(name: str, q: SearchQuery, admin: bool) -> int:
    score = real = 0
    for w in q.words:
        connector = admin and w in _ADMIN_CONNECTORS
        pos = name.find(w)
        if pos < 0:
            if connector:
                continue
            return -1
        if not connector:
            real += 1
        if pos == 0 or name[pos - 1] == " ":
            score += 10
        score += 1
    return -1 if admin and not real else score


def forms_contain(rec: dict, q: SearchQuery) -> bool:
    """The viewer's streaming filter."""
    if not q.folded:
        return True
    if rec.get("t") != "admin":
        # A non-admin record's forms are its names: stop at the first hit.
        for k in ("n", "nn", "nl"):
            v = rec.get(k)
            if isinstance(v, str) and v and q.folded in fold(v):
                return True
        ln = rec.get("ln")
        if isinstance(ln, dict):
            return any(isinstance(v, str) and v and q.folded in fold(v) for v in ln.values())
        return False
    return any(_words_score(f, q, True) >= 0 for f, _ in _forms(rec))


def _int(v: object) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        try:
            return int(v)
        except ValueError:
            return None
    return None


def text_score(rec: dict, q: SearchQuery) -> int:
    """``_szTextScore`` with no visitor languages; -1 when no match."""
    t = rec.get("t")
    admin = t == "admin"
    best = -1
    for f, foreign in _forms(rec):
        s = _words_score(f, q, admin)
        if s < 0:
            continue
        if f == q.folded and not foreign:
            s += 50
        if f.startswith(q.folded):
            s += 25
        best = max(best, s)
    if best < 0:
        return -1
    best += _TYPE_BONUS.get(t, 0) if isinstance(t, str) else 0
    sub = rec.get("s")
    if t == "place" and isinstance(sub, str) and sub:
        best += _PLACE_SUB_BONUS.get(sub, 0)
    if admin:
        best += _ADMIN_LEVEL_BONUS.get(_int(rec.get("al")), 0)
    return best


def has_exact_name(rec: dict, q: SearchQuery) -> bool:
    return any(f == q.folded and not foreign for f, foreign in _forms(rec))


def _dedup_key(rec: dict) -> tuple:
    def num(v: object) -> float | None:
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    n = rec.get("n")
    return (n if isinstance(n, str) else "", num(rec.get("a")), num(rec.get("o")))


def rank(entries: list[dict], q: SearchQuery, limit: int) -> list[tuple[int, int]]:
    """The viewer's ``scoreResults`` without proximity: [(index, score)],
    deduplicated on name and point, a place at an admin area's point dropped
    for the area, ordered by score with ties in reading order."""
    if limit <= 0:
        return []
    admin_keys = {_dedup_key(e) for e in entries if e.get("t") == "admin"}
    seen: set[tuple] = set()
    scored: list[tuple[int, int]] = []
    for i, item in enumerate(entries):
        key = _dedup_key(item)
        if key in seen:
            continue
        if item.get("t") != "admin" and key in admin_keys:
            continue
        seen.add(key)
        s = text_score(item, q)
        if s >= 0:
            scored.append((i, s))
    scored.sort(key=lambda x: -x[1])  # stable: ties keep reading order
    return scored[:limit]


class BestMatches:
    """The viewer's ``streamFilterChunks`` + ``scoreResults`` over leaves
    read in any order: the first ``cap`` (the viewer's ``MAX_RESULTS``,
    20,000) matching records in the viewer's reading order, deduplicated on
    name and point (the first copy wins; a non-admin record at an admin
    area's name and point is dropped without counting as that copy),
    ordered by score with ties in reading order. Reading order comes from
    ``order`` (leaf -> position in the viewer's list) and the record index,
    not from the order leaves were read.

    Compact: a match is (score, leaf, index, dedup key, admin flag); the
    records are not kept, ``ranked`` returns locators ``(leaf, index)`` and
    the caller re-reads the winners. At most 1.25 x ``cap`` matches are held
    (the latest positions go first: the viewer never sees them)."""

    VIEWER_CAP = 20_000

    def __init__(self, q: SearchQuery, cap: int = VIEWER_CAP) -> None:
        self.q = q
        self.cap = max(cap, 1)
        self.order: dict[str, int] = {}
        self._entries: list[tuple[int, str, int, tuple, bool]] = []

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, rec: dict, leaf: str, index: int) -> None:
        s = text_score(rec, self.q)
        if s < 0:
            return
        self._entries.append((s, leaf, index, _dedup_key(rec), rec.get("t") == "admin"))
        if len(self._entries) > self.cap + self.cap // 4:
            self._entries = self._stream()

    def _pos(self, leaf: str) -> int:
        return self.order.get(leaf, 1 << 60)

    def _stream(self) -> list:
        return sorted(self._entries, key=lambda e: (self._pos(e[1]), e[1], e[2]))[: self.cap]

    def cap_leaf_position(self) -> int | None:
        """Once ``cap`` matches are held, the viewer position of the cap-th
        one's leaf: a leaf after it cannot change the answer (the viewer
        stops fetching there)."""
        if len(self._entries) < self.cap:
            return None
        return sorted(self._pos(e[1]) for e in self._entries)[self.cap - 1]

    def _ranked(self, limit: int) -> list:
        stream = self._stream()
        admin_keys = {e[3] for e in stream if e[4]}
        seen: set[tuple] = set()
        kept = []
        for e in stream:
            # The viewer's order: skip a duplicate, then drop a place at an
            # admin area's name and point WITHOUT marking its key, so the
            # area after it (the writer appends areas last) still counts.
            if e[3] in seen:
                continue
            if not e[4] and e[3] in admin_keys:
                continue
            seen.add(e[3])
            kept.append(e)
        kept.sort(key=lambda e: -e[0])  # stable: ties keep reading order
        return kept[:limit]

    def ranked(self, limit: int) -> list[tuple[str, int]]:
        """The winners' locators ``(leaf, index)``, best first."""
        return [(e[1], e[2]) for e in self._ranked(limit)]


def iter_records(raw: bytes) -> Iterator[object]:
    """The elements of a JSON array, one at a time (never the whole list)."""
    text = raw.decode("utf-8")
    dec = json.JSONDecoder()
    ws = re.compile(r"[ \t\n\r]*")
    i = ws.match(text, 0).end()
    if i >= len(text) or text[i] != "[":
        raise ValueError("not a JSON array")
    i = ws.match(text, i + 1).end()
    if i < len(text) and text[i] == "]":
        return
    while True:
        obj, i = dec.raw_decode(text, i)
        yield obj
        i = ws.match(text, i).end()
        if i < len(text) and text[i] == ",":
            i = ws.match(text, i + 1).end()
            continue
        if i < len(text) and text[i] == "]":
            return
        raise ValueError("malformed JSON array")


def _place(rec: dict) -> Place | None:
    # Skip records whose coordinates aren't usable rather than failing the
    # whole geocode over one malformed index entry.
    try:
        lat = float(rec.get("a", 0.0))
        lon = float(rec.get("o", 0.0))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    return Place(
        name=rec["n"],
        type=str(rec.get("t", "") or ""),
        lat=lat,
        lon=lon,
        subtype=str(rec.get("s", "") or ""),
        location=str(rec.get("l", "") or ""),
    )


# ---------------------------------------------------------------------------
# The geocoder
# ---------------------------------------------------------------------------


def _read_bytes(zim: OpenZim, path: str) -> bytes | None:
    with zim.lock:
        try:
            entry = zim.archive.get_entry_by_path(path)
        except Exception:
            return None
        if getattr(entry, "is_redirect", False):
            entry = entry.get_redirect_entry()
        return bytes(entry.get_item().content)


class Geocoder:
    """Per-ZIM cache of search manifests and raw leaf bytes."""

    def __init__(self) -> None:
        self.first_pass_bytes = _FIRST_PASS_BYTES
        self.match_cap = BestMatches.VIEWER_CAP
        self.fallback_bytes = _WHOLE_PREFIX_FALLBACK_BYTES
        self._leaves: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self._leaf_bytes = 0
        self._manifests: dict[str, SearchManifest | None] = {}
        self._lock = threading.Lock()

    def _manifest(self, zim: OpenZim) -> SearchManifest | None:
        key = str(zim.path.resolve())
        with self._lock:
            if key in self._manifests:
                return self._manifests[key]
        raw = _read_bytes(zim, "search-data/manifest.json")
        m: SearchManifest | None = None
        if raw is not None:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                parsed = {}
            m = SearchManifest(parsed if isinstance(parsed, dict) else {})
        with self._lock:
            self._manifests.setdefault(key, m)
        return m

    def _leaf(self, zim: OpenZim, leaf: str) -> bytes | None:
        key = (str(zim.path.resolve()), leaf)
        with self._lock:
            cached = self._leaves.get(key)
            if cached is not None:
                self._leaves.move_to_end(key)
                return cached
        raw = _read_bytes(zim, f"search-data/{leaf}.json")
        if raw is None:
            return None
        with self._lock:
            if key not in self._leaves and len(raw) <= _LEAF_CACHE_BYTES:
                self._leaves[key] = raw
                self._leaf_bytes += len(raw)
                while self._leaves and (self._leaf_bytes > _LEAF_CACHE_BYTES or len(self._leaves) > _LEAF_CACHE_MAX):
                    _, old = self._leaves.popitem(last=False)
                    self._leaf_bytes -= len(old)
        return raw

    def _scan(self, zim: OpenZim, leaf: str, keep: Callable[[dict], bool],
              each: Callable[[dict, int], None]) -> int:
        """Hand each record of ``leaf`` that ``keep`` accepts (and its index)
        to ``each``; returns the leaf's size in bytes."""
        raw = self._leaf(zim, leaf)
        if raw is None:
            return 0
        try:
            for i, rec in enumerate(iter_records(raw)):
                if isinstance(rec, dict) and isinstance(rec.get("n"), str) and rec["n"] and keep(rec):
                    each(rec, i)
        except (ValueError, UnicodeDecodeError):
            log.debug("bad JSON at search-data/%s.json in %s", leaf, zim.path.name)
        return len(raw)

    def search(
        self,
        zim: OpenZim,
        query: str,
        *,
        limit: int = 10,
        kinds: list[str] | None = None,
    ) -> list[Place]:
        """The places the map viewer would list for ``query``, best first.

        Both passes read exactly the viewer's leaves and rank exactly as it
        does (ties in its reading order), so on a ZIM where the budgets are
        not reached the results are the viewer's: the first pass reads every
        group ``getPrefixes`` reads, and when that gives fewer than 5
        results with any targeting, the viewer's whole-prefix re-read is
        merged in. The budgets (``first_pass_bytes``, ``fallback_bytes``)
        only decide what a pass leaves out when it does not fit; to degrade
        toward the most precise leaves they are read in this order: the whole
        query's group, the targeted groups smallest first, then the
        untargeted ones smallest first (an old hash fan-out with the branch
        an exact name hashes to first)."""
        query = (query or "").strip()
        if not query or limit <= 0:
            return []
        q = SearchQuery(query)
        if not q.folded:
            return []
        wanted = set(kinds) if kinds else None
        wants_addrs = bool(wanted and "addr" in wanted)
        include_addrs = q.has_digit or wants_addrs

        def keep(rec: dict) -> bool:
            t = rec.get("t")
            if not include_addrs and t == "addr":
                return False
            if wanted and t not in wanted:
                return False
            return forms_contain(rec, q)

        best = BestMatches(q, self.match_cap)
        read: set[str] = set()
        cap_pos: list[int | None] = [None]

        def read_leaves(leaves: list[str], budget: int) -> None:
            spent = 0
            for leaf in leaves:
                if leaf in read:
                    continue
                # The viewer stops fetching at its match cap: a leaf it would
                # reach only after that cannot change the answer.
                if cap_pos[0] is not None and best.order.get(leaf, 1 << 60) > cap_pos[0]:
                    continue
                if spent >= budget:
                    log.info("geocode: stopped at the %d MB search budget", budget >> 20)
                    return
                read.add(leaf)
                spent += self._scan(zim, leaf, keep, lambda rec, i, leaf=leaf: best.add(rec, leaf, i))
                cap_pos[0] = best.cap_leaf_position()

        def results() -> list[Place]:
            # Re-read the winners from their leaves (the leaf cache usually
            # still holds them).
            winners = best.ranked(max(limit, 5) + 64)
            wanted: dict[str, set[int]] = {}
            for leaf, i in winners:
                wanted.setdefault(leaf, set()).add(i)
            recs: dict[tuple[str, int], dict] = {}
            for leaf, idx in wanted.items():
                raw = self._leaf(zim, leaf)
                if raw is None:
                    continue
                last = max(idx)
                for i, rec in enumerate(iter_records(raw)):
                    if i in idx and isinstance(rec, dict):
                        recs[(leaf, i)] = rec
                    if i >= last:
                        break
            places: list[Place] = []
            for loc in winners:
                rec = recs.get(loc)
                p = _place(rec) if rec is not None else None
                if p is not None:
                    places.append(p)
                    if len(places) >= limit:
                        break
            return places

        manifest = self._manifest(zim)
        if manifest is None or manifest.is_empty:
            read_leaves([normalize_prefix(query)], self.first_pass_bytes)  # legacy: no manifest
            return results()

        def order(groups: list[dict]) -> dict[str, int]:
            o: dict[str, int] = {}
            for g in groups:
                for leaf in g["leaves"]:
                    o.setdefault(leaf, len(o))
            return o

        def reading_order(groups: list[dict]) -> list[str]:
            def size(g: dict) -> int:
                return sum(max(1, _int(manifest.chunks.get(leaf)) or 1) for leaf in g["leaves"])

            whole = [g for g in groups if g["whole"]]
            targeted = sorted((g for g in groups if not g["whole"] and g["targeted"]), key=size)
            rest = sorted((g for g in groups if not g["whole"] and not g["targeted"]), key=size)
            out: dict[str, None] = {}
            for g in whole + targeted + rest:
                leaves = g["leaves"]
                if not g["targeted"] and any("-" in x and "~" not in x for x in leaves):
                    # An old hash fan-out: the branch an exact name hashes to first.
                    leaves = prioritize_leaves(leaves, "", query)
                else:
                    # Every character leaf covers what was typed: smallest
                    # first (a leaf the writer never split is where a rare
                    # name sits): "Main Street"'s 2 streets before its delis.
                    leaves = sorted(leaves, key=lambda x: _int(manifest.chunks.get(x)) or 0)
                out.update(dict.fromkeys(leaves))
            return list(out)

        addresses = True if wants_addrs else None
        groups = manifest.groups(query, addresses=addresses)
        best.order = order(groups)
        cap_pos[0] = best.cap_leaf_position()
        if not best.order:
            return []  # the viewer: no leaf for what was typed means no results, no re-read
        read_leaves(reading_order(groups), self.first_pass_bytes)
        if any(g["targeted"] for g in groups) and len(best.ranked(5)) < 5:
            whole_groups = manifest.groups(query, no_targeting=True, addresses=addresses)
            # The viewer's results then come from its whole-prefix read.
            o = order(whole_groups)
            for leaf in best.order:
                o.setdefault(leaf, len(o))
            best.order = o
            cap_pos[0] = best.cap_leaf_position()
            read_leaves(reading_order(whole_groups), self.fallback_bytes)
        return results()


__all__ = [
    "BestMatches",
    "Geocoder",
    "Place",
    "SearchManifest",
    "SearchQuery",
    "fold",
    "forms_contain",
    "key_for",
    "normalize_prefix",
    "prefix_candidates",
    "rank",
    "sub_bucket_for",
    "text_score",
    "words",
]
