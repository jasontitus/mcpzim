"""Streetzim geocoding: resolve place/address strings to (lat, lon).

StreetZim ZIMs ship a prefix-chunked JSON search index at
``search-data/manifest.json`` + ``search-data/{prefix}.json`` containing address
points, places and POIs. This module mirrors the viewer's ``_queryPlaces``
behavior so a local LLM can ask "where is 45 Main St" and get coordinates it can
feed into the router.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass

from .library import OpenZim

log = logging.getLogger(__name__)

_CHUNK_CACHE_MAX = 64  # parsed prefix chunks kept resident, LRU-evicted.
_PREFIX_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")
# Hot prefixes on continent-scale builds fan out into hundreds of leaves. Like
# the Swift reader, stop reading leaves once this many candidates are in hand
# (the leaf most likely to hold an exact match is read first).
_ENOUGH_MATCHES = 200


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


def normalize_prefix(query: str) -> str:
    """Chunk key of ``search-data/{key}.json`` for a query.

    Mirrors the writer's ``_prefix_key`` and the Swift ``Geocoder.normalizePrefix``,
    working on codepoints: a non-ASCII first codepoint buckets into
    ``"u" + lowercase hex`` of it (``"東京"`` → ``"u6771"``); otherwise the key
    is two characters, each kept if it is ASCII ``[a-z0-9_]`` after
    lowercasing (spaces become ``_``) and replaced by ``_`` if not, padded
    with ``_``.
    """
    # Precompose first, like the Swift reader: decomposed input
    # ("Ae\u0301roport") must key like "Aéroport".
    q = unicodedata.normalize("NFC", query or "").lower().replace(" ", "_")
    if not q:
        return "__"
    if ord(q[0]) > 0x7F:
        return f"u{ord(q[0]):x}"
    key = "".join(c if c in _PREFIX_CHARS else "_" for c in q[:2])
    return key.ljust(2, "_")


def fold(text: str) -> str:
    """Case- and diacritic-insensitive form used for name matching.

    "Montreal" must find "Montréal" and "Zurich" "Zürich". ASCII text (the bulk
    of every index) only pays for ``lower()``.
    """
    lower = (text or "").lower()
    if lower.isascii():
        return lower
    decomposed = unicodedata.normalize("NFKD", lower)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def prefix_candidates(query: str) -> list[str]:
    """Chunk keys worth trying, most literal first.

    The writer strips diacritics before keying, so "École" is filed under "ec"
    and "Zürich" under "zu"; older builds and scripts NFKD leaves alone key on
    the raw codepoint. Trying both makes lookups independent of the writer.
    """
    literal = normalize_prefix(query)
    folded = normalize_prefix(fold(query))
    return [literal] if literal == folded else [literal, folded]


def sub_bucket_for(name: str, n_buckets: int = 16) -> int:
    """FNV-1a 32-bit over UTF-8 bytes, mod ``n_buckets`` — the writer's
    ``_sub_bucket_for_name`` (and Swift ``Geocoder.subBucketFor``)."""
    h = 0x811C9DC5
    for b in name.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h % n_buckets


def prioritize_leaves(leaves: list[str], prefix: str, query: str, n_buckets: int = 16) -> list[str]:
    """Put the hot-split branch an exact-name match would hash into first.

    The splitter hashes the full record name at level one, so an exact query
    narrows a 256-leaf prefix to one 16-leaf branch. Every leaf stays in the
    list, in original order within each group, so substring matches are
    still found. Case variants are tried because the hash is case-sensitive.
    """
    if len(leaves) <= 1:
        return list(leaves)
    first: list[str] = []
    seen: set[str] = set()
    variants = dict.fromkeys(v for v in (query, query.title(), query.lower(), query.upper()) if v)
    for variant in variants:
        branch = f"{prefix}-{sub_bucket_for(variant, n_buckets):x}"
        for leaf in leaves:
            if (leaf == branch or leaf.startswith(branch + "-")) and leaf not in seen:
                seen.add(leaf)
                first.append(leaf)
    return first + [leaf for leaf in leaves if leaf not in seen]


def _read_json(zim: OpenZim, path: str) -> object | None:
    with zim.lock:
        try:
            entry = zim.archive.get_entry_by_path(path)
        except Exception:
            return None
        if getattr(entry, "is_redirect", False):
            entry = entry.get_redirect_entry()
        item = entry.get_item()
        raw = bytes(item.content)
    try:
        return json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        log.debug("bad JSON at %s in %s", path, zim.path.name)
        return None


class Geocoder:
    """Per-ZIM cache of loaded search chunks."""

    def __init__(self) -> None:
        self._chunks: OrderedDict[tuple[str, str], list[dict]] = OrderedDict()
        self._manifests: dict[str, dict | None] = {}
        self._lock = threading.Lock()

    def _manifest(self, zim: OpenZim) -> dict | None:
        key = str(zim.path.resolve())
        with self._lock:
            if key in self._manifests:
                return self._manifests[key]
        m = _read_json(zim, "search-data/manifest.json")
        m = m if isinstance(m, dict) else None
        with self._lock:
            self._manifests.setdefault(key, m)
        return m

    def _chunk(self, zim: OpenZim, prefix: str) -> list[dict]:
        key = (str(zim.path.resolve()), prefix)
        with self._lock:
            cached = self._chunks.get(key)
            if cached is not None:
                self._chunks.move_to_end(key)
                return cached
        data = _read_json(zim, f"search-data/{prefix}.json")
        records = data if isinstance(data, list) else []
        with self._lock:
            records = self._chunks.setdefault(key, records)
            self._chunks.move_to_end(key)
            while len(self._chunks) > _CHUNK_CACHE_MAX:
                self._chunks.popitem(last=False)
        return records

    def search(
        self,
        zim: OpenZim,
        query: str,
        *,
        limit: int = 10,
        kinds: list[str] | None = None,
    ) -> list[Place]:
        query = (query or "").strip()
        if not query or limit <= 0:
            return []
        manifest = self._manifest(zim)
        for prefix in prefix_candidates(query):
            leaves = self._leaves(manifest, prefix)
            if not leaves:
                continue
            places = self._search_leaves(zim, leaves, prefix, query, limit, kinds)
            if places:
                return places
        return []

    @staticmethod
    def _leaves(manifest: dict | None, prefix: str) -> list[str]:
        """Chunk files that can hold names starting with ``prefix``.

        A prefix is a plain chunk, a hot prefix split into the sub-chunk
        leaves listed under ``sub_chunks`` (continent-scale builds), or absent.
        A ZIM with no manifest (legacy build) is read directly.
        """
        if manifest is None:
            return [prefix]
        chunks = manifest.get("chunks")
        chunks = chunks if isinstance(chunks, dict) else {}
        if prefix in chunks:
            return [prefix]
        subs = manifest.get("sub_chunks")
        split = subs.get(prefix) if isinstance(subs, dict) else None
        if isinstance(split, list):
            return [leaf for leaf in split if isinstance(leaf, str) and leaf]
        if not chunks and not subs:
            return [prefix]
        return []

    def _search_leaves(
        self,
        zim: OpenZim,
        leaves: list[str],
        prefix: str,
        query: str,
        limit: int,
        kinds: list[str] | None,
    ) -> list[Place]:
        q = fold(query)
        wanted = set(kinds) if kinds else None
        enough = max(_ENOUGH_MATCHES, limit * 8)

        # (match offset, name length, file order, record): earliest match wins,
        # then the shorter name, then index order — a stable, deterministic
        # ranking. Places are only built for the winners.
        scored: list[tuple[int, int, int, dict]] = []
        order = 0
        for leaf in prioritize_leaves(leaves, prefix, query):
            for rec in self._chunk(zim, leaf):
                order += 1
                if not isinstance(rec, dict):
                    continue  # one malformed entry must not fail the geocode
                name = rec.get("n")
                if not isinstance(name, str) or not name:
                    continue
                t = str(rec.get("t", "") or "")
                if wanted and t not in wanted:
                    continue
                at = fold(name).find(q)
                if at < 0:
                    continue
                scored.append((at, len(name), order, rec))
            if len(leaves) > 1 and len(scored) >= enough:
                break

        scored.sort(key=lambda s: s[:3])
        places: list[Place] = []
        for _, _, _, rec in scored:
            # Skip records whose coordinates aren't usable rather than failing
            # the whole geocode over one malformed index entry.
            try:
                lat = float(rec.get("a", 0.0))
                lon = float(rec.get("o", 0.0))
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(lat) and math.isfinite(lon)):
                continue
            places.append(
                Place(
                    name=rec["n"],
                    type=str(rec.get("t", "") or ""),
                    lat=lat,
                    lon=lon,
                    subtype=str(rec.get("s", "") or ""),
                    location=str(rec.get("l", "") or ""),
                )
            )
            if len(places) >= limit:
                break
        return places


__all__ = ["Geocoder", "Place", "fold", "normalize_prefix", "prefix_candidates", "sub_bucket_for"]
