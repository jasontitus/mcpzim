"""FastMCP server that exposes a Library of ZIM files to an LLM agent.

Tools are registered conditionally based on what's in the library: a Wikipedia
ZIM adds general-knowledge search; an mdwiki ZIM adds a medical flag; a
streetzim ZIM adds routing and geocoding tools.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from mcp.server.fastmcp import FastMCP

from .content import fetch_article, fetch_main_page, search_zim
from .geocode import Geocoder
from .library import Library, OpenZim, ZimKind
from .routing import MAX_SNAP_M, STRICT_SNAP_M, OutsideCoverageError, Route, RouterCache, plan_route

log = logging.getLogger(__name__)


@dataclass
class ServerState:
    library: Library
    router: RouterCache
    geocoder: Geocoder

    def find_streetzim(self, zim_name: str | None) -> OpenZim | None:
        candidates = self.library.streetzims
        if not candidates:
            return None
        if zim_name is None:
            return candidates[0]
        match = self.library.find_by_path(zim_name)
        if match is not None and match in candidates:
            return match
        for z in candidates:
            if z.path.name == zim_name:
                return z
        return None


# get_article page size. Whole Wikipedia articles run to hundreds of KB of
# text, which silently evicts everything else from a local model's context
# window; hand back a bounded page plus the offset to continue from instead.
DEFAULT_ARTICLE_CHARS = 20_000
_MAX_SEARCH_LIMIT = 50
_MAX_GEOCODE_LIMIT = 50


def build_server(
    library: Library,
    *,
    name: str = "mcpzim",
    host: str | None = None,
    port: int | None = None,
) -> FastMCP:
    """Return a FastMCP instance whose tools reflect the contents of ``library``.

    ``host``/``port`` only matter for the HTTP transports. They have to be
    given here rather than patched onto ``server.settings`` afterwards: FastMCP
    decides at construction time whether to restrict the accepted ``Host``
    header to loopback names, so a server built for 127.0.0.1 and then rebound
    to 0.0.0.0 answers every LAN client with ``421 Invalid Host header``.
    """
    settings: dict = {}
    if host is not None:
        settings["host"] = host
    if port is not None:
        settings["port"] = port
    # HTTP transports only: answer each POST on its own, as plain JSON. With
    # FastMCP's defaults a one-shot client (the Android sample, curl) gets
    # 406 without an SSE Accept header and then 400 "Missing session ID"
    # unless it first runs the initialize handshake. Full MCP clients work
    # either way, and every tool here is a single request/response.
    mcp = FastMCP(name, stateless_http=True, json_response=True, **settings)
    state = ServerState(library=library, router=RouterCache(), geocoder=Geocoder())

    _register_core_tools(mcp, state)
    if library.streetzims:
        _register_routing_tools(mcp, state)
    else:
        log.info("no streetzim ZIMs with routing data — route tools disabled")

    return mcp


def _register_core_tools(mcp: FastMCP, state: ServerState) -> None:
    library = state.library

    @mcp.tool()
    def list_libraries() -> dict:
        """Inventory the ZIM archives this server can read.

        Returns a list of archives with their kind (wikipedia / mdwiki /
        streetzim / generic), metadata, and the aggregate capabilities exposed
        (e.g. ``plan_route`` is only present when a streetzim ZIM is loaded).
        Call this first so you know what sources and tools are available.
        """
        return {
            "zims": [z.info.to_dict() for z in library],
            **library.summary(),
        }

    @mcp.tool()
    def search(query: str, limit: int = 10, kind: str | None = None) -> dict:
        """Full-text search across all loaded ZIMs.

        Args:
            query: search terms.
            limit: max results per ZIM (default 10).
            kind: optional filter, one of ``wikipedia``, ``mdwiki``,
                ``streetzim``, ``generic``.

        Each hit includes the source ZIM, path, title and a short snippet.
        """
        limit = _clamp(limit, 1, _MAX_SEARCH_LIMIT)
        wanted = _parse_kind(kind)
        hits: list[dict] = []
        for zim in library:
            if wanted is not None and zim.kind != wanted:
                continue
            for hit in search_zim(zim, query, limit):
                hits.append(hit.to_dict())
        return {"query": query, "count": len(hits), "hits": hits}

    @mcp.tool()
    def get_article(
        path: str,
        zim: str | None = None,
        max_chars: int = DEFAULT_ARTICLE_CHARS,
        offset: int = 0,
    ) -> dict:
        """Fetch a single article by path, as plain text ready for reading.

        Long articles come back one page at a time: when ``truncated`` is true,
        call again with ``offset`` set to the returned ``next_offset`` to read
        on.

        Args:
            path: the ZIM entry path exactly as returned in search results
                (e.g. ``Aspirin``).
            zim: optional filename or path of the ZIM to read from. If
                omitted, all loaded ZIMs are tried in scan order.
            max_chars: most characters of text to return (default 20000);
                0 means the whole article.
            offset: character position to start from (default 0).
        """
        if zim:
            target = library.find_by_path(zim)
            if target is None:
                raise RuntimeError(
                    f"unknown zim {zim!r}; loaded: {[z.path.name for z in library]}"
                )
            targets = [target]
        else:
            targets = list(library)
        if not targets:
            raise RuntimeError("no ZIM files are loaded")
        # Exact path in every archive before any near-miss spelling, so a
        # fuzzy match in an earlier archive can't beat an exact hit later.
        for fuzzy in (False, True):
            for target in targets:
                article = fetch_article(target, path, fuzzy=fuzzy)
                if article is not None:
                    return _paginate(article.to_dict(), max_chars, offset)
        raise RuntimeError(
            f"no entry for path={path!r} in {[t.path.name for t in targets]}; "
            "use the exact path from a search result"
        )

    @mcp.tool()
    def get_main_page(zim: str | None = None) -> dict:
        """Fetch the main/home page of a ZIM. If no zim name is given, returns
        the main page of every loaded ZIM."""
        if zim:
            target = library.find_by_path(zim)
            if target is None:
                raise RuntimeError(f"unknown zim {zim!r}")
            article = fetch_main_page(target)
            if article is None:
                raise RuntimeError(f"{zim!r} has no main page")
            return article.to_dict()
        pages = []
        for z in library:
            art = fetch_main_page(z)
            if art is not None:
                pages.append(art.to_dict())
        return {"pages": pages}


def _register_routing_tools(mcp: FastMCP, state: ServerState) -> None:
    @mcp.tool()
    def plan_driving_route(
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        zim: str | None = None,
        include_polyline: bool = False,
    ) -> dict:
        """Compute a driving route between two lat/lon points.

        Uses the routing graph bundled inside a streetzim ZIM and the same
        rules as streetzim's own map viewer: footways, steps and other ways
        closed to cars are never driven, one-ways are driven one way only,
        and the turn restrictions a spatial (country-sized) streetzim carries
        are obeyed. Each endpoint snaps to a nearby junction a car can
        actually leave or reach (``snapped_origin`` / ``snapped_destination``
        say where). Returns total distance, estimated duration, and a list of
        road segments (consecutive edges sharing a street name are coalesced
        so the result reads as turn-by-turn directions).

        Fails with an explanatory error when an endpoint lies outside the area
        the map covers (more than 25 km from any road in it).

        Args:
            origin_lat, origin_lon: starting coordinates (WGS84, decimal degrees).
            dest_lat, dest_lon: destination coordinates.
            zim: optional streetzim filename. If omitted, every loaded
                streetzim is tried and the first one covering both endpoints
                is used.
            include_polyline: also return the full route polyline (can be
                thousands of points; off by default — ``turn_by_turn`` and
                ``roads`` already carry the useful signal).
        """
        _check_coord("origin", origin_lat, origin_lon)
        _check_coord("destination", dest_lat, dest_lon)
        targets = _route_targets(state, zim)
        # With several maps, first look for one whose roads pass close to
        # both endpoints; only then accept the looser MAX_SNAP_M tolerance.
        # A single pass in scan order picked a small map that merely
        # reached the trip within 25 km over the map that contains it.
        passes = [STRICT_SNAP_M, MAX_SNAP_M] if len(targets) > 1 else [MAX_SNAP_M]
        attempts = _RouteAttempts()
        settled: set[str] = set()  # maps already answered "no path" / broken
        for max_snap_m in passes:
            previous, attempts = attempts, _RouteAttempts()
            # Keep why settled maps failed, so the final error still says so.
            attempts.no_path = list(previous.no_path)
            attempts.broken = list(previous.broken)
            for target in targets:
                if target.path.name in settled:
                    continue
                no_path, broken = len(attempts.no_path), len(attempts.broken)
                route = attempts.run(state, target, origin_lat, origin_lon, dest_lat, dest_lon,
                                     max_snap_m=max_snap_m)
                if route is not None:
                    return {"zim": target.path.name, **route.to_dict(include_polyline=include_polyline)}
                if len(attempts.no_path) > no_path or len(attempts.broken) > broken:
                    settled.add(target.path.name)
        raise RuntimeError(attempts.failure("the supplied coordinates"))

    @mcp.tool()
    def geocode(query: str, limit: int = 5, zim: str | None = None, kinds: list[str] | None = None) -> dict:
        """Resolve a place or address string to coordinates using streetzim's
        search index.

        Args:
            query: free text (e.g. "45 Main St, Riga" or "Logan Airport").
                Matching ignores case and accents ("Zurich" finds "Zürich").
            limit: max results.
            zim: optional streetzim filename. If omitted, every loaded
                streetzim is searched and the first one with matches answers.
            kinds: optional list of streetzim types to restrict to
                (e.g. ``["addr"]`` for addresses, ``["place", "poi"]``).
        """
        targets = _route_targets(state, zim)
        limit = _clamp(limit, 1, _MAX_GEOCODE_LIMIT)
        places: list = []
        target = targets[0]
        for candidate in targets:
            places = state.geocoder.search(candidate, query, limit=limit, kinds=kinds)
            if places:
                target = candidate
                break
        return {
            "zim": target.path.name,
            "query": query,
            "count": len(places),
            "results": [p.to_dict() for p in places],
        }

    @mcp.tool()
    def route_from_places(
        origin: str,
        destination: str,
        zim: str | None = None,
        include_polyline: bool = False,
    ) -> dict:
        """Plan a driving route between two free-text place names.

        Convenience wrapper that calls ``geocode`` on each string, picks the
        top match, then runs the same A* search as ``plan_driving_route``.
        Raises an error if either query is ambiguous (no match) — in that case
        call ``geocode`` yourself and pick the correct result, then use
        ``plan_driving_route``. Pass ``include_polyline=True`` to also get the
        full route polyline (off by default; it can be thousands of points).
        Without ``zim``, every loaded streetzim is tried and the first one in
        which both places resolve and connect is used.
        """
        geocoder = state.geocoder
        attempts = _RouteAttempts()
        found_origin: list[str] = []
        found_destination: list[str] = []
        for target in _route_targets(state, zim):
            ohits = geocoder.search(target, origin, limit=1)
            dhits = geocoder.search(target, destination, limit=1)
            if ohits:
                found_origin.append(target.path.name)
            if dhits:
                found_destination.append(target.path.name)
            if not (ohits and dhits):
                continue
            route = attempts.run(state, target, ohits[0].lat, ohits[0].lon, dhits[0].lat, dhits[0].lon)
            if route is None:
                continue
            resp = route.to_dict(include_polyline=include_polyline)
            resp["origin_resolved"] = ohits[0].to_dict()
            resp["destination_resolved"] = dhits[0].to_dict()
            resp["zim"] = target.path.name
            return resp
        if not found_origin:
            raise RuntimeError(f"could not locate origin {origin!r}")
        if not found_destination:
            raise RuntimeError(f"could not locate destination {destination!r}")
        if attempts.tried:
            raise RuntimeError(attempts.failure("the resolved places"))
        raise RuntimeError(
            f"origin {origin!r} was found only in {found_origin} and destination "
            f"{destination!r} only in {found_destination}; no single loaded map contains "
            "both, so no route can be planned between them"
        )


class _RouteAttempts:
    """Runs a route on one streetzim at a time and remembers why each failed,
    so the final error tells the caller what to do next."""

    def __init__(self) -> None:
        self.tried = 0
        self.outside: list[OutsideCoverageError] = []
        self.no_path: list[str] = []
        self.broken: list[str] = []

    def run(
        self,
        state: ServerState,
        target: OpenZim,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        max_snap_m: float = MAX_SNAP_M,
    ) -> Route | None:
        self.tried += 1
        try:
            graph = state.router.graph_for(target)
            route = plan_route(target, graph, origin_lat, origin_lon, dest_lat, dest_lon,
                               max_snap_m=max_snap_m)
        except OutsideCoverageError as exc:
            self.outside.append(exc)
            return None
        except ValueError as exc:  # missing / corrupt routing graph
            log.warning("routing on %s failed: %s", target.path.name, exc)
            self.broken.append(str(exc))
            return None
        if route is None:
            self.no_path.append(target.path.name)
        return route

    def failure(self, what: str) -> str:
        if self.no_path:
            return (
                f"no drivable route found between {what} in {', '.join(self.no_path)}: both "
                "ends are on the map but no road connection joins them"
            )
        if self.outside:
            if len(self.outside) == 1 and not self.broken:
                return str(self.outside[0])
            return "no loaded streetzim covers both endpoints — " + "; ".join(
                str(e) for e in self.outside
            )
        if self.broken:
            return "; ".join(self.broken)
        return f"no route found between {what}"


def _route_targets(state: ServerState, zim: str | None) -> list[OpenZim]:
    """The streetzims to try: the named one, or every routable one in scan order."""
    if zim:
        return [_require_streetzim(state, zim)]
    targets = state.library.streetzims
    if not targets:
        raise RuntimeError("no streetzim ZIM with routing data is loaded")
    return targets


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(int(value), high))


def _check_coord(label: str, lat: float, lon: float) -> None:
    """Reject coordinates that can't be a WGS84 point (swapped, NaN, ...)."""
    if not (math.isfinite(lat) and math.isfinite(lon)) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise RuntimeError(
            f"{label} ({lat}, {lon}) is not a valid latitude/longitude; "
            "latitude must be within -90..90 and longitude within -180..180"
        )


def _require_streetzim(state: ServerState, zim: str | None) -> OpenZim:
    target = state.find_streetzim(zim)
    if target is None:
        available = [z.path.name for z in state.library.streetzims]
        if zim is not None and available:
            raise RuntimeError(f"{zim!r} is not a loaded streetzim ZIM with routing data; choose one of {available}")
        raise RuntimeError("no streetzim ZIM with routing data is loaded")
    return target


def _paginate(article: dict, max_chars: int, offset: int) -> dict:
    """Window ``article['text']`` to ``max_chars`` from ``offset``.

    Prefers to end a page on a line break (when one falls in the last fifth of
    the window) so a continuation doesn't resume mid-sentence.
    """
    text: str = article["text"]
    total = len(text)
    offset = _clamp(offset, 0, total)
    max_chars = int(max_chars)
    end = total if max_chars <= 0 else min(total, offset + max_chars)
    if end < total:
        cut = text.rfind("\n", offset + (end - offset) * 4 // 5, end)
        if cut > offset:
            end = cut + 1
    article["text"] = text[offset:end]
    article["total_chars"] = total
    article["offset"] = offset
    article["truncated"] = end < total
    if end < total:
        article["next_offset"] = end
    return article


def _parse_kind(kind: str | None) -> ZimKind | None:
    if kind is None or not kind.strip():
        return None
    try:
        return ZimKind(kind.strip().lower())
    except ValueError as e:
        raise RuntimeError(
            f"unknown kind {kind!r}; choose one of {[k.value for k in ZimKind]}"
        ) from e


__all__ = ["build_server", "ServerState"]
