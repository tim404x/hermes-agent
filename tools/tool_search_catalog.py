"""Deferred-tool catalog for tool search: BM25 retrieval over deferrable tool
defs plus the budgeted, byte-stable catalog listing embedded in the bridge."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import snowballstemmer

# Reserved bridge names: a user/plugin/MCP tool may not take them (registry override
# protection rejects such registrations).
TOOL_SEARCH_NAME = "tool_search"
TOOL_DESCRIBE_NAME = "tool_describe"
TOOL_CALL_NAME = "tool_call"
BRIDGE_TOOL_NAMES = frozenset({TOOL_SEARCH_NAME, TOOL_DESCRIBE_NAME, TOOL_CALL_NAME})
# Chars-per-token rule of thumb; 4.0 slightly underestimates (fewer false activations).
CHARS_PER_TOKEN = 4.0


@dataclass
class CatalogEntry:
    """One deferrable tool, in a form the bridge tools can search and serve."""

    name: str
    description: str
    schema: dict[str, Any]  # the full {"type":"function", "function": {...}} entry
    source: str  # "mcp" | "plugin" | "other"
    source_name: str  # toolset name, e.g. "mcp-github" or "kanban"
    _tokens: list[str] = field(default_factory=list)  # pre-tokenized for BM25


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_thread_local = threading.local()


@functools.lru_cache(maxsize=16384)
def _stem(token: str) -> str:
    """Stem one token, memoized across stateless catalog rebuilds. Snowball stemmers carry
    mutable parsing state and bridge dispatch runs on parallel tool-call threads, so the
    stemmer is one-per-thread, created lazily."""
    if getattr(_thread_local, "stemmer", None) is None:
        _thread_local.stemmer = snowballstemmer.stemmer("english")
    return _thread_local.stemmer.stemWord(token)


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, Snowball-stemmed (English); shared by the index and
    query paths so "issues" matches ``create_issue``."""
    return [_stem(token.lower()) for token in _TOKEN_RE.findall(text)] if text else []


def _fn(td: dict[str, Any]) -> dict[str, Any]:
    """The ``function`` block of a tool-def (``{}`` when absent/None)."""
    return td.get("function") or {}


def _registry_entry(name: str) -> Any:
    """Registry entry for ``name``; None when unregistered OR the registry raises (lookup
    failures must never fail a bridge call). Lazy import: tests patch the registry."""
    try:
        from tools.registry import registry
        return registry.get_entry(name)
    except Exception:
        return None


def _registry_toolset(name: str) -> Optional[str]:
    """Toolset of a registered tool; None when unregistered or malformed (no str toolset)."""
    toolset = getattr(_registry_entry(name), "toolset", None)
    return toolset if isinstance(toolset, str) else None


_DEFAULT_REGISTRY_TOOLSET = _registry_toolset
_CATALOG_CACHE_LOCK = threading.Lock()
_BUILD_CATALOG_CACHE_MAX = 16
_BUILD_CATALOG_CACHE: OrderedDict[tuple, tuple[CatalogEntry, ...]] = OrderedDict()
_CATALOG_LISTING_CACHE_MAX = 32
_CATALOG_LISTING_CACHE: OrderedDict[tuple, tuple[Optional[str], str]] = OrderedDict()


def clear_catalog_caches() -> None:
    """Drop cached deferred-tool catalog & listing renders (used by tests)."""
    with _CATALOG_CACHE_LOCK:
        _BUILD_CATALOG_CACHE.clear()
        _CATALOG_LISTING_CACHE.clear()


def _session_overlay_sig() -> tuple[Optional[str], str]:
    """``(session_scope, overlay_digest)`` for the active session tool overlay, if any."""
    try:
        from tools.registry import _session_slot_key, registry
        slot = _session_slot_key()
        if slot is None:
            return (None, "")
        with registry._lock:
            entries = dict(registry._scoped_tools.get(slot) or {})
        if not entries:
            return (slot, "")
        overlay_rows = [
            (name, entry.toolset, entry.schema)
            for name, entry in sorted(entries.items())
        ]
        digest = hashlib.blake2b(
            json.dumps(overlay_rows, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"),
            digest_size=16,
        ).hexdigest()
        return (slot, digest)
    except Exception:
        return (None, "")


def _catalog_cache_scope() -> tuple[str, tuple[Optional[str], str], object, int, int]:
    """``(profile_home, session_overlay_sig, config_sig, registry_generation, check_fn_epoch)`` for cache keying."""
    try:
        from tools.registry import _current_config_sig, check_fn_cache_epoch, registry
        return (
            registry.current_scope_key(),
            _session_overlay_sig(),
            _current_config_sig(),
            registry._generation,
            check_fn_cache_epoch(),
        )
    except Exception:
        return ("", (None, ""), None, -1, -1)


def _toolset_map_snapshot() -> Optional[dict[str, str]]:
    """Single-lock snapshot of ``{tool_name: toolset}`` when ``_registry_toolset`` is unpatched."""
    if _registry_toolset is not _DEFAULT_REGISTRY_TOOLSET:
        return None
    try:
        from tools.registry import registry
        return registry.get_tool_to_toolset_map()
    except Exception:
        return None


def _entry_search_text(td: dict[str, Any], source_label: str = "") -> str:
    """Search-text blob: split name words + source label + description + top-level parameter
    names (schema bodies are noise with no recall gain). The ``mcp__`` prefix is dropped — it
    is in every MCP document, so its IDF is ~0. The source label lets a service-name query
    ("linear") reach a tool whose own name omits the vendor."""
    fn = _fn(td)
    name = fn.get("name", "")
    name = name.removeprefix("mcp__")
    name_words = re.sub(r"[_.:-]", " ", name)
    extra = source_label if source_label and source_label not in name_words.split() else ""
    param_names = " ".join(((fn.get("parameters") or {}).get("properties") or {}).keys())
    return f"{name_words} {extra} {fn.get('description', '') or ''} {param_names}"


def _classify_source(name: str, toolset_map: Optional[dict[str, str]] = None) -> tuple[str, str]:
    """Return (source_kind, source_name) for a registered tool name."""
    toolset = toolset_map.get(name) if toolset_map is not None else _registry_toolset(name)
    if not isinstance(toolset, str):
        return ("other", "")
    return ("mcp" if toolset.startswith("mcp-") else "plugin", toolset)


def _catalog_defs_sig(tool_defs: list[dict[str, Any]]) -> str:
    """Full-schema content digest of *tool_defs* so identical tool names with different
    parameter types, constraints, or descriptions never collide in the catalog cache."""
    payload = json.dumps(tool_defs, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


def build_catalog(tool_defs: list[dict[str, Any]]) -> list[CatalogEntry]:
    """Build the deferred-tool catalog from the deferrable subset of tool-defs.

    Cached per ``(profile_home, session_overlay_sig, config_sig, registry_generation,
    tool_defs_digest)`` so repeated searches over 500+ tools avoid re-tokenizing and
    re-locking the registry while never serving a stale schema or session overlay."""
    profile_home, overlay_sig, config_sig, reg_gen, _epoch = _catalog_cache_scope()
    use_cache = _registry_toolset is _DEFAULT_REGISTRY_TOOLSET and reg_gen >= 0
    cache_key = (profile_home, overlay_sig, config_sig, reg_gen, _catalog_defs_sig(tool_defs)) if use_cache else None
    if cache_key is not None:
        with _CATALOG_CACHE_LOCK:
            cached = _BUILD_CATALOG_CACHE.get(cache_key)
            if cached is not None:
                _BUILD_CATALOG_CACHE.move_to_end(cache_key)
                return list(cached)
    toolset_map = _toolset_map_snapshot()
    catalog: list[CatalogEntry] = []
    for td in tool_defs:
        fn = _fn(td)
        name = fn.get("name", "")
        if not name:
            continue
        source, source_name = _classify_source(name, toolset_map)
        # Index the human-facing label ("linear", not "mcp-linear").
        source_label = _listing_group_label(source_name) if source_name else ""
        catalog.append(CatalogEntry(
            name=name, description=fn.get("description", "") or "", schema=td, source=source,
            source_name=source_name, _tokens=_tokenize(_entry_search_text(td, source_label))))
    if cache_key is not None:
        with _CATALOG_CACHE_LOCK:
            _BUILD_CATALOG_CACHE[cache_key] = tuple(catalog)
            _BUILD_CATALOG_CACHE.move_to_end(cache_key)
            while len(_BUILD_CATALOG_CACHE) > _BUILD_CATALOG_CACHE_MAX:
                _BUILD_CATALOG_CACHE.popitem(last=False)
    return catalog


def _bm25_score(query_tokens: list[str], doc_tokens: list[str], doc_lengths: list[int],
                avg_dl: float, doc_freq: dict[str, int], n_docs: int, k1: float = 1.5,
                b: float = 0.75) -> float:
    """Standard BM25 for one query against one document (inlined; the catalog is bounded —
    typically < 500 tools — so a dependency is not worth it)."""
    score = 0.0
    dl = len(doc_tokens)
    doc_tf = Counter(doc_tokens)
    for q in query_tokens:
        df, tf = doc_freq.get(q, 0), doc_tf.get(q, 0)
        if df and tf:
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / max(avg_dl, 1.0)))
    return score


_CorpusStats = tuple[list[int], float, dict[str, int], int]  # doc_lengths, avg_dl, df, n_docs


def _corpus_stats(catalog: list[CatalogEntry]) -> _CorpusStats:
    """Compute the BM25 statistics shared by every query over a catalog."""
    doc_lengths = [len(entry._tokens) for entry in catalog]
    avg_dl = sum(doc_lengths) / max(len(doc_lengths), 1)
    doc_freq = Counter(tok for entry in catalog for tok in set(entry._tokens))
    return doc_lengths, avg_dl, dict(doc_freq), len(catalog)


def _gate_tokens(query_tokens: list[str], doc_freq: dict[str, int]) -> frozenset[str]:
    """The query tokens with the highest IDF: the words that name the intent. ``send``,
    ``read``, ``create`` sit in dozens of tool documents and separate nothing; ``gmail``,
    ``github``, ``incident`` sit in a few and separate everything. A document without one of
    them answered a different question, however many common tokens it shares. Equally rare
    tokens all gate: on a small catalog "owned echo" has both words in one tool each, and
    picking the first would hide the echo tool behind whichever tool says "owned"."""
    rarest = min(doc_freq.get(token, 0) for token in query_tokens)
    return frozenset(token for token in query_tokens if doc_freq.get(token, 0) == rarest)


# Relevance floor. The rarest-token gate stops queries whose intent word no tool carries; it
# does not stop a long hunt whose every word exists SOMEWHERE in the catalog while no single
# tool carries more than one of them (observed: "run shell command execute code python" -> a
# workflow-rerun tool sharing only "run"; the model read "results exist" as "it is in here"
# and re-searched 216 times). A document must also match MIN_QUERY_TERM_COVERAGE of the
# query's ANSWERABLE terms (present in at least one document) before it is offered. Coverage
# only engages from MIN_ANSWERABLE_TERMS_FOR_COVERAGE terms up: short queries ("list issues")
# legitimately differ from a tool by a word, and are where a coverage rule costs real recall.
MIN_QUERY_TERM_COVERAGE = 0.5
MIN_ANSWERABLE_TERMS_FOR_COVERAGE = 4


def _required_term_coverage(answerable_term_count: int) -> int:
    """How many of a query's ANSWERABLE unique terms a document must match to be offered:
    one below the engagement floor, else at least half, rounded up."""
    if answerable_term_count < MIN_ANSWERABLE_TERMS_FOR_COVERAGE:
        return 1
    return math.ceil(answerable_term_count * MIN_QUERY_TERM_COVERAGE)


def search_catalog(catalog: list[CatalogEntry], query: str, limit: int = 5, *,
                   corpus_stats: Optional[_CorpusStats] = None) -> list[CatalogEntry]:
    """Top-``limit`` catalog entries for ``query`` by BM25 (exact name match ranks first).

    Admission is by the query's rarest token (:func:`_gate_tokens`), not by ``score > 0``:
    BM25 is additive over the tokens a document shares with the query, so on a large catalog
    ``score > 0`` admits one-token matches and fills every slot with them (measured: "send
    gmail email" returned 5 incident tools that only shared ``email``). A token no document
    carries admits nothing; the caller's empty-group hint tells the model to retry without it.
    Long queries additionally need :func:`_required_term_coverage` of their answerable terms."""
    query_tokens = _tokenize(query) if catalog and limit > 0 else []
    if not query_tokens:
        return []
    corpus_stats = corpus_stats or _corpus_stats(catalog)
    doc_freq = corpus_stats[2]
    gates = _gate_tokens(query_tokens, doc_freq)
    answerable = {t for t in query_tokens if doc_freq.get(t, 0) > 0}
    required_terms = _required_term_coverage(len(answerable))
    exact_name = query.strip().lower()

    def _admitted(entry: CatalogEntry) -> bool:
        """Carries the intent word AND enough of the answerable terms (exact name is exempt)."""
        if entry.name.lower() == exact_name:
            return True
        tokens = set(entry._tokens)
        return not gates.isdisjoint(tokens) and sum(1 for t in answerable if t in tokens) >= required_terms

    scored = [
        (float("inf") if entry.name.lower() == exact_name
         else _bm25_score(query_tokens, entry._tokens, *corpus_stats), entry)
        for entry in catalog if _admitted(entry)]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [e for _, e in scored[:limit]]


# Sentence end: ., !, ? followed by whitespace/EOS, not inside e.g./i.e./etc.
_SENTENCE_END_RE = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)[.!?](?=\s|$)")


# A catalog line is its tool's first sentence: built-in tools keep that sentence within this cap
# and lead with the key capability (tests/tools/test_tool_search.py pins it), so no line clips.
CATALOG_SUMMARY_MAX_CHARS = 80


def _short_desc(description: str, max_chars: int = CATALOG_SUMMARY_MAX_CHARS) -> str:
    """First sentence of a tool description, clipped to ``max_chars`` on a word boundary.
    ``e.g.``/``i.e.``/``etc.`` do not end a sentence; whitespace normalization and the regex
    search stay linear-time on hostile input."""
    text = " ".join((description or "").split())
    m = _SENTENCE_END_RE.search(text)
    text = text[:m.end()] if m else text
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars]
    clipped = clipped.rsplit(" ", 1)[0] if " " in clipped else clipped
    return clipped.rstrip(",;: ") + "…"


def _listing_group_label(source_name: str) -> str:
    """Human-facing group heading for a toolset, e.g. ``mcp-github`` -> ``github``."""
    label = source_name or "other"
    return label.removeprefix("mcp-")


def hidden_declared_sources() -> list[dict[str, Any]]:
    """Return deterministic summaries for declared MCP servers hidden by their check."""
    from hermes_platform import declaration
    from tools.mcp.errors import unavailable_details
    from tools.registry import _check_fn_cached, registry

    grouped: dict[str, list[Any]] = {}
    for entry in registry.get_all_entries():
        if entry.toolset.startswith("mcp-"):
            grouped.setdefault(entry.toolset[4:], []).append(entry)
    rows: list[dict[str, Any]] = []
    for server_name in sorted(grouped):
        if declaration.lookup(server_name) is None:
            continue
        entries = grouped[server_name]
        if any(entry.check_fn is None or _check_fn_cached(entry.check_fn) for entry in entries):
            continue
        details = unavailable_details(server_name)
        if details is None:
            continue
        _decl, _current, sentence = details
        rows.append({"name": server_name, "tool_count": len(entries), "unavailable": sentence})
    return rows


def build_catalog_listing_with_form(
    deferrable: list[dict[str, Any]], *, max_tokens: int = 4000) -> tuple[Optional[str], str]:
    """Render the deferred-catalog manifest: ``- name: short desc`` lines grouped per source.
    Returns ``(text, form)``; form is ``"full"``, ``"names"``, ``"mixed"`` (oversized servers
    collapsed to a name + count line), ``"groups"`` (every server summarized) or ``"none"``
    (over budget even summarized -> text is None). Ordering is deterministic (sorted groups
    and tools) so the block is byte-stable — the request prefix stays cacheable. Degradation
    is PER SERVER, largest first: one huge server must not cost a small one its listing."""
    unavailable = hidden_declared_sources()
    profile_home, overlay_sig, config_sig, reg_gen, check_epoch = _catalog_cache_scope()
    use_cache = _registry_toolset is _DEFAULT_REGISTRY_TOOLSET and reg_gen >= 0
    cache_key: Optional[tuple] = None
    if use_cache:
        tool_sig = tuple(
            (_fn(td).get("name", ""), _fn(td).get("description", "") or "")
            for td in deferrable
        )
        unavail_sig = tuple(
            (row["name"], row.get("tool_count"), row.get("unavailable", ""))
            for row in unavailable
        )
        cache_key = (
            profile_home, overlay_sig, config_sig, reg_gen, check_epoch, max_tokens, tool_sig, unavail_sig,
        )
        with _CATALOG_CACHE_LOCK:
            cached = _CATALOG_LISTING_CACHE.get(cache_key)
            if cached is not None:
                _CATALOG_LISTING_CACHE.move_to_end(cache_key)
                return cached

    toolset_map = _toolset_map_snapshot()
    groups: dict[str, list[tuple[str, str]]] = {}
    for td in deferrable:
        fn = _fn(td)
        name = fn.get("name", "")
        if name:
            # _classify_source gives ("other", "") when unregistered; the label of "" is "other".
            label = _listing_group_label(_classify_source(name, toolset_map)[1])
            groups.setdefault(label, []).append((name, _short_desc(fn.get("description", ""))))
    if not groups and not unavailable:
        result: tuple[Optional[str], str] = (None, "none")
        if cache_key is not None:
            with _CATALOG_CACHE_LOCK:
                _CATALOG_LISTING_CACHE[cache_key] = result
                _CATALOG_LISTING_CACHE.move_to_end(cache_key)
                while len(_CATALOG_LISTING_CACHE) > _CATALOG_LISTING_CACHE_MAX:
                    _CATALOG_LISTING_CACHE.popitem(last=False)
        return result

    sorted_groups = {label: sorted(items) for label, items in groups.items()}
    rendered_cache: dict[tuple[str, str], str] = {}

    def render_group(label: str, mode: str) -> str:
        """Render one server's block. mode: 'full' | 'names' | 'summary'."""
        key = (label, mode)
        cached_block = rendered_cache.get(key)
        if cached_block is not None:
            return cached_block
        tools = sorted_groups[label]
        if mode == "summary":
            out = (f"{label} ({len(tools)} tools — names not listed; "
                   f"discover via `{TOOL_SEARCH_NAME}`)")
        elif mode == "full":
            lines = [f"- {name}: {desc}" if desc else f"- {name}" for name, desc in tools]
            out = "\n".join(lines if len(tools) == 1 else [f"{label} tools ({len(tools)}):", *lines])
        else:
            lines = [", ".join(name for name, _ in tools)] if len(tools) > 1 else [f"- {tools[0][0]}"]
            # A one-tool group's "<label> tools (1):" heading says nothing its single line does not.
            out = "\n".join(lines if len(tools) == 1 else [f"{label} tools ({len(tools)}):", *lines])
        rendered_cache[key] = out
        return out

    header = ("Deferred tool catalog (call schemas via "
              f"`{TOOL_DESCRIBE_NAME}`, invoke via `{TOOL_CALL_NAME}`):")
    unavailable_blocks = {
        row["name"]: (
            f"{row['name']} ({row['tool_count']} tools unavailable: {row['unavailable']})"
            if row.get("tool_count") is not None
            else f"{row['name']} (tools unavailable: {row['unavailable']})"
        )
        for row in unavailable
    }

    def assemble_if_fits(modes: dict[str, str]) -> Optional[str]:
        # Headless one-tool lines go first, straight under the catalog header: placed between
        # groups they would read as members of the group above them.
        singles = [render_group(label, modes[label]) for label in sorted(groups)
                   if len(groups[label]) == 1 and modes[label] != "summary"]
        available_blocks = {label: render_group(label, modes[label]) for label in groups
                            if len(groups[label]) > 1 or modes[label] == "summary"}
        blocks = [
            available_blocks[label] if label in available_blocks else unavailable_blocks[label]
            for label in sorted(available_blocks | unavailable_blocks)
        ]
        text = "\n".join([header] + singles + blocks)
        return text if math.ceil(len(text) / CHARS_PER_TOKEN) <= max_tokens else None

    def _finish(res: tuple[Optional[str], str]) -> tuple[Optional[str], str]:
        if cache_key is not None:
            with _CATALOG_CACHE_LOCK:
                _CATALOG_LISTING_CACHE[cache_key] = res
                _CATALOG_LISTING_CACHE.move_to_end(cache_key)
                while len(_CATALOG_LISTING_CACHE) > _CATALOG_LISTING_CACHE_MAX:
                    _CATALOG_LISTING_CACHE.popitem(last=False)
        return res

    for mode in ("full", "names"):  # 1. everything full; 2. everything names-only
        text = assemble_if_fits({lbl: mode for lbl in groups})
        if text is not None:
            return _finish((text, mode))
    # 3. Collapse the LARGEST rendered groups first (deterministic: size then label); the servers
    # left uncollapsed get their full lines back when those fit, else names-only.
    summarized: set[str] = set()
    for lbl in sorted(groups, key=lambda lbl: (-len(render_group(lbl, "names")), lbl)):
        summarized.add(lbl)
        for rest in ("full", "names"):
            text = assemble_if_fits({g: "summary" if g in summarized else rest for g in groups})
            if text is not None:
                return _finish((text, "groups" if len(summarized) == len(groups) else "mixed"))
    return _finish((None, "none"))
