import json
import logging
import re
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("graphrag")

app = FastAPI(title="GraphRAG Pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================================================================
# Shared constants
# ======================================================================

ALLOWED_ENTITY_TYPES = {"Person", "Organization", "Product", "Framework"}
ALLOWED_RELATIONS = {"FOUNDED", "DEVELOPED", "INTEGRATED_INTO", "HIRED", "AUTHORED"}

ORG_KEYWORDS = {
    "inc", "inc.", "llc", "corp", "corp.", "corporation", "labs", "lab",
    "ai", "technologies", "technology", "systems", "solutions", "team",
    "research", "university", "institute", "group", "ltd", "co", "co.",
    "company", "foundation", "ventures", "partners",
}

# Suffixes checked against the *end* of each token (not just whole-token
# equality) so compound names like "OpenAI" or "DeepMind" (no space
# before "AI"/"Mind") still get caught, not just "Meta AI" style names
# with a space.
ORG_SUFFIXES = (
    "ai", "labs", "lab", "inc", "corp", "llc", "ltd", "co",
    "technologies", "systems", "solutions", "team", "research",
    "university", "institute", "group", "foundation",
)

# A short list of extremely common AI-industry org names that show up
# constantly in this kind of text and don't fit the suffix/keyword
# heuristics on their own (e.g. "OpenAI" is one token, "Google" has no
# organizational suffix at all). Kept intentionally small.
KNOWN_ORG_NAMES = {
    "openai", "deepmind", "google deepmind", "anthropic", "google",
    "microsoft", "meta", "amazon", "ibm", "nvidia",
}

PRODUCT_KEYWORDS = {"product", "tool", "platform", "app", "application", "service"}
FRAMEWORK_KEYWORDS = {"framework", "library", "sdk", "engine", "toolkit"}

# Proper-noun run: one or more Title-Case / ALLCAPS tokens, allowing
# internal '&', '.', '-' (e.g. "Harrison Chase", "OpenAI", "Meta AI",
# "R&D Labs"). Capped at 5 tokens to avoid swallowing whole sentences.
NAME = r"[A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*){0,4}"


def _clean(name: str) -> str:
    return re.sub(r"[.,;:]+$", "", name.strip())


# ======================================================================
# Endpoint 1: /extract-graph
# ======================================================================

# Each pattern: (compiled regex, relation, source_group, target_group)
# Passive forms are listed before their corresponding active forms so
# the intervening "was ... by" doesn't get mis-split; in practice the
# active pattern's rigid "NAME <space> KEYWORD" adjacency requirement
# already fails to match passive phrasing (there's an extra "was"
# token in between), but we still order them defensively.
_REL_PATTERNS: List[Tuple[re.Pattern, str, str, str]] = []


def _add(trigger_regex: str, relation: str, source_first: bool):
    # Allow up to 4 lowercase filler words (e.g. "the paper on", "a tool
    # called") between the trigger and the entity that follows it in the
    # regex -- real sentences often insert a descriptive noun phrase
    # rather than putting the entity immediately after the verb/"by".
    # Filler tokens are required to start lowercase, so they can never
    # accidentally consume a real (capitalized) entity name.
    pattern = re.compile(
        rf"(?P<a>{NAME})\s+{trigger_regex}(?:\s+[a-z][\w\-]*){{0,4}}\s+(?P<b>{NAME})"
    )
    if source_first:
        _REL_PATTERNS.append((pattern, relation, "a", "b"))
    else:
        _REL_PATTERNS.append((pattern, relation, "b", "a"))


AUX = r"(?:was|were|is|are|has\s+been|have\s+been)"

# FOUNDED
_add(rf"{AUX}\s+founded\s+by", "FOUNDED", source_first=False)
_add(r"(?:found|founds|founded)", "FOUNDED", source_first=True)

# DEVELOPED (covers created / developed / built / designed -- "created"
# is treated as a synonym for DEVELOPED since CREATED is not in the
# allowed relation set; see caveat in project notes)
_add(rf"{AUX}\s+(?:created|develops?|developed|built|designed)\s+by", "DEVELOPED", source_first=False)
_add(r"(?:creates?|created|develops?|developed|builds?|built|designs?|designed)", "DEVELOPED", source_first=True)

# INTEGRATED_INTO -- both active ("X integrates into Y") and the
# passive-with-"is/was" form ("X is integrated into Y") point the same
# direction (a -> b), unlike the other relations, since integration
# doesn't flip subject/object under passive voice.
_add(rf"{AUX}\s+integrated\s+into", "INTEGRATED_INTO", source_first=True)
_add(r"(?:integrates?|integrated)\s+(?:with|into)", "INTEGRATED_INTO", source_first=True)

# HIRED
_add(rf"{AUX}\s+hired\s+by", "HIRED", source_first=False)
_add(r"(?:hires?|hired)", "HIRED", source_first=True)

# AUTHORED
_add(rf"{AUX}\s+authored\s+by", "AUTHORED", source_first=False)
_add(r"(?:authors?|authored)", "AUTHORED", source_first=True)


def _infer_type(name: str, slot_hint: str) -> str:
    """slot_hint is one of: 'person', 'org', 'framework_product',
    'framework_product_authored'. Keyword overrides take priority over
    the structural slot guess."""
    if name.strip().lower() in KNOWN_ORG_NAMES:
        return "Organization"

    tokens = {t.strip(".,").lower() for t in name.split()}
    if tokens & ORG_KEYWORDS:
        return "Organization"
    if any(tok.endswith(suffix) for tok in tokens for suffix in ORG_SUFFIXES):
        return "Organization"
    if tokens & PRODUCT_KEYWORDS:
        return "Product"
    if tokens & FRAMEWORK_KEYWORDS:
        return "Framework"

    if slot_hint == "person":
        return "Person"
    if slot_hint == "org":
        return "Organization"
    if slot_hint == "framework_product_authored":
        # Authored artifacts default to Product (closest fit in the
        # allowed type set for something like a paper or a tool).
        return "Product"
    # Default for created/developed/integrated targets.
    return "Framework"


_SLOT_HINTS: Dict[str, Tuple[str, str]] = {
    # relation -> (source_slot_hint, target_slot_hint)
    "FOUNDED": ("person", "org"),
    "DEVELOPED": ("person", "framework_product"),
    "INTEGRATED_INTO": ("framework_product", "framework_product"),
    "HIRED": ("org", "person"),
    "AUTHORED": ("person", "framework_product_authored"),
}


def extract_graph_from_text(text: str) -> Dict[str, Any]:
    entities_types: Dict[str, Set[str]] = {}
    relationships: List[Dict[str, str]] = []
    seen_rel_keys: Set[Tuple[str, str, str]] = set()

    # Work sentence by sentence so an entity match doesn't accidentally
    # bridge two unrelated sentences.
    sentences = re.split(r"(?<=[.!?])\s+", text.strip()) if text else []

    for sent in sentences:
        for pattern, relation, src_key, tgt_key in _REL_PATTERNS:
            for m in pattern.finditer(sent):
                source = _clean(m.group(src_key))
                target = _clean(m.group(tgt_key))
                if not source or not target or source == target:
                    continue

                src_hint, tgt_hint = _SLOT_HINTS[relation]
                src_type = _infer_type(source, src_hint)
                tgt_type = _infer_type(target, tgt_hint)

                entities_types.setdefault(source, set()).add(src_type)
                entities_types.setdefault(target, set()).add(tgt_type)

                key = (source, target, relation)
                if key not in seen_rel_keys:
                    seen_rel_keys.add(key)
                    relationships.append(
                        {"source": source, "target": target, "relation": relation}
                    )

    # Resolve a single type per entity: prefer Organization (keyword-
    # verified, high confidence) if it was ever inferred, then fall back
    # to whatever else was seen.
    entities = []
    for name, types in entities_types.items():
        if "Organization" in types:
            final_type = "Organization"
        else:
            final_type = sorted(types)[0]
        entities.append({"name": name, "type": final_type})

    return {"entities": entities, "relationships": relationships}


# ======================================================================
# Endpoint 2: /graph-query  (multi-hop BFS reasoning)
# ======================================================================

_RELATION_KEYWORD_MAP = [
    (re.compile(r"integrat", re.I), "INTEGRATED_INTO"),
    (re.compile(r"creat|develop|built|build|design", re.I), "DEVELOPED"),
    (re.compile(r"found", re.I), "FOUNDED"),
    (re.compile(r"hir", re.I), "HIRED"),
    (re.compile(r"author|wrote|written", re.I), "AUTHORED"),
]

_TARGET_TYPE_MAP = [
    (re.compile(r"\bwho\b", re.I), "Person"),
    (re.compile(r"which\s+organi[sz]ation|what\s+organi[sz]ation|which\s+company|what\s+company", re.I), "Organization"),
    (re.compile(r"which\s+framework|what\s+framework", re.I), "Framework"),
    (re.compile(r"which\s+product|what\s+product", re.I), "Product"),
]


def _build_adjacency(entities: List[Dict[str, Any]], relationships: List[Dict[str, Any]]):
    type_by_name = {e.get("name"): e.get("type") for e in entities if e.get("name")}
    adjacency: Dict[str, List[Tuple[str, str]]] = {}
    for rel in relationships:
        s, t, r = rel.get("source"), rel.get("target"), rel.get("relation")
        if not s or not t:
            continue
        adjacency.setdefault(s, []).append((t, r))
        adjacency.setdefault(t, []).append((s, r))
        type_by_name.setdefault(s, None)
        type_by_name.setdefault(t, None)
    return adjacency, type_by_name


def _bfs_shortest_path(
    adjacency: Dict[str, List[Tuple[str, str]]],
    start: str,
    type_by_name: Dict[str, Optional[str]],
    target_type: Optional[str],
    allowed_relations: Optional[Set[str]],
) -> Optional[List[str]]:
    """Shortest path from `start` to any node matching target_type
    (or any other node if target_type is None), optionally restricted
    to edges whose relation is in allowed_relations."""
    if start not in adjacency and start not in type_by_name:
        return None

    visited = {start}
    queue = deque([[start]])
    while queue:
        path = queue.popleft()
        node = path[-1]
        for neighbor, relation in adjacency.get(node, []):
            if allowed_relations and relation not in allowed_relations:
                continue
            if neighbor in visited:
                continue
            new_path = path + [neighbor]
            if len(new_path) > 1:
                if target_type is None or type_by_name.get(neighbor) == target_type:
                    return new_path
            visited.add(neighbor)
            queue.append(new_path)
    return None


def answer_graph_query(question: str, graph: Dict[str, Any]) -> Dict[str, Any]:
    entities = graph.get("entities") or []
    relationships = graph.get("relationships") or []
    adjacency, type_by_name = _build_adjacency(entities, relationships)

    q_lower = question or ""

    # Anchor entities: any graph entity name that appears verbatim in the
    # question, longest names first so "Harrison Chase" is preferred over
    # a coincidental partial match.
    names = sorted(type_by_name.keys(), key=len, reverse=True)
    anchors = [n for n in names if n and n.lower() in q_lower.lower()]

    target_type = None
    for pattern, ttype in _TARGET_TYPE_MAP:
        if pattern.search(q_lower):
            target_type = ttype
            break

    allowed_relations = {rel for pattern, rel in _RELATION_KEYWORD_MAP if pattern.search(q_lower)}

    best_path: Optional[List[str]] = None
    for anchor in anchors:
        # Try relation-restricted search first (more precise), then fall
        # back to an unrestricted search from the same anchor.
        for rel_filter in (allowed_relations or None, None):
            path = _bfs_shortest_path(adjacency, anchor, type_by_name, target_type, rel_filter)
            if path and (best_path is None or len(path) < len(best_path)):
                best_path = path
            if path:
                break
        if best_path:
            break

    # Last-resort fallback: if nothing matched via anchors, but a
    # target_type was requested, just return any node of that type with
    # a trivial single-node "path" so the response is never empty.
    if not best_path:
        if target_type:
            for name, t in type_by_name.items():
                if t == target_type:
                    best_path = [name]
                    break
        elif anchors:
            best_path = [anchors[0]]

    if not best_path:
        return {"answer": "Unknown", "reasoning_path": [], "hops": 0}

    answer = best_path[-1]
    hops = max(len(best_path) - 1, 0)
    return {"answer": answer, "reasoning_path": best_path, "hops": hops}


# ======================================================================
# Endpoint 3: /community-summary
# ======================================================================

_RELATION_PHRASE = {
    "FOUNDED": "founded",
    "DEVELOPED": "developed",
    "INTEGRATED_INTO": "integrates with",
    "HIRED": "hired",
    "AUTHORED": "authored",
}


def summarize_community(community_id: str, entities: List[str], relationships: List[Dict[str, Any]]) -> str:
    entities = [e for e in (entities or []) if e]
    relationships = [r for r in (relationships or []) if r.get("source") and r.get("target")]

    if not entities and not relationships:
        return f"Community {community_id} has no entities or relationships."

    if not relationships:
        return f"This community includes {', '.join(entities)}."

    degree: Dict[str, int] = {}
    for r in relationships:
        degree[r["source"]] = degree.get(r["source"], 0) + 1
        degree[r["target"]] = degree.get(r["target"], 0) + 1

    center = max(degree, key=lambda n: (degree[n], -entities.index(n) if n in entities else 0))

    sentences = [f"This community centers around {center}."]
    mentioned = set()
    for r in relationships:
        phrase = _RELATION_PHRASE.get(r["relation"], r["relation"].lower().replace("_", " "))
        sentences.append(f"{r['source']} {phrase} {r['target']}.")
        mentioned.add(r["source"])
        mentioned.add(r["target"])

    leftover = [e for e in entities if e not in mentioned]
    if leftover:
        sentences.append(f"Other entities in this community include {', '.join(leftover)}.")

    return " ".join(sentences)


# ======================================================================
# Routes
# ======================================================================


class ExtractRequest(BaseModel):
    chunk_id: Optional[str] = None
    text: Optional[str] = ""


class GraphQueryRequest(BaseModel):
    question: Optional[str] = ""
    graph: Optional[Dict[str, Any]] = None


class CommunitySummaryRequest(BaseModel):
    community_id: Optional[str] = None
    entities: Optional[List[str]] = None
    relationships: Optional[List[Dict[str, Any]]] = None


@app.get("/")
def home():
    return {"status": "running"}


@app.post("/extract-graph")
async def extract_graph_route(request: Request):
    try:
        raw = await request.json()
    except Exception:
        logger.info("EXTRACT_GRAPH_UNPARSEABLE")
        return JSONResponse(content={"entities": [], "relationships": []})

    logger.info("EXTRACT_GRAPH_REQUEST: %s", json.dumps(raw)[:2000])

    try:
        req = ExtractRequest(**raw) if isinstance(raw, dict) else ExtractRequest()
    except Exception:
        return JSONResponse(content={"entities": [], "relationships": []})

    try:
        result = extract_graph_from_text(req.text or "")
    except Exception:
        logger.exception("EXTRACT_GRAPH_FAILED")
        result = {"entities": [], "relationships": []}

    logger.info("EXTRACT_GRAPH_RESPONSE chunk_id=%r: %s", req.chunk_id, json.dumps(result)[:2000])
    return JSONResponse(content=result)


@app.post("/graph-query")
async def graph_query_route(request: Request):
    try:
        raw = await request.json()
    except Exception:
        logger.info("GRAPH_QUERY_UNPARSEABLE")
        return JSONResponse(content={"answer": "Unknown", "reasoning_path": [], "hops": 0})

    logger.info("GRAPH_QUERY_REQUEST: %s", json.dumps(raw)[:2000])

    try:
        req = GraphQueryRequest(**raw) if isinstance(raw, dict) else GraphQueryRequest()
    except Exception:
        return JSONResponse(content={"answer": "Unknown", "reasoning_path": [], "hops": 0})

    try:
        result = answer_graph_query(req.question or "", req.graph or {})
    except Exception:
        logger.exception("GRAPH_QUERY_FAILED")
        result = {"answer": "Unknown", "reasoning_path": [], "hops": 0}

    logger.info("GRAPH_QUERY_RESPONSE: %s", json.dumps(result)[:2000])
    return JSONResponse(content=result)


@app.post("/community-summary")
async def community_summary_route(request: Request):
    try:
        raw = await request.json()
    except Exception:
        logger.info("COMMUNITY_SUMMARY_UNPARSEABLE")
        return JSONResponse(content={"community_id": None, "summary": ""})

    logger.info("COMMUNITY_SUMMARY_REQUEST: %s", json.dumps(raw)[:2000])

    try:
        req = CommunitySummaryRequest(**raw) if isinstance(raw, dict) else CommunitySummaryRequest()
    except Exception:
        return JSONResponse(content={"community_id": None, "summary": ""})

    try:
        summary = summarize_community(req.community_id, req.entities or [], req.relationships or [])
    except Exception:
        logger.exception("COMMUNITY_SUMMARY_FAILED")
        summary = ""

    result = {"community_id": req.community_id, "summary": summary}
    logger.info("COMMUNITY_SUMMARY_RESPONSE: %s", json.dumps(result)[:2000])
    return JSONResponse(content=result)
