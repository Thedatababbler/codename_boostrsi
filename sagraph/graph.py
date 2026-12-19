"""The searched object: a graph that describes how one agent works on a task (design doc 2026-12-05, sections 2.1,
2.4; R1, R2a).

Nodes (three types):
  tool   the program calls a tool and puts the result in context (no model call);
  skill  one model call with a specific prompt; inside it the model may call the tools the node allows
         (params.allowed_tools, at most params.max_tool_calls calls, hard limit 30);
  check  a rule (params.rule) or one model call (impl "model_check", a prompt that ends in YES / NO) that decides a
         condition; its two outcomes "yes" / "no" are the branches.
Edges (three kinds):
  seq     the only edge out of a tool or skill node;
  branch  the edge out of a check node for one outcome;
  loop    a branch edge that goes back upstream; it carries max_iter (1..5); after max_iter traversals within one
          pass the check's other outcome is taken.
One pass runs from `entry` to the terminal END; the base loop (repeat passes) is implicit and shown as
`"outer_loop": true` in the file. The graph without loop edges must be acyclic, every node reachable from entry and
able to reach END.

A graph file (JSON) holds the nodes, edges, every prompt it uses (full text), and the frozen set; it can be loaded
and run unchanged on another task (node implementations come from the dataset adapter, by name).

Growth (R2a): a candidate is a patch - a list of operations - applied to the current graph:
  add_node    a new node (new id);
  insert      on an existing edge (src, outcome): src -> path[0] -> ... -> path[-1] -> old target; the path holds new
              nodes only; a check node inside the path continues the path on outcome `on` (default "yes") and needs
              its other outcome added with add_edge;
  add_edge    an outgoing edge of a NEW node (to any node or END);
  set_params  parameters of a NEW node;
  add_prompt  a new prompt (full text) under a new name.
Frozen nodes (everything accepted so far, the base graph included) are never deleted or changed; a frozen edge may
only be split by inserting new nodes (it must still lead, through new nodes only, from its source to its target).
validate_patch() checks this, and freeze() marks everything after an accepted round.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

END = "END"
NODE_TYPES = ("tool", "skill", "check")
EDGE_KINDS = ("seq", "branch", "loop")
OUTCOMES = ("yes", "no")
MAX_TOOL_CALLS_HARD = 30
MAX_LOOP_ITER = 5
PLACEHOLDER = re.compile(r"\{([a-z_]+(?::[A-Za-z0-9_]+)?)\}")


@dataclass
class Node:
    id: str
    type: str
    impl: str                       # adapter implementation name (tool name, "skill", a rule check, "model_check")
    params: dict = field(default_factory=dict)
    prompt: Optional[str] = None     # prompt name (skill, model_check)
    note: str = ""                   # one-line description (shown to the planner and in reports)
    added_round: Optional[str] = None


@dataclass
class Edge:
    src: str
    dst: str
    kind: str = "seq"
    when: Optional[str] = None       # "yes" / "no" for branch and loop edges
    max_iter: Optional[int] = None   # loop edges


class GraphError(ValueError):
    pass


class Graph:
    def __init__(self, name: str, entry: str, nodes: list[Node], edges: list[Edge], prompts: dict,
                 frozen_nodes=(), frozen_edges=(), history=()):
        self.name, self.entry = name, entry
        self.nodes = {n.id: n for n in nodes}
        self.edges = list(edges)
        self.prompts = dict(prompts)
        self.frozen_nodes = set(frozen_nodes)
        self.frozen_edges = set(tuple(e) for e in frozen_edges)     # (src, when or "", dst)
        self.history = list(history)                                # accepted patches with their round tag

    # ---- serialisation ------------------------------------------------------------------------------------------
    def to_json(self) -> dict:
        return {"name": self.name, "entry": self.entry, "outer_loop": True,
                "nodes": [asdict(n) for n in self.nodes.values()], "edges": [asdict(e) for e in self.edges],
                "prompts": self.prompts, "frozen_nodes": sorted(self.frozen_nodes),
                "frozen_edges": sorted(list(e) for e in self.frozen_edges), "history": self.history}

    @staticmethod
    def from_json(d: dict) -> "Graph":
        return Graph(d["name"], d["entry"], [Node(**n) for n in d["nodes"]], [Edge(**e) for e in d["edges"]],
                     d.get("prompts", {}), d.get("frozen_nodes", ()), d.get("frozen_edges", ()), d.get("history", ()))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=1, ensure_ascii=False)

    @staticmethod
    def load(path) -> "Graph":
        return Graph.from_json(json.load(open(path)))

    def copy(self) -> "Graph":
        return Graph.from_json(copy.deepcopy(self.to_json()))

    # ---- structure ----------------------------------------------------------------------------------------------
    def out_edges(self, nid: str) -> list[Edge]:
        return [e for e in self.edges if e.src == nid]

    def next_edge(self, nid: str, outcome: Optional[str]) -> Edge:
        es = self.out_edges(nid)
        if self.nodes[nid].type != "check":
            return es[0]
        return next(e for e in es if e.when == outcome)

    def edge_key(self, e: Edge) -> tuple:
        return (e.src, e.when or "", e.dst)

    def freeze(self, tag: str):
        self.frozen_nodes = set(self.nodes)
        self.frozen_edges = {self.edge_key(e) for e in self.edges}

    def text(self) -> str:
        """Readable rendering: every node with its type, implementation, parameters, allowed tools; every edge."""
        lines = [f"graph {self.name}: entry {self.entry}; after END the next pass starts at {self.entry} (outer loop)"]
        for n in self.nodes.values():
            fz = "frozen" if n.id in self.frozen_nodes else "new"
            tools = n.params.get("allowed_tools")
            lines.append(f"  [{n.type}] {n.id} impl={n.impl} ({fz}{', added ' + n.added_round if n.added_round else ''})"
                         + (f" prompt={n.prompt}" if n.prompt else "")
                         + (f" params={json.dumps(n.params, sort_keys=True)}" if n.params else "")
                         + (f" tools={tools}" if tools is not None else "") + (f" - {n.note}" if n.note else ""))
        for e in self.edges:
            lines.append(f"  {e.src} -{e.kind}{'[' + e.when + ']' if e.when else ''}"
                         f"{'(max ' + str(e.max_iter) + ')' if e.max_iter else ''}-> {e.dst}")
        return "\n".join(lines)


# ---- validation -----------------------------------------------------------------------------------------------------
def validate(g: Graph, catalog: dict) -> list[str]:
    """catalog: {"tool": {impl: {param: allowed values or callable}}, "skill": {...}, "check": {...},
    "agent_tools": set of tool names a skill may call, "placeholders": set of prompt placeholders}.
    Returns a list of problems (empty = legal)."""
    errs = []
    if g.entry not in g.nodes:
        errs.append(f"entry {g.entry!r} is not a node")
    for n in g.nodes.values():
        if n.type not in NODE_TYPES:
            errs.append(f"{n.id}: unknown node type {n.type!r}")
            continue
        impls = catalog.get(n.type, {})
        if n.impl not in impls:
            errs.append(f"{n.id}: unknown {n.type} implementation {n.impl!r} (known: {sorted(impls)})")
            continue
        spec = impls[n.impl]
        for k, v in n.params.items():
            if k not in spec:
                errs.append(f"{n.id}: unknown parameter {k!r} for {n.impl} (known: {sorted(spec)})")
                continue
            ok = spec[k](v) if callable(spec[k]) else v in spec[k]
            if not ok:
                errs.append(f"{n.id}: bad value {v!r} for parameter {k!r}")
        if n.type == "skill":
            mt = n.params.get("max_tool_calls", 0)
            if not isinstance(mt, int) or mt < 0 or mt > MAX_TOOL_CALLS_HARD:
                errs.append(f"{n.id}: max_tool_calls must be an integer in 0..{MAX_TOOL_CALLS_HARD}")
            bad = set(n.params.get("allowed_tools", [])) - set(catalog.get("agent_tools", ()))
            if bad:
                errs.append(f"{n.id}: allowed_tools not available: {sorted(bad)}")
        if n.type == "skill" or n.impl == "model_check":
            if not n.prompt or n.prompt not in g.prompts:
                errs.append(f"{n.id}: needs a prompt that exists in the graph's prompts")
            else:
                bad = {p for p in PLACEHOLDER.findall(g.prompts[n.prompt])
                       if p.split(":")[0] not in catalog.get("placeholders", set())}
                if bad:
                    errs.append(f"{n.id}: unknown placeholders in prompt {n.prompt!r}: {sorted(bad)}")
    for e in g.edges:
        if e.src not in g.nodes:
            errs.append(f"edge from unknown node {e.src!r}")
        if e.dst != END and e.dst not in g.nodes:
            errs.append(f"edge to unknown node {e.dst!r}")
        if e.kind not in EDGE_KINDS:
            errs.append(f"edge {e.src}->{e.dst}: unknown kind {e.kind!r}")
        if e.kind == "loop" and not (isinstance(e.max_iter, int) and 1 <= e.max_iter <= MAX_LOOP_ITER):
            errs.append(f"loop edge {e.src}->{e.dst}: max_iter must be 1..{MAX_LOOP_ITER}")
    if errs:
        return errs
    for n in g.nodes.values():
        es = g.out_edges(n.id)
        if n.type == "check":
            whens = sorted(e.when or "" for e in es)
            if whens != ["no", "yes"] or any(e.kind not in ("branch", "loop") for e in es):
                errs.append(f"check {n.id}: needs exactly one 'yes' and one 'no' edge (kind branch or loop), has "
                            f"{[(e.kind, e.when, e.dst) for e in es]}")
            if all(e.kind == "loop" for e in es) and es:
                errs.append(f"check {n.id}: at most one of its two edges may be a loop")
        else:
            if len(es) != 1 or es[0].kind not in ("seq", "loop") or es[0].when:
                errs.append(f"{n.type} {n.id}: needs exactly one outgoing edge, of kind 'seq' or 'loop' (with "
                            f"max_iter) and no 'when' (only check nodes branch), has "
                            f"{[(e.kind, e.when, e.dst) for e in es]}")
    if errs:
        return errs
    fwd = [e for e in g.edges if e.kind != "loop"]
    # acyclic without loop edges (Kahn)
    indeg = {n: 0 for n in g.nodes}
    for e in fwd:
        if e.dst != END:
            indeg[e.dst] += 1
    q = [n for n, d in indeg.items() if d == 0]
    seen = 0
    while q:
        x = q.pop()
        seen += 1
        for e in fwd:
            if e.src == x and e.dst != END:
                indeg[e.dst] -= 1
                if indeg[e.dst] == 0:
                    q.append(e.dst)
    if seen != len(g.nodes):
        errs.append("the graph has a cycle that is not a loop edge")
    # loop edges go back upstream
    for e in g.edges:
        if e.kind == "loop" and not reaches(g, e.dst, e.src, fwd):
            errs.append(f"loop edge {e.src}->{e.dst} does not go back upstream")
    reach = reachable(g, g.entry, g.edges)
    for n in g.nodes:
        if n not in reach:
            errs.append(f"node {n} is not reachable from the entry")
        elif not reaches(g, n, END, g.edges):
            errs.append(f"node {n} cannot reach END")
    errs += tool_outputs_shown(g, catalog)
    return errs


def tool_outputs_shown(g: Graph, catalog: dict) -> list[str]:
    """User fix 1 (2026-12-08): the output of every tool node must appear in the prompt of the skill node that follows
    it. catalog["tool_outputs"] = {tool impl: placeholders that show its output} (tools not listed, e.g. evaluate or
    notes_write, are exempt); a prompt also shows a tool node's output through {slot:<its slot>} or the generic
    catalog["generic_output_placeholder"]. From the tool node, every path is followed through tool and check nodes up
    to the first skill node; each such skill must show the output. If no skill node follows on any path, the output
    must be read by a check node listed in catalog["tool_output_checks"][impl] (e.g. try_run -> try_run_finished);
    otherwise the candidate is illegal."""
    spec = catalog.get("tool_outputs")
    if not spec:
        return []
    generic = catalog.get("generic_output_placeholder")
    errs = []
    for n in g.nodes.values():
        if n.type != "tool" or n.impl not in spec:
            continue
        slot = n.params.get("into") or n.impl
        shows = {f"slot:{slot}"} | set(spec[n.impl]) | ({generic} if generic else set())
        skills, checks, seen, st = set(), set(), {n.id}, [e.dst for e in g.out_edges(n.id)]
        while st:
            x = st.pop()
            if x == END or x in seen:
                continue
            seen.add(x)
            m = g.nodes[x]
            if m.type == "skill":
                skills.add(x)
                continue
            if m.type == "check":
                checks.add(m.impl)
            st.extend(e.dst for e in g.out_edges(x))
        if skills:
            for s in sorted(skills):
                ph = set(PLACEHOLDER.findall(g.prompts.get(g.nodes[s].prompt or "", "")))
                if not ph & shows:
                    errs.append(f"tool node {n.id}: its output is not shown in the prompt of the following skill "
                                f"node {s} (use one of {sorted('{' + p + '}' for p in shows)})")
        elif not checks & set(catalog.get("tool_output_checks", {}).get(n.impl, ())):
            errs.append(f"tool node {n.id}: its output is not shown to any following skill node and not read by any "
                        f"check node")
    return errs


def reachable(g: Graph, start: str, edges) -> set:
    seen, st = {start}, [start]
    while st:
        x = st.pop()
        for e in edges:
            if e.src == x and e.dst not in seen:
                seen.add(e.dst)
                if e.dst != END:
                    st.append(e.dst)
    return seen


def reaches(g: Graph, a: str, b: str, edges) -> bool:
    return b in reachable(g, a, edges)


# ---- patches --------------------------------------------------------------------------------------------------------
def apply_patch(g: Graph, changes: list, prompts: dict | None = None, tag: str = "") -> Graph:
    """Returns a new graph (g is not changed). Raises GraphError on an operation that cannot be applied or that would
    touch a frozen node."""
    h = g.copy()
    new_ids = set()
    auto = []          # edges created by insert; an explicit add_edge for the same (source, outcome) overrides them
    for p_name, text in (prompts or {}).items():
        if p_name in h.prompts and h.prompts[p_name] != text:
            raise GraphError(f"prompt {p_name!r} already exists with a different text (use a new name)")
        h.prompts[p_name] = text
    for i, op in enumerate(changes):
        kind = op.get("op")
        try:
            if kind == "add_node":
                nd = dict(op["node"])
                if nd["id"] in h.nodes or nd["id"] == END:
                    raise GraphError(f"node id {nd['id']!r} already exists")
                h.nodes[nd["id"]] = Node(id=nd["id"], type=nd["type"], impl=nd["impl"],
                                         params=dict(nd.get("params") or {}), prompt=nd.get("prompt"),
                                         note=nd.get("note", ""), added_round=tag or None)
                new_ids.add(nd["id"])
            elif kind == "add_prompt":
                if op["name"] in h.prompts and h.prompts[op["name"]] != op["text"]:
                    raise GraphError(f"prompt {op['name']!r} already exists")
                h.prompts[op["name"]] = op["text"]
            elif kind == "insert":
                src, when, path = op["edge"]["src"], op["edge"].get("when"), list(op["path"])
                if not path or any(p not in new_ids for p in path):
                    raise GraphError("insert: the path must consist of nodes added by this candidate")
                cands = [e for e in h.edges if e.src == src and (e.when or None) == (when or None)]
                if len(cands) != 1:
                    raise GraphError(f"insert: no unique edge out of {src!r} with outcome {when!r}")
                e = cands[0]
                old_dst = e.dst
                e.dst = path[0]
                on = op.get("on", "yes")
                for a, b in zip(path, path[1:] + [old_dst]):
                    ne = Edge(a, b, "branch", on) if h.nodes[a].type == "check" else Edge(a, b, "seq")
                    h.edges.append(ne)
                    auto.append(ne)
            elif kind == "add_edge":
                if op["src"] not in new_ids:
                    raise GraphError(f"add_edge: source {op['src']!r} is not a node added by this candidate")
                h.edges.append(Edge(op["src"], op["dst"], op.get("kind", "seq"), op.get("when"), op.get("max_iter")))
            elif kind == "set_params":
                if op["node"] not in new_ids:
                    raise GraphError(f"set_params: {op['node']!r} is not a node added by this candidate")
                h.nodes[op["node"]].params.update(op["params"])
            else:
                raise GraphError(f"unknown operation {kind!r}")
        except KeyError as e:
            raise GraphError(f"change {i} ({kind}): missing field {e}") from None
    # an insert-created edge is dropped when the candidate also gave an explicit edge from the same new node with the
    # same outcome (the explicit one states the intent); identical duplicates collapse
    explicit = {(e.src, e.when or None) for e in h.edges if not any(e is a for a in auto) and e.src in new_ids}
    h.edges = [e for e in h.edges if not (any(e is a for a in auto) and (e.src, e.when or None) in explicit)]
    return h


def validate_patch(g: Graph, h: Graph, catalog: dict) -> list[str]:
    """h = apply_patch(g, ...): legal graph, frozen nodes unchanged, frozen edges only split by new nodes."""
    errs = validate(h, catalog)
    for nid in g.frozen_nodes:
        if nid not in h.nodes:
            errs.append(f"frozen node {nid} was removed")
        elif asdict(h.nodes[nid]) != asdict(g.nodes[nid]):
            errs.append(f"frozen node {nid} was changed")
        elif h.nodes[nid].prompt and h.prompts.get(h.nodes[nid].prompt) != g.prompts.get(g.nodes[nid].prompt):
            errs.append(f"prompt of frozen node {nid} was changed")
    new = set(h.nodes) - set(g.nodes)
    for (src, when, dst) in g.frozen_edges:
        # the frozen edge must still lead from src (same outcome) to dst, through new nodes only
        first = [e for e in h.edges if e.src == src and (e.when or "") == when]
        if len(first) != 1:
            errs.append(f"frozen edge {src}[{when}]->{dst} was removed")
            continue
        ok, st, seen = False, [first[0].dst], set()
        while st and not ok:
            x = st.pop()
            if x == dst:
                ok = True
                break
            if x in new and x not in seen:
                seen.add(x)
                st.extend(e.dst for e in h.edges if e.src == x)
        if not ok:
            errs.append(f"frozen edge {src}[{when}]->{dst} no longer leads to {dst} through new nodes")
    return errs


def frozen_unchanged(before: Graph, after: Graph) -> list[str]:
    """The automatic check for the report: every node frozen in `before` is present and identical in `after` (with
    its prompt), and every frozen edge of `before` still leads from its source (same outcome) to its target, through
    nodes that are new in `after` only."""
    probs = [f"node {nid}" for nid in before.frozen_nodes
             if nid not in after.nodes or asdict(after.nodes[nid]) != asdict(before.nodes[nid])
             or (before.nodes[nid].prompt and after.prompts.get(after.nodes[nid].prompt)
                 != before.prompts.get(before.nodes[nid].prompt))]
    new = set(after.nodes) - set(before.nodes)
    for (src, when, dst) in before.frozen_edges:
        first = [e for e in after.edges if e.src == src and (e.when or "") == when]
        ok, st, seen = False, [e.dst for e in first], set()
        while st and not ok and len(first) == 1:
            x = st.pop()
            if x == dst:
                ok = True
            elif x in new and x not in seen:
                seen.add(x)
                st.extend(e.dst for e in after.edges if e.src == x)
        if not ok:
            probs.append(f"edge {src}[{when}]->{dst}")
    return probs


def structure_hash(changes: list) -> str:
    """Branch structure for playbook merging: operations with node ids renamed in order of appearance and prompt
    texts left out (the same structure written in other words merges; wording is grouped later by the planner)."""
    ren = {}

    def r(x):
        if x is None or x == END:
            return x
        return ren.get(x, x)

    canon = []
    for op in changes:
        k = op.get("op")
        if k == "add_node":
            nd = op["node"]
            ren[nd["id"]] = f"n{len(ren)}"
            canon.append(("add_node", ren[nd["id"]], nd.get("type"), nd.get("impl"),
                          json.dumps(nd.get("params") or {}, sort_keys=True), bool(nd.get("prompt"))))
    for op in changes:
        k = op.get("op")
        if k == "insert":
            canon.append(("insert", op["edge"]["src"], op["edge"].get("when"), tuple(r(p) for p in op["path"]),
                          op.get("on", "yes")))
        elif k == "add_edge":
            canon.append(("add_edge", r(op["src"]), r(op["dst"]), op.get("kind", "seq"), op.get("when"),
                          op.get("max_iter")))
        elif k == "set_params":
            canon.append(("set_params", r(op["node"]), json.dumps(op["params"], sort_keys=True)))
    return hashlib.sha1(json.dumps(canon).encode()).hexdigest()[:12]


def rename_new_nodes(changes: list, prompts: dict, existing: set, prefix: str) -> tuple[list, dict]:
    """Give the patch's new nodes and prompts fresh names (to apply a playbook branch to another graph)."""
    ids = [op["node"]["id"] for op in changes if op.get("op") == "add_node"]
    ren = {}
    for i in ids:
        j, k = f"{prefix}{i}", 1
        while j in existing:
            j, k = f"{prefix}{i}_{k}", k + 1
        ren[i] = j
    pren = {p: f"{prefix}{p}" for p in (prompts or {})}
    out = []
    for op in copy.deepcopy(changes):
        k = op.get("op")
        if k == "add_node":
            op["node"]["id"] = ren[op["node"]["id"]]
            if op["node"].get("prompt") in pren:
                op["node"]["prompt"] = pren[op["node"]["prompt"]]
        elif k == "insert":
            op["path"] = [ren.get(p, p) for p in op["path"]]
        elif k == "add_edge":
            op["src"], op["dst"] = ren.get(op["src"], op["src"]), ren.get(op["dst"], op["dst"])
        elif k == "set_params":
            op["node"] = ren.get(op["node"], op["node"])
        elif k == "add_prompt":
            op["name"] = pren.get(op["name"], op["name"])
        out.append(op)
    return out, {pren[p]: t for p, t in (prompts or {}).items()}


def n_changes(changes: list) -> int:
    return len([op for op in changes if op.get("op") != "add_prompt"])
