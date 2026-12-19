"""Runs one pass of a graph (entry -> END) with dataset-supplied node implementations."""
from __future__ import annotations

from typing import Callable, Optional

from sagraph.graph import END, Graph

MAX_NODE_EXECS = 60      # runaway guard per pass (loops are bounded by max_iter anyway)


def other(outcome: str) -> str:
    return "no" if outcome == "yes" else "yes"


def run_pass(g: Graph, state, impl: Callable, trace: Optional[list] = None, stop: Callable = lambda s: False):
    """impl(node, state) -> "yes"/"no" for check nodes, anything for the others. `stop(state)` ends the pass early
    (e.g. the arm's step budget is used up). trace receives (node id, outcome) per executed node."""
    nid, loops, n = g.entry, {}, 0
    while nid != END:
        n += 1
        if n > MAX_NODE_EXECS:
            if trace is not None:
                trace.append(("__guard__", "max node executions"))
            return "guard"
        node = g.nodes[nid]
        out = impl(node, state)
        if trace is not None:
            trace.append((nid, out if node.type == "check" else None))
        if stop(state):
            return "stopped"
        if node.type == "check":
            out = "yes" if out == "yes" else "no"
            e = g.next_edge(nid, out)
            if e.kind == "loop":
                c = loops.get((nid, out), 0) + 1
                loops[(nid, out)] = c
                if c > e.max_iter:
                    e = g.next_edge(nid, other(out))
        else:
            e = g.next_edge(nid, None)
            if e.kind == "loop":           # a tool/skill loop edge: taken max_iter times, then the pass ends
                c = loops.get((nid, None), 0) + 1
                loops[(nid, None)] = c
                if c > e.max_iter:
                    return "end"
        nid = e.dst
    return "end"
