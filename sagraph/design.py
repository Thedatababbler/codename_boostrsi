"""Design rules M1-M5 (user instruction 2026-12-24, NewtonBench): candidate slots assigned by code, weights that act,
replicated trials, tried-candidate memory, playbook portability. Every rule sits behind a flag of GrowthOptions so it
can be switched off for ablations. An adapter opts in by setting `adapter.growth_options`; without it sagraph.rounds
keeps the earlier behaviour (tau2, Frontier-Eng).

M1  each round has n slots (3); slot i gets an aspect (A tool type / tool chain, B budget and control, C other
    details) and a target symptom from the code; the planner only fills in the content. A candidate that does not
    match its slot (declared aspect, evidence of that aspect in its changes, target symptom, a required new node
    type) or repeats an already rejected candidate is invalid and the planner is asked again (up to 3 attempts).
M2  a. the highest-weight symptom gets at least one slot, the rest in proportion to weight (largest remainder);
    b. a symptom targeted last round that did not fall by >= 30% (its weight doubles through the tracker, cap 2^3)
       gets one more slot this round, and one of its slots must add a node type/impl not yet tried for it;
    c. over a task set the selection measure is the weighted mean score, w = 1/(0.1 + p) capped at 5x the mean
       (sagraph.weights.task_weights), reported next to the unweighted mean; d. on one task the plain score.
M3  the control and every candidate run R times (seeds paired); accept the best mean only if it beats the control's
    mean by >= margin * |control mean| and wins in >= min_seed_wins of the paired seeds.
M4  the planner sees every candidate tried so far on this task (accepted, rejected, voided) with its symptom, node
    types and score against the control.
M5  playbook entries store the branches they depend on, the domain and the graph signature; reused on another graph
    or domain, the planner first rewrites the entry for that graph; original and rewritten versions are recorded.
Ablations: no_weights (uniform slots, unweighted selection), single_candidate (1 slot), no_freeze, no_playbook.
"""
from __future__ import annotations

import difflib
import json
import re
import statistics as stt
from dataclasses import asdict, dataclass, field

from sagraph.graph import Graph, GraphError, apply_patch, structure_hash, validate_patch

ASPECTS = ("A", "B", "C")
ASPECT_TEXT = {"A": "tool type or tool chain (which tools are called, by the program or by a skill, and in what "
                    "order)",
               "B": "budget and control (how many calls or experiments, loops, stop or switch conditions)",
               "C": "other details (the prompt content of a skill, a check, a model or sampling setting)"}
BUDGET_KEY = re.compile(r"max_|budget|limit|calls|experiments|iter|stop|patience|n_|num_|time", re.I)
SAMPLING_KEY = re.compile(r"temperature|top_p|top_k|reasoning|model|sampling|max_tokens", re.I)


@dataclass
class GrowthOptions:
    slots_by_code: bool = True        # M1
    n_slots: int = 3                  # single_candidate ablation: 1
    weighted_slots: bool = True       # M2a/b; no_weights ablation: uniform slots
    weighted_selection: bool = True   # M2c; no_weights ablation: unweighted mean
    replicates: int = 3               # M3
    accept_margin: float = 0.01
    min_seed_wins: int = 2
    tried_memory: bool = True         # M4
    playbook_rewrite: bool = True     # M5
    final_without_tools: bool = True  # M6 (applied by the dataset's agent)
    freeze: bool = True               # no_freeze ablation: False
    use_playbook: bool = True         # no_playbook ablation: False
    max_planner_asks: int = 3
    repeat_lost_rounds: int = 2
    repeat_similarity: float = 0.9    # M1 "essentially the same content"
    ablation: str = ""
    notes: list = field(default_factory=list)

    @classmethod
    def for_ablation(cls, name: str = "", **kw) -> "GrowthOptions":
        o = cls(ablation=name, **kw)
        if name in ("", "full"):
            pass
        elif name == "no_weights":
            o.weighted_slots = o.weighted_selection = False
        elif name == "single_candidate":
            o.n_slots = 1
        elif name == "no_freeze":
            o.freeze = False
        elif name == "no_playbook":
            o.use_playbook = False
        else:
            raise ValueError(f"unknown ablation {name!r}")
        return o

    def to_json(self) -> dict:
        return asdict(self)


# ---- M1/M2: slots ------------------------------------------------------------------------------------------------
def unresolved_last_round(tracker) -> list[str]:
    """Symptoms targeted in the previous round whose share did not fall by >= 30% into the current window."""
    if len(tracker.windows) < 2:
        return []
    f0, f1, tg = tracker.windows[-2], tracker.windows[-1], tracker.targeted[-2]
    return sorted(c for c in tg if f0.get(c, 0.0) > 0 and f1.get(c, 0.0) > 0.7 * f0.get(c, 0.0))


def _largest_remainder(weights: dict, n: int) -> dict:
    tot = sum(weights.values())
    if tot <= 0 or n <= 0:
        return {c: 0 for c in weights}
    raw = {c: n * w / tot for c, w in weights.items()}
    cnt = {c: int(v) for c, v in raw.items()}
    rest = sorted(weights, key=lambda c: (-(raw[c] - cnt[c]), -weights[c], c))
    for c in rest[: n - sum(cnt.values())]:
        cnt[c] += 1
    return cnt


def assign_slots(table: list[dict], n: int, rnd: int, unresolved: list[str] = (), weighted: bool = True) -> list[dict]:
    """table: SymptomTracker.table() rows (sorted by weight). Returns n slots {slot, aspect, symptom,
    require_new_type, reason}. Aspects rotate with the round so that no symptom is always paired with one aspect."""
    present = [r for r in table if r["share"] > 0] or table[:max(1, n)]
    names = [r["category"] for r in present]
    if not names:
        return []
    if weighted:
        w = {r["category"]: max(r["weight"], 1e-9) for r in present}
        top = max(names, key=lambda c: (w[c], c))
        cnt = _largest_remainder(w, n)
        if cnt[top] == 0:                                   # M2a: the highest weight gets at least one slot
            donor = min((c for c in names if cnt[c] > 0), key=lambda c: (w[c], c))
            cnt[donor] -= 1
            cnt[top] += 1
        extra = [c for c in unresolved if c in w]
        for c in extra:                                     # M2b: one more slot for an unresolved symptom
            donors = [d for d in names if cnt[d] > 0 and d != c and d not in extra]
            if sum(cnt.values()) >= n and donors:
                d = min(donors, key=lambda x: (w[x], x))
                cnt[d] -= 1
            if sum(cnt.values()) < n or donors:
                cnt[c] += 1
        order = sorted(names, key=lambda c: (-w[c], c))
        syms = [c for c in order for _ in range(cnt[c])][:n]
        reason = {c: ("highest weight" if c == top else "share of weight") + (
            "; unresolved last round: one more slot, a new node type" if c in extra else "") for c in names}
    else:                                                   # no_weights ablation: uniform, round robin
        order = sorted(names)
        syms = [order[(rnd * n + i) % len(order)] for i in range(n)]
        extra, reason = [], {c: "uniform (no-weights ablation)" for c in names}
    slots, need_new = [], set(extra)
    for i, s in enumerate(syms):
        req = s in need_new
        need_new.discard(s)
        slots.append({"slot": i + 1, "aspect": ASPECTS[(i + rnd) % 3], "symptom": s, "require_new_type": req,
                      "reason": reason.get(s, "")})
    return slots


def slots_text(slots: list[dict], tried_types: dict) -> str:
    rows = []
    for s in slots:
        r = (f"  slot {s['slot']}: aspect {s['aspect']} = {ASPECT_TEXT[s['aspect']]}; target symptom "
             f"{s['symptom']} ({s['reason']})")
        if s["require_new_type"]:
            tried = sorted(f"{t}/{i}" for t, i in tried_types.get(s["symptom"], ()))
            r += ("; REQUIRED: add at least one node of a type/impl not yet tried for this symptom (tried: "
                  + (", ".join(tried) or "none") + ")")
        rows.append(r)
    return "\n".join(rows)


def slot_rules(slots: list[dict], tried_types: dict) -> str:
    return (f"- The code has assigned {len(slots)} slot(s) this round; give exactly one candidate per slot, in slot "
            "order, with \"slot\", \"aspect\" and \"target_symptom\" equal to the slot's:\n"
            + slots_text(slots, tried_types) + "\n"
            "- A candidate's changes must actually be of its slot's aspect: A adds or re-chains tools (a tool node, or "
            "a skill's allowed_tools); B changes budget or control (call or experiment limits, loops, stop "
            "conditions); C changes other details (a skill or check prompt, a check node, a sampling setting). A "
            "candidate may change several nodes at once; it need not be a single edit.\n"
            "- Do not repeat a candidate that was already rejected on this task (same symptom, same node types, "
            "essentially the same content) - see the list of candidates tried so far.")


def aspect_evidence(c: dict) -> set:
    """Aspects for which the candidate's changes give evidence (M1 slot match)."""
    ev = set()
    prompts = c.get("prompts") or {}
    for op in c.get("changes") or []:
        if not isinstance(op, dict):
            continue
        k = op.get("op")
        if k == "add_node" and isinstance(op.get("node"), dict):
            nd = op["node"]
            p = nd.get("params") or {}
            if nd.get("type") == "tool" or "allowed_tools" in p:
                ev.add("A")
            if any(BUDGET_KEY.search(x) for x in p):
                ev.add("B")
            if nd.get("type") == "check" or nd.get("prompt") or any(SAMPLING_KEY.search(x) for x in p):
                ev.add("C")
        elif k == "add_edge" and (op.get("kind") == "loop" or op.get("max_iter")):
            ev.add("B")
        elif k == "set_params":
            p = op.get("params") or {}
            if "allowed_tools" in p:
                ev.add("A")
            if any(BUDGET_KEY.search(x) for x in p):
                ev.add("B")
            if any(SAMPLING_KEY.search(x) for x in p):
                ev.add("C")
    if prompts:
        ev.add("C")
    return ev


def _content(c: dict) -> str:
    return json.dumps({"changes": c.get("changes"), "prompts": c.get("prompts") or {}}, sort_keys=True,
                      ensure_ascii=False)


def added_types(c: dict) -> set:
    return {(ch["node"].get("type"), ch["node"].get("impl")) for ch in (c.get("changes") or [])
            if isinstance(ch, dict) and ch.get("op") == "add_node" and isinstance(ch.get("node"), dict)}


def is_repeat(c: dict, rejected: list[dict], threshold: float = 0.9) -> dict | None:
    """M1: same symptom, same node types and essentially the same content as a rejected candidate."""
    for r in rejected:
        if r.get("target_symptom") != c.get("target_symptom") or added_types(r) != added_types(c):
            continue
        try:
            if structure_hash(r.get("changes") or []) == structure_hash(c.get("changes") or []):
                same = difflib.SequenceMatcher(None, json.dumps(r.get("prompts") or {}, sort_keys=True),
                                               json.dumps(c.get("prompts") or {}, sort_keys=True)).ratio()
                if same >= threshold or not (r.get("prompts") or c.get("prompts")):
                    return r
        except (KeyError, TypeError, AttributeError):
            pass
        if difflib.SequenceMatcher(None, _content(r), _content(c)).ratio() >= threshold:
            return r
    return None


def check_slot_candidates(graph: Graph, cands: list, catalog: dict, categories: list, slots: list[dict],
                          tried_types: dict, rejected: list[dict], threshold: float = 0.9) -> tuple[list, list]:
    """(per-candidate problems, set problems) under the slot rules."""
    per = []
    for i, c in enumerate(cands):
        errs = []
        if not isinstance(c, dict):
            per.append([f"candidate is not a JSON object: {str(c)[:100]}"])
            continue
        s = slots[i] if i < len(slots) else None
        if s is None:
            per.append([f"there are only {len(slots)} slot(s); candidate {i + 1} has no slot"])
            continue
        for k in ("target_symptom", "aspect", "why", "changes"):
            if k not in c:
                errs.append(f"missing field {k!r}")
        if c.get("slot") not in (None, s["slot"], str(s["slot"])):
            errs.append(f"slot is {c.get('slot')!r}; candidate {i + 1} must fill slot {s['slot']}")
        if c.get("aspect") != s["aspect"]:
            errs.append(f"aspect is {c.get('aspect')!r}; slot {s['slot']} has aspect {s['aspect']}")
        if c.get("target_symptom") != s["symptom"]:
            errs.append(f"target_symptom is {c.get('target_symptom')!r}; slot {s['slot']} targets {s['symptom']}")
        if c.get("target_symptom") not in categories:
            errs.append(f"target_symptom {c.get('target_symptom')!r} is not a known category")
        if not errs:
            try:
                h = apply_patch(graph, c["changes"], c.get("prompts") or {})
                errs += validate_patch(graph, h, catalog)
            except GraphError as e:
                errs.append(str(e))
            except (TypeError, AttributeError, KeyError) as e:
                errs.append(f"malformed changes: {e}")
        if not errs and s["aspect"] not in aspect_evidence(c):
            errs.append(f"the changes show no change of aspect {s['aspect']} ({ASPECT_TEXT[s['aspect']]})")
        if not errs and s["require_new_type"] and not (added_types(c) - set(tried_types.get(s["symptom"], ()))):
            errs.append(f"slot {s['slot']} requires a node of a type/impl not yet tried for {s['symptom']}")
        if not errs and catalog.get("prompt_paths"):
            errs += catalog["prompt_paths"](c.get("prompts") or {})
        if not errs:
            r = is_repeat(c, rejected, threshold)
            if r is not None:
                errs.append(f"repeats a rejected candidate ({r.get('round')} {r.get('label')}): same symptom, same "
                            "node types, essentially the same content")
        per.append(errs)
    set_errs = [] if len(cands) == len(slots) else [f"expected {len(slots)} candidates (one per slot), got "
                                                    f"{len(cands)}"]
    return per, set_errs


# ---- M3: replicated decision -------------------------------------------------------------------------------------
def replicated_decision(control: list[float], arms: dict, margin: float = 0.01, min_wins: int = 2) -> dict:
    """control: scores per replicate (seed order); arms: label -> scores per replicate (same seeds). Best arm by mean;
    accepted iff mean_best - mean_ctrl >= margin * |mean_ctrl| and > 0, and it wins >= min_wins paired seeds."""
    cm = stt.fmean(control) if control else float("nan")
    per = {}
    for lab, sc in arms.items():
        if not sc:
            per[lab] = {"mean": None, "seed_wins": 0, "effect": None, "win": False, "scores": sc}
            continue
        m = stt.fmean(sc)
        wins = sum(a > b for a, b in zip(sc, control))
        need = min(min_wins, len(sc))
        ok = m > cm and (m - cm) >= margin * abs(cm) and wins >= need
        per[lab] = {"mean": m, "seed_wins": wins, "effect": m - cm, "win": ok, "scores": sc}
    valid = {k: v for k, v in per.items() if v["mean"] is not None}
    best = max(valid, key=lambda k: (valid[k]["mean"], k)) if valid else None
    acc = bool(best and per[best]["win"])
    return {"control_mean": cm, "control_scores": control, "per_arm": per, "best": best, "accepted": acc,
            "margin": margin * abs(cm) if control else None, "min_seed_wins": min_wins}


def weighted_task_mean(scores: dict, p: dict) -> dict:
    """M2c: scores task -> score of the arm; p task -> current normalised score (task weights)."""
    from sagraph.weights import task_weights
    w = task_weights({t: p.get(t, 0.0) for t in scores})
    return {"weighted": sum(w[t] * scores[t] for t in scores), "unweighted": stt.fmean(scores.values()),
            "weights": w}


# ---- M4: memory --------------------------------------------------------------------------------------------------
def memory_rows(history: list[dict]) -> list[dict]:
    """One row per candidate tried so far (from rounds.jsonl records)."""
    out = []
    for rec in history:
        dec = rec.get("decision") or {}
        per = dec.get("per_arm") or {}
        voided = dec.get("voided_arms") or {}
        for c in rec.get("candidates") or []:
            lab = c["label"]
            ev = per.get(lab) or {}
            status = ("accepted" if dec.get("accepted") and dec.get("best") == lab
                      else "voided" if lab in voided else "rejected")
            out.append({"round": rec.get("round"), "label": lab, "source": c.get("source"),
                        "target_symptom": c.get("target_symptom"), "aspect": c.get("aspect"),
                        "node_types": sorted(f"{t}/{i}" for t, i in added_types(c)),
                        "result": ev.get("result", ev.get("mean")), "control": dec.get("control_result"),
                        "effect": ev.get("effect"), "status": status,
                        "void_reason": (voided.get(lab) or {}).get("reason") if lab in voided else None,
                        "changes": c.get("changes"), "prompts": c.get("prompts"), "why": c.get("why")})
    return out


def memory_text(rows: list[dict], max_rows: int = 60) -> str:
    if not rows:
        return "(none yet)"
    lines = []
    for r in rows[-max_rows:]:
        res = r["result"]
        ctl = r["control"]
        f = (lambda x: f"{x:.4g}" if isinstance(x, (int, float)) else str(x))
        lines.append(f"- {r['round']} {r['label']} [{r['status']}] symptom {r['target_symptom']}, aspect "
                     f"{r['aspect']}, node types {', '.join(r['node_types']) or '(none added)'}; score {f(res)} vs "
                     f"control {f(ctl)}" + (f"; voided: {r['void_reason']}" if r.get("void_reason") else "")
                     + (f"; why: {str(r['why'])[:160]}" if r.get("why") else ""))
    return "\n".join(lines)


# ---- M5: playbook portability ------------------------------------------------------------------------------------
def graph_signature(g: Graph) -> str:
    return structure_hash([{"op": "add_node", "node": {"id": n.id, "type": n.type, "impl": n.impl,
                                                       "params": n.params, "prompt": n.prompt}}
                           for n in sorted(g.nodes.values(), key=lambda n: n.id)])


REWRITE_PROMPT = """A playbook entry was recorded on another graph{domain_note}. Rewrite it for the CURRENT graph below so
that it does the same thing here: re-anchor its insertions on nodes of the current graph, use tool and node
implementations that exist in the current catalog, and adapt the wording of its prompts to this task (keep the idea;
do not add a different idea). Keep its target symptom and aspect.

# Playbook entry (original)
symptom: {symptom}
aspect: {aspect}
recorded on domain {src_domain}, graph nodes {src_nodes}; it depended on earlier branches {depends}
changes: {changes}
prompts: {prompts}

# Current graph (readable)
{graph}

# Current graph (JSON)
{graph_json}

# Node implementations, parameters, tools and prompt placeholders here
{catalog}

Patch operations are the same as for any candidate (add_node, insert, add_edge, set_params); frozen nodes may not be
changed. Reply with JSON only: {{"changes": [...], "prompts": {{"<name>": "<full text>"}}, "note": "<what you changed>"}}"""


def needs_rewrite(entry: dict, graph: Graph, domain: str) -> bool:
    b = entry["branch"]
    return (b.get("domain") not in (None, domain)) or (b.get("graph_signature") not in (None, graph_signature(graph)))


def rewrite_entry(chat, entry: dict, graph: Graph, catalog: dict, catalog_text: str, domain: str,
                  max_asks: int = 3, log=lambda r: None) -> dict | None:
    """Ask the planner to rewrite a playbook entry for the current graph; returns {changes, prompts, note, raw} or
    None if no legal rewrite was obtained in max_asks."""
    from sagraph.planner import parse_json
    b = entry["branch"]
    msgs = [{"role": "user", "content": REWRITE_PROMPT.format(
        domain_note=f" (domain {b.get('domain')})" if b.get("domain") not in (None, domain) else "",
        symptom=entry["symptom"]["category"], aspect=b.get("aspect"), src_domain=b.get("domain"),
        src_nodes=b.get("graph_nodes"), depends=b.get("depends_on") or "(none)",
        changes=json.dumps(b["changes"], ensure_ascii=False), prompts=json.dumps(b.get("prompts") or {},
                                                                                ensure_ascii=False),
        graph=graph.text(), graph_json=json.dumps(graph.to_json(), ensure_ascii=False), catalog=catalog_text)}]
    raws = []
    for a in range(max_asks):
        r = chat(msgs)
        raws.append(r["content"])
        probs = []
        try:
            out = parse_json(r["content"])
            h = apply_patch(graph, out["changes"], out.get("prompts") or {})
            probs = validate_patch(graph, h, catalog)
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError, GraphError) as e:
            probs = [f"{type(e).__name__}: {e}"]
        log({"rewrite_attempt": a, "problems": probs})
        if not probs:
            return {"changes": out["changes"], "prompts": out.get("prompts") or {}, "note": out.get("note", ""),
                    "raw": raws}
        msgs = msgs + [{"role": "assistant", "content": r["content"]},
                       {"role": "user", "content": "Problems:\n- " + "\n- ".join(probs)
                        + "\nReturn the corrected JSON object."}]
    return None
