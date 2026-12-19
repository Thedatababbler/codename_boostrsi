"""Playbook (design doc section 3; R3).

Entry: symptom (category, one-line description, how to detect it), branch (patch that applies directly, new prompt
texts, aspect A/B/C, structure hash), evidence (one row per trial: task, round, candidate result, control result,
measure, effect, win), status. Entries with the same symptom category and the same branch structure merge
automatically (their evidence is pooled). After each task the planner groups entries that are the same idea in other
words (group_entries); the grouping and its reasons are saved, and a group's evidence is pooled for ranking.
Rank within a symptom: (wins + 1) / (tries + 2) * mean effect. General: won on >= 2 distinct tasks with win rate >=
0.5; otherwise unverified.
"""
from __future__ import annotations

import json
import statistics as st
import threading
from pathlib import Path

from sagraph.graph import structure_hash


class Playbook:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[dict] = []
        self.groupings: list[dict] = []
        self.lock = threading.Lock()
        if self.path and self.path.exists():
            d = json.load(open(self.path))
            self.entries, self.groupings = d["entries"], d.get("groupings", [])

    def save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            json.dump({"entries": self.entries, "groupings": self.groupings, "ranking": self.ranking()},
                      open(tmp, "w"), indent=1, ensure_ascii=False)
            tmp.replace(self.path)

    def copy_to(self, path) -> "Playbook":
        p = Playbook(None)
        p.entries, p.groupings, p.path = json.loads(json.dumps(self.entries)), json.loads(json.dumps(
            self.groupings)), Path(path)
        p.save()
        return p

    def restore_from(self, path):
        """Replace the contents with a saved copy (restart of an unfinished task)."""
        d = json.load(open(path))
        with self.lock:
            self.entries, self.groupings = d["entries"], d.get("groupings", [])
        self.save()

    # ---- write --------------------------------------------------------------------------------------------------
    def record(self, symptom: dict, branch: dict, evidence: dict, source: str) -> str:
        """symptom {category, description, detect}; branch {changes, prompts, aspect}; evidence {task, round,
        candidate, control, measure, effect, win}. Merges by (category, structure hash). Returns the entry id."""
        h = structure_hash(branch["changes"])
        with self.lock:
            e = next((x for x in self.entries if x["symptom"]["category"] == symptom["category"]
                      and x["branch"]["structure"] == h), None)
            if e is None:
                e = {"id": f"pb{len(self.entries):03d}", "symptom": symptom,
                     "branch": {**branch, "structure": h}, "evidence": [], "sources": [], "merged_from": []}
                self.entries.append(e)
            elif branch.get("prompts") != e["branch"].get("prompts") or symptom != e["symptom"]:
                e["merged_from"].append({"symptom": symptom, "prompts": branch.get("prompts"),
                                         "reason": "same symptom category and same branch structure"})
            e["evidence"].append(evidence)
            e["sources"].append(source)
            self.save()
            return e["id"]

    def backfill_score_only(self, symptom_measures=("weighted_symptom_rate",)) -> int:
        """User fix 4 (2026-12-08): only a score improvement is a win. Rows decided on symptom rates stay as tries:
        win -> False, effect -> 0.0 (no arm improved the score in those rounds); the original values are kept under
        win_symptom_rule / effect_symptom_rule. Returns the number of rows changed."""
        n = 0
        with self.lock:
            for e in self.entries:
                for r in e["evidence"]:
                    if r.get("measure") in symptom_measures and "win_symptom_rule" not in r:
                        r["win_symptom_rule"], r["effect_symptom_rule"] = r.get("win"), r.get("effect")
                        r["win"], r["effect"] = False, 0.0
                        r["backfilled"] = "2026-12-08 score-only rule"
                        n += 1
            self.save()
        return n

    # ---- statistics ---------------------------------------------------------------------------------------------
    def group_of(self, eid) -> list[str]:
        for g in (self.groupings[-1]["groups"] if self.groupings else []):
            if eid in g["members"]:
                return g["members"]
        return [eid]

    def stats(self, eid) -> dict:
        ids = self.group_of(eid)
        ev = [r for x in self.entries if x["id"] in ids for r in x["evidence"]]
        tries = len(ev)
        wins = sum(bool(r["win"]) and r.get("measure") not in ("weighted_symptom_rate",) for r in ev)
        eff = st.fmean(r["effect"] for r in ev) if ev else 0.0
        tasks_won = {r["task"] for r in ev if r["win"]}
        general = len(tasks_won) >= 2 and tries and wins / tries >= 0.5
        return {"tries": tries, "wins": wins, "mean_effect": eff, "tasks": len({r["task"] for r in ev}),
                "tasks_won": len(tasks_won), "score": (wins + 1) / (tries + 2) * eff,
                "status": "general" if general else "unverified", "group": ids}

    def ranking(self) -> dict:
        out = {}
        for e in self.entries:
            out.setdefault(e["symptom"]["category"], []).append({"id": e["id"], **self.stats(e["id"])})
        for c in out:
            out[c].sort(key=lambda r: (-r["score"], -r["tries"], r["id"]))
        return out

    # ---- use ----------------------------------------------------------------------------------------------------
    def matching(self, categories) -> list[dict]:
        """Entries whose symptom category is among `categories` (winners and losers), ranked."""
        rk = self.ranking()
        out = []
        for c in categories:
            for r in rk.get(c, []):
                e = next(x for x in self.entries if x["id"] == r["id"])
                out.append({**e, "stats": r})
        return out

    def top_candidate(self, categories, applicable, exclude=()) -> dict | None:
        """The top-ranked matching entry (over the given categories, in weight order) that can be applied to the
        current graph and was not tried on this task before. applicable(entry) -> bool."""
        best = None
        for e in self.matching(categories):
            if e["id"] in exclude or not applicable(e):
                continue
            if best is None or (e["stats"]["score"], e["stats"]["tries"]) > (best["stats"]["score"],
                                                                             best["stats"]["tries"]):
                best = e
        return best

    def record_grouping(self, after_task: str, groups: list[dict], raw: str):
        """groups: [{"members": [ids], "reason": str}] from the planner; every entry ends up in exactly one group."""
        ids = [e["id"] for e in self.entries]
        seen, clean = set(), []
        for g in groups:
            m = [i for i in g.get("members", []) if i in ids and i not in seen]
            if m:
                seen |= set(m)
                clean.append({"members": m, "reason": str(g.get("reason", ""))})
        clean += [{"members": [i], "reason": "not grouped"} for i in ids if i not in seen]
        with self.lock:
            self.groupings.append({"after_task": after_task, "groups": clean, "raw": raw})
            self.save()
