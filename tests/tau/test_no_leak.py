"""No agent prompt (the agent's own calls and every extra model step of H1-H4 / B1) contains a task's expected
actions, expected outputs or evaluation criteria - nor the simulator's hidden instructions. Runs every method on
test-split tasks with the scripted fake model and inspects every saved agent-side prompt."""
import json

import fake_server

from tau.agents import METHODS
from tau.run import load_split, main


def secrets(task) -> list[str]:
    ec, out = task.evaluation_criteria, []
    for a in ec.actions or []:
        out.append(a.action_id)
        out.append(json.dumps(a.arguments))
        out.append(f"{a.name}({json.dumps(a.arguments)})")
        for v in (a.arguments or {}).values():
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, str) and len(x) >= 6:
                    out.append(x)
    out += list(ec.nl_assertions or []) + list(ec.communicate_info or [])
    ins = task.user_scenario.instructions
    out += [s for s in (ins.reason_for_call, ins.known_info, ins.unknown_info, ins.task_instructions) if s]
    return out


def leaks(prompts, task, public: str) -> list[str]:
    text = json.dumps(prompts, ensure_ascii=False)
    # strings that also occur in the policy / tool schemas (e.g. the cancel reason 'no longer needed') are public
    return [s for s in secrets(task) if s and s not in public and s in text]


def test_no_task_information_in_agent_prompts(tmp_path):
    from tau2.registry import registry

    tasks = {t.id: t for t in registry.get_tasks_loader("retail")(None)}
    ids = load_split("test")[:6]
    srv, _ = fake_server.start()
    try:
        main(["--methods", ",".join(METHODS), "--tasks", ",".join(ids), "--trials", "1", "--keep-prompts",
              "--out", str(tmp_path / "r"), "--cache-dir", str(tmp_path / "c"),
              "--api-base", f"http://127.0.0.1:{srv.server_port}/v1"])
    finally:
        srv.shutdown()
    env = registry.get_env_constructor("retail")()
    public = env.get_policy() + json.dumps([t.openai_schema for t in env.get_tools()])
    n = 0
    for m in METHODS:
        for t in ids:
            p = json.loads((tmp_path / "r" / "sims" / m / f"{t}_0.prompts.json").read_text())
            assert p, (m, t)
            n += len(p)
            assert leaks(p, tasks[t], public) == [], (m, t)
    assert n > 0


def test_leak_check_catches_a_leaky_prompt():
    from tau2.registry import registry

    task = next(t for t in registry.get_tasks_loader("retail")(None) if t.evaluation_criteria.actions)
    leaky = [("agent", [{"role": "system", "content": "policy ... " + task.evaluation_criteria.model_dump_json()}])]
    assert leaks(leaky, task, public="")
