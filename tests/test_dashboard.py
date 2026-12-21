import json
import re
import shutil
import subprocess
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from balatro_ai.dashboard import make_server


@pytest.fixture
def dashboard(tmp_path):
    server = make_server(tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    try:
        yield tmp_path, address
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def read(address, route):
    with urlopen(address + route, timeout=3) as response:
        return json.load(response)


def send(address, run, command, origin=None):
    headers = {"Content-Type": "application/json"}
    if origin is not None:
        headers["Origin"] = origin
    request = Request(
        address + "/api/control",
        data=json.dumps({"run": run, "command": command}).encode(),
        headers=headers,
    )
    with urlopen(request, timeout=3) as response:
        return json.load(response)


def test_reads_separate_training_and_evaluation_logs_during_a_write(dashboard):
    root, address = dashboard
    run = root / "training-run"
    run.mkdir()
    (run / "latest.json").write_text(
        json.dumps({"status": "running", "timestamp": time.time(), "steps": 384}),
        encoding="utf-8",
    )
    (run / "metrics.jsonl").write_text('{"steps":128}\n{"steps":256}\n{"steps":', encoding="utf-8")
    (run / "evaluations.jsonl").write_text('{"stake":1,"wins":3,"episodes":20}\n', encoding="utf-8")
    (run / "public_view.json").write_text('{"view":{"phase":"shop"}}', encoding="utf-8")

    assert [entry["id"] for entry in read(address, "/api/runs")["runs"]] == ["training-run"]
    data = read(address, "/api/run?run=training-run")
    assert data["latest"]["steps"] == 384
    assert data["heartbeat"]["state"] == "live"
    assert [row["steps"] for row in data["metrics"]] == [128, 256]
    assert data["evaluations"] == [{"stake": 1, "wins": 3, "episodes": 20}]
    assert data["public_view"]["view"]["phase"] == "shop"


def test_pauses_resumes_and_requests_checkpoint_stop(dashboard):
    root, address = dashboard
    run = root / "training-run"
    run.mkdir()
    (run / "latest.json").write_text('{"status":"running"}', encoding="utf-8")

    for command in ("pause", "resume", "stop"):
        result = send(address, "training-run", command, origin=address)
        assert result["control"]["command"] == command
        data = json.loads((run / "control.json").read_text(encoding="utf-8"))
        assert data["command"] == command
        assert 0 <= time.time() - data["requested_at"] < 3
    assert read(address, "/api/run?run=training-run")["control"]["command"] == "stop"


@pytest.mark.parametrize(
    ("run_id", "command", "origin", "status"),
    [
        ("training-run", "stop", "https://elsewhere.example", 403),
        ("../training-run", "stop", None, 400),
        ("training-run", "kill", None, 400),
        ("unknown", "stop", None, 404),
    ],
)
def test_invalid_control_requests_leave_run_untouched(dashboard, run_id, command, origin, status):
    root, address = dashboard
    run = root / "training-run"
    run.mkdir()
    (run / "latest.json").write_text('{"status":"running"}', encoding="utf-8")

    with pytest.raises(HTTPError) as exc:
        send(address, run_id, command, origin=origin)
    assert exc.value.code == status
    assert not (run / "control.json").exists()


def test_missing_logs_and_stale_or_malformed_status_are_distinct(dashboard):
    root, address = dashboard
    run = root / "training-run"
    run.mkdir()
    latest = run / "latest.json"
    latest.write_text('{"status":"running","timestamp":100}', encoding="utf-8")

    data = read(address, "/api/run?run=training-run")
    assert data["heartbeat"]["state"] == "stale"
    assert data["metrics"] == []
    assert data["evaluations"] == []

    latest.write_text("{broken", encoding="utf-8")
    data = read(address, "/api/run?run=training-run")
    assert data["heartbeat"]["state"] == "error"
    assert "latest.json" in data["errors"]

    latest.write_text('{"status":"stopped","timestamp":100}', encoding="utf-8")
    assert read(address, "/api/run?run=training-run")["heartbeat"]["state"] == "ended"


def test_evaluation_displays_partial_and_fully_censored_samples(dashboard):
    root, _ = dashboard
    run = root / "evaluation-run"
    run.mkdir()
    evaluation = {
        "split": "test", "stake": 6, "attempts": 130, "episodes": 11, "censored": 119,
        "wins": 1, "quality_valid": False, "win_rate": 1 / 11, "checkpoint_update": 23,
        "cells": [
            {"deck": "b_red", "stake": 1, "attempts": 100, "episodes": 1, "censored": 99,
             "wins": 1, "quality_valid": False, "win_rate": 1},
            {"deck": "b_blue", "stake": 1, "attempts": 10, "episodes": 10, "censored": 0,
             "wins": 0, "quality_valid": True, "win_rate": 0},
            {"deck": "b_red", "stake": 6, "attempts": 20, "episodes": 0, "censored": 20,
             "wins": 0, "quality_valid": False, "win_rate": None},
        ],
    }
    (run / "evaluations.jsonl").write_text(json.dumps(evaluation) + "\n", encoding="utf-8")
    check_dashboard_script(dashboard, run.name, r"""
vm.runInNewContext(input.source + "\nupdateEvaluation(fixture);", browser);
assert.equal(byId("evalValue").textContent, "9.1%");
assert.match(byId("evalNote").textContent, /尝试 130.*完成 11.*删失 119.*评估不完整/);
const [white, , , , , purple] = byId("evalTable").children;
assert.deepEqual(white.children.map(cell => cell.textContent).slice(0, 6),
                 ["白注", "110", "11", "99", "1", "9.1%"]);
assert.match(purple.textContent, /全部删失/);
assert.doesNotMatch(purple.textContent, /0%/);
const red = byId("evalMatrix").children[1].children[0].children;
assert.match(red[1].textContent, /完成局 100%.*尝试 100.*完成 1.*删失 99.*评估不完整/);
assert.match(red[6].textContent, /全部删失.*尝试 20.*完成 0.*删失 20/);
assert.equal(red[2].textContent, "—");
assert.equal(String(red[1].dataset.covered), "false");
assert.equal(String(red[6].dataset.incomplete), "true");
const lastCell = input.data.evaluations[0].cells[2];
browser.fullyCensored = { evaluations: [{ ...lastCell, cells: [lastCell] }] };
vm.runInNewContext("evalSplit = ''; updateEvaluation(fullyCensored);", browser);
assert.equal(byId("evalValue").textContent, "—");
assert.match(byId("evalNote").textContent, /尝试 20.*完成 0.*删失 20.*全部删失/);
""")


def test_training_stake_table_merges_legacy_and_canonical_keys(dashboard):
    root, _ = dashboard
    run = root / "training-run"
    run.mkdir()
    latest = {
        "stakes": [3],
        "train": {
            "by_stake": {
                "1.0": {"episodes": 9, "wins": 3, "ante_sum": 31, "max_ante": 8},
                "1": {"episodes": 3, "wins": 0, "ante_sum": 5, "max_ante": 3},
                "2.0": {"episodes": 2, "wins": 0, "ante_sum": 3, "max_ante": 2},
            },
        },
    }
    (run / "latest.json").write_text(json.dumps(latest), encoding="utf-8")
    check_dashboard_script(dashboard, run.name, r"""
vm.runInNewContext(input.source + "\nrenderCurriculum(fixture.latest);", browser);
const [white, red] = byId("trainTable").children;
assert.deepEqual(white.children.map(cell => cell.textContent), ["白注", "12", "3", "25%", "3", "8"]);
assert.deepEqual(red.children.map(cell => cell.textContent), ["红注", "2", "0", "0%", "1.5", "2"]);
assert.match(byId("stakeStrip").children[1].textContent, /已采样/);
""")


def check_dashboard_script(dashboard, run, assertions):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to execute the dashboard's browser script")
    _, address = dashboard
    data = read(address, f"/api/run?run={run}")
    with urlopen(address + "/", timeout=3) as response:
        html = response.read().decode("utf-8")
    source = re.search(r"<script>([\s\S]+)</script>", html).group(1)
    # The test runs the shipped render logic. Stub only the browser APIs it
    # needs to append elements and disable network polling.
    program = r"""
const assert = require("node:assert/strict");
const input = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
function element() {
  return {
    children: [], dataset: {}, style: {}, value: "", hidden: false, _text: "",
    get textContent() { return this._text + this.children.map(c => c.textContent ?? c).join(""); },
    set textContent(value) { this._text = String(value); this.children = []; },
    get options() { return this.children; },
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this._text = ""; this.children = children; },
    addEventListener() {}, setAttribute() {}, getContext() { return null; },
  };
}
const nodes = new Map();
const byId = id => {
  if (!nodes.has(id)) nodes.set(id, element());
  return nodes.get(id);
};
const browser = {
  document: { createElement: element, getElementById: byId,
              documentElement: element(), querySelector: element },
  window: { matchMedia: () => ({matches: false}) },
  localStorage: { getItem: () => null },
  ResizeObserver: class { observe() {} },
  Option: class { constructor(label, value) { this.textContent = label; this.value = value; } },
  fetch: () => new Promise(() => {}), AbortSignal: { timeout() {} }, clearTimeout() {}, setTimeout() {},
  fixture: input.data,
};
const vm = require("node:vm");
"""
    result = subprocess.run(
        [node, "-e", program + assertions], input=json.dumps({"source": source, "data": data}),
        capture_output=True, encoding="utf-8", timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_live_policy_and_interval_diagnostics_preserve_metric_denominators(dashboard):
    root, _ = dashboard
    run = root / "training-v5"
    run.mkdir()
    latest = {
        "update": 12, "steps": 1200, "model_parameters": 432005,
        "config": {"architecture": "candidate_attention_v2", "layers": 2, "width": 96, "heads": 4},
        "effective_progress_scale": .25, "terminal_reward_scale": 2,
        "train": {"episodes": 4, "wins": 1, "by_deck": {"b_blue": {"episodes": 4, "wins": 1, "max_ante": 8}},
                  "by_stake": {"1": {"max_ante": 8, "episodes": 4}}},
        "sample_coverage": {"by_ante": {"1": 15, "4": 3, "8": 2}},
        "interval_stats": {"action_types": {"0": 7, "15": 2, "20": 1},
                           "probability_support": {"discard_actions": 40, "supported_discard_actions": 5},
                           "reward_components": {"terminal": -2, "potential": .15, "progress": .25}},
    }
    (run / "latest.json").write_text(json.dumps(latest))
    evaluation = {"split": "validation", "search_budget": 0, "checkpoint": "candidate.pt",
                  "wins": 0, "attempts": 8, "episodes": 8, "censored": 0, "quality_valid": True,
                  "cells": [{"deck": "b_blue", "stake": 1, "episodes": 8, "wins": 0,
                             "mean_max_ante": 3.5, "reach_ante4": .5, "reach_ante8": .125}]}
    (run / "evaluations.jsonl").write_text(json.dumps(evaluation) + "\n")
    check_dashboard_script(dashboard, run.name, r"""
vm.runInNewContext(input.source + "\nrunData = fixture; render();", browser);
assert.equal(byId("modelName").textContent, "candidate_attention_v2");
assert.match(byId("modelSize").textContent, /2 层.*96.*4 头/);
assert.equal(byId("parameterCount").textContent, "432,005");
assert.equal(byId("stepsValue").textContent, "1,200");
assert.match(byId("stepsNote").textContent, /PPO 更新 12/);
assert.match(byId("trainNote").textContent, /1 胜 \/ 4 局/);
assert.match(byId("evalNote").textContent, /贪心.*0 胜/);
assert.equal(byId("maxAnte").textContent, "8");
assert.match(byId("lateSamples").textContent, /A4\+ 5.*25%.*A8\+ 2.*10%/);
assert.match(byId("evalMatrix").textContent, /平均最高 Ante 3.5.*A4\+ 50%.*A8\+ 12.5%/);
assert.match(byId("intervalFacts").textContent, /30%.*3 \/ 10/);
assert.match(byId("intervalFacts").textContent, /12.5%.*5 \/ 40/);
assert.match(byId("intervalFacts").textContent, /终局奖励合计-2.*势能奖励合计0.15.*进度奖励合计0.25/);
vm.runInNewContext("runData = { latest: {} }; render();", browser);
assert.equal(byId("parameterCount").textContent, "—");
assert.equal(byId("maxAnte").textContent, "—");
assert.equal(byId("lateSamples").textContent, "—");
assert.doesNotMatch(byId("intervalFacts").textContent, /0%|0 \/ 0/);
""")


def test_named_dashboard_link_waits_for_requested_run_before_enabling_controls(dashboard):
    root, _ = dashboard
    (root / "old").mkdir()
    check_dashboard_script(dashboard, "old", r"""
browser.window.location = {search: "?run=training-v5"};
browser.URLSearchParams = URLSearchParams;
vm.runInNewContext(input.source + "\nrefreshRunOptions([{id:'old'}]); render();", browser);
assert.equal(byId("runSelect").value, "");
assert.equal(byId("stopButton").disabled, true);
vm.runInNewContext("refreshRunOptions([{id:'old'}, {id:'training-v5'}]);", browser);
assert.equal(byId("runSelect").value, "training-v5");
""")


def test_refuses_control_of_a_read_only_mirror(dashboard):
    root, address = dashboard
    run = root / "mainline"
    run.mkdir()
    (run / "latest.json").write_text(
        json.dumps({"status": "running", "timestamp": time.time(), "read_only_mirror": True}),
        encoding="utf-8",
    )
    with pytest.raises(HTTPError) as refused:
        send(address, "mainline", "stop")
    assert refused.value.code == 409
    assert not (run / "control.json").exists()
