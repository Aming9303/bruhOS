"""The dashboard must not poll /status while its tab is hidden.

Every /status request makes the server re-read and hash-verify the saved
traces, so a forgotten background tab should not fetch every 2 seconds.
Runs the real app.js under node with stubbed DOM/fetch/timers.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

HARNESS = r"""
const fs = require("fs"), vm = require("vm");
let fetches = 0, timers = new Map(), nextId = 1, visHandler = null;
const el = () => ({classList: {add() {}, remove() {}}, lastElementChild: {textContent: ""},
  textContent: "", replaceChildren() {}, append() {}, setAttribute() {}, dataset: {}});
const document = {hidden: false, getElementById: () => el(), querySelectorAll: () => [],
  createElement: () => el(),
  addEventListener: (ev, fn) => { if (ev === "visibilitychange") visHandler = fn; }};
const sandbox = {document, console, AbortSignal,
  fetch: async () => { fetches++; return {ok: true,
    json: async () => ({version: "x", episodes: [], skipped: 0})}; },
  setTimeout: (fn, ms) => { const id = nextId++; timers.set(id, {fn, ms}); return id; },
  clearTimeout: (id) => timers.delete(id)};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), sandbox);
const flush = async () => { for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r)); };
const tick = async () => { const t = [...timers.values()]; timers.clear();
  for (const {fn} of t) fn(); await flush(); };
(async () => {
  await flush(); await tick();
  const visibleFetches = fetches;
  document.hidden = true; await tick(); await tick(); await tick();
  const hiddenFetches = fetches - visibleFetches;
  document.hidden = false; if (visHandler) visHandler(); await flush();
  const resumeFetches = fetches - visibleFetches - hiddenFetches;
  const original = sandbox.fetch;
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  sandbox.fetch = async () => {
    const response = original();
    await gate;
    return response;
  };
  await tick();
  const beforeFlips = fetches;
  for (let i = 0; i < 2; i++) {
    document.hidden = true; visHandler();
    document.hidden = false; visHandler();
  }
  await flush();
  const overlapping = fetches - beforeFlips;
  release(); await flush();
  const followUps = fetches - beforeFlips;
  console.log(JSON.stringify({visibleFetches, hiddenFetches, resumeFetches,
    overlapping, followUps, timers: [...timers.values()].map(t => t.ms),
    hasVisHandler: !!visHandler}));
})();
"""


def test_dashboard_poll_pauses_while_hidden(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available to run app.js")
    harness = tmp_path / "poll_harness.js"
    harness.write_text(HARNESS)
    app_js = Path(__file__).parent.parent / "bruhos" / "dashboard" / "web" / "app.js"
    out = subprocess.run([node, str(harness), str(app_js)],
                         capture_output=True, text=True, timeout=30, check=True)
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["visibleFetches"] == 2       # initial load + one 2s tick
    assert result["hiddenFetches"] == 0        # no /status fetch while hidden
    assert result["hasVisHandler"]
    assert result["resumeFetches"] == 1        # immediate refresh on return
    assert result["overlapping"] == 0
    assert result["followUps"] == 1
    assert result["timers"] == [2000]
