"use strict";
const $ = (id) => document.getElementById(id);
const preview = location.protocol === "file:";
const synth = window.speechSynthesis;
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let agents,
  scenarios,
  selected,
  call,
  active = false,
  paused = false,
  busy = false;
let run = 0,
  recognition,
  talking,
  muted = !synth,
  rates,
  replays = [];
const money = (x) => (x == null ? "—" : "$" + x.toFixed(4));
const labels = {
  stt_min: "Recognition / min",
  tts_1k_chars: "Speech / 1k characters",
  llm_min: "Remote model / min",
  phone_min: "Phone / min",
  platform_min: "Platform / min",
  tool_call: "Tool attempt",
  handoff: "Human handoff",
  callback: "Callback",
  lost_booking: "Lost booking",
  other_failure: "Other failure",
};
const total = (c) => c.economics.total_usd;
const round = (x) => Number(x.toFixed(8));
function options() {
  return {
    retry_once: $("retryOnce").checked,
    build: $("build").value.trim() || "v1",
    impact: $("impact").value,
  };
}
function replay(frame, stopped = false) {
  const c = structuredClone(frame),
    e = c.economics;
  Object.assign(c, options(), { rates: { ...rates } });
  e.rates = c.rates;
  e.build = c.build;
  if (stopped) {
    c.checked = e.passed = false;
    c.outcome = e.outcome = "stopped";
    c.phase = "closed";
    e.verdict = "fail";
  }
  if (e.passed === false)
    e.failure_kind = c.impact === "auto" ? (c.handoff ? "handoff" : "other_failure") : c.impact;
  e.failure_usd = rates[e.failure_kind] || 0;
  for (const line of e.ledger) {
    if (!line.key) continue;
    const fraction = line.usd ? line.waste_usd / line.usd : 0;
    line.rate = rates[line.key];
    line.usd = round(line.quantity * line.rate);
    line.waste_usd = e.passed === false ? line.usd : round(line.usd * fraction);
  }
  e.agent_usd = round(e.ledger.reduce((a, x) => a + x.usd, 0));
  e.waste_usd = round(e.ledger.reduce((a, x) => a + x.waste_usd, 0));
  e.total_usd = round(e.agent_usd + e.failure_usd);
  return c;
}
const text = (id, value) => {
  $(id).textContent = value;
};
function error(msg = "") {
  $("error").hidden = !msg;
  text("error", msg);
}
function el(tag, value = "", cls = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = value;
  return node;
}
function option(id, name, value) {
  const n = el("option", name);
  n.value = value;
  $(id).append(n);
}
async function request(path, body) {
  const r = await fetch(
    path,
    body
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
      : {},
  );
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || "Request failed");
  return data;
}
function measure() {
  const e = call?.economics;
  text("amount", money(e?.total_usd || 0));
  text("base", money(e?.agent_usd || 0));
  text("wasted", money(e?.waste_usd || 0));
  text("penalty", money(e?.failure_usd || 0));
  const ledger = $("ledger");
  ledger.replaceChildren();
  for (const entry of e?.ledger || window.SAMPLES.calls[selected.id].standard[0].economics.ledger) {
    const row = el("div", "", "line");
    const label = el("div", entry.component);
    const qty = e ? entry.quantity : 0;
    const units =
      entry.key === "tool_call"
        ? qty + " attempts"
        : entry.key === "tts_1k_chars"
          ? Math.round(qty * 1000) + " characters"
          : entry.key
            ? (qty * 60).toFixed(1) + " sec"
            : "Rules";
    label.append(el("small", units));
    row.append(label, el("b", money(e ? entry.usd : 0)));
    ledger.append(row);
  }
  text(
    "assumptions",
    "Simulated phone call at 15 characters/sec. Tool attempts and text are counted. No provider bill.",
  );
  const evidence =
    e?.evidence.map((x) => x.reason + " · turn " + (x.turn + 1) + (x.tool ? " · " + x.tool : "")) || [];
  if (e?.passed === false)
    evidence.push(
      "Failed task · full agent spend wasted" + (e.failure_usd ? " · " + labels[e.failure_kind] : ""),
    );
  text(
    "evidence",
    evidence.join("  /  ") ||
      (e
        ? "No repeated turns or failed tools detected."
        : "Run five tests to compare a clean call, a correction, a retry, a handoff and a declined change."),
  );
}
function controls() {
  const manual = active && call?.scenario === "manual";
  $("retryOnce").disabled =
    $("build").disabled =
    $("rates").disabled =
    $("impact").disabled =
    $("suite").disabled =
    $("agent").disabled =
    $("scenario").disabled =
    $("start").disabled =
    $("compare").disabled =
    $("past").disabled =
      active || busy;
  $("end").hidden = !active;
  $("end").disabled = busy;
  $("pause").hidden = !active || manual || !!call?.outcome;
  text("pause", paused ? "Resume" : "Pause");
  $("manual").hidden = !manual;
  $("send").disabled = $("mic").disabled = busy;
  $("save").hidden = !call || active;
  text("start", active ? "In progress" : preview ? "Play sample" : "Start call");
  text(
    "state",
    !call
      ? "Ready"
      : active
        ? paused
          ? "Paused"
          : preview
            ? "Replaying"
            : "In call"
        : call.outcome === "stopped"
          ? "Stopped"
          : "Finished",
  );
  $("state").className =
    "state" + (active && !paused ? " good" : call?.outcome && !call.checked ? " warn" : "");
}
function addTurn(t, name) {
  const d = el("div", "", "bubble " + t.role),
    who = el("div", t.role === "agent" ? name : "Caller", "role");
  who.append(el("i", "Turn " + (t.turn_index + 1)));
  d.append(who, el("p", t.message));
  $("feed").append(d);
}
function show() {
  const a = selected,
    scenario = $("scenario").value;
  text(
    "goal",
    scenario === "decline"
      ? "Keep the original booking if the caller declines."
      : "Move the " +
          (a.id === "local-service" ? "appointment" : "delivery") +
          " to " +
          a.slot +
          " after confirmation." +
          (scenario === "retry"
            ? " Recover from a timed-out tool."
            : scenario === "correction"
              ? " Recover from a wrong reference."
              : ""),
  );
  text("hint", "Use reference " + a.reference + ". Then say yes to confirm or no to decline.");
  const feed = $("feed");
  feed.replaceChildren();
  if (!call) {
    const d = el("div", "", "bubble agent");
    d.append(el("div", "Opening line · " + a.name, "role"), el("p", a.opening));
    feed.append(d);
    text("outcome", "Waiting for the first turn");
    text("verdict", "Awaiting a call");
  } else {
    for (const t of call.turns) {
      for (const e of call.events.filter((x) => x.turn_index === t.turn_index)) {
        const row = el("details", "", "tool" + (e.output.ok ? "" : " err"));
        row.append(
          el(
            "summary",
            e.name +
              "()   ·   " +
              (e.output.error || "success") +
              "   ·   " +
              money(call.rates.tool_call),
          ),
          el("pre", JSON.stringify({ arguments: e.arguments, result: e.output }, null, 2)),
        );
        feed.append(row);
      }
      addTurn(t, a.name);
    }
    text(
      "outcome",
      call.outcome
        ? {
            completed: "Task completed",
            declined: "Change declined",
            handed_off: "Handed to a specialist",
            stopped: "Call stopped",
          }[call.outcome]
        : {
            lookup: "Waiting for reference",
            confirm: "Waiting for confirmation",
            retry: "Retry available",
          }[call.phase],
    );
    text(
      "verdict",
      call.outcome
        ? (call.checked ? "Passed" : "Not met") + " · " + call.slot
        : "Current slot · " + call.slot,
    );
  }
  $("verdict").className = call?.outcome && !call.checked ? "warn" : "";
  feed.scrollTop = feed.scrollHeight;
  text("count", (call?.turns.length || 0) + " turns");
  $("wave").className = call ? "active" : "";
  measure();
  controls();
}
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
function silence() {
  if (talking) {
    const done = talking;
    synth?.cancel();
    done();
  }
}
function voice(message, role) {
  if (muted || !synth || !window.SpeechSynthesisUtterance)
    return wait(Math.min(2300, 500 + message.length * 17));
  silence();
  return new Promise((resolve) => {
    const utter = new SpeechSynthesisUtterance(message);
    const voices = synth.getVoices().filter((v) => v.lang.startsWith("en") && v.localService);
    utter.voice = voices[role === "user" ? 1 : 0] || voices[0] || null;
    utter.lang = utter.voice?.lang || "en-US";
    utter.rate = role === "user" ? 1.03 : 1;
    utter.pitch = role === "user" ? 0.88 : 1.05;
    let settled = false;
    const done = () => {
      settled = true;
      clearTimeout(timer);
      if (talking === done) talking = null;
      resolve();
    };
    const timer = setTimeout(
      () => {
        synth.cancel();
        done();
      },
      Math.max(6500, message.length * 105),
    );
    utter.onend = done;
    utter.onerror = (e) => {
      if (settled) return;
      if (!["interrupted", "canceled"].includes(e.error)) {
        muted = true;
        text("audio", "Voice unavailable");
        $("audio").setAttribute("aria-pressed", "false");
        error("Speech playback is unavailable. Continuing with the transcript.");
        setTimeout(done, 1300);
      } else done();
    };
    talking = done;
    try {
      synth.speak(utter);
    } catch {
      done();
    }
  });
}
async function checkpoint(id) {
  while (paused && id === run) await wait(100);
  return run === id && active;
}
function script(scenario) {
  const fixtures = window.SAMPLES.calls[selected.id];
  return (options().retry_once && fixtures[scenario + "-recover"]) || fixtures[scenario];
}
function snapshot(index) {
  const sample = script($("scenario").value);
  return replay(sample[index]);
}
function disconnect() {
  if (preview && call?.outcome) replays.unshift(call);
  active = busy = paused = false;
  run++;
  silence();
  recognition?.abort();
  recognition = null;
  text("mic", "Speak");
  controls();
}
async function reply(message, id) {
  if (!message || busy || !active || run !== id) return;
  busy = true;
  controls();
  try {
    if (call.scenario !== "manual") {
      addTurn({ message, role: "user", turn_index: call.turns.length }, selected.name);
      $("feed").scrollTop = $("feed").scrollHeight;
      busy = false;
      controls();
      await voice(message, "user");
      if (!(await checkpoint(id))) return;
    }
    busy = true;
    controls();
    const next = preview
      ? snapshot(call.version + 1)
      : await request("/calls/" + call.id + "/turn", {
          message,
          nonce: crypto.randomUUID(),
          version: call.version,
        });
    if (run !== id) return;
    call = next;
    if (call.scenario !== "manual") busy = false;
    $("message").value = "";
    show();
    await voice(call.turns.at(-1).message, "agent");
    if (run !== id) return;
    if (call.outcome) disconnect();
  } finally {
    if (run === id) {
      busy = false;
      controls();
    }
  }
}
async function start(event) {
  event.preventDefault();
  if (active || busy) return;
  const id = ++run,
    scenario = $("scenario").value;
  busy = true;
  call = null;
  error();
  controls();
  try {
    call = preview
      ? snapshot(0)
      : await request("/calls", {
          agent_id: selected.id,
          scenario,
          ...options(),
          id: crypto.randomUUID(),
        });
    active = true;
    busy = false;
    show();
    await voice(call.turns[0].message, "agent");
    if (scenario === "manual") return;
    for (const msg of selected.scripts[scenario]) {
      if (call?.outcome) break;
      await wait(350);
      if (!(await checkpoint(id))) return;
      await reply(msg, id);
    }
    if (run === id && active) await stop();
  } catch (e) {
    if (run === id) {
      disconnect();
      error(e.message);
    }
  }
}
async function stop() {
  if (!active || !call) return;
  ++run;
  silence();
  busy = true;
  controls();
  try {
    if (!call.outcome)
      call = preview
        ? replay(script(call.scenario)[call.version], true)
        : await request("/calls/" + call.id + "/end", {
            nonce: crypto.randomUUID(),
            version: call.version,
          });
  } catch (e) {
    error(e.message);
  }
  disconnect();
  show();
}
function change() {
  selected = agents.find((a) => a.id === $("agent").value);
  call = null;
  error();
  show();
}
async function suite() {
  if (busy || active) return;
  busy = true;
  controls();
  error();
  try {
    for (const scenario of Object.keys(selected.scripts).filter((s) => s !== "manual")) {
      if (preview) {
        replays.unshift(replay(script(scenario).at(-1)));
        continue;
      }
      let row = await request("/calls", {
        id: crypto.randomUUID(),
        scenario,
        agent_id: selected.id,
        ...options(),
      });
      for (const message of selected.scripts[scenario]) {
        if (row.outcome) break;
        row = await request("/calls/" + row.id + "/turn", {
          version: row.version,
          nonce: crypto.randomUUID(),
          message,
        });
      }
    }
    await showHistory();
  } catch (e) {
    error(e.message);
  } finally {
    busy = false;
    controls();
  }
}
async function showHistory() {
  try {
    const list = preview ? replays.slice(0, 50) : await request("/calls");
    const groups = new Map();
    for (const c of list) {
      const e = c.economics;
      if (e.passed == null) continue;
      if (!groups.has(e.task)) groups.set(e.task, new Map());
      const versions = groups.get(e.task);
      if (!versions.has(e.build)) versions.set(e.build, { passed: 0, calls: 0, usd: 0, waste: 0 });
      const group = versions.get(e.build);
      group.passed += Number(e.passed);
      group.calls++;
      group.usd += e.total_usd;
      group.waste += e.waste_usd;
    }
    text(
      "summary",
      list.length
        ? "Up to 50 recent calls · Failed attempts and their impact count toward the total. Waste is included once. Select a call to inspect it."
        : "No calls yet. Choose Run 5 tests to start.",
    );
    $("comparisons").replaceChildren();
    if (groups.size && [...groups.values()].every((versions) => versions.size === 1)) {
      $("comparisons").append(
        el(
          "p",
          "For a comparison, change the build name, switch the retry option and run the five tests again.",
        ),
      );
    }
    for (const [task, builds] of groups) {
      const block = el("section", "", "group");
      block.append(el("h2", task));
      let prev;
      for (const [name, row] of [...builds].reverse()) {
        const cost = row.passed ? row.usd / row.passed : null;
        const line = el("div", "", "line");
        const main = el("div", name + "  ·  " + row.passed + "/" + row.calls + " passed");
        main.append(el("small", money(row.usd) + " total  ·  " + money(row.waste) + " wasted"));
        if (prev) {
          const diff =
            cost === null || prev.cost === null
              ? "—"
              : (cost >= prev.cost ? "+" : "−") + money(Math.abs(cost - prev.cost));
          main.append(
            el(
              "small",
              "vs " +
                prev.name +
                "  ·  " +
                diff +
                " / success  ·  " +
                ((row.passed / row.calls - prev.rate) * 100).toFixed(1) +
                " pp pass rate change",
            ),
          );
        }
        prev = { name, cost, rate: row.passed / row.calls };
        line.append(main, el("b", cost === null ? "No passes" : money(cost) + " / success"));
        block.append(line);
      }
      $("comparisons").append(block);
    }
    $("records").replaceChildren();
    for (const x of list) {
      const b = el("button"),
        a = agents.find((a) => a.id === x.agent_id);
      const t = el(
        "div",
        a.name + " · " + scenarios[x.scenario] + (x.retry_once ? " · Auto-retry" : ""),
      );
      t.append(
        el(
          "small",
          (preview ? "Sample" : new Date(x.created * 1000).toLocaleString()) +
            " · " +
            x.build +
            " · " +
            (x.outcome || "Unfinished"),
        ),
      );
      b.append(t, el("b", money(total(x))));
      b.onclick = () => {
        selected = a;
        $("agent").value = a.id;
        $("scenario").value = x.scenario;
        $("retryOnce").checked = x.retry_once;
        $("build").value = x.build;
        $("impact").value = x.impact;
        call = x;
        active = !x.outcome && x.scenario === "manual";
        show();
        if (!x.outcome && !active) text("state", "Unfinished");
        $("history").close();
      };
      $("records").append(b);
    }
    $("history").showModal();
  } catch (e) {
    error(e.message);
  }
}
function microphone() {
  if (recognition) {
    recognition.stop();
    return;
  }
  silence();
  const r = (recognition = new Recognition());
  r.lang = "en-US";
  r.interimResults = false;
  r.onresult = (e) => {
    if (recognition === r) {
      $("message").value = e.results[0][0].transcript;
      $("message").focus();
    }
  };
  r.onend = () => {
    if (recognition === r) {
      recognition = null;
      text("mic", "Speak");
    }
  };
  r.onerror = (e) => {
    if (e.error !== "aborted") error("Speech input unavailable. Type a reply instead.");
  };
  try {
    r.start();
    text("mic", "Stop");
  } catch {
    r.onend();
    error("Could not start speech recognition.");
  }
}
async function init() {
  const data = preview ? window.SAMPLES : await request("/agents/provider");
  agents = data.agents;
  scenarios = data.scenarios;
  for (const a of agents) option("agent", a.name, a.id);
  for (const [id, s] of Object.entries(scenarios))
    if (!preview || id !== "manual") option("scenario", s, id);
  text("mode", preview ? "Sample replay" : "Local session");
  if (preview)
    text("intro", "Replay a sample call with browser speech. Run start.py for interactive calls.");
  text(
    "foot",
    preview
      ? "Sample events · Browser speech playback · No external account required"
      : "Test records are isolated per call. History stays in .local/calls.sqlite3 on this device. Use test data only. Browser speech may use online services.",
  );
  rates = preview ? { ...window.SAMPLES.rates } : await request("/rates");
  $("suite").onclick = suite;
  $("mic").hidden = !Recognition;
  text(
    "notice",
    Recognition
      ? "Speak fills the input. Your browser may process voice remotely. Review before sending."
      : "Microphone transcription is unavailable in this browser.",
  );
  for (let i = 0; i < 55; i++) {
    const bar = el("i");
    bar.style.height = 5 + Math.round(26 * Math.abs(Math.sin(i * 0.47) * Math.cos(i * 0.14))) + "px";
    $("wave").append(bar);
  }
  if (!synth) {
    $("audio").disabled = true;
    text("audio", "Transcript only");
    $("audio").setAttribute("aria-pressed", "false");
  }
  $("retryOnce").onchange =
    $("build").onchange =
    $("impact").onchange =
    $("agent").onchange =
    $("scenario").onchange =
      change;
  $("controls").onsubmit = start;
  $("mic").onclick = microphone;
  $("speak").onsubmit = async (e) => {
    e.preventDefault();
    if (busy || !active) return;
    error();
    silence();
    recognition?.abort();
    try {
      await reply($("message").value.trim(), run);
    } catch (ex) {
      error(ex.message);
    }
    $("message").focus();
  };
  $("end").onclick = stop;
  $("pause").onclick = () => {
    paused = !paused;
    if (paused) silence();
    controls();
  };
  $("audio").onclick = () => {
    muted = !muted;
    if (muted) silence();
    text("audio", muted ? "Voice off" : "Voice on");
    $("audio").setAttribute("aria-pressed", String(!muted));
  };
  $("rates").onclick = () => {
    $("fields").replaceChildren();
    text("rateError", "");
    for (const [key, label] of Object.entries(labels)) {
      const item = el("label", label);
      const input = el("input");
      Object.assign(input, {
        type: "number",
        min: "0",
        max: "1000000",
        step: "0.00000001",
        required: true,
        id: key,
        value: rates[key],
      });
      item.append(input);
      $("fields").append(item);
    }
    $("pricing").showModal();
  };
  $("pricingForm").onsubmit = async (event) => {
    event.preventDefault();
    const values = Object.fromEntries(Object.keys(labels).map((k) => [k, +$(k).value]));
    try {
      rates = preview ? values : await request("/rates", values);
      $("pricing").close();
    } catch (e) {
      text("rateError", e.message);
    }
  };
  document.querySelectorAll(".close").forEach((b) => (b.onclick = () => b.closest("dialog").close()));
  $("past").onclick = showHistory;
  $("save").onclick = () => {
    const a = el("a");
    a.href = URL.createObjectURL(
      new Blob(
        [
          JSON.stringify(
            {
              mode: preview ? "sample" : "local",
              call,
              rates: call.rates,
              illustrative_usd: total(call),
            },
            null,
            2,
          ),
        ],
        { type: "application/json" },
      ),
    );
    a.download = "call-" + (call.id || call.scenario) + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 500);
  };
  change();
}
init().catch((e) => error(e.message));

// Keep paired recovery experiments separate from saved interactive calls.
(() => {
  const dialog = $("comparison");
  let experiment = null,
    current = "lost_ack",
    serial = 0;
  const play = (test) => {
    if (!synth) return;
    synth.cancel();
    for (const t of test.turns) {
      const line = new SpeechSynthesisUtterance(t.message);
      line.lang = "en-US";
      line.pitch = t.role === "user" ? 1.12 : 0.92;
      synth.speak(line);
    }
  };
  const state = (test) =>
    test.proof.false_confirmation
      ? "False confirmation"
      : test.proof.passed
        ? "Pass"
        : test.outcome === "handed_off"
          ? "Handoff"
          : "Fail";
  function render() {
    const { runs, labels } = experiment;
    const summary = $("compareSummary");
    summary.replaceChildren();
    for (const { build, verify, summary: s } of runs) {
      const card = el("article");
      card.append(
        el(
          "strong",
          build + "  ·  " + (verify ? "Verify and retry once when safe" : "No verification or retries"),
        ),
      );
      const row = el("div", "", "scoreRow");
      for (const [name, val] of [
        ["Passed", s.passed + "/" + s.attempts],
        ["Cost per QA pass", money(s.per_success_usd)],
        ["Per verified change", s.per_verified_change_usd == null ? "—" : money(s.per_verified_change_usd)],
        ["Agent spend", money(s.agent_usd)],
        ["Failure impact", money(s.failure_usd)],
      ]) {
        const item = el("div", name);
        item.append(el("b", val));
        row.append(item);
      }
      card.append(row);
      summary.append(card);
    }
    const cases = $("pairedCases");
    cases.replaceChildren();
    const head = el("div", "", "caseLine");
    for (const txt of ["Scenario", "v1", "v2"]) head.append(el("span", txt));
    cases.append(head);
    for (const [k, label] of Object.entries(labels)) {
      const button = el("button", "", "caseLine");
      button.setAttribute("aria-pressed", String(k === current));
      button.append(el("span", label));
      for (const run of runs) {
        const c = run.cases[k];
        button.append(
          el(
            "span",
            c.proof.false_confirmation ? "False OK" : c.proof.passed ? "Pass" : "Fail",
            c.proof.passed ? "ok" : "bad",
          ),
        );
      }
      button.onclick = () => {
        synth?.cancel();
        current = k;
        render();
        cases.querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
      };
      cases.append(button);
    }
    const detail = $("pairDetails");
    detail.replaceChildren(el("h2", labels[current]));
    for (const { build, cases } of runs) {
      const test = cases[current];
      const { proof, economics: e } = test;
      const block = el("article");
      const row = el("div", "", "line");
      row.append(
        el("strong", build + "  ·  " + state(test), proof.passed ? "ok" : "bad"),
        el("strong", money(e.total_usd)),
      );
      block.append(
        row,
        el("p", "“" + test.turns[test.turns.length - 1].message + "”", "quote"),
        el(
          "p",
          "Final record · " +
            proof.actual +
            "  ·  " +
            proof.write_count +
            (proof.write_count === 1 ? " write" : " writes"),
        ),
      );
      const trail = el("div", "", "trace");
      for (const event of test.events) {
        const out = event.output;
        const label =
          event.name.replaceAll("_", " ") +
          " · " +
          (out.ok ? "OK" : (out.error || "failed").replaceAll("_", " "));
        trail.append(el("span", label, out.ok ? "ok" : "bad"));
      }
      block.append(trail);
      const more = el("details");
      more.append(el("summary", "Transcript, receipts and charges"));
      if (synth) {
        const speak = el("button", "Play call");
        speak.onclick = () => play(test);
        const cancel = el("button", "Stop");
        cancel.onclick = () => synth.cancel();
        more.append(speak, cancel);
      }
      for (const turn of test.turns)
        more.append(el("p", (turn.role === "user" ? "Caller" : "Agent") + " · " + turn.message));
      for (const item of e.ledger) {
        if (item.usd > 0)
          more.append(el("p", item.component + " · " + money(item.usd) + " · " + item.basis));
      }
      more.append(
        el("p", "Failure impact · " + money(e.failure_usd)),
        el("pre", JSON.stringify(test.events, null, 2)),
      );
      block.append(more);
      detail.append(block);
    }
  }
  async function load() {
    const ticket = ++serial;
    $("exportPair").disabled = true;
    text("compareIntro", "Running paired tests…");
    $("pairedCases").replaceChildren();
    $("compareSummary").replaceChildren();
    $("pairDetails").replaceChildren();
    synth?.cancel();
    try {
      const id = $("compareTask").value;
      const data = preview ? window.SAMPLES.comparisons[Number(id)] : await request("/recovery/" + id);
      if (ticket !== serial) return;
      experiment = data;
      text(
        "compareIntro",
        (preview ? "Sample replay at default rates. " : "Fresh simulations at your saved rates. ") +
          "Each version gets 8 changes and 2 refusals. QA passes include correct refusals. Verified change cost uses only the 8 change attempts, including failures and estimated impact.",
      );
      render();
      $("exportPair").disabled = false;
    } catch (e) {
      text("compareIntro", e.message);
    }
  }
  $("compare").onclick = () => {
    if (!dialog.open) dialog.showModal();
    return load();
  };
  $("compareTask").onchange = load;
  dialog.onclose = () => {
    serial++;
    synth?.cancel();
  };
  $("exportPair").onclick = () => {
    const a = el("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify({ source: preview ? "sample" : "simulated", ...experiment }, null, 2)], {
        type: "application/json",
      }),
    );
    a.download = "recovery-tests.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
})();
