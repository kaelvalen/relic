"use strict";
// window.RELIC comes from recording.js: a file when recorded, made by serve.py when live.
// Only call() and the two live-only forms know which of the two it is.
const D = window.RELIC;
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
};

let fact = null;
let phase = "before"; // before, after, removed: the keys of a recording
let current = null; // the question on the stage
let entry = null; // the visitor's stored fact
let busy = false;
let startHash = "";

async function call(op, args = {}) {
  if (!D.live) {
    const i = fact.questions.findIndex((q) => q.text === args.query);
    return op === "ask" ? fact.replies[phase][i] : fact.replies[op];
  }
  let res;
  try {
    res = await fetch(`/api/${op}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(args),
    });
  } catch {
    throw new Error("The demo server is not answering. Start it again in the terminal, then reload this page.");
  }
  const data = await res.json();
  if (!res.ok) throw new Error(`That did not work: ${data.error}.`);
  return data;
}

async function run(task, doing) {
  if (busy) return;
  busy = true;
  document.body.classList.add("busy");
  const status = $("status");
  const said = [...status.childNodes];
  if (doing && D.live) status.replaceChildren(doing);
  try {
    await task();
    if (status.textContent === doing) status.replaceChildren(...said);
  } catch (e) {
    $("status").replaceChildren(el("p", { className: "error", textContent: e.message }));
  } finally {
    busy = false;
    document.body.classList.remove("busy");
  }
}

// "Paris'dir." and "Paris" are the same answer: drop end punctuation and a Turkish suffix
const bare = (s) => s.trim().replace(/[.!?]+$/, "").replace(/['’]\p{Ll}+$/u, "").toLowerCase();
const says = (r) => bare(r.answer).includes(bare(r.entry.answer));

function why(q, r) {
  const score = r.score.toFixed(1);
  if (r.entry) {
    if (!says(r))
      return `The fact's key opened (${score}; it opens above 0), but its part does not say “${r.entry.answer}” for this wording, so the model's own answer came through.`;
    if (q.about === false)
      return `Wrong. This asks for something else, but the fact's key opened (${score}; it should stay below 0), so the part changed the answer.`;
    return `The fact's key recognised the question and opened its part (${score}; it opens above 0).`;
  }
  if (phase !== "after") return "Nothing is stored, so the model answers alone.";
  if (q.about)
    return `Missed. This asks for the stored fact, but its key stayed shut (${score}; it opens above 0), so the model answered alone.`;
  return `The fact's key stayed shut (${score}; it opens above 0). The model answers alone.`;
}

function verdict(q, r) {
  if (!r.entry) return phase === "after" && q.about ? "Missed. The entry should have answered this." : "Answered by the model.";
  if (!says(r)) return "The entry opened but did not bring its answer.";
  if (q.about === false) return "Wrong. This asks something else, but the entry answered.";
  return "Answered by the entry.";
}

function drawQuestions() {
  const focused = $("questions").contains(document.activeElement);
  $("questions").replaceChildren(
    ...fact.questions.map((q) => {
      const used = q.reply?.entry && says(q.reply);
      const b = el("button", { type: "button", className: used ? "via-entry" : "" }, q.text);
      if (q.reply) b.append(el("small", { textContent: used ? "entry" : q.reply.entry ? "entry, no answer" : "model" }));
      b.setAttribute("aria-pressed", q === current);
      b.onclick = async () => {
        await run(() => ask(q), "Asking the model.");
        if (innerWidth <= 832) $("stage").scrollIntoView(); // the answer sits below the list
      };
      return el("li", {}, b);
    }),
  );
  if (focused) $("questions").querySelector("[aria-pressed=true]")?.focus();
}

async function ask(q) {
  const previous = current;
  current = q;
  try {
    q.reply = await call("ask", { query: q.text });
  } catch (e) {
    current = previous;
    throw e;
  }
  if (phase === "before") {
    q.first = q.reply.answer;
    startHash = q.reply.state_hash;
  }
  $("question").textContent = q.text;
  const covered = Boolean(q.reply.entry && says(q.reply));
  $("sheet").className = covered ? "covered" : "";
  if (covered) $("slip").textContent = q.reply.answer; // an old slip keeps its text while it leaves
  $("answer").textContent = !covered ? q.reply.answer : q.first === undefined ? "" : `Without the entry: ${q.first}`;
  $("verdict").textContent = verdict(q, q.reply);
  $("why").textContent = why(q, q.reply);
  $("was").textContent =
    phase === "before" || covered || q.first === undefined
      ? ""
      : q.first === q.reply.answer
        ? "Word for word the same as before teaching."
        : `Before teaching: ${q.first}`;
  drawQuestions();
  drawAct();
}

// how the part came to be; made_by comes from the ledger's own record of the write
function made(w) {
  const time = `${w.seconds.toFixed(1)} seconds`;
  if (w.made_by === "network") return `Written by the network in one pass, ${time}.`;
  if (w.made_by === "training")
    return `The network's own part did not hold, so this one was trained, ${time}. The key is still the network's.`;
  return "This fact was already stored, so no new part was made.";
}

function disturbed(w) {
  const moved = `them by ${w.divergence?.toFixed(3)}; the limit is ${w.limit.toFixed(2)}.`;
  if (w.made_by === "training") return `Forced on for unrelated questions, it moved ${moved}`;
  if (w.divergence === 0) return "Its key opened for none of the unrelated test questions.";
  return `Its key opened for some of the unrelated test questions and moved ${moved}`;
}

function refused(w) {
  const key = w.rejected_rungs.key; // the ledger's words: it stays shut, or another fact's key wins
  if (key) return `Not stored: ${key}. Training a part cannot mend that. Try a different wording.`;
  return "Not stored. Neither the network's part nor any of the trained ones held its check. Try a different wording.";
}

const more = (title, body) => el("details", {}, el("summary", { textContent: title }), body);

function drawAct() {
  const act = $("act");
  $("tray").className = entry ? "stored" : "";
  $("tray").replaceChildren(fact.probe, " ", el("b", { textContent: fact.answer }));
  act.textContent = { before: "Teach this", after: "Take it back", removed: "Start again" }[phase];
  act.onclick = { before: () => run(teach, "Teaching. This takes a second, or up to 20 if the first try fails its check."), after: () => run(remove, "Taking it back."), removed: () => run(() => choose(fact), "Starting again.") }[phase];
  if (phase === "before") $("status").textContent = "";
}

const forget = () => fact.questions.forEach((q) => delete q.reply);

async function teach() {
  // the page compares every later answer with the one given before teaching
  for (const q of fact.questions) q.first ??= (await call("ask", { query: q.text })).answer;
  const w = await call("write", { fact });
  if (w.action === "reject") throw new Error(refused(w));
  phase = "after";
  entry = fact;
  forget();
  await ask(fact.questions[0]);
  $("status").replaceChildren(
    `${made(w)} Now try the other questions.`,
    ...(w.made_by ? [more("Did it disturb anything else?", el("p", { textContent: disturbed(w) }))] : []),
  );
}

async function remove() {
  const r = await call("remove");
  phase = "removed";
  entry = null;
  forget();
  await ask(fact.questions[0]);
  const same = r.state_hash === startHash;
  $("status").replaceChildren(
    same ? "Gone. The store is exactly what it was before teaching." : "The store differs from the one before teaching.",
    more("Compare the fingerprints", el("dl", {}, el("dt", { textContent: "Before" }), el("dd", { textContent: startHash.slice(0, 24) }), el("dt", { textContent: "Now" }), el("dd", { textContent: r.state_hash.slice(0, 24) }))),
  );
}

function mark(tab) {
  for (const b of $("facts").children) b.setAttribute("aria-pressed", b === tab);
}

async function choose(f) {
  $("bench").hidden = false; // first, so that a failure below has a place to show
  if (D.live) await call("remove"); // a reloaded page may have left its fact behind
  fact = f;
  phase = "before";
  entry = current = null;
  f.questions.forEach((q) => delete q.first);
  forget();
  const tabs = [...$("facts").children];
  mark(tabs.find((b) => b.fact === f) ?? tabs.at(-1));
  $("own").hidden = true;
  $("note").textContent = f.note;
  await ask(f.questions[0]);
}

function start() {
  if (!D) {
    $("source").textContent = "recording.js is missing. Create it with: python -m demo.record --network FILE";
    return;
  }
  for (const f of D.facts) {
    const b = el("button", { type: "button", textContent: f.title });
    b.fact = f;
    b.onclick = () => run(() => choose(f), "Asking the model.");
    $("facts").append(b);
  }
  const model = D.model.split("/").pop();
  $("source").textContent = D.live
    ? `${model} is answering live on this computer.`
    : `Real answers from ${model}, recorded on ${D.recorded}. Long ones are cut off.`;
  if (D.live) {
    const b = el("button", { type: "button", textContent: "Teach your own fact" });
    b.onclick = () => {
      if (busy) return;
      mark(b);
      $("bench").hidden = true; // its Teach button belongs to the previous fact
      $("own").hidden = false;
      $("own").elements.subject.focus();
    };
    $("facts").append(b);
    $("own").onsubmit = (e) => {
      e.preventDefault();
      const own = Object.fromEntries(new FormData(e.target));
      if (!own.probe.toLowerCase().includes(own.subject.trim().toLowerCase())) {
        e.target.elements.probe.setCustomValidity("Write the subject in this sentence, word for word.");
        e.target.reportValidity();
        return;
      }
      run(() => choose({ ...own, note: "", questions: [{ kind: "Same wording", text: own.probe, about: true }] }), "Asking the model.");
    };
    $("own").oninput = () => $("own").elements.probe.setCustomValidity("");
    $("free").hidden = false;
    $("free").onsubmit = (e) => {
      e.preventDefault();
      const text = new FormData(e.target).get("query").trim();
      const q = fact.questions.find((x) => x.text === text) ?? { kind: "Your question", text };
      run(async () => {
        await ask(q);
        if (!fact.questions.includes(q)) fact.questions.push(q);
        drawQuestions();
        e.target.reset();
      }, "Asking the model.");
    };
  }
  run(() => choose(D.facts[0]), "Asking the model.");
}

start();
