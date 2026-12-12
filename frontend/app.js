// CrisisLink rescue coordination dashboard (spec Layer 7). React 19 + htm (no build step) + Leaflet.
// Written for the people who run a flood control room: plain words, the next action first.
import React, { useEffect, useRef, useState, useCallback } from "react";
import { createRoot } from "react-dom/client";
import htm from "htm";

const html = htm.bind(React.createElement);

// ------------------------------------------------------------------ words and colours
const LEVELS = [  // priority score -> what a coordinator reads
  { min: 0.6, name: "URGENT", css: "urgent" },
  { min: 0.4, name: "HIGH", css: "high" },
  { min: 0, name: "NORMAL", css: "normal" },
];
const level = (inc) => LEVELS.find((l) => inc.priority >= l.min);
const NEED = {
  rescue: "Rescue", medical: "Medical help", food_water: "Food / water", shelter: "Shelter",
  infrastructure_damage: "Damage report", missing_person: "Missing person", other: "Help request",
};
const LANG = { en: "English", kn: "Kannada", ta: "Tamil", hi: "Hindi", as: "Assamese", bn: "Bengali",
  te: "Telugu", ml: "Malayalam", mr: "Marathi", ur: "Urdu" };
const TEAM = { boat: "Boat", ambulance: "Ambulance", ndrf_team: "NDRF team" };
const TEAM_COLOURS = { boat: "#0277bd", ambulance: "#c62828", ndrf_team: "#2e7d32" };
const LEVEL_COLOURS = { urgent: "#d32f2f", high: "#f57c00", normal: "#fbc02d", done: "#9aa5b1" };
const REASONS = {  // priority terms in plain words
  urgency: "message sounds urgent", vulnerability: "elderly, child, pregnant or disabled person",
  people: "number of people", confirmations: "reported by several people", waiting: "waiting time",
};
const TERM_COLOURS = { urgency: "#c62828", vulnerability: "#8e24aa", people: "#1565c0",
  confirmations: "#00897b", waiting: "#f9a825" };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const teamName = (id) => {
  const m = /^([a-z_]+?)(\d+)$/.exec(id || "");
  return m ? `${TEAM[m[1]] || m[1]} ${m[2]}` : id;
};
const SHORT = { boat: "B", ambulance: "A", ndrf_team: "N" };  // map labels when zoomed out
const teamShort = (id) => {
  const m = /^([a-z_]+?)(\d+)$/.exec(id || "");
  return m ? `${SHORT[m[1]] || m[1][0].toUpperCase()}${m[2]}` : id;
};
const langName = (code) => LANG[String(code).split("-")[0]] || code || "";

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return res.json();
}

// Live: wall-clock time. Replay: time since the scenario started.
function makeClock(state) {
  return (m) => {
    if (m == null) return "";
    if (state.live && state.started_at) {
      return new Date((state.started_at + m * 60) * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }
    return `T+${String(Math.floor(m / 60)).padStart(2, "0")}:${String(Math.floor(m % 60)).padStart(2, "0")}`;
  };
}
const mins = (m) => (m < 1 ? "just now" : m < 60 ? `${Math.round(m)} min` : `${Math.floor(m / 60)} h ${Math.round(m % 60)} min`);

function statusLine(inc, clock) {
  if (inc.status === "rejected") return { text: "Marked as not a real request", css: "done" };
  if (inc.status === "served") return { text: `Reached by ${teamName(inc.team)} at ${clock(inc.arrival)}`, css: "ok" };
  if (inc.team) return { text: `${teamName(inc.team)} on the way · arrives ${clock(inc.eta)}`, css: "moving" };
  if (inc.verified) return { text: `Confirmed · waiting for a free team · ${mins(inc.waiting)}`, css: "wait" };
  return { text: `Waiting ${mins(inc.waiting)} · needs your check`, css: "check" };
}
const bucket = (inc) => (inc.status === "served" || inc.status === "rejected" ? "done"
  : !inc.verified && inc.status === "waiting" ? "check" : "moving");

// ------------------------------------------------------------------------------ map
const START = [12.95, 77.70];  // east Bengaluru, where the scenarios are

function MapView({ state, selected, onSelect }) {
  const el = useRef(null);
  const map = useRef(null);
  const layers = useRef(null);
  const fitted = useRef(false);
  const [zoom, setZoom] = useState(13);

  useEffect(() => {
    map.current = L.map(el.current).setView(START, 13);
    map.current.on("zoomend", () => setZoom(map.current.getZoom()));
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19, attribution: "&copy; OpenStreetMap contributors (ODbL)",
    }).addTo(map.current);
    api("/api/flood-zones").then((fc) => L.geoJSON(fc, {
      style: { color: "#1e88e5", weight: 1, fillOpacity: 0.15 },
    }).bindTooltip("Likely flooded area (estimated from lakes, rivers and drains)").addTo(map.current));
    layers.current = L.layerGroup().addTo(map.current);
    return () => map.current.remove();
  }, []);

  useEffect(() => {
    if (!state || !layers.current) return;
    const c = state.city;
    if (c && !fitted.current) {  // another city: show its whole area once
      fitted.current = true;
      const [s, w, n, e] = c.bbox;
      if (!(START[0] >= s && START[0] <= n && START[1] >= w && START[1] <= e)) map.current.fitBounds([[s, w], [n, e]]);
    }
    const clock = makeClock(state);
    const g = layers.current;
    g.clearLayers();
    for (const t of state.teams) {
      if (t.route.length) L.polyline(t.route, { color: TEAM_COLOURS[t.type], weight: 4, opacity: 0.8, dashArray: "8 6" }).addTo(g);
      L.marker(t.base, {
        icon: L.divIcon({ className: "", html: `<span class="team-pin" style="background:${TEAM_COLOURS[t.type]}">${esc(zoom >= 13 ? teamName(t.id) : teamShort(t.id))}</span>` }),
      }).bindTooltip(`<b>${esc(teamName(t.id))}</b><br>${t.base_name ? `Base: ${esc(t.base_name)}<br>` : ""}${t.busy ? `On a trip · back ${clock(t.free_at)}` : "Free"}`).addTo(g);
    }
    for (const inc of state.incidents) {
      if (!inc.point) continue;
      const done = bucket(inc) === "done";
      const sel = inc.id === selected;
      L.circleMarker(inc.point, {
        radius: (done ? 5 : 8) + Math.min(inc.reports, 5), color: sel ? "#111" : "#fff", weight: sel ? 3 : 1.5,
        fillColor: LEVEL_COLOURS[done ? "done" : level(inc).css], fillOpacity: done ? 0.6 : 0.95,
      }).on("click", () => onSelect(inc.id))
        .bindTooltip(`<b>#${inc.id} ${esc(NEED[inc.category] || "Help request")}</b> · ${inc.people} people<br>${esc(statusLine(inc, clock).text)}`)
        .addTo(g);
    }
  }, [state, selected, zoom]);

  useEffect(() => {  // a card was opened: bring its incident into view
    const inc = state && state.incidents.find((i) => i.id === selected);
    if (inc && inc.point && map.current) map.current.panTo(inc.point, { animate: true });
  }, [selected]);

  return html`
    <div class="map-wrap">
      <div id="map" ref=${el}></div>
      <div class="map-legend">
        <div>${["urgent", "high", "normal", "done"].map((k) => html`<span key=${k}><i class="dot" style=${{ background: LEVEL_COLOURS[k] }}></i>${k[0].toUpperCase() + k.slice(1)}</span>`)}</div>
        <div>${Object.entries(TEAM).map(([k, n]) => html`<span key=${k}><i class="sq" style=${{ background: TEAM_COLOURS[k] }}></i>${n}${zoom < 13 ? ` (${SHORT[k]})` : ""}</span>`)}</div>
        <div><span><i class="sq zone"></i>Likely flooded area</span><span class="muted">dashed line = team route</span></div>
      </div>
    </div>`;
}

// ------------------------------------------------------------------------ incidents
function Why({ inc }) {
  const parts = Object.entries(inc.breakdown).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
  return html`
    <div class="why">
      <div class="label">Why this priority (${inc.priority.toFixed(2)} out of 1)</div>
      <div class="bar">${parts.map(([k, v]) => html`<i key=${k} style=${{ width: `${v * 100}%`, background: TERM_COLOURS[k] }}></i>`)}</div>
      <ul>${parts.map(([k, v]) => html`<li key=${k}><i class="sq" style=${{ background: TERM_COLOURS[k] }}></i>${REASONS[k]} <span class="muted">+${v.toFixed(2)}</span></li>`)}</ul>
    </div>`;
}

function IncidentCard({ inc, selected, onSelect, act, clock }) {
  const open = inc.id === selected;
  const [people, setPeople] = useState("");
  const [place, setPlace] = useState("");
  const lv = level(inc);
  const st = statusLine(inc, clock);
  const finished = bucket(inc) === "done";
  return html`
    <div class=${`card ${open ? "sel" : ""} ${finished ? "finished" : ""}`} onClick=${() => onSelect(open ? null : inc.id)}>
      <div class="row">
        ${!finished && html`<span class=${`badge ${lv.css}`}>${lv.name}</span>`}
        <b class="title">${NEED[inc.category] || "Help request"} · ${inc.people} ${inc.people === 1 ? "person" : "people"}</b>
        <span class="muted id">#${inc.id}</span>
      </div>
      <div class="row place">
        ${inc.point ? html`<span>📍 ${inc.place || "Location from map pin"}</span>`
                    : html`<span class="warn">⚠ Place unknown: ask the caller, or set it below</span>`}
      </div>
      ${(inc.vulnerable.length > 0 || inc.reports > 1) && html`
        <div class="row chips">
          ${inc.vulnerable.length > 0 && html`<span class="chip vuln">Vulnerable: ${inc.vulnerable.slice(0, 3).join(", ")}</span>`}
          ${inc.reports > 1 && html`<span class="chip">${inc.reports} reports</span>`}
        </div>`}
      <div class=${`status ${st.css}`}>${st.text}</div>
      ${open && html`
        <div class="detail" onClick=${(e) => e.stopPropagation()}>
          ${!finished && html`
            <div class="actions">
              <button class="primary big" disabled=${inc.verified || inc.status !== "waiting"} onClick=${() => act(inc.id, "verify")}>
                ${inc.verified ? "✓ Confirmed" : "✓ Confirm request"}</button>
              <button class="danger" onClick=${() => act(inc.id, "reject")}>✕ Not a real request</button>
            </div>
            <p class="hint">${inc.verified ? "A team is sent automatically when one is free." : "Confirming lets the system send the nearest suitable team."}</p>`}
          <${Why} inc=${inc} />
          <div class="label">What people wrote (${inc.messages.length})</div>
          <ul class="msgs">${inc.messages.map((m) => html`
            <li key=${m.id}><small>${clock(m.minute)} · ${langName(m.lang)}${m.place ? ` · ${m.place}` : ""}</small>${m.text}</li>`)}
          </ul>
          ${!finished && html`
            <div class="label">Correct the details</div>
            <div class="actions">
              <input type="number" min="1" placeholder="people" value=${people} onInput=${(e) => setPeople(e.target.value)} />
              <button disabled=${!people} onClick=${() => act(inc.id, "edit", { people: Number(people) }).then(() => setPeople(""))}>Save number</button>
            </div>
            <div class="actions">
              <input class="grow" placeholder=${inc.point ? "Correct place (area, landmark)" : "Type the place (area, landmark)"} value=${place}
                     onInput=${(e) => setPlace(e.target.value)} />
              <button disabled=${!place} onClick=${() => act(inc.id, "edit", { place }).then(() => setPlace(""))}>Set place</button>
            </div>`}
        </div>`}
    </div>`;
}

function TeamList({ teams, incidents, clock }) {
  return html`${teams.map((t) => {
    const going = t.stops.map((s) => incidents.find((i) => i.id === s)).filter(Boolean);
    return html`
      <div class="card team" key=${t.id}>
        <div class="row"><i class="sq" style=${{ background: TEAM_COLOURS[t.type] }}></i><b class="title">${teamName(t.id)}</b>
          <span class=${`pill ${t.busy ? "busy" : "free"}`}>${t.busy ? "On a trip" : "Free"}</span></div>
        <div class="muted">Base: ${t.base_name || "—"}</div>
        ${t.busy && html`<div class="status moving">Going to ${going.map((i) => `#${i.id} ${i.place || ""}`.trim()).join(" → ")} · back ${clock(t.free_at)}</div>`}
      </div>`;
  })}`;
}

function Review({ items, total, onPromote, clock }) {
  if (!items.length) return html`<p class="empty">No messages waiting for review.</p>`;
  return html`
    <p class="hint pad">The system was not sure these are help requests. Read each one: if someone needs help, turn it into a request.${total > items.length ? ` Showing ${items.length} of ${total}.` : ""}</p>
    ${items.map((m) => html`
      <div class="card" key=${m.index}>
        <small class="muted">${clock(m.minute)} · ${langName(m.lang)} · ${m.place ? `📍 ${m.place}` : "no place found"}</small>
        <div class="text">${m.text}</div>
        <div class="actions"><button class="primary" onClick=${() => onPromote(m.index)}>Make it a request</button></div>
      </div>`)}`;
}

function MessageBox({ onSent }) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [last, setLast] = useState(null);
  const send = () => {
    setBusy(true);
    api("/api/messages", { text, source: "dashboard" })
      .then((r) => { setLast(r); setText(""); onSent(); })
      .catch((e) => setLast({ error: String(e) }))
      .finally(() => setBusy(false));
  };
  if (!open) return html`<button class="add" onClick=${() => setOpen(true)}>+ Add a message from a phone call or SMS</button>`;
  return html`
    <div class="card compose">
      <div class="row"><b class="title">New message</b><button class="link" onClick=${() => setOpen(false)}>Close</button></div>
      <textarea rows="3" value=${text} placeholder="Type what the caller said: where, how many people, what they need. Any language."
                onInput=${(e) => setText(e.target.value)}></textarea>
      <div class="actions">
        <button class="primary" disabled=${busy || !text.trim()} onClick=${send}>${busy ? "Reading…" : "Add"}</button>
        ${last && (last.error ? html`<span class="warn">${last.error}</span>`
          : html`<span class="muted">${last.incident != null ? `Added as request #${last.incident}` : "Sent to Review: not clearly a request"}
              · ${last.place ? `📍 ${last.place}` : "place not found"}</span>`)}
      </div>
    </div>`;
}

function CityPicker({ city, onSwitched, onError }) {
  const [info, setInfo] = useState(null);
  const [loading, setLoading] = useState("");
  useEffect(() => { api("/api/cities").then(setInfo).catch(() => setInfo(null)); }, [city]);
  if (!info || !info.switchable || info.cities.length < 2) return city ? html`<span class="city-name">${city}</span>` : "";
  const pick = (key) => {
    const c = info.cities.find((x) => x.key === key);
    setLoading(c.loaded ? "" : `Loading the ${c.name} map… (first time only, up to 30 s)`);
    api("/api/city", { city: key })
      .then((v) => { setInfo(v); setLoading(""); onSwitched(); })
      .catch((e) => { setLoading(""); onError(String(e)); });
  };
  return html`
    <label class="city-picker" title="New messages, including Telegram, go to the city shown here">
      City
      <select value=${info.active} disabled=${!!loading} onChange=${(e) => pick(e.target.value)}>
        ${info.cities.map((c) => html`<option key=${c.key} value=${c.key}>${c.name}</option>`)}
      </select>
      ${loading && html`<span class="loading">${loading}</span>`}
    </label>`;
}

function HowItWorks({ onClose }) {
  return html`
    <div class="how">
      <div class="row"><b class="title">How to use this screen</b><button class="link" onClick=${onClose}>Close</button></div>
      <ol>
        <li><b>Check</b> each new request in <i>To check</i>: read what people wrote, then <i>Confirm</i> it or mark it <i>Not a real request</i>.</li>
        <li>The system <b>sends the nearest suitable team</b> to confirmed requests (boats where roads are flooded) and re-plans every few minutes.</li>
        <li><b>Follow</b> the teams on the map and in <i>On the way</i>. Look at <i>Review</i> for messages the system was unsure about.</li>
      </ol>
      <p class="muted">Messages come from Telegram, from calls typed in here, or from other apps, in English, Kannada, Tamil and more. Repeated reports of the same emergency are merged into one request.</p>
    </div>`;
}

// ------------------------------------------------------------------------------ app
function App() {
  const [state, setState] = useState(null);
  const [selected, setSelected] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [tab, setTab] = useState("check");
  const [help, setHelp] = useState(() => !localStorage.getItem("cl-help-seen"));
  const [error, setError] = useState("");

  const refresh = useCallback(() => api("/api/state").then((s) => { setState(s); setError(""); }).catch((e) => setError(String(e))), []);
  const step = useCallback((minutes) => api("/api/step", { minutes }).then(setState).catch((e) => setError(String(e))), []);
  const act = (id, what, body = {}) => api(`/api/incidents/${id}/${what}`, body).then(refresh).catch((e) => setError(String(e)));

  useEffect(() => { refresh(); }, []);
  useEffect(() => {
    if (!state || !state.live) return;
    const t = setInterval(refresh, 5000);
    return () => clearInterval(t);
  }, [state && state.live]);
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => step(5), 1500);
    return () => clearInterval(t);
  }, [playing]);

  if (!state) return html`<p class="pad">Loading… ${error}</p>`;
  const clock = makeClock(state);
  const s = state.summary;
  const groups = { check: [], moving: [], done: [] };
  for (const inc of state.incidents) groups[bucket(inc)].push(inc);
  const closeHelp = () => { localStorage.setItem("cl-help-seen", "1"); setHelp(false); };
  const tabs = [
    ["check", "To check", groups.check.length, groups.check.length > 0],
    ["moving", "On the way", groups.moving.length, false],
    ["teams", "Teams", `${s.teams - s.teams_busy} free`, false],
    ["review", "Review", state.review_total || 0, false],
    ["done", "Done", groups.done.length, false],
  ];
  const list = (items) => items.length
    ? items.map((inc) => html`<${IncidentCard} key=${inc.id} inc=${inc} selected=${selected} onSelect=${setSelected} act=${act} clock=${clock} />`)
    : html`<p class="empty">${tab === "check" ? "Nothing to check right now." : "Nothing here yet."}</p>`;

  return html`
    <div class="app">
      <header>
        <div class="brand"><span class="logo">CL</span><div><b>CrisisLink</b><small>Flood rescue coordination</small></div></div>
        <${CityPicker} city=${state.city && state.city.name} onError=${setError}
                       onSwitched=${() => { setSelected(null); setError(""); refresh(); }} />
        ${state.live
          ? html`<span class="mode live"><i></i>LIVE · ${clock(state.now)}</span>`
          : html`<span class="mode">Replay · ${clock(state.now)} of ${clock(state.end)}</span>
                 <button onClick=${() => step(10)}>+10 min</button>
                 <button onClick=${() => setPlaying(!playing)}>${playing ? "❚❚ Pause" : "▶ Play"}</button>`}
        <span class="spacer"></span>
        ${error && html`<span class="warn">${error}</span>`}
        <button onClick=${() => setHelp(!help)}>How it works</button>
      </header>
      <section class="kpis">
        <div class=${`kpi ${s.awaiting_verification > 0 ? "alert" : ""}`}><b>${s.awaiting_verification}</b><span>need your check</span></div>
        <div class="kpi"><b>${s.open_incidents}</b><span>open requests</span></div>
        <div class="kpi"><b>${s.teams_busy}<small> / ${s.teams}</small></b><span>teams on a trip</span></div>
        <div class="kpi"><b>${s.people_reached}</b><span>people reached</span></div>
        <div class="kpi"><b>${s.mean_response_minutes ?? "–"}<small>${s.mean_response_minutes != null ? " min" : ""}</small></b><span>average time to reach</span></div>
        <div class="kpi"><b>${s.messages_received}</b><span>messages received</span></div>
      </section>
      <${MapView} key=${state.city ? state.city.name : "map"} state=${state} selected=${selected} onSelect=${setSelected} />
      <aside>
        ${help && html`<${HowItWorks} onClose=${closeHelp} />`}
        ${state.live && html`<${MessageBox} onSent=${refresh} />`}
        <nav class="tabs">${tabs.map(([k, name, n, hot]) => html`
          <button key=${k} class=${`${tab === k ? "on" : ""} ${hot ? "hot" : ""}`} onClick=${() => setTab(k)}>${name}<span>${n}</span></button>`)}
        </nav>
        <div class="list">
          ${tab === "check" && html`
            ${groups.check.length > 1 && html`<div class="bulk"><span class="muted">Most urgent first</span>
              <button onClick=${() => window.confirm(`Confirm all ${groups.check.length} requests without reading them?`) && api("/api/verify-all", {}).then(refresh)}>Confirm all</button></div>`}
            ${list(groups.check)}`}
          ${tab === "moving" && list(groups.moving)}
          ${tab === "done" && list(groups.done)}
          ${tab === "teams" && html`<${TeamList} teams=${state.teams} incidents=${state.incidents} clock=${clock} />`}
          ${tab === "review" && html`<${Review} items=${state.review || []} total=${state.review_total || 0} clock=${clock}
                onPromote=${(i) => api(`/api/review/${i}/promote`, {}).then(refresh).catch((e) => setError(String(e)))} />`}
        </div>
      </aside>
    </div>`;
}

createRoot(document.getElementById("root")).render(html`<${App} />`);
