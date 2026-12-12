// CrisisLink command dashboard (spec Layer 7). React 19 + htm (no build step) + Leaflet.
import React, { useEffect, useRef, useState, useCallback } from "react";
import { createRoot } from "react-dom/client";
import htm from "htm";

const html = htm.bind(React.createElement);
const TERM_COLOURS = {
  urgency: "#c62828", vulnerability: "#8e24aa", people: "#1565c0",
  confirmations: "#00897b", waiting: "#f9a825",
};
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const TEAM_COLOURS = { boat: "#0277bd", ambulance: "#c62828", ndrf_team: "#2e7d32" };

function colour(inc) {
  if (inc.status === "served" || inc.status === "rejected") return "var(--done)";
  if (inc.priority >= 0.6) return "var(--high)";
  if (inc.priority >= 0.4) return "var(--mid)";
  return "var(--low)";
}
const hex = (c) => getComputedStyle(document.documentElement).getPropertyValue(c.slice(4, -1)).trim() || c;
const clock = (m) => `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(Math.floor(m % 60)).padStart(2, "0")}`;

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path}: ${res.status} ${await res.text()}`);
  return res.json();
}

const START = [12.95, 77.70];  // east Bengaluru, where the scenarios are

function MapView({ state, selected, onSelect }) {
  const el = useRef(null);
  const map = useRef(null);
  const layers = useRef(null);
  const fitted = useRef(false);

  useEffect(() => {
    map.current = L.map(el.current).setView(START, 13);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19, attribution: "&copy; OpenStreetMap contributors (ODbL)",
    }).addTo(map.current);
    api("/api/flood-zones").then((fc) => L.geoJSON(fc, {
      style: { color: "#1e88e5", weight: 1, fillOpacity: 0.18 },
    }).bindTooltip("Approximate flood zone (from OSM water and drains)").addTo(map.current));
    layers.current = L.layerGroup().addTo(map.current);
    return () => map.current.remove();
  }, []);

  useEffect(() => {
    if (!state || !layers.current) return;
    const c = state.city;
    if (c && !fitted.current) {  // another city (D49): show its whole area once
      fitted.current = true;
      const [s, w, n, e] = c.bbox;
      if (!(START[0] >= s && START[0] <= n && START[1] >= w && START[1] <= e)) {
        map.current.fitBounds([[s, w], [n, e]]);
      }
    }
    const g = layers.current;
    g.clearLayers();
    for (const t of state.teams) {
      if (t.route.length) {
        L.polyline(t.route, { color: TEAM_COLOURS[t.type], weight: 3, dashArray: "6 6" }).addTo(g);
      }
      L.marker(t.base, {
        icon: L.divIcon({ className: "", html: `<span class="team-label" style="background:${TEAM_COLOURS[t.type]}">${t.id}</span>` }),
      }).bindTooltip(`${t.id} (${t.type})${t.base_name ? ` · base: ${esc(t.base_name)}` : ""} · ${t.busy ? `busy until ${clock(t.free_at)}` : "free"}`).addTo(g);
    }
    for (const inc of state.incidents) {
      if (!inc.point) continue;
      L.circleMarker(inc.point, {
        radius: 6 + Math.min(inc.reports, 5) * 2, color: inc.id === selected ? "#000" : "#fff",
        weight: inc.id === selected ? 3 : 1, fillColor: hex(colour(inc)), fillOpacity: 0.9,
      }).on("click", () => onSelect(inc.id))
        .bindTooltip(`#${inc.id} priority ${inc.priority.toFixed(2)} · ${inc.status}`).addTo(g);
    }
  }, [state, selected]);

  return html`<div id="map" ref=${el}></div>`;
}

function Breakdown({ b }) {
  return html`<div class="bar">${Object.entries(b).map(([k, v]) =>
    html`<i key=${k} title="${k} ${v.toFixed(2)}" style=${{ width: `${v * 100}%`, background: TERM_COLOURS[k] }}></i>`)}</div>`;
}

function IncidentCard({ inc, selected, onSelect, act }) {
  const open = inc.id === selected;
  const [people, setPeople] = useState("");
  const [place, setPlace] = useState("");
  return html`
    <div class=${`card ${open ? "sel" : ""}`} onClick=${() => onSelect(inc.id)}>
      <div class="top">
        <div><b>#${inc.id}</b> ${inc.category.replace("_", " ")}
          <span class="tag">${inc.status}${inc.verified ? " ✓" : ""}</span>
          ${inc.reports > 1 && html`<span class="tag">${inc.reports} reports</span>`}
          ${!inc.point && html`<span class="tag">no place</span>`}
        </div>
        <span class="score" style=${{ color: colour(inc) }}>${inc.priority.toFixed(2)}</span>
      </div>
      <${Breakdown} b=${inc.breakdown} />
      <div class="muted">${inc.people} people · first report ${clock(inc.first_minute)}
        ${inc.team ? ` · ${inc.team}${inc.arrival != null ? ` arrived ${clock(inc.arrival)}` : " on the way"}` : ""}</div>
      ${open && html`
        <div class="muted">${inc.explain}</div>
        <ul class="msgs">${inc.messages.map((m) => html`
          <li key=${m.id}><small>${clock(m.minute)} · ${m.lang} · ${m.place || "no place found"} · p=${m.p_actionable}</small>${m.text}</li>`)}
        </ul>
        <div class="actions" onClick=${(e) => e.stopPropagation()}>
          <button class="primary" disabled=${inc.verified || inc.status !== "waiting"} onClick=${() => act(inc.id, "verify")}>Verify</button>
          <button class="danger" disabled=${inc.status === "served" || inc.status === "rejected"} onClick=${() => act(inc.id, "reject")}>Reject</button>
          <input type="number" min="1" placeholder="people" style=${{ width: "70px" }} value=${people}
                 onInput=${(e) => setPeople(e.target.value)} />
          <button disabled=${!people} onClick=${() => act(inc.id, "edit", { people: Number(people) })}>Save count</button>
        </div>
        <div class="actions" onClick=${(e) => e.stopPropagation()}>
          <input placeholder=${inc.point ? "correct place" : "type the place (no place found)"} style=${{ flex: 1 }}
                 value=${place} onInput=${(e) => setPlace(e.target.value)} />
          <button disabled=${!place} onClick=${() => act(inc.id, "edit", { place }).then(() => setPlace(""))}>Set place</button>
        </div>`}
    </div>`;
}

function MessageBox({ onSent }) {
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
  return html`
    <div class="card">
      <b>New message</b> <span class="muted">(helpline call, SMS, social media post…)</span>
      <textarea rows="3" style=${{ width: "100%", marginTop: "6px" }} value=${text}
                placeholder="e.g. ಬೆಳ್ಳಂದೂರಲ್ಲಿ ಮನೆಗೆ ನೀರು ಬಂದಿದೆ, 4 ಜನ ಇದೀವಿ, ಅಜ್ಜಿ ಇದಾರೆ"
                onInput=${(e) => setText(e.target.value)}></textarea>
      <div class="actions">
        <button class="primary" disabled=${busy || !text.trim()} onClick=${send}>${busy ? "Reading…" : "Add"}</button>
        ${last && (last.error
          ? html`<span style=${{ color: "var(--high)" }}>${last.error}</span>`
          : html`<span class="muted">${last.incident != null ? `incident #${last.incident}` : "sent to review"}
              · request p=${last.p_actionable} · ${last.place || "no place found"}</span>`)}
      </div>
    </div>`;
}

function Review({ items, total, onPromote }) {
  if (!items.length) return null;
  return html`
    <h2>Not flagged by the classifier (${total}) — check these</h2>
    ${items.map((m) => html`
      <div class="card" key=${m.index}>
        <small class="muted">${clock(m.minute)} · p=${m.p_actionable} · ${m.place || "no place found"}</small>
        <div>${m.text}</div>
        <div class="actions"><button onClick=${() => onPromote(m.index)}>Make incident</button></div>
      </div>`)}`;
}

// Live mode, several cities downloaded: pick which city the dashboard (and Telegram) uses.
function CityPicker({ city, onSwitched, onError }) {
  const [info, setInfo] = useState(null);
  const [loading, setLoading] = useState("");
  useEffect(() => { api("/api/cities").then(setInfo).catch(() => setInfo(null)); }, [city]);
  if (!info || !info.switchable || info.cities.length < 2) {
    return city ? html`<small>${city}</small>` : "";
  }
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
      ${loading && html`<span class="muted">${loading}</span>`}
    </label>`;
}

function App() {
  const [state, setState] = useState(null);
  const [selected, setSelected] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState("");

  const refresh = useCallback(() => api("/api/state").then(setState).catch((e) => setError(String(e))), []);
  const step = useCallback((minutes) => api("/api/step", { minutes }).then(setState).catch((e) => setError(String(e))), []);
  const act = (id, what, body = {}) => api(`/api/incidents/${id}/${what}`, body).then(refresh).catch((e) => setError(String(e)));

  useEffect(() => { refresh(); }, []);
  useEffect(() => {  // live mode: poll the server
    if (!state || !state.live) return;
    const t = setInterval(refresh, 5000);
    return () => clearInterval(t);
  }, [state && state.live]);
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => step(5), 1500);
    return () => clearInterval(t);
  }, [playing]);

  if (!state) return html`<p style=${{ padding: "16px" }}>Loading… ${error}</p>`;
  const s = state.summary;
  const open = state.incidents.filter((i) => i.status === "waiting" || i.status === "planned");
  const closed = state.incidents.filter((i) => !(i.status === "waiting" || i.status === "planned"));
  return html`
    <div class="app">
      <header>
        <h1>CrisisLink</h1>
        <${CityPicker} city=${state.city && state.city.name} onError=${setError}
                       onSwitched=${() => { setSelected(null); setError(""); refresh(); }} />
        <span class="clock">${state.live
          ? `LIVE · ${clock(state.now)} since start`
          : `${clock(state.now)} / ${clock(state.end)}`} · policy ${state.policy}</span>
        ${!state.live && html`<button onClick=${() => step(10)}>+10 min</button>
          <button onClick=${() => setPlaying(!playing)}>${playing ? "Pause" : "Play"}</button>`}
        <button onClick=${() => api("/api/verify-all", {}).then(refresh)}>Verify all waiting</button>
        <span class="legend">${Object.entries(TERM_COLOURS).map(([k, c]) => html`<span key=${k}><i style=${{ background: c }}></i>${k}</span>`)}</span>
        ${error && html`<span style=${{ color: "var(--high)" }}>${error}</span>`}
      </header>
      <${MapView} key=${state.city ? state.city.name : "map"} state=${state} selected=${selected} onSelect=${setSelected} />
      <aside>
        <div class="summary">
          <div class="stat"><b>${s.open_incidents}</b><span>open incidents</span></div>
          <div class="stat"><b>${s.awaiting_verification}</b><span>awaiting verification</span></div>
          <div class="stat"><b>${s.served}</b><span>reached by a team</span></div>
          <div class="stat"><b>${s.people_reached}</b><span>people reached</span></div>
          <div class="stat"><b>${s.mean_response_minutes ?? "–"}</b><span>mean response (min)</span></div>
          <div class="stat"><b>${s.teams_busy}/${s.teams}</b><span>teams busy</span></div>
        </div>
        <div class="queue">
          ${state.live && html`<${MessageBox} onSent=${refresh} />`}
          <h2>Priority queue (${open.length})</h2>
          ${open.map((inc) => html`<${IncidentCard} key=${inc.id} inc=${inc} selected=${selected} onSelect=${setSelected} act=${act} />`)}
          <${Review} items=${state.review || []} total=${state.review_total || 0}
                     onPromote=${(i) => api(`/api/review/${i}/promote`, {}).then(refresh).catch((e) => setError(String(e)))} />
          <h2>Closed (${closed.length})</h2>
          ${closed.map((inc) => html`<${IncidentCard} key=${inc.id} inc=${inc} selected=${selected} onSelect=${setSelected} act=${act} />`)}
        </div>
      </aside>
    </div>`;
}

createRoot(document.getElementById("root")).render(html`<${App} />`);
