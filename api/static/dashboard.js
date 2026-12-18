// Dashboard for the Netflix catalogue API. Plain JavaScript, no build step, no libraries.
// It is just another client of the JSON endpoints: GET /stats, GET /titles,
// GET /titles/{id}, POST /ask, GET /health.
//
// Safety rule used everywhere below: data from the API (titles, descriptions, the LLM's
// answer) is only ever inserted with textContent, never innerHTML, so a title or an
// LLM answer containing "<script>" is shown as text instead of being run.

"use strict";

const PAGE_SIZE = 20;
const EXAMPLE_QUESTIONS = [
  "Suggest me a comedy movie from India with a strong female lead",
  "Korean thriller series about revenge",
  "Movies starring Shah Rukh Khan",
  "A documentary about the ocean",
];
const numberFormat = new Intl.NumberFormat("en-US");

let currentOffset = 0;
let currentTotal = 0;

// ---------- small helpers ----------

/** Create an element with optional class and text. */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** fetch() wrapper: returns parsed JSON, or throws an Error with the API's message. */
async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map((e) => `${e.loc.at(-1)}: ${e.msg}`).join("; ")
      : body.detail || response.statusText;
    throw new Error(`${response.status}: ${detail}`);
  }
  return body;
}

function showError(id, message) {
  const node = document.getElementById(id);
  node.textContent = message;
  node.hidden = !message;
}

// ---------- tooltip (shared by every chart) ----------

const tooltip = document.getElementById("tooltip");

/** Show `text` next to the mouse while it is over `target`. */
function attachTooltip(target, text) {
  target.addEventListener("mousemove", (event) => {
    tooltip.textContent = text;
    tooltip.hidden = false;
    tooltip.style.left = `${event.clientX + 12}px`;
    tooltip.style.top = `${event.clientY - 28}px`;
  });
  target.addEventListener("mouseleave", () => {
    tooltip.hidden = true;
  });
}

// ---------- overview: tiles and charts ----------

function renderTiles(stats) {
  const ratings = Object.entries(stats.count_by_rating);
  const tiles = [
    ["Titles", stats.total_titles],
    ["Movies", stats.count_by_type["Movie"] || 0],
    ["TV shows", stats.count_by_type["TV Show"] || 0],
    ["Most common rating", ratings.length ? ratings[0][0] : "n/a"],
  ];
  const container = document.getElementById("tiles");
  container.replaceChildren(
    ...tiles.map(([label, value]) => {
      const tile = el("div", "tile");
      tile.append(
        el("div", "label", label),
        el("div", "value", typeof value === "number" ? numberFormat.format(value) : value),
      );
      return tile;
    }),
  );
}

/** Ranked horizontal bars. rows = [{label, count}], longest bar = largest count. */
function renderHorizontalBars(containerId, rows) {
  const max = Math.max(...rows.map((r) => r.count));
  const bars = rows.map((row) => {
    const bar = el("div", "hbar");
    const track = el("div", "track");
    const fill = el("div", "fill");
    fill.style.width = `${(row.count / max) * 100}%`;
    track.append(fill);
    bar.append(el("span", "name", row.label), track, el("span", "count", numberFormat.format(row.count)));
    attachTooltip(bar, `${row.label}: ${numberFormat.format(row.count)} titles`);
    return bar;
  });
  document.getElementById(containerId).replaceChildren(...bars);
}

/** One column per year; only the tallest column gets a number label (the rest via hover). */
function renderColumns(containerId, rows) {
  const max = Math.max(...rows.map((r) => r.count));
  const container = document.getElementById(containerId);
  const columns = rows.map((row) => {
    const column = el("div", "column");
    const fill = el("div", "fill");
    fill.style.height = `${(row.count / max) * 100}%`;
    if (row.count === max) {
      const peak = el("span", "peak", numberFormat.format(row.count));
      peak.style.bottom = `calc(${(row.count / max) * 100}% + 2px)`;
      column.append(peak);
    }
    column.append(fill);
    attachTooltip(column, `${row.label}: ${numberFormat.format(row.count)} titles added`);
    return column;
  });
  container.replaceChildren(...columns);

  const labels = el("div", "column-labels");
  labels.append(...rows.map((row) => el("span", "", row.label)));
  container.after(labels);
}

/** The "Show as table" version of a chart, for screen readers and exact numbers. */
function renderTable(tableId, header, rows) {
  const table = document.getElementById(tableId);
  const head = el("tr");
  head.append(el("th", "", header), el("th", "", "Titles"));
  table.replaceChildren(
    head,
    ...rows.map((row) => {
      const tr = el("tr");
      tr.append(el("td", "", row.label), el("td", "num", numberFormat.format(row.count)));
      return tr;
    }),
  );
}

function fillRatingSelect(stats) {
  const select = document.getElementById("rating-select");
  for (const rating of Object.keys(stats.count_by_rating).sort()) {
    select.append(el("option", "", rating));
  }
}

async function loadOverview() {
  const stats = await api("/stats");
  const countries = stats.top_countries.map((c) => ({ label: c.country, count: c.count }));
  const genres = stats.top_genres.map((g) => ({ label: g.genre, count: g.count }));
  const years = stats.titles_added_by_year.map((y) => ({ label: String(y.year), count: y.count }));

  renderTiles(stats);
  renderHorizontalBars("chart-countries", countries);
  renderHorizontalBars("chart-genres", genres);
  renderColumns("chart-years", years);
  renderTable("table-countries", "Country", countries);
  renderTable("table-genres", "Genre", genres);
  renderTable("table-years", "Year", years);
  fillRatingSelect(stats);
}

// ---------- title details dialog ----------

async function openTitle(showId) {
  const title = await api(`/titles/${encodeURIComponent(showId)}`);
  const duration = title.duration_value === null ? "unknown" : `${title.duration_value} ${title.duration_unit}`;
  const fields = [
    ["Type", title.type],
    ["Released", title.release_year],
    ["Added", title.date_added || "unknown"],
    ["Rating", title.rating || "unknown"],
    ["Duration", duration],
    ["Country", title.countries.join(", ") || "unknown"],
    ["Genres", title.genres.join(", ")],
    ["Director", title.directors.join(", ") || "unknown"],
    ["Cast", title.cast.join(", ") || "unknown"],
    ["show_id", title.show_id],
  ];
  const list = el("dl");
  for (const [name, value] of fields) list.append(el("dt", "", name), el("dd", "", String(value)));

  document.getElementById("title-details").replaceChildren(
    el("h2", "", title.title),
    el("p", "", title.description || ""),
    list,
  );
  document.getElementById("title-dialog").showModal();
}

// ---------- ask ----------

/** Turn "Watch X [123]." into text nodes plus clickable citation buttons. */
function renderAnswer(answer, sourceIds) {
  const parts = answer.split(/\[(\d+)\]/); // odd indexes are the captured ids
  const nodes = parts.map((part, i) => {
    if (i % 2 === 0) return document.createTextNode(part);
    if (!sourceIds.has(part)) return document.createTextNode(`[${part}]`);
    const button = el("button", "cite", `[${part}]`);
    button.type = "button";
    button.addEventListener("click", () => openTitle(part));
    return button;
  });
  document.getElementById("answer").replaceChildren(...nodes);
}

function renderFilters(filters) {
  const chips = [];
  for (const [name, value] of Object.entries(filters)) {
    const text = Array.isArray(value) ? value.flat().join(" / ") : value;
    chips.push(el("span", "chip", `${name}: ${text}`));
  }
  if (!chips.length) chips.push(el("span", "chip", "no filters: searched the whole catalogue"));
  document.getElementById("filters-applied").replaceChildren(...chips);
}

async function renderSources(sources) {
  const list = document.getElementById("sources");
  if (!sources.length) {
    list.replaceChildren(el("li", "meta", "No sources: the answer above is a refusal."));
    return;
  }
  // /ask returns ids + titles; fetch each title so the list can show year and genres.
  const titles = await Promise.all(sources.map((s) => api(`/titles/${encodeURIComponent(s.show_id)}`)));
  list.replaceChildren(
    ...titles.map((title) => {
      const item = el("li");
      item.append(
        el("strong", "", title.title),
        el("div", "meta", `${title.type} · ${title.release_year} · ${title.countries.join(", ") || "unknown country"} · ${title.genres.join(", ")}`),
        el("div", "", title.description || ""),
      );
      item.addEventListener("click", () => openTitle(title.show_id));
      return item;
    }),
  );
}

async function ask(event) {
  event.preventDefault();
  const question = document.getElementById("question").value.trim();
  if (!question) return;
  const button = document.getElementById("ask-button");
  button.disabled = true;
  button.textContent = "Thinking…";
  showError("ask-error", "");
  try {
    const result = await api("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    renderFilters(result.filters_applied);
    renderAnswer(result.answer, new Set(result.sources.map((s) => s.show_id)));
    await renderSources(result.sources);
    document.getElementById("ask-result").hidden = false;
  } catch (error) {
    document.getElementById("ask-result").hidden = true;
    showError("ask-error", error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Ask";
  }
}

function renderExamples() {
  const buttons = EXAMPLE_QUESTIONS.map((question) => {
    const button = el("button", "secondary", question);
    button.type = "button";
    button.addEventListener("click", () => {
      document.getElementById("question").value = question;
      document.getElementById("ask-form").requestSubmit();
    });
    return button;
  });
  document.getElementById("examples").replaceChildren(...buttons);
}

// ---------- browse ----------

/** Query string from the filter form, skipping empty fields. */
function filterParams(offset) {
  const params = new URLSearchParams();
  for (const [key, value] of new FormData(document.getElementById("filter-form"))) {
    if (String(value).trim()) params.set(key, String(value).trim());
  }
  params.set("limit", PAGE_SIZE);
  params.set("offset", offset);
  return params;
}

async function loadTitles(offset) {
  showError("browse-error", "");
  let page;
  try {
    page = await api(`/titles?${filterParams(offset)}`);
  } catch (error) {
    showError("browse-error", error.message);
    return;
  }
  currentOffset = offset;
  currentTotal = page.total;

  const rows = page.items.map((title) => {
    const tr = el("tr");
    tr.append(
      el("td", "", title.title),
      el("td", "", title.type),
      el("td", "", String(title.release_year)),
      el("td", "", title.rating || "–"),
      el("td", "", title.countries.join(", ") || "–"),
      el("td", "", title.genres.join(", ")),
    );
    tr.addEventListener("click", () => openTitle(title.show_id));
    return tr;
  });
  if (!rows.length) {
    const empty = el("tr");
    const cell = el("td", "", "No titles match these filters.");
    cell.colSpan = 6;
    empty.append(cell);
    rows.push(empty);
  }
  document.getElementById("titles-body").replaceChildren(...rows);

  const first = page.total ? offset + 1 : 0;
  const last = Math.min(offset + PAGE_SIZE, page.total);
  document.getElementById("page-info").textContent =
    `${numberFormat.format(first)}–${numberFormat.format(last)} of ${numberFormat.format(page.total)}`;
  document.getElementById("prev-page").disabled = offset === 0;
  document.getElementById("next-page").disabled = offset + PAGE_SIZE >= page.total;
}

// ---------- start-up ----------

async function loadQaStatus() {
  const status = document.getElementById("qa-status");
  try {
    const health = await api("/health");
    status.textContent = health.qa_enabled ? "Q&A ready" : "Q&A off: set LLM_API_KEY and build the index";
  } catch (error) {
    status.textContent = "API unreachable";
  }
}

document.getElementById("ask-form").addEventListener("submit", ask);
document.getElementById("filter-form").addEventListener("submit", (event) => {
  event.preventDefault();
  loadTitles(0);
});
// "reset" fires before the fields are cleared, so wait one tick before reloading.
document.getElementById("filter-form").addEventListener("reset", () => setTimeout(() => loadTitles(0)));
document.getElementById("prev-page").addEventListener("click", () => loadTitles(Math.max(0, currentOffset - PAGE_SIZE)));
document.getElementById("next-page").addEventListener("click", () => {
  if (currentOffset + PAGE_SIZE < currentTotal) loadTitles(currentOffset + PAGE_SIZE);
});

renderExamples();
loadQaStatus();
loadOverview().catch((error) => showError("browse-error", `Could not load stats: ${error.message}`));
loadTitles(0);
