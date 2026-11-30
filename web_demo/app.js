"use strict";

const examples = {
  cat: [
    [[20, 46], [22, 10], [45, 29], [72, 28], [96, 9], [94, 46], [101, 65], [96, 83], [82, 96], [57, 102], [32, 94], [17, 78], [13, 61], [20, 46]],
    [[31, 58], [37, 53], [45, 57]], [[68, 57], [75, 52], [83, 57]],
    [[51, 68], [63, 68], [57, 75], [51, 68]],
    [[57, 75], [57, 80], [49, 86], [42, 84]], [[57, 80], [65, 86], [72, 84]],
    [[35, 70], [9, 65], [3, 65]], [[33, 78], [12, 82], [6, 85]],
    [[79, 70], [103, 64], [116, 66]], [[80, 79], [104, 82], [111, 86]],
  ],
  fish: [
    [[89, 49], [72, 34], [54, 26], [35, 29], [19, 39], [9, 52], [18, 63], [34, 73], [55, 76], [74, 69], [89, 53], [112, 74], [110, 48], [112, 28], [89, 49]],
    [[34, 32], [42, 41], [44, 51], [41, 62], [35, 70]],
    [[25, 47], [27, 50], [25, 52], [23, 50], [25, 47]],
    [[48, 28], [55, 13], [73, 32]], [[48, 75], [54, 86], [71, 73]],
  ],
  house: [
    [[8, 51], [61, 10], [113, 51], [8, 51]],
    [[19, 51], [19, 103], [102, 103], [102, 51]],
    [[53, 103], [53, 73], [74, 73], [74, 103]],
    [[30, 62], [45, 62], [45, 78], [30, 78], [30, 62]],
    [[81, 62], [93, 62], [93, 77], [81, 77], [81, 62]],
  ],
  dog: [
    [[25, 44], [20, 24], [7, 21], [5, 45], [16, 68], [27, 64]],
    [[25, 44], [42, 26], [72, 26], [88, 44], [92, 71], [82, 89], [58, 98], [31, 89], [21, 72], [25, 44]],
    [[88, 44], [95, 24], [110, 20], [114, 46], [103, 66], [91, 64]],
    [[40, 53], [41, 54]], [[72, 53], [73, 54]],
    [[48, 68], [64, 68], [57, 75], [48, 68]], [[57, 75], [57, 84], [48, 86]],
  ],
  rabbit: [
    [[33, 58], [21, 37], [21, 13], [27, 6], [36, 20], [43, 49]],
    [[67, 49], [77, 17], [86, 6], [91, 15], [88, 38], [79, 58]],
    [[33, 58], [24, 71], [28, 89], [45, 101], [68, 100], [85, 88], [88, 71], [79, 58], [67, 49], [43, 49], [33, 58]],
    [[41, 70], [43, 71]], [[70, 70], [71, 71]], [[51, 82], [61, 82], [56, 87], [51, 82]],
  ],
  owl: [
    [[23, 41], [22, 17], [42, 30], [74, 30], [94, 17], [95, 42], [103, 62], [97, 84], [81, 97], [55, 101], [31, 96], [16, 80], [15, 59], [23, 41]],
    [[45, 43], [32, 50], [33, 64], [45, 72], [57, 65], [58, 51], [45, 43]],
    [[73, 43], [61, 50], [62, 64], [73, 72], [85, 65], [86, 51], [73, 43]],
    [[45, 57], [46, 58]], [[73, 57], [74, 58]], [[53, 76], [65, 76], [59, 86], [53, 76]],
  ],
};

const byId = (id) => document.getElementById(id);
const drawing = byId("drawing");
const drawingContext = drawing.getContext("2d");
const analyzeButton = byId("analyze");
const settings = byId("settings");
const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
const methodLabels = { classifier: "Classifier", knn: "Neighbor vote", fused: "Combined" };
const maxPoints = 12000;
let strokes = [];
let activeStroke = null;
let activePointer = null;
let pointCount = 0;
let samplingLimit = false;
let pendingRequest = null;
let selectedExample = null;
let apiBase = "";

function setStatus(text, error = false) {
  const status = byId("status");
  status.textContent = text;
  status.classList.toggle("error", error);
}

function paint(context, lines, weight, color) {
  context.lineWidth = weight;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.strokeStyle = color;
  context.fillStyle = color;
  for (const line of lines) {
    if (!line.length) continue;
    context.beginPath();
    context.moveTo(...line[0]);
    if (line.length === 1) {
      context.arc(...line[0], weight / 2, 0, 2 * Math.PI);
      context.fill();
    } else {
      for (const point of line.slice(1)) context.lineTo(...point);
      context.stroke();
    }
  }
}

function fit(lines, width, height, padding) {
  const points = lines.flat();
  if (!points.length) return [];
  let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
  for (const [x, y] of points) {
    left = Math.min(left, x);
    right = Math.max(right, x);
    top = Math.min(top, y);
    bottom = Math.max(bottom, y);
  }
  const scale = Math.min(
    right > left ? (width - padding * 2) / (right - left) : Infinity,
    bottom > top ? (height - padding * 2) / (bottom - top) : Infinity,
  );
  const factor = Number.isFinite(scale) ? scale : 1;
  return lines.map((line) => line.map(([x, y]) => [
    width / 2 + (x - (left + right) / 2) * factor,
    height / 2 + (y - (top + bottom) / 2) * factor,
  ]));
}

function repaint() {
  drawingContext.clearRect(0, 0, drawing.width, drawing.height);
  paint(drawingContext, activeStroke ? [...strokes, activeStroke] : strokes, 4.5, "#29223c");
  byId("canvas-hint").hidden = Boolean(strokes.length || activeStroke);
  byId("undo").disabled = !strokes.length || Boolean(activeStroke);
  byId("clear").disabled = !strokes.length || Boolean(activeStroke);
  analyzeButton.disabled = pointCount < 2 || Boolean(activeStroke || pendingRequest);
  analyzeButton.textContent = pendingRequest ? "Finding matches…" : "Find matches";
}

function makeElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function validLines(value) {
  return Array.isArray(value) && value.every((line) =>
    Array.isArray(line) && line.every((point) =>
      Array.isArray(point) && point.length === 2 && point.every(Number.isFinite)));
}

function readResponse(value) {
  const prediction = value?.prediction;
  const method = prediction?.method;
  const predictions = Object.hasOwn(methodLabels, method) ? prediction[method] : null;
  if (!Array.isArray(predictions) || !predictions.length || typeof prediction.label !== "string" ||
      !predictions.every((row) => typeof row?.label === "string" && Number.isFinite(row.score)) ||
      !Array.isArray(value.results) || !value.results.every((row) =>
        typeof row?.label === "string" && Number.isFinite(row.similarity) && validLines(row.strokes))) {
    throw new Error("The backend returned an unexpected result.");
  }
  return {
    label: prediction.label,
    source: methodLabels[method],
    predictions: predictions.slice(0, 5),
    neighbors: value.results.slice(0, 5),
    latency: Number.isFinite(value.latency_ms) ? value.latency_ms : null,
  };
}

function showResults(result, preview = false) {
  const source = byId("prediction-source");
  const predictionList = byId("predictions");
  const neighborList = byId("neighbors");
  predictionList.replaceChildren();
  neighborList.replaceChildren();
  source.hidden = !result;
  byId("prediction-result").hidden = !result;
  byId("prediction-empty").hidden = Boolean(result);
  byId("neighbors-empty").hidden = Boolean(result?.neighbors.length);
  const timer = byId("latency");
  timer.hidden = result?.latency == null;
  byId("neighbors-caption").textContent = preview ?
    "Example drawings for layout preview." : "Training sketches ranked by similarity.";
  if (!result) return;
  source.textContent = result.source;
  byId("best-label").textContent = result.label;
  byId("best-score").textContent = percent.format(result.predictions[0].score);
  if (result.latency != null) timer.textContent = `${Math.round(result.latency)} ms server time`;
  for (const { label, score } of result.predictions) {
    const item = makeElement("li");
    const row = makeElement("div", "prediction-row");
    row.append(makeElement("span", "label", label), makeElement("span", "prediction-score", percent.format(score)));
    const track = makeElement("span", "track");
    track.setAttribute("aria-hidden", "true");
    const fill = makeElement("span", "fill");
    fill.style.width = `${Math.max(0, Math.min(1, score)) * 100}%`;
    track.append(fill);
    item.append(row, track);
    predictionList.append(item);
  }
  for (const { label, similarity, strokes: lines } of result.neighbors) {
    const card = makeElement("li", "neighbor");
    const thumbnail = makeElement("canvas");
    thumbnail.width = 240;
    thumbnail.height = 120;
    thumbnail.setAttribute("aria-hidden", "true");
    paint(thumbnail.getContext("2d"), fit(lines, 240, 120, 15), 2.4, "#34265f");
    const meta = makeElement("div", "neighbor-meta");
    const score = makeElement("span", "", similarity.toFixed(2));
    score.setAttribute("aria-label", `Cosine similarity ${similarity.toFixed(2)}`);
    score.title = "Cosine similarity";
    meta.append(makeElement("strong", "label", label), score);
    card.append(thumbnail, meta);
    neighborList.append(card);
  }
}

function previewResult(label) {
  const related = [label, ...["cat", "dog", "rabbit", "owl", "fish", "house"]
    .filter((candidate) => candidate !== label)].slice(0, 5);
  return {
    label, source: "Sample results", latency: null,
    predictions: related.map((name, index) => ({ label: name, score: [.86, .061, .031, .017, .012][index] })),
    neighbors: related.map((name, index) => ({
      label: name, similarity: [.95, .89, .84, .81, .79][index], strokes: examples[name],
    })),
  };
}

function invalidate() {
  pendingRequest?.abort();
  pendingRequest = null;
  showResults(null);
}

function loadExample(name) {
  invalidate();
  strokes = fit(examples[name], drawing.width, drawing.height, 83);
  pointCount = strokes.reduce((sum, line) => sum + line.length, 0);
  samplingLimit = false;
  selectedExample = name;
  if (apiBase) {
    setStatus("Example loaded. Select Find matches to analyze it.");
  } else {
    showResults(previewResult(name), true);
    setStatus(`Showing sample results for ${name}.`);
  }
  repaint();
}

function coordinates(event, bounds) {
  const x = (event.clientX - bounds.left) * drawing.width / bounds.width;
  const y = (event.clientY - bounds.top) * drawing.height / bounds.height;
  return [Math.max(0, Math.min(drawing.width, x)), Math.max(0, Math.min(drawing.height, y))];
}

function capturePoints(event) {
  const bounds = drawing.getBoundingClientRect();
  const coalesced = event.getCoalescedEvents?.();
  for (const item of coalesced?.length ? coalesced : [event]) {
    if (pointCount >= maxPoints) {
      samplingLimit = true;
      setStatus("The drawing is long. Undo a stroke or clear the board to keep drawing.", true);
      break;
    }
    const point = coordinates(item, bounds);
    const last = activeStroke.at(-1);
    if (!last || Math.hypot(point[0] - last[0], point[1] - last[1]) >= 1.5) {
      activeStroke.push(point);
      pointCount++;
    }
  }
}

drawing.addEventListener("pointerdown", (event) => {
  if (activeStroke || event.button !== 0) return;
  if (pointCount >= maxPoints) {
    setStatus("The drawing is long. Undo a stroke or clear the board to keep drawing.", true);
    return;
  }
  invalidate();
  selectedExample = null;
  activeStroke = [];
  activePointer = event.pointerId;
  drawing.setPointerCapture(activePointer);
  capturePoints(event);
  if (!samplingLimit) setStatus(apiBase ? "Select Find matches when your drawing is ready." :
    "Connect the backend to analyze your drawing.");
  repaint();
});

drawing.addEventListener("pointermove", (event) => {
  if (event.pointerId !== activePointer) return;
  capturePoints(event);
  repaint();
});

function finishStroke(event, addPoint) {
  if (event.pointerId !== activePointer) return;
  if (addPoint) capturePoints(event);
  if (activeStroke.length) strokes.push(activeStroke);
  activeStroke = null;
  activePointer = null;
  repaint();
}

drawing.addEventListener("pointerup", (event) => finishStroke(event, true));
drawing.addEventListener("pointercancel", (event) => finishStroke(event, false));
drawing.addEventListener("lostpointercapture", (event) => finishStroke(event, false));

byId("undo").addEventListener("click", () => {
  if (!strokes.length || activeStroke) return;
  invalidate();
  pointCount -= strokes.pop().length;
  samplingLimit = false;
  selectedExample = null;
  setStatus(strokes.length ? "Last stroke removed." : "Draw a sketch or choose an example.");
  repaint();
});

byId("clear").addEventListener("click", () => {
  if (activeStroke) return;
  invalidate();
  strokes = [];
  pointCount = 0;
  samplingLimit = false;
  selectedExample = null;
  setStatus("Draw a sketch or choose an example.");
  repaint();
});

for (const button of document.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => {
    if (!activeStroke) loadExample(button.dataset.example);
  });
}

async function analyze() {
  if (pointCount < 2 || activeStroke || pendingRequest) return;
  if (!apiBase) {
    if (selectedExample) showResults(previewResult(selectedExample), true);
    setStatus(selectedExample ? `Showing sample results for ${selectedExample}.` :
      "Connect a backend in settings to analyze your drawing.");
    return;
  }

  showResults(null);
  const controller = new AbortController();
  pendingRequest = controller;
  const timeout = setTimeout(() => controller.abort(), 12000);
  setStatus("Sending the sketch to the backend…");
  repaint();
  try {
    const response = await fetch(`${apiBase}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ format: "points", strokes, k: 5, top_n: 5, include_strokes: true }),
      signal: controller.signal,
    });
    const data = await response.json().catch(() => null);
    if (pendingRequest !== controller) return;
    if (!response.ok) {
      if (response.status === 422) {
        throw new Error(typeof data?.detail === "string" ? data.detail : "Try a simpler drawing.");
      }
      throw new Error(`The backend returned HTTP ${response.status}.`);
    }
    const result = readResponse(data);
    showResults(result);
    setStatus(`Found ${result.neighbors.length} similar sketches.`);
  } catch (error) {
    if (pendingRequest !== controller) return;
    const message = error.name === "AbortError" ? "The backend did not respond in time." :
      error instanceof TypeError ? "Could not reach the backend. Check that it is running and the URL is correct." :
        error.message;
    setStatus(message, true);
  } finally {
    clearTimeout(timeout);
    if (pendingRequest === controller) {
      pendingRequest = null;
      repaint();
    }
  }
}

analyzeButton.addEventListener("click", analyze);

function parseApiBase(value) {
  const url = new URL(value);
  if (!["http:", "https:"].includes(url.protocol) ||
      url.username || url.password || url.search || url.hash) {
    throw new Error("Enter an HTTP or HTTPS backend URL, such as http://127.0.0.1:8000.");
  }
  return url.href.replace(/\/+(?:query\/?)?$/, "");
}

function setMode(next) {
  invalidate();
  apiBase = next;
  const mode = byId("connection-mode");
  mode.textContent = next ? "API mode" : "Preview mode";
  mode.classList.toggle("is-live", Boolean(next));
  if (!next && selectedExample) showResults(previewResult(selectedExample), true);
  setStatus(next ? "Backend URL set. Select Find matches to send the drawing." :
    "Preview mode shows sample results for the example drawings.");
  repaint();
}

byId("open-settings").addEventListener("click", () => {
  byId("api-url").value = apiBase || "http://127.0.0.1:8000";
  byId("settings-error").hidden = true;
  settings.showModal();
});
byId("close-settings").addEventListener("click", () => settings.close());
byId("preview-mode").addEventListener("click", () => {
  setMode("");
  settings.close();
});
byId("settings-form").addEventListener("submit", (event) => {
  event.preventDefault();
  try {
    setMode(parseApiBase(byId("api-url").value.trim()));
    settings.close();
  } catch {
    const error = byId("settings-error");
    error.textContent = "Enter a backend URL such as http://127.0.0.1:8000.";
    error.hidden = false;
  }
});

loadExample("cat");
const configuredApi = new URLSearchParams(location.search).get("api");
if (configuredApi) {
  try {
    setMode(parseApiBase(configuredApi));
  } catch {
    setStatus("The backend URL in the page address is invalid.", true);
  }
}
