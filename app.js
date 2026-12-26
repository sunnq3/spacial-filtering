const $ = (id) => document.getElementById(id);
const MIME = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", gif: "image/gif", webp: "image/webp",
  bmp: "image/bmp", avif: "image/avif", ico: "image/x-icon" };
const RAW = /\.(arw|cr2|cr3|dng|nef|nrw|orf|pef|raf|raw|rw2|srw)$/i;
const LAYERS = 6;                 // five detail layers and the base
const MAX_VIEW = 12e6;            // pixels kept for display; the saved file is always full size

// ------------------------------------------------------------- settings

// Every setting and the unit after its number box. Defaults are the values in the page.
const UNITS = {
  tones: "levels", scales: "%", channels: "%", warp: "px", jitter: "%",
  prnu: "%", size: "", edge: "×", smooth: "×", sharpness: "%", quality: "", test_quality: "",
};
const PERCENT = new Set(["scales", "channels", "jitter", "sharpness"]);
const layerIds = Array.from({ length: LAYERS - 1 }, (_, i) => `layer${i}`);
const settings = [...Object.keys(UNITS), ...layerIds];
let timer;

const isDefault = (el) => +el.value === +el.defaultValue;

function paintSlider(el) {
  const at = (v) => (100 * (v - el.min)) / (el.max - el.min);
  el.style.setProperty("--p", `${at(el.value)}%`);
  el.style.setProperty("--d", at(el.defaultValue) / 100);
}

// Show every value; leave the box alone that is being typed in.
function labels() {
  for (const id of settings) {
    const el = $(id), box = $(`${id}-box`);
    if (document.activeElement !== box) box.value = el.value;
    $(`${id}-reset`).disabled = isDefault(el);
    paintSlider(el);
  }
  for (const [button, ids] of panelResets) button.disabled = ids.every((id) => isDefault($(id)));
  $("reset").disabled = settings.every((id) => isDefault($(id)));
  paintSlider($("gain"));
}

function changed() {
  labels();
  clearTimeout(timer);
  timer = setTimeout(run, 200);
}

function reset(ids) {
  for (const id of ids) {
    $(id).value = $(id).defaultValue;
    $(`${id}-box`).value = $(id).defaultValue;
  }
  changed();
}

function resetButton(text, name, ids) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "reset";
  button.textContent = text;
  button.title = name;
  button.setAttribute("aria-label", name);
  button.addEventListener("click", () => reset(ids));
  return button;
}

// Add a number box and a reset button to every slider, and a reset to every panel.
const panelResets = new Map();
for (const id of settings) {
  const el = $(id), name = el.getAttribute("aria-label") || el.labels[0].textContent;
  const box = document.createElement("input");
  box.type = "number";
  box.id = `${id}-box`;
  for (const key of ["min", "max", "step", "defaultValue"]) box[key] = el[key];
  box.setAttribute("aria-label", `${name}, value`);
  box.title = `Default ${el.defaultValue}, range ${el.min} to ${el.max}`;
  const value = document.createElement("span");
  value.className = "value";
  const button = resetButton("↺", `Reset ${name} to ${el.defaultValue}`, [id]);
  button.id = `${id}-reset`;
  value.append(box, UNITS[id] || "", button);
  if (id in UNITS) el.before(value);
  else el.parentElement.nextElementSibling.append(value);

  el.addEventListener("input", changed);
  el.addEventListener("dblclick", () => reset([id]));
  box.addEventListener("input", () => {
    if (box.value === "") return;
    el.value = box.value;                 // the slider keeps it in range and on a step
    changed();
  });
  box.addEventListener("change", () => { box.value = el.value; });
  box.addEventListener("blur", () => { box.value = el.value; });
}
for (const panel of document.querySelectorAll(".panel")) {
  const ids = settings.filter((id) => panel.contains($(id))), title = panel.querySelector("h2");
  if (!ids.length) continue;
  const button = resetButton("Reset", `Reset ${title.textContent}`, ids);
  title.append(button);
  panelResets.set(button, ids);
}

// -------------------------------------------------------------- worker

const worker = new Worker("worker.js?v=21", { type: "module" });
let engine = null;                // how far loading the engine has come
let image = null;                 // { name, bytes, seed, decoded }
let last = null;                  // previous scores, to show what a slider did
let sourceBlob = null, saveUrl = null;
let ready = false, dead = false, busy = false;
let jobId = 0, loadId = 0, started = 0;

function say(text, kind = "") {
  $("status").textContent = text;
  $("status").className = kind;
}

// ------------------------------------------------------------ progress

let stage = null;                 // { done, step, since } as last reported

function showProgress() {
  const { done, step, since } = stage, now = performance.now();
  const seconds = (now - since) / 1000;
  $("progress").style.setProperty("--done", done);
  $("progress").setAttribute("aria-valuenow", Math.round(done * 100));
  $("veil").hidden = !stage.loading && seconds < 0.4;       // no flash on small images
  $("veil-step").textContent = step;
  let time = "";
  if (stage.loading) time = "First visit only; your browser keeps it";
  else if (seconds > 1 && done > 0.05) {
    // Time so far, scaled by the share of work it covered.
    const left = ((stage.at - since) / 1000) * (1 - done) / done - (now - stage.at) / 1000;
    time = left > 1 ? `About ${Math.ceil(left)} s left` : "Almost done";
  }
  $("veil-time").textContent = time;
  say(stage.loading ? step : `${Math.round(done * 100)}%  ${step}  ${seconds.toFixed(0)} s`, "busy");
}

function progress(done, step, loading = false) {
  const now = performance.now();
  stage = { done, step, loading, at: now, since: started || now };
  showProgress();
}

function endProgress() {
  stage = null;
  $("veil").hidden = true;
}
setInterval(() => { if (stage) showProgress(); }, 250);

function disableSave() {
  $("save").removeAttribute("href");
}

// A new job makes the worker drop the one it is on.
function run() {
  if (!image || dead) return;
  disableSave();
  busy = true;
  if (ready) {
    started = performance.now();
    progress(0, "Starting");
  } else if (engine) progress(engine.done, engine.step, true);
  const options = { seed: image.seed, layers: layerIds.map((id) => +$(id).value) };
  for (const id in UNITS) options[id] = $(id).value / (PERCENT.has(id) ? 100 : 1);
  worker.postMessage({ id: ++jobId, name: image.name, bytes: image.bytes, wantSource: !image.loaded, options });
}

worker.onmessage = async ({ data: m }) => {
  if (m.type === "ready") {
    ready = true;
    started = performance.now();
    if (busy) progress(0, "Starting");
    else { endProgress(); say("Ready"); }
    return;
  }
  if (m.type === "progress" && !m.id) {
    if (image) progress(m.done, m.step, true);
    else say(m.step, "busy");
    engine = m;
    return;
  }
  if (m.type === "fatal") {
    dead = true;
    endProgress();
    say(`The image engine didn't load (${m.message}). Check your connection and reload the page.`, "bad");
    return;
  }
  if (m.id !== jobId) return;               // from a job that was replaced
  if (m.type === "progress") { progress(m.done, m.step); return; }
  busy = false;
  endProgress();
  if (m.type === "error") { retryDecoded(m.message); return; }

  const current = image;
  if (m.source) sourceBlob = new Blob([m.source], { type: "image/png" });
  const file = new Blob([m.output], { type: "image/jpeg" });
  if (saveUrl) URL.revokeObjectURL(saveUrl);
  saveUrl = URL.createObjectURL(file);
  try {
    if (!current.loaded) views.source = await pixels(sourceBlob);
    const size = [views.source.width, views.source.height];
    [views.output, views.map] = await Promise.all([
      pixels(file, size), pixels(new Blob([m.map], { type: "image/jpeg" }), size)]);
  } catch {
    say("The result was made but can't be shown. You can still save it.", "bad");
  }
  if (image !== current) return;
  if (!current.loaded) { current.loaded = true; fit(); }
  $("save").href = saveUrl;
  $("save").download = m.name;
  $("save").title = m.name;
  paintThird();
  paintHistogram();
  draw();
  showResults(m);
};
worker.onerror = () => {
  dead = true;
  endProgress();
  say("The image engine didn't load. Check your connection and reload the page.", "bad");
};

// ------------------------------------------------------------- results

function delta(id, now, before) {
  const d = Math.round(now) - Math.round(before ?? now);
  $(id).textContent = before === undefined ? "" : d ? `${d > 0 ? "Up" : "Down"} ${Math.abs(d)} from last` : "Same as last";
}

function cell(id, value, text, width) {
  $(id).textContent = value === undefined || value === null ? "–" : text(value);
  $(id).style.setProperty("--v", `${Math.min(100, width(value || 0))}%`);
}

function fillTable(id, names, rows, text) {
  $(id).replaceChildren(...rows.map((row, i) => {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = names[i];
    tr.append(th, ...row.map((v) => {
      const td = document.createElement("td");
      td.textContent = v === undefined || v === null ? "–" : text(v, i);
      return td;
    }));
    return tr;
  }));
}

function clearResults() {
  last = null;
  for (const id of ["survival", "shrunk", "similarity", "mean-a", "std-a", "mean-b", "std-b"]) $(id).textContent = "–";
  $("survival-delta").textContent = $("similarity-delta").textContent = $("shrunk-delta").textContent = "";
  for (let i = 0; i < LAYERS; i++) {
    for (const id of ["change", "red", "green", "blue"]) cell(id + i, null, String, () => 0);
  }
  $("structure").replaceChildren();
  $("forensics").replaceChildren();
  $("hist").width = 0;
  profile = null;
  paintProfile();
}

function showResults(m) {
  const none = m.survival === undefined || m.survival === null;
  $("survive-label").textContent = `Left at JPEG ${m.quality}`;
  $("survival").textContent = none ? "None" : `${Math.round(m.survival)}%`;
  $("similarity").textContent = `${Math.round(m.similarity)}%`;
  $("shrunk").textContent = none ? "None" : `${Math.round(m.shrunk)}%`;
  delta("survival-delta", m.survival ?? 0, last?.survival);
  delta("shrunk-delta", m.shrunk ?? 0, last?.shrunk);
  delta("similarity-delta", m.similarity, last?.similarity);
  profile = m.profile;
  paintProfile();
  last = { survival: m.survival ?? 0, shrunk: m.shrunk ?? 0, similarity: m.similarity };

  for (let i = 0; i < LAYERS; i++) {
    const [levels, ...left] = m.layers?.[i] || [];
    cell(`change${i}`, levels, (v) => v.toFixed(2), (v) => v * 12);
    ["red", "green", "blue"].forEach((name, c) => cell(name + i, left[c], (v) => `${Math.round(v)}%`, (v) => v));
  }
  fillTable("structure", ["Global tones", "Across scales", "Between channels", "Co-occurrence", "Neighbour pixels", "Pixel pairs"],
    m.structure, (v, i) => v.toFixed(1) + [" lv", " pt", " pt", "%", " pt", "%"][i]);
  fillTable("forensics", ["ELA at 95", "ELA at 90", "Kurtosis 2–4 px", "Kurtosis 4–8 px", "Kurtosis 8–16 px"],
    [...m.ela, ...m.kurtosis], (v, i) => v.toFixed(i < 2 ? 2 : 1));
  const seconds = ((performance.now() - started) / 1000).toFixed(1);
  say(none ? "Nothing changed. Raise any slider above 0 in the first three panels."
    : `Done in ${seconds} s`);
}

// -------------------------------------------------------------- images

const views = { source: null, output: null, map: null, ela: null, third: null };
const canvases = { source: $("c-source"), output: $("c-output"), third: $("c-third") };
let view = { scale: 1, x: 0, y: 0, fitted: true };   // x, y: image point at the window centre

async function decode(blob) {
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  } finally {
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

// Decode to a canvas that is small enough to read back; keeps its pixels.
async function pixels(blob, size) {
  const img = await decode(blob);
  const full = [img.naturalWidth, img.naturalHeight];
  const shrink = Math.min(1, Math.sqrt(MAX_VIEW / (full[0] * full[1])));
  const [w, h] = size || full.map((n) => Math.max(1, Math.round(n * shrink)));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const g = canvas.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "#fff";
  g.fillRect(0, 0, w, h);
  g.drawImage(img, 0, 0, w, h);
  canvas.data = g.getImageData(0, 0, w, h).data;
  canvas.full = full;
  return canvas;
}

// Like Fiji's split channels: -1 is the merged image, 0 to 2 one greyscale channel.
let channel = -1;

function split(picture) {
  if (!picture || channel < 0) return picture;
  picture.split ??= [];
  return (picture.split[channel] ??= (() => {
    const canvas = document.createElement("canvas");
    canvas.width = picture.width;
    canvas.height = picture.height;
    const g = canvas.getContext("2d"), out = g.createImageData(canvas.width, canvas.height);
    const from = picture.data, to = out.data;
    for (let i = 0; i < to.length; i += 4) {
      to[i] = to[i + 1] = to[i + 2] = from[i + channel];
      to[i + 3] = 255;
    }
    g.putImageData(out, 0, 0);
    return canvas;
  })());
}

const LUTS = {
  violet: [[0, 14, 12, 20], [0.3, 70, 40, 150], [0.65, 178, 120, 255], [1, 255, 245, 255]],
  fire: [[0, 0, 0, 0], [0.25, 90, 0, 150], [0.5, 220, 40, 40], [0.75, 255, 170, 0], [1, 255, 255, 230]],
};
function lut(stops) {
  const table = new Uint8Array(768);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    const n = Math.max(1, stops.findIndex((s) => s[0] >= t));
    const [a, b] = [stops[n - 1], stops[n]];
    for (let c = 0; c < 3; c++) table[i * 3 + c] = a[c + 1] + ((b[c + 1] - a[c + 1]) * (t - a[0])) / (b[0] - a[0]);
  }
  return table;
}

// The filtered image as the browser saves it again at quality 90.
async function resaved() {
  const from = views.output;
  if (!from.again) {
    const blob = await new Promise((done) => from.toBlob(done, "image/jpeg", 0.9));
    from.again = await pixels(blob, [from.width, from.height]);
  }
  return from === views.output ? from.again : null;
}

async function paintThird() {
  const kindOfView = $("third").value, isMap = kindOfView === "map", isEla = kindOfView === "ela";
  $("gain-label").hidden = $("lut").hidden = isMap;
  canvases.third.setAttribute("aria-label", isMap ? "Strength map"
    : isEla ? "Error level of the filtered image" : "Difference between original and filtered");
  if (!views.output) return;
  if (isMap) { views.third = views.map; draw(); return; }
  const other = isEla ? await resaved() : views.output;
  if (!other || $("third").value !== kindOfView) return;
  const { width, height, data: a } = isEla ? views.output : views.source, b = other.data;
  const gain = +$("gain").value, kind = $("lut").value;
  const table = kind === "signed" ? null : lut(LUTS[kind]);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const g = canvas.getContext("2d");
  const out = g.createImageData(width, height), d = out.data;
  for (let i = 0; i < d.length; i += 4) {
    let red = b[i] - a[i], green = b[i + 1] - a[i + 1], blue = b[i + 2] - a[i + 2];
    if (channel >= 0) red = green = blue = channel === 0 ? red : channel === 1 ? green : blue;
    if (table) {
      const size = Math.max(Math.abs(red), Math.abs(green), Math.abs(blue)) * gain;
      const k = (size > 255 ? 255 : size) * 3;
      d[i] = table[k]; d[i + 1] = table[k + 1]; d[i + 2] = table[k + 2];
    } else {
      d[i] = 128 + red * gain; d[i + 1] = 128 + green * gain; d[i + 2] = 128 + blue * gain;
    }
    d[i + 3] = 255;
  }
  g.putImageData(out, 0, 0);
  views.third = canvas;
  draw();
}

function histogram(data) {
  const bins = new Float64Array(256);
  let sum = 0, squares = 0;
  for (let i = 0; i < data.length; i += 4) {
    const y = channel >= 0 ? data[i + channel] : 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    bins[y | 0]++;
    sum += y;
    squares += y * y;
  }
  const n = data.length / 4, mean = sum / n;
  return { bins, mean, std: Math.sqrt(Math.max(0, squares / n - mean * mean)) };
}

function paintHistogram() {
  if (!views.output) return;
  const a = histogram(views.source.data), b = histogram(views.output.data);
  const canvas = $("hist"), dpr = devicePixelRatio;
  const w = (canvas.width = canvas.clientWidth * dpr), h = (canvas.height = canvas.clientHeight * dpr);
  const g = canvas.getContext("2d");
  // Scale to a high percentile, so one spike doesn't flatten the rest.
  const top = [...a.bins, ...b.bins].sort((x, y) => y - x)[6] || 1;
  const y = (v) => h - Math.min(1, v / top) * (h - 2);
  g.fillStyle = "#6f6885";
  a.bins.forEach((v, i) => g.fillRect((i * w) / 256, y(v), w / 256 + 0.5, h));
  g.strokeStyle = "#a78bfa";
  g.lineWidth = 1.5 * dpr;
  g.beginPath();
  b.bins.forEach((v, i) => g.lineTo(((i + 0.5) * w) / 256, y(v)));
  g.stroke();
  for (const [k, s] of [["a", a], ["b", b]]) {
    $(`mean-${k}`).textContent = s.mean.toFixed(1);
    $(`std-${k}`).textContent = s.std.toFixed(1);
  }
}

// Detail strength per size: the middle line is the original, the edges 50% off.
let profile = null;
function paintProfile() {
  const canvas = $("profile"), dpr = devicePixelRatio;
  const w = (canvas.width = canvas.clientWidth * dpr), h = (canvas.height = canvas.clientHeight * dpr);
  const known = profile?.filter((v) => v !== null && v !== undefined) || [];
  $("profile-range").textContent = known.length
    ? `${Math.round(Math.min(...known))}–${Math.round(Math.max(...known))}% of original` : "";
  if (!known.length) return;
  const g = canvas.getContext("2d");
  g.fillStyle = "#6f6885";
  g.fillRect(0, h / 2 - dpr / 2, w, dpr);
  g.strokeStyle = "#a78bfa";
  g.lineWidth = 2 * dpr;
  g.beginPath();
  profile.forEach((v, i) => {
    if (v === null || v === undefined) return;
    g.lineTo((i * w) / (profile.length - 1), h / 2 - (Math.max(-50, Math.min(50, v - 100)) / 50) * (h / 2 - 2 * dpr));
  });
  g.stroke();
}

// -------------------------------------------- linked windows: zoom and pan

let probe = null;                 // image point under the pointer
let frame = 0;
function draw() {
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => {
    for (const key in canvases) {
      const canvas = canvases[key], picture = key === "third" ? views.third : split(views[key]), dpr = devicePixelRatio;
      canvas.width = Math.round(canvas.clientWidth * dpr);
      canvas.height = Math.round(canvas.clientHeight * dpr);
      if (!picture) continue;
      const g = canvas.getContext("2d"), s = view.scale * dpr;
      const left = canvas.width / 2 - view.x * s, top = canvas.height / 2 - view.y * s;
      g.imageSmoothingEnabled = view.scale < 2;
      g.imageSmoothingQuality = "high";
      g.drawImage(picture, left, top, picture.width * s, picture.height * s);
      if (probe) {
        const px = left + (probe.x + 0.5) * s, py = top + (probe.y + 0.5) * s, arm = 7 * dpr;
        g.strokeStyle = "#d9c8ff";
        g.lineWidth = dpr;
        g.beginPath();
        g.moveTo(px - arm, py); g.lineTo(px + arm, py);
        g.moveTo(px, py - arm); g.lineTo(px, py + arm);
        g.stroke();
      }
    }
    $("zoom").value = views.source ? `${Math.round((100 * view.scale * views.source.width) / views.source.full[0])}%` : "–";
  });
}

function fit() {
  if (!views.source) return;
  const { width, height } = views.source, c = canvases.source;
  view = { scale: Math.min(c.clientWidth / width, c.clientHeight / height), x: width / 2, y: height / 2, fitted: true };
  draw();
}

function clampView() {
  view.x = Math.min(views.source.width, Math.max(0, view.x));
  view.y = Math.min(views.source.height, Math.max(0, view.y));
}

// Zoom while keeping the point at (ox, oy) from the window centre in place.
function zoomTo(scale, ox = 0, oy = 0) {
  if (!views.source) return;
  scale = Math.min(40, Math.max(0.02, scale));
  view.x += ox / view.scale - ox / scale;
  view.y += oy / view.scale - oy / scale;
  view.scale = scale;
  view.fitted = false;
  clampView();
  draw();
}
const actual = () => views.source && zoomTo(views.source.full[0] / views.source.width);

function offset(canvas, e) {
  const box = canvas.getBoundingClientRect();
  return [e.clientX - box.left - box.width / 2, e.clientY - box.top - box.height / 2];
}

function showProbe(canvas, e) {
  const [ox, oy] = offset(canvas, e), { source, output } = views;
  const x = Math.floor(view.x + ox / view.scale), y = Math.floor(view.y + oy / view.scale);
  const inside = source && output && x >= 0 && y >= 0 && x < source.width && y < source.height;
  probe = inside ? { x, y } : null;
  if (!inside) { $("probe").textContent = ""; return; }
  const i = (y * source.width + x) * 4;
  const a = [...source.data.slice(i, i + 3)], b = [...output.data.slice(i, i + 3)];
  const change = b.map((v, c) => (v - a[c] > 0 ? "+" : "") + (v - a[c]));
  const k = source.full[0] / source.width;
  $("probe").textContent = `x ${Math.floor(x * k)}  y ${Math.floor(y * k)}  RGB ${a.join(",")} → ${b.join(",")}  (${change.join(", ")})`;
}

const pointers = new Map();
for (const canvas of Object.values(canvases)) {
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    zoomTo(view.scale * Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)), ...offset(canvas, e));
  }, { passive: false });
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, [e.clientX, e.clientY]);
    canvas.classList.add("drag");
    showProbe(canvas, e);
    draw();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!views.source) return;
    const before = pointers.get(e.pointerId);
    if (before) {
      const other = [...pointers].find(([id]) => id !== e.pointerId)?.[1];
      if (other) {
        const reach = (p) => Math.hypot(p[0] - other[0], p[1] - other[1]) || 1;
        zoomTo((view.scale * reach([e.clientX, e.clientY])) / reach(before), ...offset(canvas, e));
      } else {
        view.x -= (e.clientX - before[0]) / view.scale;
        view.y -= (e.clientY - before[1]) / view.scale;
        view.fitted = false;
        clampView();
      }
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
    }
    showProbe(canvas, e);
    draw();
  });
  const release = (e) => { pointers.delete(e.pointerId); canvas.classList.remove("drag"); };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("pointerleave", () => { probe = null; $("probe").textContent = ""; draw(); });
  canvas.addEventListener("keydown", (e) => {
    const step = 40 / view.scale;
    const move = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (!views.source) return;
    if (move) { view.x += move[0]; view.y += move[1]; view.fitted = false; clampView(); draw(); }
    else if (e.key === "+" || e.key === "=") zoomTo(view.scale * 1.25);
    else if (e.key === "-") zoomTo(view.scale / 1.25);
    else if (e.key === "0") fit();
    else return;
    e.preventDefault();
  });
}
$("zoom-in").addEventListener("click", () => zoomTo(view.scale * 1.5));
$("zoom-out").addEventListener("click", () => zoomTo(view.scale / 1.5));
$("fit").addEventListener("click", fit);
$("actual").addEventListener("click", actual);
new ResizeObserver(() => { view.fitted ? fit() : draw(); paintHistogram(); paintProfile(); }).observe($("windows"));

// ------------------------------------------------------------- loading

// Pyodide's Pillow lacks some decoders (AVIF, for one). If the browser can
// read the file, hand Python a PNG of it instead.
async function retryDecoded(message) {
  const failed = image;
  if (!failed.decoded) {
    say("Decoding with the browser…", "busy");
    try {
      const png = await rasterise(new File([failed.bytes], failed.name));
      const bytes = await png.arrayBuffer();
      if (image !== failed) return;
      image = { ...failed, name: png.name, bytes, decoded: true };
      sourceBlob = png;
      run();
      return;
    } catch {
      if (image !== failed) return;
    }
  }
  say(`Couldn't process ${failed.name}: ${message}. If it's a valid image, try edge_noise.py on it.`, "bad");
}

// Draw a file with the browser and return it as a PNG.
async function rasterise(file) {
  const img = await decode(new Blob([file], /\.svg$/i.test(file.name) ? { type: "image/svg+xml" } : {}));
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth || 1024;
  canvas.height = img.naturalHeight || 1024;
  canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((done) => canvas.toBlob(done, "image/png"));
  return new File([blob], file.name.replace(/(\.[^.]*)?$/, ".png"), { type: "image/png" });
}

async function load(file) {
  if (!file) return;
  if (RAW.test(file.name)) {
    say("Camera RAW doesn't work in the browser. Use edge_noise.py for this file, or export it as TIFF.", "bad");
    return;
  }
  const id = ++loadId;
  disableSave();
  say("Reading the image…", "busy");
  let bytes;
  try {
    if (/\.svg$/i.test(file.name)) file = await rasterise(file);
    bytes = await file.arrayBuffer();
  } catch {
    say(`Couldn't read ${file.name}.`, "bad");
    return;
  }
  if (id !== loadId) return;
  const type = MIME[file.name.split(".").pop().toLowerCase()];
  image = { name: file.name, bytes, seed: Math.floor(Math.random() * 2 ** 31) };
  sourceBlob = type ? new Blob([bytes], { type }) : null;
  clearResults();
  for (const key in views) views[key] = null;
  draw();
  $("info").textContent = file.name;
  $("drop").hidden = true;
  run();
  // Show the original straight away when the browser can read it.
  if (sourceBlob) {
    const current = image;
    try {
      const picture = await pixels(sourceBlob);
      if (image === current && !views.source) { views.source = picture; fit(); }
    } catch { /* the worker reports unreadable files */ }
  }
}

// ------------------------------------------------------------ controls

$("reset").addEventListener("click", () => reset(settings));
for (const radio of document.getElementsByName("channel")) {
  radio.addEventListener("change", () => {
    channel = +radio.value;
    $("hist-channel").textContent = channel < 0 ? "" : ` – ${["red", "green", "blue"][channel]}`;
    paintThird();
    paintHistogram();
    draw();
  });
}
for (const id of ["third", "lut", "gain"]) {
  $(id).addEventListener("input", () => {
    $("gain-out").value = $("gain").value;
    paintSlider($("gain"));
    paintThird();
  });
}
labels();

$("pick").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (e) => { load(e.target.files[0]); e.target.value = ""; });
addEventListener("paste", (e) => load(e.clipboardData.files[0]));
addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("over"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("over"); });
addEventListener("drop", (e) => {
  e.preventDefault();
  document.body.classList.remove("over");
  load(e.dataTransfer.files[0]);
});
