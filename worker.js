// Runs edge_noise.py unchanged in the browser through Pyodide.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const HEIF = /\.(heic|heif|hif)$/i;
let py, heifReady = false;

const BRIDGE = `
import argparse, importlib, io, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
sys.path.insert(0, "/app")
import edge_noise

NATIVE = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".avif", ".ico"}
WORK = Path("/work")

def preview(path):
    """PNG bytes for formats a browser can't display, else None."""
    if path.suffix.lower() in NATIVE:
        return None
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode == "F":
            a = np.nan_to_num(np.array(img))
            img = Image.fromarray(np.uint8(np.clip(a / (np.abs(a).max() or 1), 0, 1) * 255))
        elif img.mode not in ("1", "L", "LA", "P", "RGB", "RGBA", "I;16"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()

def jpeg(pixels):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "JPEG", quality=90)
    return buf.getvalue()

cache = {}

def run(name, data, options, want_source):
    """Yields (share done, step name), then returns everything the page shows."""
    shutil.rmtree(WORK, ignore_errors=True)
    folder = WORK / str(options["seed"])    # one per image, so the cache can tell them apart
    folder.mkdir(parents=True)
    path = folder / name
    path.write_bytes(data.to_bytes())
    args = argparse.Namespace(**options, ccm=None, bayer="RGGB", save_mask=False, verbose=False)
    try:
        source = preview(path) if want_source else None
        saved, stats = yield from edge_noise.filter_steps(path, args, cache)
        return (saved.name, saved.read_bytes(), source, jpeg(stats["map"]),
                stats["survival"], stats["layers"], stats["similarity"], stats["structure"],
                stats["layer_change"], stats["ela"], stats["kurtosis"], stats["sharpness"], stats["contrast"], stats["profile"])
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
`;

const loading = (done, step) => postMessage({ type: "progress", id: 0, done, step });

const ready = (async () => {
  loading(0, "Downloading Python");
  const [runtime, script] = await Promise.all([
    loadPyodide(),
    fetch(new URL("edge_noise.py" + self.location.search, import.meta.url)).then((r) => {
      if (!r.ok) throw new Error(`edge_noise.py: HTTP ${r.status}`);
      return r.text();
    }),
  ]);
  py = runtime;
  loading(0.5, "Downloading the image libraries");
  await py.loadPackage(["numpy", "pillow"]);
  loading(0.9, "Starting up");
  py.FS.mkdirTree("/app");
  py.FS.writeFile("/app/edge_noise.py", script);
  py.runPython(BRIDGE);
})();

ready.then(
  () => postMessage({ type: "ready" }),
  (e) => postMessage({ type: "fatal", message: e.message }),
);

// Python's last traceback line is the useful part.
const reason = (e) => String(e.message).trim().split("\n").pop().replace(/^[\w.]+: /, "").replace(/\/work\/\d+\//g, "");

// Python pauses between steps. That lets progress out, and lets a newer job in,
// which makes the running one stop there.
const pause = () => new Promise((resume) => {
  const { port1, port2 } = new MessageChannel();
  port1.onmessage = () => { port1.close(); resume(); };
  port2.postMessage(0);
});

let newest = 0, queue = Promise.resolve();
onmessage = ({ data: job }) => {
  newest = job.id;
  queue = queue.then(() => handle(job));
};

async function handle(job) {
  let steps, options;
  try {
    await ready;
    if (job.id !== newest) return;
    if (HEIF.test(job.name) && !heifReady) {
      postMessage({ type: "progress", id: job.id, done: 0, step: "Downloading the HEIC reader" });
      await py.loadPackage("pillow-heif");
      py.runPython("importlib.reload(edge_noise)");
      heifReady = true;
    }
    options = py.toPy(job.options);
    const run = py.globals.get("run");
    steps = run(job.name, new Uint8Array(job.bytes), options, job.wantSource);
    run.destroy();
    let next;
    while (!(next = steps.next()).done) {
      const [done, step] = next.value.toJs();
      next.value.destroy();
      postMessage({ type: "progress", id: job.id, done, step });
      await pause();
      if (job.id !== newest) return;
    }
    const [name, output, source, map, survival, layers, similarity, structure, layerChange, ela, kurtosis, sharpness, contrast, profile] =
      next.value.toJs({ create_pyproxies: false });
    next.value.destroy();
    postMessage({ type: "done", id: job.id, name, output, source, map,
      survival, layers, similarity, structure, layerChange, ela, kurtosis, sharpness, contrast, profile, quality: job.options.test_quality });
  } catch (e) {
    postMessage({ type: "error", id: job.id, message: reason(e) });
  } finally {
    steps?.return();                         // runs Python's cleanup
    steps?.destroy();
    options?.destroy();
  }
}
