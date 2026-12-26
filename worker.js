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

def run(name, data, count, edge, smooth, survive, resample, demosaic, ccm_strength, edge_percent, sigma, seed, want_source):
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir()
    path = WORK / name
    path.write_bytes(data.to_bytes())
    args = argparse.Namespace(count=count, edge=edge, smooth=smooth, survive=survive, resample=resample,
                              demosaic=demosaic, bayer="RGGB", ccm=None,
                              ccm_strength=ccm_strength, edge_percent=edge_percent, sigma=sigma, quality=95,
                              seed=seed, save_mask=True)
    try:
        source = preview(path) if want_source else None
        saved, stats = edge_noise.filter_file(path, args)
        mask = path.with_name(path.stem + "_MASK.png")
        return (saved.name, saved.read_bytes(), mask.read_bytes(), source,
                stats["edge_blocks"], stats["survival"])
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
`;

const ready = (async () => {
  const [runtime, script] = await Promise.all([
    loadPyodide(),
    fetch(new URL("edge_noise.py", import.meta.url)).then((r) => {
      if (!r.ok) throw new Error(`edge_noise.py: HTTP ${r.status}`);
      return r.text();
    }),
  ]);
  py = runtime;
  await py.loadPackage(["numpy", "pillow"]);
  py.FS.mkdirTree("/app");
  py.FS.writeFile("/app/edge_noise.py", script);
  py.runPython(BRIDGE);
})();

ready.then(
  () => postMessage({ type: "ready" }),
  (e) => postMessage({ type: "fatal", message: e.message }),
);

// Python's last traceback line is the useful part.
const reason = (e) => String(e.message).trim().split("\n").pop().replace(/^[\w.]+: /, "").replaceAll("/work/", "");

onmessage = async ({ data: job }) => {
  try {
    await ready;
    if (HEIF.test(job.name) && !heifReady) {
      await py.loadPackage("pillow-heif");
      py.runPython("importlib.reload(edge_noise)");
      heifReady = true;
    }
    const run = py.globals.get("run");
    const result = run(job.name, new Uint8Array(job.bytes), job.count, job.edge, job.smooth, job.survive,
      job.resample, job.demosaic, job.ccmStrength, job.edgePercent, job.sigma, job.seed, job.wantSource);
    const [name, output, mask, source, edgeBlocks, survival] =
      result.toJs({ create_pyproxies: false });
    result.destroy();
    run.destroy();
    postMessage({ type: "done", id: job.id, name, output, mask, source, edgeBlocks, survival,
      survive: job.survive });
  } catch (e) {
    postMessage({ type: "error", id: job.id, message: reason(e) });
  }
};
