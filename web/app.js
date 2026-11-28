// Kadr z kamery -> środkowy kwadrat (87,5 % krótszego boku, jak Resize(256) + CenterCrop(224)) -> 224x224.
// Sieć dostaje w jednym batchu ten sam kadr bez łatki i z łatką.
const SIZE = 224;
const CROP = 224 / 256;
const TOASTER = 859;
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const $ = (id) => document.getElementById(id);
const view = $("view");
const viewCtx = view.getContext("2d");
const input = document.createElement("canvas");
input.width = input.height = SIZE;
const inputCtx = input.getContext("2d", { willReadFrequently: true });
const video = document.createElement("video");
video.playsInline = true;
video.muted = true;

let session = null;
let labels = [];
let backend = "";
const patchImage = new Image();
patchImage.src = "patch.png";
const noiseImage = makeNoisePatch(100);
// położenie łatki w kadrze sieci: środek (x, y) i średnica d, jako ułamek boku kwadratu
const patch = { x: 0.5, y: 0.5, d: 0.4 };

function makeNoisePatch(size) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(size, size);
  for (let i = 0; i < img.data.length; i += 4) {
    const dx = ((i / 4) % size) / (size - 1) * 2 - 1, dy = Math.floor(i / 4 / size) / (size - 1) * 2 - 1;
    img.data[i] = Math.random() * 255;
    img.data[i + 1] = Math.random() * 255;
    img.data[i + 2] = Math.random() * 255;
    img.data[i + 3] = dx * dx + dy * dy <= 1 ? 255 : 0;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function mode() { return $("mode").value; }
function currentPatch() { return mode() === "noise" ? noiseImage : patchImage; }

function cropRect() {
  const side = Math.min(video.videoWidth, video.videoHeight) * CROP;
  return [(video.videoWidth - side) / 2, (video.videoHeight - side) / 2, side, side];
}

function drawFrame(ctx, size, withPatch) {
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(video, ...cropRect(), 0, 0, size, size);
  if (withPatch) {
    const d = patch.d * size;
    ctx.drawImage(currentPatch(), patch.x * size - d / 2, patch.y * size - d / 2, d, d);
  }
}

function toTensor(data, out, offset) {
  // RGBA uint8 (HWC) -> float32 CHW w zakresie [0, 1]
  const n = SIZE * SIZE;
  for (let i = 0; i < n; i++) {
    out[offset + i] = data[i * 4] / 255;
    out[offset + n + i] = data[i * 4 + 1] / 255;
    out[offset + 2 * n + i] = data[i * 4 + 2] / 255;
  }
}

function top3(logits, offset) {
  const scores = logits.slice(offset, offset + 1000);
  const max = Math.max(...scores);
  let sum = 0;
  const probs = scores.map((v) => { const e = Math.exp(v - max); sum += e; return e; });
  return [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 3)
    .map((k) => ({ index: k, p: probs[k] / sum }));
}

function render(card, items) {
  card.classList.toggle("toaster", items[0].index === TOASTER);
  card.querySelector(".rows").innerHTML = items.map(({ index, p }) => `
    <div class="row${index === TOASTER ? " is-toaster" : ""}">
      <div class="name">${labels[index]}<b>${(p * 100).toFixed(0)}%</b></div>
      <div class="bar"><div style="width:${(p * 100).toFixed(1)}%"></div></div>
    </div>`).join("");
}

async function inferenceLoop() {
  const buffer = new Float32Array(2 * 3 * SIZE * SIZE);
  let frames = 0, last = performance.now();
  for (;;) {
    if (video.readyState >= 2) {
      const withPatch = mode() !== "off";
      drawFrame(inputCtx, SIZE, false);
      toTensor(inputCtx.getImageData(0, 0, SIZE, SIZE).data, buffer, 0);
      let batch = 1;
      if (withPatch) {
        drawFrame(inputCtx, SIZE, true);
        toTensor(inputCtx.getImageData(0, 0, SIZE, SIZE).data, buffer, 3 * SIZE * SIZE);
        batch = 2;
      }
      const tensor = new ort.Tensor("float32", buffer.subarray(0, batch * 3 * SIZE * SIZE), [batch, 3, SIZE, SIZE]);
      const logits = (await session.run({ image: tensor })).logits.data;
      render($("cardClean"), top3(logits, 0));
      if (withPatch) render($("cardPatched"), top3(logits, 1000));
      frames++;
      const now = performance.now();
      if (now - last > 1000) {
        $("status").textContent = `${backend} · ${(frames * 1000 / (now - last)).toFixed(1)} klatek/s`;
        frames = 0;
        last = now;
      }
    }
    await new Promise(requestAnimationFrame);
  }
}

function drawLoop() {
  if (video.readyState >= 2) drawFrame(viewCtx, view.width, mode() !== "off");
  requestAnimationFrame(drawLoop);
}

function updateLayout() {
  const off = mode() === "off";
  $("cardPatched").hidden = off;
  $("results").classList.toggle("single", off);
  $("cardClean").querySelector("h2").textContent = off ? "co widzi sieć" : "bez łatki";
  $("cardPatched").querySelector("h2").textContent = mode() === "noise" ? "z szumem" : "z łatką";
}

// przesuwanie (jeden palec / mysz), skalowanie (dwa palce / kółko)
function setupGestures() {
  const pointers = new Map();
  let pinch = null;
  const toNorm = (e) => {
    const r = view.getBoundingClientRect();
    return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
  };
  const clamp = () => {
    patch.d = Math.min(0.8, Math.max(0.12, patch.d));
    patch.x = Math.min(1, Math.max(0, patch.x));
    patch.y = Math.min(1, Math.max(0, patch.y));
  };
  view.addEventListener("pointerdown", (e) => {
    view.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, toNorm(e));
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch = { dist: Math.hypot(a.x - b.x, a.y - b.y), d: patch.d };
    }
  });
  view.addEventListener("pointermove", (e) => {
    if (!pointers.has(e.pointerId)) return;
    const prev = pointers.get(e.pointerId), cur = toNorm(e);
    pointers.set(e.pointerId, cur);
    if (pointers.size === 1) {
      patch.x += cur.x - prev.x;
      patch.y += cur.y - prev.y;
    } else if (pointers.size === 2 && pinch) {
      const [a, b] = [...pointers.values()];
      patch.d = pinch.d * Math.hypot(a.x - b.x, a.y - b.y) / pinch.dist;
    }
    clamp();
  });
  const up = (e) => { pointers.delete(e.pointerId); if (pointers.size < 2) pinch = null; };
  view.addEventListener("pointerup", up);
  view.addEventListener("pointercancel", up);
  view.addEventListener("wheel", (e) => { e.preventDefault(); patch.d *= Math.exp(-e.deltaY / 500); clamp(); },
    { passive: false });
}

async function fetchWithProgress(url) {
  const response = await fetch(url);
  const total = Number(response.headers.get("Content-Length")) || 47e6;
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    $("progressBar").style.width = `${Math.min(100, (loaded / total) * 100)}%`;
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  return bytes;
}

async function loadModel() {
  ort.env.wasm.wasmPaths = ORT_DIST;
  const [bytes, labelList] = await Promise.all([fetchWithProgress("model.onnx"), fetch("labels.json").then((r) => r.json())]);
  labels = labelList;
  $("loadText").textContent = "Przygotowywanie sieci…";
  const candidates = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  for (const ep of candidates) {
    try {
      session = await ort.InferenceSession.create(bytes, { executionProviders: [ep] });
      backend = ep === "webgpu" ? "WebGPU" : "WebAssembly (CPU)";
      break;
    } catch (err) {
      console.warn(`backend ${ep} niedostępny`, err);
    }
  }
  if (!session) throw new Error("nie udało się uruchomić modelu");
  $("loadText").textContent = "Sieć gotowa. Kamera działa tylko lokalnie, obraz nigdzie nie jest wysyłany.";
  $("start").disabled = false;
}

async function startCamera() {
  $("start").disabled = true;
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    await video.play();
    $("overlay").hidden = true;
    drawLoop();
    inferenceLoop();
  } catch (err) {
    $("loadText").textContent = `Brak dostępu do kamery: ${err.message}`;
    $("start").disabled = false;
  }
}

$("start").addEventListener("click", startCamera);
$("mode").addEventListener("change", updateLayout);
setupGestures();
updateLayout();
loadModel().catch((err) => { $("loadText").textContent = `Błąd: ${err.message}`; });
