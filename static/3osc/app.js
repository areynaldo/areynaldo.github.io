import createDsp from "./dsp.js";  // built by web/build.sh
import { SR, FRAMES, MELS, WAVES, GLOBAL, randomPatch, makeDsp, guess } from "./synth.js";

const $ = id => document.getElementById(id);
let dsp, session, ctx, playing;
const sounds = {};

// ink on paper: louder is darker
function draw(canvas, mel) {
  canvas.width = FRAMES; canvas.height = MELS;
  const g = canvas.getContext("2d"), img = g.createImageData(FRAMES, MELS);
  const paper = [240, 235, 221], ink = [27, 26, 23];
  for (let m = 0; m < MELS; m++)
    for (let t = 0; t < FRAMES; t++) {
      const v = ((mel[m * FRAMES + t] + 1) / 2) ** 3, i = 4 * ((MELS - 1 - m) * FRAMES + t);
      img.data.set([...paper.map((c, k) => c + v * (ink[k] - c)), 255], i);
    }
  g.putImageData(img, 0, 0);
}

function play(samples) {
  ctx ??= new AudioContext();
  ctx.resume();
  playing?.stop();
  const buf = ctx.createBuffer(1, samples.length, SR);
  buf.copyToChannel(samples.map(v => v * 0.5), 0);
  playing = ctx.createBufferSource();
  playing.buffer = buf;
  playing.connect(ctx.destination);
  playing.start();
}

function table(truth, pred) {
  const row = (name, a, b, bad) => `<tr${bad ? ' class="bad"' : ""}><td>${name}</td><td>${a}</td><td>${b}</td></tr>`;
  // the three oscillators have no order: show the best matching assignment
  const perms = [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
  const cost = order => order.reduce((s, j, i) => {
    const a = truth.oscs[i], b = pred.oscs[j];
    return s + (a.wave !== b.wave) + (a.octave !== b.octave) + 2 * Math.abs(a.level - b.level);
  }, 0);
  const best = perms.reduce((x, y) => cost(y) < cost(x) ? y : x);
  const osc = o => `${WAVES[o.wave]}, oct ${o.octave - 1}, level ${(0.1 + 0.9 * o.level).toFixed(2)}`;
  let html = "<tr><th>knob</th><th>true</th><th>guess</th></tr>";
  best.forEach((j, i) => {
    const a = truth.oscs[i], b = pred.oscs[j];
    html += row(`osc ${i + 1}`, osc(a), osc(b), a.wave !== b.wave || a.octave !== b.octave);
  });
  GLOBAL.forEach(([name, f], i) => {
    const fmt = u => +f(u).toPrecision(2);
    html += row(name, fmt(truth.glob[i]), fmt(pred.glob[i]), Math.abs(truth.glob[i] - pred.glob[i]) > 0.15);
  });
  $("knobs").innerHTML = html;
}

async function next() {
  $("new").disabled = true;
  const truth = randomPatch();
  sounds.T = dsp.render(truth);
  draw($("specT"), dsp.logmel(sounds.T));
  const t0 = performance.now();
  const pred = await guess(ort, session, dsp, sounds.T, truth.note);
  const ms = Math.round(performance.now() - t0);
  sounds.G = dsp.render(pred);
  draw($("specG"), dsp.logmel(sounds.G));
  table(truth, pred);
  $("status").textContent = `MIDI note ${truth.note}, guessed in ${ms} ms. Red = off.`;
  for (const id of ["new", "playT", "playG"]) $(id).disabled = false;
}

try {
  ort.env.wasm.numThreads = 1;
  [dsp, session] = await Promise.all([
    createDsp().then(makeDsp),
    ort.InferenceSession.create(new URL("model.onnx", import.meta.url).href),
  ]);
  $("new").onclick = next;
  $("playT").onclick = () => play(sounds.T);
  $("playG").onclick = () => play(sounds.G);
  await next();
} catch (e) {
  $("status").textContent = `could not run: ${e.message ?? e}`;
}
