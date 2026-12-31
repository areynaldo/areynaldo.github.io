// Parameter space and model decoding. Mirrors data.py and model.py.
export const SR = 22050, N = 2 * SR, FRAMES = 1 + Math.floor(N / 256), MELS = 128;
export const WAVES = ["saw", "square", "tri", "sine"];

const lin = (lo, hi) => u => lo + u * (hi - lo);
const log = (lo, hi) => u => lo * (hi / lo) ** u;
const OSC = [["level", lin(0.1, 1)], ["pw", lin(0.1, 0.5)], ["cents", lin(-20, 20)]];
const env = e => [[`${e}_a`, log(0.002, 0.8)], [`${e}_d`, log(0.02, 1.5)],
                  [`${e}_s`, lin(0, 1)], [`${e}_r`, log(0.02, 0.5)]];
export const GLOBAL = [["cutoff", log(80, 8000)], ["res", lin(0, 0.9)], ["env_amt", lin(0, 4)],
                       ...env("amp"), ...env("filt")];

const pick = n => Math.floor(Math.random() * n);

// A patch holds every knob in 0..1, plus wave and octave classes.
export function randomPatch() {
  const oscs = [0, 1, 2].map(() => ({ wave: pick(4), octave: pick(3),
    level: Math.random(), pw: Math.random(), cents: Math.random() }));
  const top = Math.max(...oscs.map(o => 0.1 + 0.9 * o.level));
  for (const o of oscs) o.level = (Math.max((0.1 + 0.9 * o.level) / top, 0.1) - 0.1) / 0.9;
  return { oscs, glob: GLOBAL.map(() => Math.random()), note: 36 + pick(37) };
}

export function decode(out, note) {
  const sig = x => 1 / (1 + Math.exp(-x));
  const argmax = a => a.indexOf(Math.max(...a));
  const oscs = [0, 1, 2].map(j => {
    const s = Array.from(out.slice(j * 10, j * 10 + 10));
    return { wave: argmax(s.slice(0, 4)), octave: argmax(s.slice(4, 7)),
             level: sig(s[7]), pw: sig(s[8]), cents: sig(s[9]) };
  });
  return { oscs, glob: GLOBAL.map((_, i) => sig(out[30 + i])), note };
}

// The 27 numbers render.c reads.
export function pack(p, phases) {
  const g = Object.fromEntries(GLOBAL.map(([name, f], i) => [name, f(p.glob[i])]));
  const rows = p.oscs.flatMap((o, j) => {
    const [level, pw, cents] = OSC.map(([name, f]) => f(o[name]));
    const semis = p.note + 12 * (o.octave - 1) + cents / 100;
    return [440 * 2 ** ((semis - 69) / 12) / SR, o.wave, level, pw, phases[j]];
  });
  return [...rows, g.cutoff, g.res, g.env_amt, 0.3 * (p.note - 60) / 12,
    ...["amp", "filt"].flatMap(e => [..."adsr"].map(k => g[`${e}_${k}`]))];
}

export function makeDsp(wasm) {
  const params = wasm._malloc(27 * 8), audio = wasm._malloc(N * 4),
        mel = wasm._malloc(MELS * FRAMES * 4);
  return {
    render(patch, phases = [Math.random(), Math.random(), Math.random()]) {
      wasm.HEAPF64.set(pack(patch, phases), params / 8);
      wasm._render_one(params, audio);
      return wasm.HEAPF32.slice(audio / 4, audio / 4 + N);
    },
    logmel(samples) {
      wasm.HEAPF32.set(samples, audio / 4);
      wasm._logmel(audio, N, mel);
      return wasm.HEAPF32.slice(mel / 4, mel / 4 + MELS * FRAMES);
    },
  };
}

export async function guess(ort, session, dsp, samples, note) {
  const out = await session.run({
    mel: new ort.Tensor("float32", dsp.logmel(samples), [1, MELS, FRAMES]),
    note: new ort.Tensor("int64", BigInt64Array.from([BigInt(note)]), [1]),
  });
  return decode(out.params.data, note);
}
