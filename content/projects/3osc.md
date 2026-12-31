---
title: "3osc guesser"
description: "A tiny synth, and a small neural net that listens to it and guesses the knobs."
date: 2026-12-31
---

[Try it in your browser](/3osc/) · {{< source "https://github.com/areynaldo/3osc_predictor" >}}

I wrote a small synth with 3 oscillators, a resonant filter and two envelopes. Then I trained a model to do the reverse: hear one note and say which settings made it.

## How it works

- **Data is free.** The synth is the teacher: pick random settings, render the sound, and the settings are the answer. New examples are made while training.
- **Input** is a spectrogram, a picture of which frequencies sound over time.
- **Model:** a small CNN finds shapes like harmonics and onsets, then a few attention layers compare moments in time, which is how you hear attack and release. About 2.6M parameters.
- **Order doesn't matter.** The 3 oscillators are interchangeable, so the model is scored on its best matching.

## How good is it

On 1024 sounds it never heard:

| | |
|---|---|
| Waveform correct | 89% |
| Octave correct | 99% |
| Cutoff error | 3% of its range |

Things I learned:

- **More data beat more training.** With 65k fixed sounds the model memorized them. With fresh ones it didn't.
- **Attention needed help.** A transformer on raw spectrogram frames was the weakest. With a CNN in front it was the best.
- **A rounding step matters.** Training audio and test audio were rounded differently, and the quiet noise floor was enough to spoil the results.

## Limits

It only knows this synth, a note held 1.5 seconds, and you tell it which note. Background noise or a late start confuses it badly. Small detune is still mostly a guess.

The goal is a VST plugin that does this for any sound.
