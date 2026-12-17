---
title: "Video Editor"
description: "A small music-video editor that cuts clips to the beat of a song. Odin, Dear ImGui, ffmpeg."
date: 2026-12-17
---

[GitHub Repository](https://github.com/areynaldo/video_editor)

# Video Editor

A small video editor for music videos. It cuts clips to the beat of a song. It is written in Odin with Dear ImGui, and uses ffmpeg to decode and export.

![Video Editor](https://raw.githubusercontent.com/areynaldo/video_editor/main/docs/screenshot.png)

## What it does

- **Beat grid.** It detects the bpm (or you tap it), and cuts and clips snap to the grid.
- **Patterns and parts.** A pattern is a loop of hits like a drum machine, and each hit makes a cut. You paint patterns over time ranges called parts.
- **Randomize.** It fills each slice of the rhythm with your footage on a new layer, never the same source twice in a row. Lock the slices you like and randomize again, and only the others change.
- **Lyrics in layers.** One layer per language, aligned from the song with whisper or a CTC voice model, burned into the export. It reads and writes SRT, LRC, ASS and TXT.
- **Slow motion and enhance.** Smooth slow motion with RIFE and upscaling with Real-ESRGAN, both optional.
- **Export.** mp4, mkv, webm or mov at three quality levels, with an optional mask area (for example 9:16 inside a 16:9 project) as a second video. NVENC encoding is available for GPU export.
- **Background jobs, undo and redo**, and an `F1` search over every command.

## Build

You need Windows, the [Odin compiler](https://odin-lang.org), and `ffmpeg` and `ffprobe` in your `PATH`.

```
git clone --recurse-submodules https://github.com/areynaldo/video_editor.git
cd video_editor
.\setup.ps1
odin build . -out:editor.exe
editor.exe
```
