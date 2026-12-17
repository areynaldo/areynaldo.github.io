---
title: "funC"
description: "A language that stores programs as trees, so you can read and write them in any syntax."
date: 2026-12-17
---

[Playground](/func/) · [Source](https://github.com/areynaldo/funC)

# funC

funC stores a program as a tree, not as text. You read and write it in the syntax you like, someone else uses a different one, and the program stays the same.

[Try it in your browser](/func/): type in one syntax on the left, see the same program in another syntax (or the C89 it compiles to) on the right. The whole compiler runs in WebAssembly, nothing is sent anywhere.

## What the playground shows

- **Ten views of one tree.** Odin, Rust, Go, Python, GDScript, Lua, C, Haskell, Lisp and the canonical tree form. A view is a short `.syntax` file.
- **Comments cross views.** Doc comments, notes and trailing comments are part of the tree, so converting to another syntax keeps them.
- **Hygienic macros.** A `#macro` is a normal procedure that sees the scope it is written in. What it declares can't clash with the caller's, and a backtick (`` `counter ``) reaches the caller's variable on purpose.
- **Compiles to C89.** The output builds with `-std=c89 -pedantic -Werror`.

## Run it yourself

```
funC print examples/flappy/flappy.func python    # the same game, in another syntax
funC run examples/flappy/flappy.func             # build and run it (raylib)
```
