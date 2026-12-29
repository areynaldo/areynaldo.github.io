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

- **Eleven views of one tree.** Odin, Rust, Go, Python, GDScript, Lua, C, Haskell, Lisp, pipes, methods and the canonical tree form. A view is a short `.syntax` file.
- **Pipes and method calls are only views.** `add(1, 2) |> twice() |> add(3)` and `add(1, 2).twice().add(3)` are the same call as `add(twice(add(1, 2)), 3)`. One line in a syntax file spells it, and nothing in the language knows about either. The tree remembers how you wrote it.
- **Comments cross views.** Doc comments, notes and trailing comments are part of the tree, so converting to another syntax keeps them.
- **Hygienic macros.** A `#macro` is a normal procedure that sees the scope it is written in. What it declares can't clash with the caller's, and a backtick (`` `counter ``) reaches the caller's variable on purpose.
- **Compiles to C89.** The output builds with `-std=c89 -pedantic -Wall -Wextra -Werror`.
- **Fuzzed.** Damaged programs and damaged syntax files go through the parser, the checker and the C backend, and every program that checks must come out as C a compiler accepts. It has found four compiler bugs so far.

## Credits

Few of the ideas are mine.

- [Odin](https://odin-lang.org), Ginger Bill: the shape of the language, and its checker (generic structs, the implicit context and import aliases were studied from its source).
- [Dion Systems](https://dion.systems), Ryan Fleury and Allen Webster: a program is a structure, not text.
- [Hazel](https://hazel.org), Cyrus Omar and group: typed holes, and editing the structure directly.
- Jai (Jonathan Blow), Zig (Andrew Kelley), Nim (Andreas Rumpf): macros written in the same language.
- rxi, Casey Muratori, Mike Acton and Richard Fabian: how the compiler is written.
- Vim, Bram Moolenaar: the editor keys.

## Run it yourself

```
funC print examples/flappy/flappy.func python    # the same game, in another syntax
funC run examples/flappy/flappy.func             # build and run it (raylib)
```
