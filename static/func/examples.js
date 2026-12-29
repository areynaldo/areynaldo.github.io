// The examples of the demo, written in the Odin view (the page converts them to whichever view is selected).
globalThis.FuncExamples = [
	{
		name: "Fibonacci",
		source: `package main
import "core:fmt"

fib :: proc(n: int) -> int {
    if n < 2 {
        return n
    }
    return fib(n - 1) + fib(n - 2)
}

main :: proc() {
    fmt.println("fib(20) =", fib(20))
}`,
	},
	{
		name: "Comments are part of the program",
		source: `package main
import "core:fmt"

// ---- shapes ----

// Point is a place on the screen.
// Doc comments sit right above what they describe.
Point :: struct {
    // the column
    x: int, // from the left
    y: int,
}

Color :: enum {Red, Green = 5, Blue}

// norm1 is the distance from the origin, walking along the axes.
norm1 :: proc(p: Point) -> int {
    // a note: any other comment
    return p.x + p.y // trailing
}

main :: proc() {
    p := Point{3, 4}
    fmt.println(norm1(p))
}`,
	},
	{
		name: "Typed and inferred variables",
		source: `package main
import "core:fmt"

main :: proc() {
    // the type is stated
    count: int = 3
    ratio: f32 = 0.5
    ready: bool
    // the type is worked out from the value
    total := count * 2
    half := ratio / 2.0
    fmt.println(count, ratio, ready, total, half)
}`,
	},
	{
		name: "Hygienic macros",
		source: `package main
import "core:fmt"

limit :: 10

// A macro sees the scope it is written in (limit, fmt) and what it declares
// can't clash with the caller's. A backtick reaches the caller: \`counter.
#macro bump_by :: proc(amount: expr) {
    \`counter = \`counter + amount
}

#macro swap :: proc(a: expr, b: expr) {
    t := a
    a = b
    b = t
}

#macro over_limit :: proc(x: expr) -> expr {
    return x > limit
}

main :: proc() {
    counter := 1
    t := 7
    bump_by(5)
    swap(counter, t)
    fmt.println(counter, t, over_limit(counter))
}`,
	},
	{
		name: "Loops and switch",
		source: `package main
import "core:fmt"

describe :: proc(n: int) -> int {
    switch n {
    case 0:
        return 100
    case 1, 2:
        return 200
    case:
        return 300
    }
    return 0
}

main :: proc() {
    sum := 0
    for i in 0..<5 {
        sum += describe(i)
    }
    fmt.println(sum)
}`,
	},
	{
		name: "A mistake",
		source: `package main
import "core:fmt"

main :: proc() {
    x: int = "text"
    fmt.println(y)
}`,
	},
	{
		name: "Pipes and methods are just views",
		source: `package main
import "core:fmt"

twice :: proc(x: int) -> int {
    return x * 2
}

add :: proc(a: int, b: int) -> int {
    return a + b
}

main :: proc() {
    a := add(twice(add(1, 2)), 3)
    fmt.println(twice(a), a + twice(1))
}`,
	},
	{
		name: "A table, from metadata",
		source: `package main
import "core:fmt"

Point :: struct {
    x: int,
    y: int,
}

main :: proc() {
    // #view is metadata: an editor shows what follows as a table (see the Outline). The program is the same without it.
    #view("table", "Waypoints") waypoints := []Point{Point{x = 1, y = 2}, Point{x = 4, y = 6}, Point{x = 9, y = 1}}
    total := 0
    for p in waypoints {
        total += p.x + p.y
    }
    for i in 0 ..< 3 {
        fmt.println(i * total)
    }
}`,
	},
];
