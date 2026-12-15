<p align="center"><img src="assets/logo.svg" width="160" alt="Vroom logo"></p>

# Vroom

**Your Luau, on the graphics card.** Put `--@gpu` above a loop, and Vroom runs every step of that
loop at the same time on your NVIDIA GPU instead of one after another on the CPU. Image filters,
noise, light baking and other number crunching get 10 to 50 times faster. The same file still runs
unchanged in Roblox Studio and in [Lune](https://github.com/lune-org/lune): there `--@gpu` is just a
comment.

Faster versions of tools Roblox developers already use (Studio screenshots, StyLua, luau-lsp,
Rojo) live in their own repositories: see [What's in the box](#whats-in-the-box).

## Why

Luau runs one thing at a time. A 2048 by 2048 image is four million pixels, so a filter that does a
little maths per pixel still takes seconds, and every tweak means waiting again. A graphics card
has thousands of small cores made for exactly this: the same maths on many pixels at once.

Using one has meant learning CUDA or shader languages, C++ build tools and a second copy of your
code. Vroom skips all that. You keep writing plain Luau; it translates the marked loop for the GPU
when the script runs, checks the answers are the same as Luau's, and quietly falls back to Luau when
a loop can't go to the GPU.

## Quick start

You need Windows and an NVIDIA graphics card. You do not need Rust, CUDA or a C++ compiler to use it.

1. Get `vroom.exe`: from [Releases](https://github.com/kiceba/vroom/releases), or with
   [Rokit](https://github.com/rojo-rbx/rokit): `rokit add kiceba/vroom`. Then run `vroom setup` once:
   it downloads NVIDIA's runtime compiler and headers from NVIDIA (about 150 MB, to
   `%LOCALAPPDATA%\vroom`), checks that your GPU works, and sets up type definitions for your editor
   in the current folder, `gpu` included (`--gpu-only` skips that).
2. Write a script, `blur.luau`:

```luau
local width, height = 2048, 2048
local pixels = buffer.create(width * height * 4)
local out = buffer.create(width * height * 4)

--@gpu 2
for y = 0, height - 1 do
	for x = 0, width - 1 do
		-- Average of the pixel and its left and right neighbours, red channel only.
		local left = buffer.readu8(pixels, (y * width + math.max(x - 1, 0)) * 4)
		local middle = buffer.readu8(pixels, (y * width + x) * 4)
		local right = buffer.readu8(pixels, (y * width + math.min(x + 1, width - 1)) * 4)
		buffer.writeu8(out, (y * width + x) * 4, (left + middle + right) // 3)
	end
end
```

3. Run it: `vroom run blur.luau`. Everything Lune can do (`@lune/fs`, `@lune/roblox`, ...) works
   as usual.

The rules, in short:

- Each step of the loop must stand on its own: step 5 must not need what step 4 wrote. Not sure?
  Run with `VROOM=check` and Vroom tells you exactly which two lines clash.
- Inside the loop, stick to numbers, `math`, `bit32`, buffers and your own functions. No strings,
  no creating tables. A loop that breaks the rules still works: it just runs as normal Luau, and
  Vroom prints why.

## How fast

Open samples in [tests/images](tests/images), RTX 3060 Ti against the same Luau with native code
generation on an i5-12400F, data transfers included. The results are byte for byte the same.

| 2048 x 2048 | Luau | Vroom | Faster |
| --- | --- | --- | --- |
| Perlin noise, 6 octaves | 2007 ms | 44 ms | 46x |
| Gaussian blur, radius 10 | 1823 ms | 60 ms | 30x |
| Bloom | 1254 ms | 60 ms | 21x |
| Normal map from height | 143 ms | 11 ms | 13x |

Run them yourself: `vroom run tests/images/bench.luau`, then again with `VROOM=off`.

## What's in the box

| | What it does |
| --- | --- |
| `--@gpu` loops | Runs marked loops on the GPU (above) |
| `gpu` ray tracing | Casts millions of rays per second against your own triangles ([Ray tracing](#ray-tracing)) |
| [Light baking](#baking-a-saved-place) | Bakes sun, sky and lamp light for a `.rbxl` place in seconds, without Studio |
| [Place pictures](#pictures-of-a-saved-place) | Renders a `.rbxl` or `.rbxm` file to a PNG, without Studio |
| [vroom-studio](https://github.com/kiceba/vroom-studio) | Studio for AI agents: screenshots several at once and 3x quicker, survives Studio restarts and playtests, no repeated logs |
| [Rojo, steady](https://github.com/kiceba/rojo-steady) | Rojo 7.7.1 that keeps serving when an agent deletes files (stock Rojo exits) |
| [StyLua, faster](https://github.com/kiceba/stylua-fast) | StyLua 2.6.0, same output, about 2x faster on deeply nested UI code |
| [luau-lsp, warm](https://github.com/kiceba/luau-lsp-warm) | `luau-lsp analyze` that stays loaded: type checks in 0.5 s instead of 4 s |

## Coming next

- [ ] **AMD and Intel graphics cards**: `--@gpu` loops through Vulkan, `fast` (f32) first, then exact
  (f64) on cards that have it. Elsewhere loops keep running as Luau, as now.
- [ ] **Ray tracing on any card**: `gpu.trace` through Vulkan ray queries, and Intel's Open Image
  Denoise for `gpu.denoise`.
- [ ] **Linux**
- [ ] **The GPU from Studio plugins**: a plugin sends work to Vroom running on the same machine.
- [ ] **Place report**: what is in a `.rbxl`, and what makes it heavy, without opening Studio.
- [ ] **Mesh checker**: finds meshes that are too detailed or broken, and simplifies them.

Ideas and bug reports are welcome in the issues.

## The `--@gpu` mark

The rest of this page is the full reference.

- `--@gpu` above a numeric `for` runs its iterations at once, in no set order. They must not depend
  on each other: the runtime does not check that, unless run with `VROOM=check` (below).
- `--@gpu 2` takes two loops nested directly inside each other.
- `--@gpu fast` uses 32-bit floats and fused multiply-add. Many times faster kernels, not bit-equal
  to Luau. Without it numbers are doubles, as in Luau.
- `--@gpu async` does not wait for the loop. Reading what it wrote waits; `gpu.wait()` waits for all.
  Its errors come up at the next loop or `gpu.wait()`.
- The loop may call other Luau functions, in the same file or through `require`.
- A loop that cannot run on the GPU stays Luau, and says why on stderr. So does one the GPU would
  not speed up.

## What a loop may use

Numbers, booleans, vectors, buffers and arrays of numbers (read only) from outside, also as fields
(`settings.inner.weights[i]`) and as values of the modules its functions come from; its own locals;
`math`, `bit32`, `buffer` reads and writes; `if`, `while`, `for`, `break`, `continue`; functions with
several results. Not a table as a value, strings, CFrames, or `return` out of the loop.

Vectors work as in Roblox and Luau, with the same 32-bit results: `Vector3.new`, `Vector2.new`,
`Vector3.zero` and the other constants, `+ - * / //` and unary `-`, `==`, `.X .Y .Z .Magnitude .Unit`,
`:Dot :Cross :Lerp :Min :Max :Abs :Floor :Ceil :Sign :Angle :FuzzyEq`, and Luau's `vector` library
(`create`, `magnitude`, `normalize`, `dot`, `cross`, `floor`, `ceil`, `abs`, `sign`, `min`, `max`,
`clamp`, `lerp`). A vector can be a local, a function's argument or its result, but not written to a
buffer whole: write `v.X`, `v.Y` and `v.Z`. A field of a function's result needs a local first.

Outside variables can be assigned in these ways, and not be read otherwise: `x += e`, `x -= e`,
`x = math.min(x, e)`, `x = math.max(x, e)`, and `if e < x then x, at = e, i end` (any of `<`, `<=`,
`>`, `>=`, with `c and` in front). The result is the one Luau gets, rounding and ties included. A sum
in an inner loop needs `fast`, which may round otherwise. Sums of fractions are put together on the
CPU in their order, so a loop that does little else is not faster on the GPU.

`math.sin`, `exp`, `pow` and the like may differ from Luau in the last bit. Whole-number maths has
no negative zero.

## Buffers

Buffers of 64 KB and more stay on the GPU between loops. They come back when Luau touches them, so
a chain of loops moves its data once. This works by page protection (`src/memory.rs`).

## Finding races

`VROOM=check` runs every loop it can on the GPU and records who wrote and read each byte. Two
iterations that touch the same byte, one of them writing, raise an error with both lines:

```
--@gpu race: i = 5 (line 39) writes byte 20 of `out`, which i = 15520 (line 41) reads
```

## Ray tracing

The global `gpu` traces rays on the RT cores (OptiX). It is missing from other runtimes, so check
for it. Its types are in [types/gpu.d.luau](types/gpu.d.luau); `vroom setup` adds them to
luau-lsp in VS Code (`.vscode/settings.json`), elsewhere pass `--definitions`.

- `gpu.ready()`: whether it works on this machine.
- `gpu.scene(vertices, indices?)`: f32 x, y, z per vertex, u32 indices; every three a triangle.
- `gpu.trace(scene, rays, hits, any?)`: a ray is 32 bytes (f32 origin, tmin, direction, tmax), a hit
  16 bytes (f32 t, -1 for a miss; u32 triangle; f32 u, v). `any` stops at the first hit found.
- `gpu.free(scene)`.
- `gpu.denoise(picture, out, width, height, albedo?, normals?)`: the denoiser of the NVIDIA driver. All
  are f32 r, g, b (x, y, z) per pixel.

It needs the headers of [optix-dev](https://github.com/NVIDIA/optix-dev): in `references/optix-dev`
(or `VROOM_OPTIX`) at build time, without them the build leaves it out, and when a script uses it
(`vroom setup` downloads them). They are NVIDIA's, under their own licence: do not add them to this
repository.

`tools/lightbake/Lightbake.luau` bakes sky, bounce, sun and point lights with it.

## Baking a saved place

`vroom run tools/bake/bake.luau PLACE.rbxl OUT_FOLDER` bakes light onto the anchored blocks, wedges,
cylinders and balls of a place file, without Studio. It writes `page1.png`... and `faces.json` (part,
face, page, rectangle). Options are at the top of the file. A place of 4,100 parts (1.2 million
triangles, 3.3 million texels at 80 rays and 79 lights) takes 2 seconds.

MeshParts and unions cast shadows with the collision shape kept in the file, the shape
`Workspace:Raycast` hits, but get no light themselves. Terrain is left out. Checked in Studio against
the same light traced with `Raycast`: 585 of 587 exposed points equal, the others within 0.1.

## Pictures of a saved place

`vroom run tools/render/render.luau FILE OUT.png` draws a place or model file, without Studio: from
`--at X,Y,Z --look X,Y,Z`, from the camera saved in it, or (`--all`, `--root ServerStorage.Cars`) of
all there is. `--list FILE` also writes which parts are in the picture and where. The other options
are at the top of the file. 1280x720 of the place above (1.6 million
triangles, 79 lights) takes 1.2 seconds, opening included: 8 samples per pixel and the denoiser,
2 of 255 (RMS) from 256 samples without it.

It shows colours, light, shadows and transparency, with the light model of the bake; no textures,
decals, particles or terrain. A MeshPart has its collision shape, and is a box where the file holds
none.

## Settings

| Variable | Effect |
| --- | --- |
| `VROOM=off` | Everything runs as Luau |
| `VROOM=force` | Skips the cost model |
| `VROOM=check` | Looks for races, slowly |
| `VROOM_STATS=1` | What each loop did, at the end |
| `VROOM_DUMP=1` | Prints the CUDA source |
| `VROOM_PROFILE=1` | Samples the script; a file name with a dot also saves collapsed stacks |
| `VROOM_PLAIN_COMPILER` | Leaves out the compiler options set in `src/lib.rs` |
| `VROOM_NVRTC` | Path of `nvrtc64_*.dll`, when it is not where `vroom setup` put it |
| `VROOM_OPTIX` | Folder of the OptiX headers, likewise |
| `VROOM_HOME` | Where `vroom setup` puts NVIDIA's files (`%LOCALAPPDATA%\vroom`) |

Settings used to start with `LUAUGPU`; those names still work.

## Building

```
git clone --depth 1 -b v9.1.0 https://github.com/NVIDIA/optix-dev references/optix-dev
cd vendor/lune && CARGO_TARGET_DIR=../../target/lune-gpu cargo build --release -p lune
../../target/lune-gpu/release/vroom.exe setup --gpu-only
```

This needs Rust and the Visual Studio C++ build tools; using `vroom.exe` afterwards needs neither.
A tag `v*` makes a release on GitHub (`.github/workflows/build.yml`).

`cargo build --release` at the root builds a bare runner without the `@lune` libraries, for tests.
`tests/parity.sh` checks that the GPU and plain Luau give the same output, and that known races are
found; it needs the full Lune.

`vendor/lune` (MPL-2.0) and `vendor/mlua` (MIT) are upstream copies with small patches: look for
`vroom` in them.

## Licence

Vroom is under the [Mozilla Public License 2.0](LICENSE). `vendor/lune` is Lune (MPL-2.0) and
`vendor/mlua` is mlua (MIT), each with its own licence file.


