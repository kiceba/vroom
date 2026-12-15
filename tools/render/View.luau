--!strict
--!native
--!optimize 2
-- Pictures of a place, traced on the RT cores and lit with Lightbake's light model.

local Lightbake = require("../lightbake/Lightbake")
local Scene = require("../scene/Scene")

local View = {}

type Vec = { number }

export type Camera = {
	Position: Vec,
	Right: Vec,
	Up: Vec,
	-- Away from where it looks.
	Back: Vec,
	-- Degrees, top to bottom.
	FieldOfView: number,
}

-- A see-through surface is passed with the chance its transparency gives, this many times.
local LAYERS = 6
local FAR = 100000

-- 0..1 from whole numbers.
local function random(a: number, b: number): number
	local n = bit32.bxor(a * 1619, b * 31337)
	n = bit32.band(n * 1664525 + 1013904223, 0xFFFFFFFF)
	n = bit32.bxor(n, bit32.rshift(n, 15))
	n = bit32.band(n * 48271, 0x7FFFFFFF)
	n = bit32.bxor(n, bit32.rshift(n, 12))
	n = bit32.band(n * 16807, 0x7FFFFFFF)
	return n / 2147483648
end

local function cameraRays(
	rays: buffer,
	width: number,
	height: number,
	pass: number,
	px: number,
	py: number,
	pz: number,
	rx: number,
	ry: number,
	rz: number,
	ux: number,
	uy: number,
	uz: number,
	bx: number,
	by: number,
	bz: number,
	slope: number
)
	--@gpu fast
	for i = 0, width * height - 1 do
		local jx, jy = random(i, pass * 2), random(i, pass * 2 + 1)
		local x = ((i % width + jx) / width * 2 - 1) * slope * width / height
		local y = (1 - (i // width + jy) / height * 2) * slope
		local dx, dy, dz = rx * x + ux * y - bx, ry * x + uy * y - by, rz * x + uz * y - bz
		local m = 1 / math.sqrt(dx * dx + dy * dy + dz * dz)
		local o = i * 32
		buffer.writef32(rays, o, px)
		buffer.writef32(rays, o + 4, py)
		buffer.writef32(rays, o + 8, pz)
		buffer.writef32(rays, o + 12, 0.05)
		buffer.writef32(rays, o + 16, dx * m)
		buffer.writef32(rays, o + 20, dy * m)
		buffer.writef32(rays, o + 24, dz * m)
		buffer.writef32(rays, o + 28, FAR)
	end
end

-- Rays that go through what they hit start again behind it; the others stay as they are.
local function passThrough(rays: buffer, hits: buffer, seeThrough: buffer, count: number, seed: number)
	--@gpu fast
	for i = 0, count - 1 do
		local t = buffer.readf32(hits, i * 16)
		if t >= 0 then
			local clear = buffer.readf32(seeThrough, buffer.readu32(hits, i * 16 + 4) * 4)
			if clear > 0 and random(i, seed) < clear then
				buffer.writef32(rays, i * 32 + 12, t + 0.001)
			end
		end
	end
end

-- What each ray sees: a point for Lightbake, and its colour (r, g, b, then 0 for sky, 1 for a surface,
-- 2 for one that glows).
local function surfaces(
	rays: buffer,
	hits: buffer,
	vertices: buffer,
	colors: buffer,
	points: buffer,
	seen: buffer,
	count: number,
	pass: number,
	topR: number,
	topG: number,
	topB: number
)
	--@gpu fast
	for i = 0, count - 1 do
		local o, p, c = i * 32, i * 32, i * 16
		local t = buffer.readf32(hits, i * 16)
		local dx, dy, dz = buffer.readf32(rays, o + 16), buffer.readf32(rays, o + 20), buffer.readf32(rays, o + 24)
		buffer.writef32(points, p + 24, random(i, pass + 5000))
		if t < 0 then
			local up = math.clamp(dy * 1.6 + 0.1, 0, 1)
			buffer.writef32(seen, c, 0.82 + (topR - 0.82) * up)
			buffer.writef32(seen, c + 4, 0.88 + (topG - 0.88) * up)
			buffer.writef32(seen, c + 8, 0.93 + (topB - 0.93) * up)
			buffer.writef32(seen, c + 12, 0)
			buffer.writef32(points, p, 0)
			buffer.writef32(points, p + 4, 1e7)
			buffer.writef32(points, p + 8, 0)
			buffer.writef32(points, p + 12, 0)
			buffer.writef32(points, p + 16, 1)
			buffer.writef32(points, p + 20, 0)
		else
			local triangle = buffer.readu32(hits, i * 16 + 4)
			local v = triangle * 36
			local ax, ay, az = buffer.readf32(vertices, v), buffer.readf32(vertices, v + 4), buffer.readf32(vertices, v + 8)
			local ex, ey, ez = buffer.readf32(vertices, v + 12) - ax, buffer.readf32(vertices, v + 16) - ay, buffer.readf32(vertices, v + 20) - az
			local fx, fy, fz = buffer.readf32(vertices, v + 24) - ax, buffer.readf32(vertices, v + 28) - ay, buffer.readf32(vertices, v + 32) - az
			local nx, ny, nz = ey * fz - ez * fy, ez * fx - ex * fz, ex * fy - ey * fx
			local m = math.sqrt(nx * nx + ny * ny + nz * nz)
			if nx * dx + ny * dy + nz * dz > 0 then
				m = -m
			end
			buffer.writef32(points, p, buffer.readf32(rays, o) + dx * t)
			buffer.writef32(points, p + 4, buffer.readf32(rays, o + 4) + dy * t)
			buffer.writef32(points, p + 8, buffer.readf32(rays, o + 8) + dz * t)
			buffer.writef32(points, p + 12, nx / m)
			buffer.writef32(points, p + 16, ny / m)
			buffer.writef32(points, p + 20, nz / m)
			buffer.writef32(seen, c, buffer.readf32(colors, triangle * 16))
			buffer.writef32(seen, c + 4, buffer.readf32(colors, triangle * 16 + 4))
			buffer.writef32(seen, c + 8, buffer.readf32(colors, triangle * 16 + 8))
			buffer.writef32(seen, c + 12, 1 + buffer.readf32(colors, triangle * 16 + 12))
		end
	end
end

-- How bright surfaces are, as a mean of logarithms (of every 7th pixel).
local function meanLog(seen: buffer, light: buffer, count: number): number
	local total, lit = 0, 0
	for k = 0, count // 7 - 1 do
		local i = k * 7
		if buffer.readf32(seen, i * 16 + 12) == 1 then
			local r = buffer.readf32(seen, i * 16) * buffer.readf32(light, i * 12)
			local g = buffer.readf32(seen, i * 16 + 4) * buffer.readf32(light, i * 12 + 4)
			local b = buffer.readf32(seen, i * 16 + 8) * buffer.readf32(light, i * 12 + 8)
			total += math.log(math.max(r * 0.3 + g * 0.6 + b * 0.1, 0.002))
			lit += 1
		end
	end
	return if lit > 0 then total / lit else 0
end

local function add(seen: buffer, light: buffer, sums: buffer, count: number, exposure: number)
	--@gpu fast
	for i = 0, count - 1 do
		local c, l, s = i * 16, i * 12, i * 12
		local kind = buffer.readf32(seen, c + 12)
		local r, g, b = 1.0, 1.0, 1.0
		if kind == 1 then
			r, g, b = buffer.readf32(light, l) * exposure, buffer.readf32(light, l + 4) * exposure, buffer.readf32(light, l + 8) * exposure
		elseif kind == 2 then
			r, g, b = 1.3, 1.3, 1.3
		end
		-- Each sample is held to 1, so edges of bright surfaces are smooth.
		buffer.writef32(sums, s, buffer.readf32(sums, s) + math.min(buffer.readf32(seen, c) * r, 1))
		buffer.writef32(sums, s + 4, buffer.readf32(sums, s + 4) + math.min(buffer.readf32(seen, c + 4) * g, 1))
		buffer.writef32(sums, s + 8, buffer.readf32(sums, s + 8) + math.min(buffer.readf32(seen, c + 8) * b, 1))
	end
end

-- The surface colours and normals, for the denoiser.
local function addGuides(seen: buffer, points: buffer, albedo: buffer, normals: buffer, count: number)
	--@gpu fast
	for i = 0, count - 1 do
		local a, c, p = i * 12, i * 16, i * 32 + 12
		buffer.writef32(albedo, a, buffer.readf32(albedo, a) + buffer.readf32(seen, c))
		buffer.writef32(albedo, a + 4, buffer.readf32(albedo, a + 4) + buffer.readf32(seen, c + 4))
		buffer.writef32(albedo, a + 8, buffer.readf32(albedo, a + 8) + buffer.readf32(seen, c + 8))
		if buffer.readf32(seen, c + 12) > 0 then
			buffer.writef32(normals, a, buffer.readf32(normals, a) + buffer.readf32(points, p))
			buffer.writef32(normals, a + 4, buffer.readf32(normals, a + 4) + buffer.readf32(points, p + 4))
			buffer.writef32(normals, a + 8, buffer.readf32(normals, a + 8) + buffer.readf32(points, p + 8))
		end
	end
end

local function divide(values: buffer, count: number, by: number)
	--@gpu fast
	for i = 0, count - 1 do
		buffer.writef32(values, i * 4, buffer.readf32(values, i * 4) / by)
	end
end

local function pixels(sums: buffer, out: buffer, count: number)
	--@gpu fast
	for i = 0, count - 1 do
		local r = math.floor(math.clamp(buffer.readf32(sums, i * 12), 0, 1) * 255 + 0.5)
		local g = math.floor(math.clamp(buffer.readf32(sums, i * 12 + 4), 0, 1) * 255 + 0.5)
		local b = math.floor(math.clamp(buffer.readf32(sums, i * 12 + 8), 0, 1) * 255 + 0.5)
		buffer.writeu8(out, i * 4, r)
		buffer.writeu8(out, i * 4 + 1, g)
		buffer.writeu8(out, i * 4 + 2, b)
		buffer.writeu8(out, i * 4 + 3, 255)
	end
end

-- A camera at a place, looking at another.
function View.lookAt(from: Vec, to: Vec, fieldOfView: number): Camera
	local bx, by, bz = from[1] - to[1], from[2] - to[2], from[3] - to[3]
	local m = math.sqrt(bx * bx + by * by + bz * bz)
	assert(m > 0, "the camera must look at another place than where it is")
	bx, by, bz = bx / m, by / m, bz / m
	-- Straight up or down: the top of the picture is -Z.
	local rx, rz = bz, -bx
	local side = math.sqrt(rx * rx + rz * rz)
	if side < 1e-4 then
		rx, rz, side = 1, 0, 1
	end
	rx, rz = rx / side, rz / side
	return {
		Position = from,
		Right = { rx, 0, rz },
		Up = { by * rz, bz * rx - bx * rz, -by * rx },
		Back = { bx, by, bz },
		FieldOfView = fieldOfView,
	}
end

export type Options = {
	Width: number,
	Height: number,
	-- Samples per pixel.
	Passes: number,
	SkyTop: Vec?,
	-- Without one, dark pictures are made brighter.
	Exposure: number?,
	Denoise: boolean?,
}

export type Picture = {
	-- RGBA.
	Pixels: buffer,
	-- u32 per pixel: the triangle seen first, 0xFFFFFFFF for none.
	Triangles: buffer,
	Exposure: number,
}

-- `seen` are the triangles to look at and `seeThrough` how transparent each is (f32); `shadows` the
-- ones that keep light away.
function View.render(
	seen: Scene.Scene,
	seeThrough: buffer,
	shadows: Scene.Scene,
	settings: Lightbake.Settings,
	camera: Camera,
	options: Options
): Picture
	local width, height, passes = options.Width, options.Height, options.Passes
	local count = width * height
	local view = gpu.scene(seen.Vertices)
	local shade = gpu.scene(shadows.Vertices)
	local rays, hits = buffer.create(count * 32), buffer.create(count * 16)
	local points, colors, sums = buffer.create(count * 32), buffer.create(count * 16), buffer.create(count * 12)
	local triangles = buffer.create(count * 4)
	local albedo, normals = buffer.create(count * 12), buffer.create(count * 12)
	local out = buffer.create(count * 4)
	local p, r, u, b = camera.Position, camera.Right, camera.Up, camera.Back
	local slope = math.tan(math.rad(camera.FieldOfView) / 2)
	local top = options.SkyTop or { 0.35, 0.55, 0.85 }
	local work = {}
	local exposure = options.Exposure or 0
	local skyAll, sunAll = settings.Sky or {}, settings.SunDisc or {}
	for pass = 1, passes do
		cameraRays(rays, width, height, pass, p[1], p[2], p[3], r[1], r[2], r[3], u[1], u[2], u[3], b[1], b[2], b[3], slope)
		gpu.trace(view, rays, hits)
		if pass == 1 then
			--@gpu
			for i = 0, count - 1 do
				local t = buffer.readf32(hits, i * 16)
				buffer.writeu32(triangles, i * 4, if t < 0 then 0xFFFFFFFF else buffer.readu32(hits, i * 16 + 4))
			end
		end
		for layer = 1, LAYERS do
			passThrough(rays, hits, seeThrough, count, pass * 16 + layer)
			gpu.trace(view, rays, hits)
		end
		surfaces(rays, hits, seen.Vertices, seen.Colors, points, colors, count, pass, top[1], top[2], top[3])
		-- Every pass takes its share of the ray directions.
		local sky, sun = {}, {}
		for k = pass, #skyAll, passes do
			table.insert(sky, skyAll[k])
		end
		for k = pass, #sunAll, passes do
			table.insert(sun, sunAll[k])
		end
		if #sun == 0 and #sunAll > 0 then
			sun[1] = sunAll[(pass - 1) % #sunAll + 1]
		end
		if #sky == 0 and #skyAll > 0 then
			sky[1] = skyAll[(pass - 1) % #skyAll + 1]
		end
		local mine = table.clone(settings)
		mine.Sky, mine.SunDisc = sky, sun
		local light =
			Lightbake.bake({ Vertices = shadows.Vertices, Colors = shadows.Colors, Handle = shade, Work = work }, points, mine)
		if exposure == 0 then
			exposure = math.clamp(0.25 / math.exp(meanLog(colors, light, count)), 1, 12)
		end
		add(colors, light, sums, count, exposure)
		if options.Denoise then
			addGuides(colors, points, albedo, normals, count)
		end
	end
	divide(sums, count * 3, passes)
	if options.Denoise then
		divide(albedo, count * 3, passes)
		divide(normals, count * 3, passes)
		local clean = buffer.create(count * 12)
		gpu.denoise(sums, clean, width, height, albedo, normals)
		sums = clean
	end
	pixels(sums, out, count)
	gpu.free(view)
	gpu.free(shade)
	return { Pixels = out, Triangles = triangles, Exposure = exposure }
end

return table.freeze(View)
