--!native
--!optimize 2
-- Light arriving at points of a scene, with the rays on the RT cores: ambient, sky, a soft sun,
-- local lights and one bounce. Needs the luaugpu runtime (its `gpu` global).

local Lightbake = {}

export type Color = { number }

export type Light = {
	Position: { number },
	-- Spot and surface lights: where they shine, and the cosine of half their angle.
	Direction: { number }?,
	Cone: number?,
	Range: number,
	-- Colour times brightness.
	Color: Color,
	Shadows: boolean,
}

export type Scene = {
	-- f32 x, y, z; every three vertices are a triangle.
	Vertices: buffer,
	-- Per triangle 16 bytes: f32 r, g, b, then 1 when it glows (Neon). Only a bounce needs it.
	Colors: buffer?,
	-- Its gpu.scene, when there is one already.
	Handle: any?,
	-- An empty table keeps the working buffers for the next bake of as many points.
	Work: { [string]: buffer }?,
}

export type Settings = {
	Mode: ("Lighting" | "Occlusion")?,
	-- The unit direction towards the sun; nil for none.
	Sun: { number }?,
	SunColor: Color?,
	-- Offsets on a unit disc (pairs), one shadow ray each, and the disc's radius at distance 1.
	SunDisc: { { number } }?,
	SunRadius: number?,
	Lights: { Light }?,
	-- Directions round the normal (x, y along the surface, z out), one ray each.
	Sky: { { number } }?,
	SkyColor: Color?,
	SkyDistance: number?,
	Ambient: Color?,
	Bounce: boolean?,
	Strength: number?,
	-- Results are divided by it.
	Reference: number?,
}

-- Bytes of a point: f32 x, y, z, normal x, y, z, seed (0..1, turns the ray pattern), unused.
local POINT = 32
local RAY = 32
local HIT = 16
-- Sums per point: f32 open, bounced r, g, b, sun seen, local lights r, g, b.
local SUMS = 32
-- Points traced at once (their rays and hits take 48 bytes each on the GPU).
local CHUNK = 2097152
-- Rays start 0.04 studs off the surface, so they do not hit the surface they leave.

-- The first of two directions square to n (n x it is the other).
local function tangent(nx: number, ny: number, nz: number): (number, number, number)
	local tx, ty, tz = nz, 0, -nx
	if math.abs(ny) >= 0.99 then
		tx, ty, tz = 0, -nz, ny
	end
	local m = math.sqrt(tx * tx + ty * ty + tz * tz)
	return tx / m, ty / m, tz / m
end

local function normalized(v: { number }): (number, number, number)
	local m = math.sqrt(v[1] * v[1] + v[2] * v[2] + v[3] * v[3])
	return v[1] / m, v[2] / m, v[3] / m
end

-- Sky rays: direction d (round the normal) from every point.
local function skyRays(points: buffer, rays: buffer, first: number, count: number, dx: number, dy: number, dz: number, far: number)
	--@gpu fast
	for i = 0, count - 1 do
		local p, o = (first + i) * 32, i * 32
		local nx, ny, nz = buffer.readf32(points, p + 12), buffer.readf32(points, p + 16), buffer.readf32(points, p + 20)
		local angle = buffer.readf32(points, p + 24) * 6.283185307179586
		local c, s = math.cos(angle), math.sin(angle)
		local x, y = dx * c - dy * s, dx * s + dy * c
		local tx, ty, tz = tangent(nx, ny, nz)
		local bx, by, bz = ny * tz - nz * ty, nz * tx - nx * tz, nx * ty - ny * tx
		buffer.writef32(rays, o, buffer.readf32(points, p) + nx * 0.04)
		buffer.writef32(rays, o + 4, buffer.readf32(points, p + 4) + ny * 0.04)
		buffer.writef32(rays, o + 8, buffer.readf32(points, p + 8) + nz * 0.04)
		buffer.writef32(rays, o + 12, 0)
		buffer.writef32(rays, o + 16, tx * x + bx * y + nx * dz)
		buffer.writef32(rays, o + 20, ty * x + by * y + ny * dz)
		buffer.writef32(rays, o + 24, tz * x + bz * y + nz * dz)
		buffer.writef32(rays, o + 28, far)
	end
end

local function countOpen(hits: buffer, sums: buffer, count: number)
	--@gpu fast
	for i = 0, count - 1 do
		if buffer.readf32(hits, i * 16) < 0 then
			buffer.writef32(sums, i * 32, buffer.readf32(sums, i * 32) + 1)
		end
	end
end

-- What the sky rays hit sends back light: rays towards the sun from there (empty ones where it
-- cannot matter), then the sum. `bounced` keeps each hit's facing towards the sun.
local function bounceRays(
	points: buffer,
	rays: buffer,
	hits: buffer,
	sunRays: buffer,
	vertices: buffer,
	first: number,
	count: number,
	sx: number,
	sy: number,
	sz: number,
	discX: number,
	discY: number,
	radius: number
)
	--@gpu fast
	for i = 0, count - 1 do
		local o, h = i * 32, i * 16
		local t = buffer.readf32(hits, h)
		local lit = 0.0
		if t >= 0 then
			local v = buffer.readu32(hits, h + 4) * 36
			local ax, ay, az = buffer.readf32(vertices, v), buffer.readf32(vertices, v + 4), buffer.readf32(vertices, v + 8)
			local ex, ey, ez = buffer.readf32(vertices, v + 12) - ax, buffer.readf32(vertices, v + 16) - ay, buffer.readf32(vertices, v + 20) - az
			local fx, fy, fz = buffer.readf32(vertices, v + 24) - ax, buffer.readf32(vertices, v + 28) - ay, buffer.readf32(vertices, v + 32) - az
			local nx, ny, nz = ey * fz - ez * fy, ez * fx - ex * fz, ex * fy - ey * fx
			local dx, dy, dz = buffer.readf32(rays, o + 16), buffer.readf32(rays, o + 20), buffer.readf32(rays, o + 24)
			local m = math.sqrt(nx * nx + ny * ny + nz * nz)
			-- The side the ray came from.
			if nx * dx + ny * dy + nz * dz > 0 then
				m = -m
			end
			nx, ny, nz = nx / m, ny / m, nz / m
			lit = math.max(nx * sx + ny * sy + nz * sz, 0)
			local angle = buffer.readf32(points, (first + i) * 32 + 24) * 6.283185307179586
			local c, s = math.cos(angle), math.sin(angle)
			local x, y = (discX * c - discY * s) * radius, (discX * s + discY * c) * radius
			local tx, ty, tz = tangent(sx, sy, sz)
			local bx, by, bz = sy * tz - sz * ty, sz * tx - sx * tz, sx * ty - sy * tx
			local rx, ry, rz = sx + tx * x + bx * y, sy + ty * x + by * y, sz + tz * x + bz * y
			local far = 2048 / math.sqrt(rx * rx + ry * ry + rz * rz)
			buffer.writef32(sunRays, o, buffer.readf32(rays, o) + dx * t + nx * 0.04)
			buffer.writef32(sunRays, o + 4, buffer.readf32(rays, o + 4) + dy * t + ny * 0.04)
			buffer.writef32(sunRays, o + 8, buffer.readf32(rays, o + 8) + dz * t + nz * 0.04)
			buffer.writef32(sunRays, o + 16, rx)
			buffer.writef32(sunRays, o + 20, ry)
			buffer.writef32(sunRays, o + 24, rz)
			buffer.writef32(sunRays, o + 28, if lit > 0 then far else 0)
		else
			buffer.writef32(sunRays, o, 0)
			buffer.writef32(sunRays, o + 4, 0)
			buffer.writef32(sunRays, o + 8, 0)
			buffer.writef32(sunRays, o + 16, 0)
			buffer.writef32(sunRays, o + 20, 1)
			buffer.writef32(sunRays, o + 24, 0)
			buffer.writef32(sunRays, o + 28, 0)
		end
		buffer.writef32(sunRays, o + 12, 0)
		-- v of the hit is no longer needed.
		buffer.writef32(hits, h + 12, lit)
	end
end

local function addBounce(
	hits: buffer,
	sunHits: buffer,
	colors: buffer,
	sums: buffer,
	count: number,
	sunR: number,
	sunG: number,
	sunB: number,
	skyR: number,
	skyG: number,
	skyB: number
)
	--@gpu fast
	for i = 0, count - 1 do
		local h, o = i * 16, i * 32
		if buffer.readf32(hits, h) < 0 then
			buffer.writef32(sums, o, buffer.readf32(sums, o) + 1)
		else
			local c = buffer.readu32(hits, h + 4) * 16
			local r, g, b = buffer.readf32(colors, c), buffer.readf32(colors, c + 4), buffer.readf32(colors, c + 8)
			local lit = buffer.readf32(hits, h + 12)
			if buffer.readf32(sunHits, h) >= 0 then
				lit = 0.0
			end
			local fr, fg, fb = lit * sunR + 0.35 * skyR, lit * sunG + 0.35 * skyG, lit * sunB + 0.35 * skyB
			if buffer.readf32(colors, c + 12) > 0 then
				fr, fg, fb = 1.2, 1.2, 1.2
			end
			buffer.writef32(sums, o + 4, buffer.readf32(sums, o + 4) + r * fr)
			buffer.writef32(sums, o + 8, buffer.readf32(sums, o + 8) + g * fg)
			buffer.writef32(sums, o + 12, buffer.readf32(sums, o + 12) + b * fb)
		end
	end
end

local function sunRays(
	points: buffer,
	rays: buffer,
	first: number,
	count: number,
	sx: number,
	sy: number,
	sz: number,
	discX: number,
	discY: number,
	radius: number
)
	--@gpu fast
	for i = 0, count - 1 do
		local p, o = (first + i) * 32, i * 32
		local nx, ny, nz = buffer.readf32(points, p + 12), buffer.readf32(points, p + 16), buffer.readf32(points, p + 20)
		local seed = buffer.readf32(points, p + 24) * 7.31
		local angle = (seed - math.floor(seed)) * 6.283185307179586
		local c, s = math.cos(angle), math.sin(angle)
		local x, y = (discX * c - discY * s) * radius, (discX * s + discY * c) * radius
		local tx, ty, tz = tangent(sx, sy, sz)
		local bx, by, bz = sy * tz - sz * ty, sz * tx - sx * tz, sx * ty - sy * tx
		local rx, ry, rz = sx + tx * x + bx * y, sy + ty * x + by * y, sz + tz * x + bz * y
		local far = 2048 / math.sqrt(rx * rx + ry * ry + rz * rz)
		buffer.writef32(rays, o, buffer.readf32(points, p) + nx * 0.04)
		buffer.writef32(rays, o + 4, buffer.readf32(points, p + 4) + ny * 0.04)
		buffer.writef32(rays, o + 8, buffer.readf32(points, p + 8) + nz * 0.04)
		buffer.writef32(rays, o + 12, 0)
		buffer.writef32(rays, o + 16, rx)
		buffer.writef32(rays, o + 20, ry)
		buffer.writef32(rays, o + 24, rz)
		-- Faces turned away get no sun: an empty ray.
		buffer.writef32(rays, o + 28, if nx * sx + ny * sy + nz * sz > 0 then far else 0)
	end
end

local function countSun(points: buffer, hits: buffer, sums: buffer, first: number, count: number, sx: number, sy: number, sz: number)
	--@gpu fast
	for i = 0, count - 1 do
		local p = (first + i) * 32
		local facing = buffer.readf32(points, p + 12) * sx + buffer.readf32(points, p + 16) * sy + buffer.readf32(points, p + 20) * sz
		if facing > 0 and buffer.readf32(hits, i * 16) < 0 then
			buffer.writef32(sums, i * 32 + 16, buffer.readf32(sums, i * 32 + 16) + 1)
		end
	end
end

-- How strongly a local light reaches a point; its ray is empty where it does not.
local function lightRays(
	points: buffer,
	rays: buffer,
	first: number,
	count: number,
	lx: number,
	ly: number,
	lz: number,
	dx: number,
	dy: number,
	dz: number,
	cone: number,
	range: number
)
	--@gpu fast
	for i = 0, count - 1 do
		local p, o = (first + i) * 32, i * 32
		local nx, ny, nz = buffer.readf32(points, p + 12), buffer.readf32(points, p + 16), buffer.readf32(points, p + 20)
		local ox = buffer.readf32(points, p) + nx * 0.04
		local oy = buffer.readf32(points, p + 4) + ny * 0.04
		local oz = buffer.readf32(points, p + 8) + nz * 0.04
		local x, y, z = lx - ox, ly - oy, lz - oz
		local distance = math.sqrt(x * x + y * y + z * z)
		local strength = 0.0
		if distance < range and distance >= 1e-3 then
			local facing = (nx * x + ny * y + nz * z) / distance
			if facing > 0 then
				local spot = 1.0
				if cone > -1 then
					local along = -(x * dx + y * dy + z * dz) / distance
					spot = if along <= cone then 0.0 else math.clamp((along - cone) / math.max((1 - cone) * 0.2, 1e-3), 0, 1)
				end
				local falloff = 1 - (distance / range) ^ 2
				strength = falloff * falloff * facing * spot
				if strength <= 0.002 then
					strength = 0.0
				end
			end
		end
		buffer.writef32(rays, o, ox)
		buffer.writef32(rays, o + 4, oy)
		buffer.writef32(rays, o + 8, oz)
		buffer.writef32(rays, o + 12, 0)
		buffer.writef32(rays, o + 16, x)
		buffer.writef32(rays, o + 20, y)
		buffer.writef32(rays, o + 24, z)
		buffer.writef32(rays, o + 28, if strength > 0 then 0.98 else 0)
	end
end

local function addLight(
	points: buffer,
	hits: buffer,
	sums: buffer,
	first: number,
	count: number,
	lx: number,
	ly: number,
	lz: number,
	dx: number,
	dy: number,
	dz: number,
	cone: number,
	range: number,
	shadows: boolean,
	r: number,
	g: number,
	b: number
)
	--@gpu fast
	for i = 0, count - 1 do
		if not shadows or buffer.readf32(hits, i * 16) < 0 then
			local p, o = (first + i) * 32, i * 32
			local nx, ny, nz = buffer.readf32(points, p + 12), buffer.readf32(points, p + 16), buffer.readf32(points, p + 20)
			local x = lx - buffer.readf32(points, p) - nx * 0.04
			local y = ly - buffer.readf32(points, p + 4) - ny * 0.04
			local z = lz - buffer.readf32(points, p + 8) - nz * 0.04
			local distance = math.sqrt(x * x + y * y + z * z)
			if distance < range and distance >= 1e-3 then
				local facing = (nx * x + ny * y + nz * z) / distance
				if facing > 0 then
					local spot = 1.0
					if cone > -1 then
						local along = -(x * dx + y * dy + z * dz) / distance
						spot = if along <= cone then 0.0 else math.clamp((along - cone) / math.max((1 - cone) * 0.2, 1e-3), 0, 1)
					end
					local falloff = 1 - (distance / range) ^ 2
					local strength = falloff * falloff * facing * spot
					if strength > 0.002 then
						buffer.writef32(sums, o + 20, buffer.readf32(sums, o + 20) + r * strength)
						buffer.writef32(sums, o + 24, buffer.readf32(sums, o + 24) + g * strength)
						buffer.writef32(sums, o + 28, buffer.readf32(sums, o + 28) + b * strength)
					end
				end
			end
		end
	end
end

local function finish(
	points: buffer,
	sums: buffer,
	out: buffer,
	first: number,
	count: number,
	sky: number,
	sun: number,
	occlusionOnly: boolean,
	strength: number,
	reference: number,
	sx: number,
	sy: number,
	sz: number,
	sunR: number,
	sunG: number,
	sunB: number,
	skyR: number,
	skyG: number,
	skyB: number,
	ambientR: number,
	ambientG: number,
	ambientB: number
)
	--@gpu fast
	for i = 0, count - 1 do
		local p, o, at = (first + i) * 32, i * 32, (first + i) * 12
		local open = if sky > 0 then buffer.readf32(sums, o) / math.max(sky, 1) else 1
		if occlusionOnly then
			local value = 1 - strength * (1 - open)
			buffer.writef32(out, at, value)
			buffer.writef32(out, at + 4, value)
			buffer.writef32(out, at + 8, value)
		else
			local shade = 0.35 + 0.65 * open
			local bounce = 0.9 / math.max(sky, 1)
			local r = ambientR * shade + skyR * open + buffer.readf32(sums, o + 4) * bounce
			local g = ambientG * shade + skyG * open + buffer.readf32(sums, o + 8) * bounce
			local b = ambientB * shade + skyB * open + buffer.readf32(sums, o + 12) * bounce
			if sun > 0 then
				local facing = buffer.readf32(points, p + 12) * sx + buffer.readf32(points, p + 16) * sy + buffer.readf32(points, p + 20) * sz
				if facing > 0 then
					facing = facing * buffer.readf32(sums, o + 16) / math.max(sun, 1)
					r += sunR * facing
					g += sunG * facing
					b += sunB * facing
				end
			end
			buffer.writef32(out, at, (r + buffer.readf32(sums, o + 20)) / reference)
			buffer.writef32(out, at + 4, (g + buffer.readf32(sums, o + 24)) / reference)
			buffer.writef32(out, at + 8, (b + buffer.readf32(sums, o + 28)) / reference)
		end
	end
end

local function clear(sums: buffer, count: number)
	--@gpu
	for i = 0, count * 8 - 1 do
		buffer.writef32(sums, i * 4, 0)
	end
end

-- Light at every point (POINT bytes each): f32 r, g, b per point.
function Lightbake.bake(scene: Scene, points: buffer, settings: Settings): buffer
	local count = buffer.len(points) // POINT
	local out = buffer.create(count * 12)
	if count == 0 then
		return out
	end
	local occlusionOnly = settings.Mode == "Occlusion"
	local black = { 0, 0, 0 }
	local sunColor, skyColor, ambient = settings.SunColor or black, settings.SkyColor or black, settings.Ambient or black
	local sky, disc = settings.Sky or {}, settings.SunDisc or {}
	local far = settings.SkyDistance or 24
	local sun = if occlusionOnly then nil else settings.Sun
	local sx, sy, sz = 0, 1, 0
	if sun then
		sx, sy, sz = normalized(sun)
	else
		disc = {}
	end
	local radius = settings.SunRadius or 0
	local colors = scene.Colors
	local bounce = settings.Bounce == true and colors ~= nil and not occlusionOnly
	local handle = scene.Handle or gpu.scene(scene.Vertices)
	local room = math.min(count, CHUNK)
	local work = scene.Work or {}
	local function working(name: string, size: number): buffer
		local kept = work[name]
		if not kept or buffer.len(kept) ~= size then
			kept = buffer.create(size)
			work[name] = kept
		end
		return kept
	end
	local rays, hits = working("rays", room * RAY), working("hits", room * HIT)
	local rays2 = if bounce then working("rays2", room * RAY) else rays
	local hits2 = if bounce then working("hits2", room * HIT) else hits
	local sums = working("sums", room * SUMS)
	for first = 0, count - 1, room do
		local n = math.min(room, count - first)
		-- A last, shorter chunk leaves old rays behind its own: those are traced and not read.
		clear(sums, n)
		for _, d in sky do
			skyRays(points, rays, first, n, d[1], d[2], d[3], far)
			gpu.trace(handle, rays, hits, not bounce)
			if bounce then
				local offset = disc[1] or { 0, 0 }
				bounceRays(points, rays, hits, rays2, scene.Vertices, first, n, sx, sy, sz, offset[1], offset[2], radius)
				gpu.trace(handle, rays2, hits2, true)
				local r, g, b = sunColor[1], sunColor[2], sunColor[3]
				if not sun then
					r, g, b = 0, 0, 0
				end
				addBounce(hits, hits2, colors :: buffer, sums, n, r, g, b, skyColor[1], skyColor[2], skyColor[3])
			else
				countOpen(hits, sums, n)
			end
		end
		for _, d in disc do
			sunRays(points, rays, first, n, sx, sy, sz, d[1], d[2], radius)
			gpu.trace(handle, rays, hits, true)
			countSun(points, hits, sums, first, n, sx, sy, sz)
		end
		for _, light in if occlusionOnly then {} else settings.Lights or {} do
			local p, c = light.Position, light.Color
			local dx, dy, dz, cone = 0, 0, 0, -1
			if light.Direction then
				dx, dy, dz = normalized(light.Direction)
				cone = light.Cone or -1
			end
			if light.Shadows then
				lightRays(points, rays, first, n, p[1], p[2], p[3], dx, dy, dz, cone, light.Range)
				gpu.trace(handle, rays, hits, true)
			end
			addLight(points, hits, sums, first, n, p[1], p[2], p[3], dx, dy, dz, cone, light.Range, light.Shadows, c[1], c[2], c[3])
		end
		finish(
			points,
			sums,
			out,
			first,
			n,
			#sky,
			#disc,
			occlusionOnly,
			settings.Strength or 0.85,
			settings.Reference or 1,
			sx,
			sy,
			sz,
			sunColor[1],
			sunColor[2],
			sunColor[3],
			skyColor[1],
			skyColor[2],
			skyColor[3],
			ambient[1],
			ambient[2],
			ambient[3]
		)
	end
	if not scene.Handle then
		gpu.free(handle)
	end
	return out
end

-- Directions spread over the hemisphere, more of them up (what a matte surface gathers).
function Lightbake.hemisphere(count: number): { { number } }
	local side = math.max(1, math.round(math.sqrt(count)))
	local list = {}
	local state = 1
	local function random(): number
		state = (state * 48271) % 2147483647
		return state / 2147483647
	end
	for i = 0, side - 1 do
		for j = 0, side - 1 do
			local u = (i + random()) / side
			local phi = 2 * math.pi * (j + random()) / side
			local r = math.sqrt(u)
			table.insert(list, { r * math.cos(phi), r * math.sin(phi), math.sqrt(math.max(0, 1 - u)) })
		end
	end
	return list
end

-- Points spread over a unit disc.
function Lightbake.disc(count: number): { { number } }
	local list = {}
	local golden = math.pi * (3 - math.sqrt(5))
	for i = 0, count - 1 do
		local r = math.sqrt((i + 0.5) / count)
		table.insert(list, { math.cos(i * golden) * r, math.sin(i * golden) * r })
	end
	return list
end

return table.freeze(Lightbake)
