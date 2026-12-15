--!native
--!optimize 2
-- gpu.trace against the same question asked in plain Luau, then occlusion of a big scene where
-- the rays are made and the hits are counted by --@gpu loops.

if not gpu or not gpu.ready() then
	print("no ray tracing here")
	return
end

local BOXES = 10000
local state = 1
local function random(): number
	state = (state * 48271) % 2147483647
	return state / 2147483647
end

local function boxes(count: number, span: number, half: number): buffer
	local vertices = buffer.create(count * 12 * 9 * 4)
	local o = 0
	for _ = 1, count do
		local cx, cy, cz = random() * span, random() * span / 8, random() * span
		local angle = random() * 2 * math.pi
		local c, s = math.cos(angle), math.sin(angle)
		local hx, hy, hz = random() * half + 0.5, random() * half + 0.5, random() * half + 0.5
		for axis = 0, 2 do
			for side = -1, 1, 2 do
				for _, k in { 0, 1, 2, 1, 3, 2 } do
					local e = { 0, 0, 0 }
					e[axis + 1] = side
					e[(axis + 1) % 3 + 1] = if k % 2 == 1 then 1 else -1
					e[(axis + 2) % 3 + 1] = if k >= 2 then 1 else -1
					local x, y, z = e[1] * hx, e[2] * hy, e[3] * hz
					buffer.writef32(vertices, o, x * c + z * s + cx)
					buffer.writef32(vertices, o + 4, y + cy)
					buffer.writef32(vertices, o + 8, -x * s + z * c + cz)
					o += 12
				end
			end
		end
	end
	return vertices
end

-- Nearest hit by trying every triangle.
local function slow(vertices: buffer, rays: buffer, r: number): (number, number)
	local o = r * 32
	local ox, oy, oz = buffer.readf32(rays, o), buffer.readf32(rays, o + 4), buffer.readf32(rays, o + 8)
	local dx, dy, dz = buffer.readf32(rays, o + 16), buffer.readf32(rays, o + 20), buffer.readf32(rays, o + 24)
	local best, which = buffer.readf32(rays, o + 28), -1
	for t = 0, buffer.len(vertices) // 36 - 1 do
		local v = t * 36
		local ax, ay, az = buffer.readf32(vertices, v), buffer.readf32(vertices, v + 4), buffer.readf32(vertices, v + 8)
		local e1x, e1y, e1z = buffer.readf32(vertices, v + 12) - ax, buffer.readf32(vertices, v + 16) - ay, buffer.readf32(vertices, v + 20) - az
		local e2x, e2y, e2z = buffer.readf32(vertices, v + 24) - ax, buffer.readf32(vertices, v + 28) - ay, buffer.readf32(vertices, v + 32) - az
		local px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x
		local det = e1x * px + e1y * py + e1z * pz
		if math.abs(det) < 1e-12 then
			continue
		end
		local tx, ty, tz = ox - ax, oy - ay, oz - az
		local u = (tx * px + ty * py + tz * pz) / det
		local qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
		local w = (dx * qx + dy * qy + dz * qz) / det
		local d = (e2x * qx + e2y * qy + e2z * qz) / det
		if u >= 0 and w >= 0 and u + w <= 1 and d > 0 and d < best then
			best, which = d, t
		end
	end
	return if which < 0 then -1 else best, which
end

do
	local vertices = boxes(40, 40, 4)
	local scene = gpu.scene(vertices)
	local count = 4096
	local rays, hits = buffer.create(count * 32), buffer.create(count * 16)
	for r = 0, count - 1 do
		local o = r * 32
		buffer.writef32(rays, o, random() * 40)
		buffer.writef32(rays, o + 4, random() * 20 - 5)
		buffer.writef32(rays, o + 8, random() * 40)
		local x, y, z = random() * 2 - 1, random() * 2 - 1, random() * 2 - 1
		local m = math.sqrt(x * x + y * y + z * z)
		buffer.writef32(rays, o + 16, x / m)
		buffer.writef32(rays, o + 20, y / m)
		buffer.writef32(rays, o + 24, z / m)
		buffer.writef32(rays, o + 28, 30)
	end
	gpu.trace(scene, rays, hits)
	local wrong, hit = 0, 0
	for r = 0, count - 1 do
		local d, which = slow(vertices, rays, r)
		local gotD, got = buffer.readf32(hits, r * 16), buffer.readu32(hits, r * 16 + 4)
		if which >= 0 then
			hit += 1
		end
		if math.abs(d - gotD) > 1e-3 or (which >= 0 and which ~= got and math.abs(d - gotD) > 1e-5) then
			wrong += 1
		end
	end
	print(`{count} rays against plain Luau: {hit} hit, {wrong} differ`)
	-- The same triangles through an index list.
	local indices = buffer.create(40 * 12 * 12)
	for i = 0, 40 * 36 - 1 do
		buffer.writeu32(indices, i * 4, i)
	end
	local indexed, hits2 = gpu.scene(vertices, indices), buffer.create(count * 16)
	gpu.trace(indexed, rays, hits2)
	print(`indexed scene same: {buffer.tostring(hits) == buffer.tostring(hits2)}`)
	gpu.free(scene)
	gpu.free(indexed)
	print(pcall(gpu.trace, scene, rays, hits))
	print(pcall(gpu.trace, 99, rays, buffer.create(8)))
	buffer.writeu32(indices, 0, 99999)
	print(pcall(gpu.scene, vertices, indices))
end

do
	local clock = os.clock()
	local vertices = boxes(BOXES, 512, 4)
	print(`made {BOXES} boxes in {math.round((os.clock() - clock) * 1000)} ms`)
	clock = os.clock()
	local scene = gpu.scene(vertices)
	print(`scene {math.round((os.clock() - clock) * 1000)} ms`)
	local points, passes = 1048576, 64
	local places = buffer.create(points * 24)
	-- Points on the boxes' triangles, and which way those face.
	for i = 0, points - 1 do
		local v = math.floor(random() * BOXES * 12) * 36
		local a, b = random(), random()
		if a + b > 1 then
			a, b = 1 - a, 1 - b
		end
		local p, e1, e2 = {}, {}, {}
		for k = 0, 2 do
			p[k] = buffer.readf32(vertices, v + k * 4)
			e1[k] = buffer.readf32(vertices, v + 12 + k * 4) - p[k]
			e2[k] = buffer.readf32(vertices, v + 24 + k * 4) - p[k]
		end
		local nx, ny, nz = e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]
		local m = math.sqrt(nx * nx + ny * ny + nz * nz)
		nx, ny, nz = nx / m, ny / m, nz / m
		for k = 0, 2 do
			buffer.writef32(places, i * 24 + k * 4, p[k] + e1[k] * a + e2[k] * b + (if k == 0 then nx elseif k == 1 then ny else nz) * 0.04)
		end
		buffer.writef32(places, i * 24 + 12, nx)
		buffer.writef32(places, i * 24 + 16, ny)
		buffer.writef32(places, i * 24 + 20, nz)
	end
	local rays, hits, open = buffer.create(points * 32), buffer.create(points * 16), buffer.create(points * 4)
	for round = 1, 3 do
		buffer.fill(open, 0, 0)
		clock = os.clock()
		for pass = 1, passes do
			--@gpu fast
			for i = 0, points - 1 do
				local n = (i * 73856093 + pass * 19349663) % 2147483647
				n = (n * 48271) % 2147483647
				local r2 = n / 2147483647
				n = (n * 48271) % 2147483647
				local phi = n / 2147483647 * 6.283185307
				local r = math.sqrt(r2)
				local x, y, z = r * math.cos(phi), r * math.sin(phi), math.sqrt(1 - r2)
				local at, o = i * 24, i * 32
				local nx = buffer.readf32(places, at + 12)
				local ny = buffer.readf32(places, at + 16)
				local nz = buffer.readf32(places, at + 20)
				local s = if nz >= 0 then 1 else -1
				local a = -1 / (s + nz)
				local b = nx * ny * a
				buffer.writef32(rays, o, buffer.readf32(places, at))
				buffer.writef32(rays, o + 4, buffer.readf32(places, at + 4))
				buffer.writef32(rays, o + 8, buffer.readf32(places, at + 8))
				buffer.writef32(rays, o + 12, 0)
				buffer.writef32(rays, o + 16, (1 + s * nx * nx * a) * x + b * y + nx * z)
				buffer.writef32(rays, o + 20, s * b * x + (s + ny * ny * a) * y + ny * z)
				buffer.writef32(rays, o + 24, -s * nx * x - ny * y + nz * z)
				buffer.writef32(rays, o + 28, 24)
			end
			gpu.trace(scene, rays, hits, true)
			--@gpu
			for i = 0, points - 1 do
				if buffer.readf32(hits, i * 16) < 0 then
					buffer.writef32(open, i * 4, buffer.readf32(open, i * 4) + 1)
				end
			end
		end
		local sum = 0
		for i = 0, points - 1 do
			sum += buffer.readf32(open, i * 4)
		end
		local took = os.clock() - clock
		print(
			string.format(
				"%d points x %d rays: %.0f ms, %.0f Mrays/s, mean open %.4f",
				points,
				passes,
				took * 1000,
				points * passes / took / 1e6,
				sum / points / passes
			)
		)
	end
end
