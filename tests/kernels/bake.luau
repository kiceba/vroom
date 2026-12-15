--!native
-- A height to normal map, with whiteout blending over a flat normal, GPU against Luau.
local function at(pixels: buffer, o: number): number
	return (buffer.readu8(pixels, o) / 255 - 0.5) * buffer.readu8(pixels, o + 3) / 255
end

local function slope(pixels: buffer, width: number, height: number, x: number, y: number): (number, number)
	local left, right = if x > 0 then x - 1 else x, if x < width - 1 then x + 1 else x
	local top, bottom = if y > 0 then y - 1 else y, if y < height - 1 then y + 1 else y
	local row = y * width
	local sx = 0
	if right > left then
		sx = (at(pixels, (row + right) * 4) - at(pixels, (row + left) * 4)) / (right - left)
	end
	local sy = 0
	if bottom > top then
		sy = (at(pixels, (top * width + x) * 4) - at(pixels, (bottom * width + x) * 4)) / (bottom - top)
	end
	return sx, sy
end

local function combine(r: number, g: number, b: number, sx: number, sy: number): (number, number, number)
	local inverse = 1 / math.sqrt(sx * sx + sy * sy + 1)
	local hx, hy, hz = -sx * inverse, -sy * inverse, inverse
	local nx = r / 127.5 - 1 + hx
	local ny = g / 127.5 - 1 + hy
	local nz = (b / 127.5 - 1) * hz
	local length = math.sqrt(nx * nx + ny * ny + nz * nz)
	if length < 1e-6 then
		return r, g, b
	end
	return (nx / length * 0.5 + 0.5) * 255, (ny / length * 0.5 + 0.5) * 255, (nz / length * 0.5 + 0.5) * 255
end

local function luau(pixels: buffer, width: number, height: number, scale: number): buffer
	local out = buffer.create(width * height * 4)
	for y = 0, height - 1 do
		for x = 0, width - 1 do
			local sx, sy = slope(pixels, width, height, x, y)
			local r, g, b = combine(127.5, 127.5, 255, sx * scale, sy * scale)
			buffer.writeu32(
				out,
				(y * width + x) * 4,
				math.clamp(r + 0.5, 0, 255) // 1
					+ (math.clamp(g + 0.5, 0, 255) // 1) * 0x100
					+ (math.clamp(b + 0.5, 0, 255) // 1) * 0x10000
					+ 0xFF000000
			)
		end
	end
	return out
end

local function gpu(pixels: buffer, width: number, height: number, scale: number): buffer
	local out = buffer.create(width * height * 4)
	--@gpu 2
	for y = 0, height - 1 do
		for x = 0, width - 1 do
			local sx, sy = slope(pixels, width, height, x, y)
			local r, g, b = combine(127.5, 127.5, 255, sx * scale, sy * scale)
			buffer.writeu32(
				out,
				(y * width + x) * 4,
				math.clamp(r + 0.5, 0, 255) // 1
					+ (math.clamp(g + 0.5, 0, 255) // 1) * 0x100
					+ (math.clamp(b + 0.5, 0, 255) // 1) * 0x10000
					+ 0xFF000000
			)
		end
	end
	return out
end

local function gpuFast(pixels: buffer, width: number, height: number, scale: number): buffer
	local out = buffer.create(width * height * 4)
	--@gpu 2 fast
	for y = 0, height - 1 do
		for x = 0, width - 1 do
			local sx, sy = slope(pixels, width, height, x, y)
			local r, g, b = combine(127.5, 127.5, 255, sx * scale, sy * scale)
			buffer.writeu32(
				out,
				(y * width + x) * 4,
				math.clamp(r + 0.5, 0, 255) // 1
					+ (math.clamp(g + 0.5, 0, 255) // 1) * 0x100
					+ (math.clamp(b + 0.5, 0, 255) // 1) * 0x10000
					+ 0xFF000000
			)
		end
	end
	return out
end

math.randomseed(1)
for _, size in { 256, 1024, 2048 } do
	local pixels = buffer.create(size * size * 4)
	for i = 0, size * size - 1 do
		buffer.writeu32(pixels, i * 4, math.random(0, 0x7FFFFFFF) * 2 + math.random(0, 1))
	end
	local function time(f): (number, buffer)
		local best, out = math.huge, nil
		for _ = 1, 3 do
			local t = os.clock()
			out = f(pixels, size, size, 12.7)
			best = math.min(best, os.clock() - t)
		end
		return best * 1000, out
	end
	local cpu, a = time(luau)
	local exact, b = time(gpu)
	local fast, c = time(gpuFast)
	local off, worst = 0, 0
	for i = 0, size * size * 4 - 1 do
		local d = math.abs(buffer.readu8(a, i) - buffer.readu8(c, i))
		if d > 0 then
			off += 1
			worst = math.max(worst, d)
		end
	end
	print(
		`bake {size}: luau {cpu // 0.01 / 100} ms, gpu {exact // 0.01 / 100} ms ({cpu / exact // 0.1 / 10}x, same={buffer.tostring(a)
			== buffer.tostring(b)}), fast {fast // 0.01 / 100} ms ({cpu / fast // 0.1 / 10}x, {off} bytes off, worst {worst})`
	)
end
