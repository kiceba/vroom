--!strict
--!native
-- Perlin gradient noise with octaves (fractal Brownian motion), as a greyscale height image.

local Noise = {}

-- A shuffled 0..255, twice over, so lookups never wrap.
local function permutation(seed: number): { number }
	local values = table.create(256, 0)
	for i = 1, 256 do
		values[i] = i - 1
	end
	local state = seed
	for i = 256, 2, -1 do
		state = (state * 1103515245 + 12345) % 2147483648
		local j = state % i + 1
		values[i], values[j] = values[j], values[i]
	end
	local doubled = table.create(512, 0)
	for i = 1, 512 do
		doubled[i] = values[(i - 1) % 256 + 1]
	end
	return doubled
end

local function fade(t: number): number
	return t * t * t * (t * (t * 6 - 15) + 10)
end

local function gradient(hash: number, x: number, y: number): number
	local h = hash % 8
	local u = if h < 4 then x else y
	local v = if h < 4 then y else x
	return (if h % 2 == 0 then u else -u) + (if h // 2 % 2 == 0 then 2 * v else -2 * v)
end

local function perlin(p: { number }, x: number, y: number): number
	local fx, fy = math.floor(x), math.floor(y)
	local xi, yi = fx % 256, fy % 256
	x -= fx
	y -= fy
	local u, v = fade(x), fade(y)
	local a, b = p[xi + 1] + yi, p[xi + 2] + yi
	local n00 = gradient(p[a + 1], x, y)
	local n10 = gradient(p[b + 1], x - 1, y)
	local n01 = gradient(p[a + 2], x, y - 1)
	local n11 = gradient(p[b + 2], x - 1, y - 1)
	local top = n00 + u * (n10 - n00)
	local bottom = n01 + u * (n11 - n01)
	return top + v * (bottom - top)
end

-- Heights 0 to 255 in the red, green and blue bytes; `scale` is pixels per feature.
function Noise.height(width: number, height: number, scale: number, octaves: number, seed: number): buffer
	local p = permutation(seed)
	local out = buffer.create(width * height * 4)
	--@gpu 2
	for y = 0, height - 1 do
		for x = 0, width - 1 do
			local sum, amplitude, frequency, total = 0, 1, 1 / scale, 0
			for _ = 1, octaves do
				sum += amplitude * perlin(p, x * frequency, y * frequency)
				total += amplitude
				amplitude *= 0.5
				frequency *= 2
			end
			local level = math.clamp((sum / total * 0.5 + 0.5) * 255 + 0.5, 0, 255) // 1
			buffer.writeu32(out, (y * width + x) * 4, level * 0x10101 + 0xFF000000)
		end
	end
	return out
end

return table.freeze(Noise)
