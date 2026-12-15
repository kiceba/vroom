--!strict
--!native
-- Gaussian blur and bloom for RGBA pixel buffers (one u32 per pixel, red in the low byte).
-- The blur is separable: a pass along rows into a float buffer, then one along columns. Every
-- output pixel only reads, so each pass is one GPU loop.

local Blur = {}

-- Weights for the offsets -radius to radius, adding up to 1.
function Blur.weights(radius: number): { number }
	local sigma = math.max(radius / 3, 0.5)
	local weights = table.create(2 * radius + 1, 0)
	local total = 0
	for i = -radius, radius do
		local weight = math.exp(-(i * i) / (2 * sigma * sigma))
		weights[i + radius + 1] = weight
		total += weight
	end
	for i, weight in weights do
		weights[i] = weight / total
	end
	return weights
end

local function rows(pixels: buffer, floats: buffer, width: number, height: number, weights: { number }, radius: number)
	--@gpu 2
	for y = 0, height - 1 do
		for x = 0, width - 1 do
			local r, g, b, a = 0, 0, 0, 0
			for i = -radius, radius do
				local weight = weights[i + radius + 1]
				local p = buffer.readu32(pixels, (y * width + math.clamp(x + i, 0, width - 1)) * 4)
				r += weight * (p % 256)
				g += weight * (p // 256 % 256)
				b += weight * (p // 65536 % 256)
				a += weight * (p // 16777216)
			end
			local o = (y * width + x) * 16
			buffer.writef32(floats, o, r)
			buffer.writef32(floats, o + 4, g)
			buffer.writef32(floats, o + 8, b)
			buffer.writef32(floats, o + 12, a)
		end
	end
end

local function byte(v: number): number
	return math.clamp(v + 0.5, 0, 255) // 1
end

local function columns(floats: buffer, out: buffer, width: number, height: number, weights: { number }, radius: number)
	--@gpu 2
	for y = 0, height - 1 do
		for x = 0, width - 1 do
			local r, g, b, a = 0, 0, 0, 0
			for i = -radius, radius do
				local weight = weights[i + radius + 1]
				local o = (math.clamp(y + i, 0, height - 1) * width + x) * 16
				r += weight * buffer.readf32(floats, o)
				g += weight * buffer.readf32(floats, o + 4)
				b += weight * buffer.readf32(floats, o + 8)
				a += weight * buffer.readf32(floats, o + 12)
			end
			buffer.writeu32(out, (y * width + x) * 4, byte(r) + byte(g) * 0x100 + byte(b) * 0x10000 + byte(a) * 0x1000000)
		end
	end
end

function Blur.gaussian(pixels: buffer, width: number, height: number, radius: number): buffer
	local weights = Blur.weights(radius)
	local floats = buffer.create(width * height * 16)
	local out = buffer.create(width * height * 4)
	rows(pixels, floats, width, height, weights, radius)
	columns(floats, out, width, height, weights, radius)
	return out
end

-- Pixels brighter than `threshold` (0 to 1), blurred and added back on top: a glow.
function Blur.bloom(pixels: buffer, width: number, height: number, radius: number, threshold: number): buffer
	local bright = buffer.create(width * height * 4)
	local limit = threshold * 255
	--@gpu
	for i = 0, width * height - 1 do
		local p = buffer.readu32(pixels, i * 4)
		local light = 0.2126 * (p % 256) + 0.7152 * (p // 256 % 256) + 0.0722 * (p // 65536 % 256)
		buffer.writeu32(bright, i * 4, if light > limit then p else 0)
	end
	local glow = Blur.gaussian(bright, width, height, radius)
	local out = buffer.create(width * height * 4)
	--@gpu
	for i = 0, width * height - 1 do
		local p = buffer.readu32(pixels, i * 4)
		local q = buffer.readu32(glow, i * 4)
		local r = math.min(p % 256 + q % 256, 255)
		local g = math.min(p // 256 % 256 + q // 256 % 256, 255)
		local b = math.min(p // 65536 % 256 + q // 65536 % 256, 255)
		buffer.writeu32(out, i * 4, r + g * 0x100 + b * 0x10000 + (p // 16777216) * 0x1000000)
	end
	return out
end

return table.freeze(Blur)
