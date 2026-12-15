--!strict
--!native
-- A normal map from a height image (red byte, 0 to 255): central differences, then the normal of
-- that slope in tangent space (+X right, +Y up, +Z out), stored as (n * 0.5 + 0.5) * 255.

local Normal = {}

local function height(pixels: buffer, width: number, height: number, x: number, y: number): number
	local px = math.clamp(x, 0, width - 1)
	local py = math.clamp(y, 0, height - 1)
	return buffer.readu8(pixels, (py * width + px) * 4) / 255
end

local function byte(v: number): number
	return math.clamp((v * 0.5 + 0.5) * 255 + 0.5, 0, 255) // 1
end

-- `strength` is how tall a full step from black to white is, in pixels.
function Normal.bake(pixels: buffer, width: number, height_: number, strength: number): buffer
	local out = buffer.create(width * height_ * 4)
	--@gpu 2
	for y = 0, height_ - 1 do
		for x = 0, width - 1 do
			local dx = (height(pixels, width, height_, x + 1, y) - height(pixels, width, height_, x - 1, y)) * 0.5 * strength
			local dy = (height(pixels, width, height_, x, y - 1) - height(pixels, width, height_, x, y + 1)) * 0.5 * strength
			local inverse = 1 / math.sqrt(dx * dx + dy * dy + 1)
			buffer.writeu32(
				out,
				(y * width + x) * 4,
				byte(-dx * inverse) + byte(-dy * inverse) * 0x100 + byte(inverse) * 0x10000 + 0xFF000000
			)
		end
	end
	return out
end

return table.freeze(Normal)
