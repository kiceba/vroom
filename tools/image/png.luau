--!strict
--!native
--!optimize 2

local serde = require("@lune/serde")

local CRC: { number } = table.create(256)
for n = 0, 255 do
	local c = n
	for _ = 1, 8 do
		c = if c % 2 == 1 then bit32.bxor(0xEDB88320, bit32.rshift(c, 1)) else bit32.rshift(c, 1)
	end
	CRC[n + 1] = c
end

local function chunk(kind: string, data: string): string
	local body = buffer.fromstring(kind .. data)
	local c = 0xFFFFFFFF
	for i = 0, buffer.len(body) - 1 do
		c = bit32.bxor(CRC[bit32.band(bit32.bxor(c, buffer.readu8(body, i)), 255) + 1], bit32.rshift(c, 8))
	end
	return string.pack(">I4", #data) .. buffer.tostring(body) .. string.pack(">I4", bit32.bxor(c, 0xFFFFFFFF))
end

-- RGBA pixels, row by row from the top, as a PNG file.
return function(pixels: buffer, width: number, height: number): string
	local stride = width * 4
	local raw = buffer.create((stride + 1) * height)
	for y = 0, height - 1 do
		buffer.copy(raw, y * (stride + 1) + 1, pixels, y * stride, stride)
	end
	return "\137PNG\r\n\26\n"
		.. chunk("IHDR", string.pack(">I4I4BBBBB", width, height, 8, 6, 0, 0, 0))
		.. chunk("IDAT", serde.compress("zlib", buffer.tostring(raw)))
		.. chunk("IEND", "")
end
