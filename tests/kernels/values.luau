-- Values from outside a loop: fields, arrays in fields, and what helpers keep at the top of their module.
local Noise = require("./lib/Noise")
local N = 40000

local function checksum(data: buffer): string
	local sum = 0
	for i = 0, buffer.len(data) - 4, 4 do
		sum = (sum * 31 + buffer.readu32(data, i)) % 4294967291
	end
	return tostring(sum)
end

local settings = { scale = 0.25, flip = true, inner = { offset = 7, weights = { 3, 1, 4, 1, 5 } }, out = buffer.create(N * 8) }
--@gpu
for i = 0, N - 1 do
	local w = settings.inner.weights[i % 5 + 1]
	local v = i * settings.scale + settings.inner.offset
	buffer.writef64(settings.out, i * 8, if settings.flip then v - w else v)
end
print("fields", checksum(settings.out))

local function noisy(): string
	local out = buffer.create(N * 8)
	--@gpu 2
	for y = 0, 199 do
		for x = 0, 199 do
			buffer.writef64(out, (y * 200 + x) * 8, Noise.at(x, y))
		end
	end
	return checksum(out)
end
print("helper values", noisy())
Noise.reseed(9)
print("helper values, changed", noisy())

--@gpu
for i = 0, N - 1 do
	Noise.mark(i)
end
print("helper buffer", checksum(Noise.tally))

-- A top-level value of this file, used by a function of this file.
local BASE = { 10, 20, 30 }
local function base(i: number): number
	return BASE[i % 3 + 1]
end
do
	-- Not the one the helper means.
	local BASE = { 1, 2, 3 }
	local out = buffer.create(N * 8)
	--@gpu
	for i = 0, N - 1 do
		buffer.writef64(out, i * 8, base(i) + BASE[1])
	end
	print("shadowed", checksum(out))
end

-- A buffer under another name, which the loop writes.
do
	local out = buffer.create(N * 8)
	--@gpu
	for i = 0, N - 1 do
		local other = out
		buffer.writef64(other, i * 8, i / 3)
	end
	print("other name", checksum(out))
end

-- A field that is missing stays Luau, where it is an error only when reached.
local empty = {} :: any
print("missing field", pcall(function()
	local out = buffer.create(N * 8)
	--@gpu
	for i = 0, N - 1 do
		buffer.writef64(out, i * 8, if i < N then i else empty.value)
	end
	print(checksum(out))
end))

-- Luau goes on while the GPU works; what it sees is the same.
local a, b = buffer.create(N * 8), buffer.create(N * 8)
for round = 1, 20 do
	--@gpu async
	for i = 0, N - 1 do
		buffer.writef64(b, i * 8, buffer.readf64(a, (i * 7 % N) * 8) * 0.5 + i + round)
	end
	a, b = b, a
	if round % 6 == 0 then
		print("async", round, buffer.readf64(a, round * 8))
	end
end
print("async", checksum(a))
