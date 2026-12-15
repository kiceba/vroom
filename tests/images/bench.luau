-- Image work on the GPU against Luau. Run it twice, once with LUAUGPU=off: the checksums must match.
-- `lune run tests/images/bench.luau check` prints only the checksums of small images (for parity.sh).
local process = require("@lune/process")

local Blur = require("./Blur")
local Noise = require("./Noise")
local Normal = require("./Normal")

local check = process.args[1] == "check"

local function checksum(data: buffer): number
	local sum = 0
	for i = 0, buffer.len(data) - 4, 4 do
		sum = (sum * 31 + buffer.readu32(data, i)) % 4294967291
	end
	return sum
end

local function measure(name: string, f: () -> buffer)
	local best, sum = math.huge, 0
	for _ = 1, if check then 1 else 3 do
		local start = os.clock()
		local out = f()
		buffer.readu8(out, 0) -- Waits for the bytes to come back.
		best = math.min(best, os.clock() - start)
		sum = checksum(out)
	end
	if check then
		print(`{name}: checksum {sum}`)
	else
		print(`{name}: {string.format("%.2f", best * 1000)} ms, checksum {sum}`)
	end
end

for _, size in if check then { 64, 200 } else { 512, 1024, 2048 } do
	local heights = Noise.height(size, size, size / 8, 6, 1)
	measure(`noise {size}`, function()
		return Noise.height(size, size, size / 8, 6, 1)
	end)
	measure(`normal {size}`, function()
		return Normal.bake(heights, size, size, 40)
	end)
	measure(`gaussian {size}`, function()
		return Blur.gaussian(heights, size, size, 10)
	end)
	measure(`bloom {size}`, function()
		return Blur.bloom(heights, size, size, 6, 0.6)
	end)
end
