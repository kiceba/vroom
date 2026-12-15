-- Every line the GPU prints must equal the line plain Luau prints (LUAUGPU=off).
local N = 40000

local function checksum(data: buffer): string
	local sum, odd = 0, 0
	for i = 0, buffer.len(data) - 4, 4 do
		local v = buffer.readu32(data, i)
		sum = (sum * 31 + v) % 4294967291
		odd += v % 2
	end
	return `{sum}/{odd}`
end

local input = buffer.create(N * 8)
local state = 7
for i = 0, N * 2 - 1 do
	state = (state * 1664525 + 1013904223) % 4294967296
	buffer.writeu32(input, i * 4, state)
end

local function run(name: string, size: number, f: (out: buffer) -> ())
	local out = buffer.create(N * size)
	f(out)
	print(name, checksum(out))
end

run("integer reads and writes", 8, function(out)
	--@gpu
	for i = 0, N - 1 do
		local a = buffer.readi8(input, i * 8) + buffer.readi16(input, i * 8 + 2) * 3
		local b = buffer.readi32(input, i * 8 + 4)
		buffer.writei32(out, i * 8, a - b // 7)
		buffer.writei16(out, i * 8 + 4, b)
		buffer.writeu8(out, i * 8 + 6, a)
		buffer.writei8(out, i * 8 + 7, -a)
	end
end)

run("division and modulo", 8, function(out)
	--@gpu
	for i = 0, N - 1 do
		local a = buffer.readi32(input, i * 8)
		local b = buffer.readi16(input, i * 8 + 4)
		local x = a // 13 + a % 13 - (-a) // 13 + (-a) % 13
		local y = if b ~= 0 then a / b + a % b + a // b else 0
		buffer.writef64(out, i * 8, x + y * 0.25)
	end
end)

run("hash past 53 bits", 8, function(out)
	--@gpu
	for i = 0, N - 1 do
		local x, y = i % 200, i // 200
		local h = (x * 374761393 + y * 668265263) % 4294967296
		h = bit32.bxor(h, bit32.rshift(h, 13)) * 1274126177 % 4294967296
		buffer.writef64(out, i * 8, h)
	end
end)

run("bit32", 8, function(out)
	--@gpu
	for i = 0, N - 1 do
		local a = buffer.readu32(input, i * 8)
		local b = buffer.readu32(input, i * 8 + 4)
		buffer.writeu32(out, i * 8, bit32.band(a, b, 0xFFFF00FF) + bit32.bor(a, 5) // 3)
		buffer.writeu32(out, i * 8 + 4, bit32.bxor(bit32.lshift(a, 5), bit32.rshift(b, i % 40), bit32.bnot(b)))
	end
end)

run("math", 16, function(out)
	local half, whole, name = 0.5, 12, math.pi
	--@gpu
	for i = 0, N - 1 do
		local a = (buffer.readi32(input, i * 8) / 65536) * half
		local b = buffer.readu8(input, i * 8 + 5) + whole
		local x = math.floor(a) + math.ceil(a) + math.round(a) + math.abs(a) + math.sign(a) + math.sqrt(b)
		local y = math.min(a, b, 3) + math.max(a, -b, -100.5) + math.clamp(a, -7, b) + math.lerp(a, b, 0.3)
		buffer.writef64(out, i * 16, x * name + a ^ 2 + b ^ 0.5 + a ^ 3)
		buffer.writef32(out, i * 16 + 8, y)
	end
end)

const LIMIT = 5
local function helper(a: number, b: number): (number, number, boolean)
	if a > b then
		return a - b, a, true
	end
	local t = 0
	for k = 10, 1, -3 do
		t += k * a
		if t > 1000 then
			break
		end
	end
	return t, b, false
end

run("flow", 8, function(out)
	--@gpu
	for i = 0, N - 1 do
		local a = buffer.readu8(input, i * 8)
		local b = buffer.readu8(input, i * 8 + 1)
		if a == 17 or (b < 3 and not (a > 100)) then
			continue
		end
		local x, y, big = helper(a, b)
		local n = 0
		while n < LIMIT and x > 1 do
			x /= 2
			n += 1
			if n == 3 then
				continue
			end
			y -= n
		end
		x, y = y, x
		for k = 1, 4 do
			if k == 2 then
				continue
			elseif k * 50 > a then
				break
			end
			y += k
		end
		buffer.writef32(out, i * 8, x)
		buffer.writef32(out, i * 8 + 4, if big then y elseif x > 10 then y + 0.5 else -y)
	end
end)

do
	local out = buffer.create(N * 4)
	--@gpu 2
	for y = -100, 99 do
		for x = 0, 199 do
			buffer.writei32(out, ((y + 100) * 200 + x) * 4, y * 1000 + x)
		end
	end
	print("two loops", checksum(out))
end

-- The same buffer twice, work in place, GPU and Luau taking turns.
local work = buffer.create(N * 8)
buffer.copy(work, 0, input)
for round = 1, 6 do
	local other = work
	--@gpu
	for i = 0, N - 1 do
		buffer.writeu32(work, i * 8, (buffer.readu32(other, i * 8) + round * i) % 4294967296)
	end
	if round % 2 == 0 then
		buffer.writeu32(work, round * 8, round)
	end
	if round == 3 then
		print("seen half way", checksum(work))
	end
end
print("taking turns", checksum(work))

-- Buffers come and go: freed blocks are used again.
local total = 0
for round = 1, 200 do
	local data = buffer.create(N * 8)
	--@gpu
	for i = 0, N - 1 do
		buffer.writef64(data, i * 8, i + round)
	end
	if round % 3 == 0 then
		total += buffer.readf64(data, round * 8)
	end
end
print("come and go", total)

local ok, message = pcall(function()
	local small = buffer.create(N)
	--@gpu
	for i = 0, N - 1 do
		buffer.writeu32(small, i, i)
	end
end)
print("out of bounds", ok, string.find(message, "buffer access out of bounds", 1, true) ~= nil)

local lookup = table.create(300)
for i = 1, 300 do
	lookup[i] = i * 1.37 % 7
end
run("number arrays", 8, function(out)
	--@gpu
	for i = 0, N - 1 do
		buffer.writef64(out, i * 8, lookup[i % 300 + 1] - lookup[math.floor(i / 200) + 1])
	end
end)
print("past an array's end", pcall(function()
	local data = buffer.create(N * 8)
	--@gpu
	for i = 0, N - 1 do
		buffer.writef64(data, i * 8, lookup[i] * 2)
	end
end) == false)

-- Things that must stay Luau: a table write, an outer variable.
local list = {}
--@gpu
for i = 1, 3 do
	list[i] = i
end
local count = 0
--@gpu
for i = 1, 3 do
	count += i
end
print("stays luau", #list, count)
