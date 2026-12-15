-- Outside variables that loops assign: sums, smallest, largest, and what goes along with them.
local N = 100000
local values = buffer.create(N * 8)
local state = 7
for i = 0, N - 1 do
	state = (state * 48271) % 2147483647
	-- Few distinct values, so that there are ties, and both zeros among them.
	buffer.writef64(values, i * 8, (state % 2001 - 1000) / 7 * (if state % 3 == 0 then -1 else 1))
end

local function show(name: string, ...: any)
	local parts = {}
	for i = 1, select("#", ...) do
		local v = select(i, ...)
		-- Every digit, with the sign of a zero.
		parts[i] = if type(v) == "number" and v == v
			then string.format("%.17g %s", v, if v == 0 and 1 / v < 0 then "-" else "")
			else tostring(v)
	end
	print(name, table.concat(parts, " "))
end

local sum = 0.1
--@gpu
for i = 0, N - 1 do
	sum += buffer.readf64(values, i * 8) * 0.1
end
show("sum", sum)

local odd, even, both = 0, 0, 1e9
--@gpu
for i = 0, N - 1 do
	local v = buffer.readf64(values, i * 8) / 3
	if i % 2 == 1 then
		odd -= v
		both += v
		continue
	end
	even = even + v
	both -= v * 0.7
	both = both - 1 / 3
end
show("apart", odd, even, both)

local count = 0
--@gpu 2
for y = 0, 299 do
	for x = 0, 399 do
		if buffer.readf64(values, (y * 300 + x) % N * 8) > 50 then
			count += 1
		end
	end
end
show("count", count)

local low, high = math.huge, -math.huge
--@gpu
for i = 0, N - 1 do
	low = math.min(low, buffer.readf64(values, i * 8))
	high = math.max(high, buffer.readf64(values, i * 8))
end
show("range", low, high)

local function best(target: number, from: number, to: number): (number, number?, number?)
	local least: number, at: number?, other: number? = math.huge, nil, nil
	--@gpu
	for i = from, to do
		local d = math.abs(buffer.readf64(values, i * 8) - target)
		if d < least then
			least = d
			at = i
			other = i * 0.1
		end
	end
	return least, at, other
end
show("nearest", best(3, 0, N - 1))
show("nearest of few", best(3, 5, 2000))
show("none", best(3, 5, 4))
show("never", best(0 / 0, 0, N - 1))

local last, lastAt = 1e9, -1
--@gpu
for i = 0, N - 1 do
	local v = buffer.readf64(values, i * 8)
	if i % 5 ~= 2 and v <= last then
		last, lastAt = v, i
	end
end
show("last smallest", last, lastAt)

local top, topAt = -5, "nothing"
--@gpu
for i = 0, N - 1 do
	if top < buffer.readf64(values, i * 8) then
		topAt = i
		top = buffer.readf64(values, i * 8)
	end
end
show("largest", top, topAt)

local kept, keptAt = 1e6, "nothing"
--@gpu
for i = 0, N - 1 do
	if kept < buffer.readf64(values, i * 8) then
		kept, keptAt = buffer.readf64(values, i * 8), i
	end
end
show("kept", kept, keptAt)

-- Zeros of both signs, and numbers that are none: the first that is not more than the rest.
local zeros = buffer.create(N * 8)
for i = 0, N - 1 do
	buffer.writef64(zeros, i * 8, if i % 7 == 3 then 0 / 0 elseif i % 5 == 1 then -0 elseif i % 3 == 0 then 4 else 0)
end
local zero, zeroAt = 9, 0
--@gpu
for i = 0, N - 1 do
	if buffer.readf64(zeros, i * 8) < zero then
		zero, zeroAt = buffer.readf64(zeros, i * 8), i
	end
end
show("zero", zero, zeroAt)
local least = 0 / 0
--@gpu
for i = 0, N - 1 do
	least = math.min(least, buffer.readf64(zeros, i * 8))
end
show("none is none", least ~= least)
local nothing = -0
--@gpu
for i = 0, N - 1 do
	if i < 0 then
		nothing += 1
	end
end
show("nothing added", nothing)

-- In an inner loop, and from several places.
local deep = math.huge
--@gpu
for i = 0, N // 10 - 1 do
	deep = math.min(deep, i + 100)
	for k = 0, 9 do
		deep = math.min(deep, buffer.readf64(values, (i * 10 + k) * 8))
	end
end
show("deep", deep)

-- With a buffer written too, in a function, of variables a closure shares.
local out = buffer.create(N * 4)
local shared, calls = 0, 0
local function run()
	--@gpu
	for i = 0, N - 1 do
		local v = math.floor(buffer.readf64(values, i * 8))
		buffer.writei32(out, i * 4, v)
		shared += v
	end
	calls += 1
end
run()
run()
local check = 0
for i = 0, N - 1 do
	check += buffer.readi32(out, i * 4)
end
show("closure", shared, calls, check)

-- These stay Luau.
local seen, total = 0, 0
--@gpu
for i = 1, 40000 do
	seen += i
	total = math.max(total, seen)
end
show("read too", seen, total)
local deepSum = 0
--@gpu
for i = 1, 40000 do
	for k = 1, 3 do
		deepSum += i * k * 0.1
	end
end
show("inner sum", deepSum)
local missing: any = nil
local once = buffer.create(40001 * 4)
print("no number", pcall(function()
	--@gpu
	for i = 1, 40000 do
		buffer.writei32(once, i * 4, buffer.readi32(once, i * 4) + 1)
		missing += i
	end
end))
show("not run twice", buffer.readi32(once, 4), buffer.readi32(once, 400))
local running = 0
--@gpu async
for i = 1, 40000 do
	running += i
end
show("async", running)
