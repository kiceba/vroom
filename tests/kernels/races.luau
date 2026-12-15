-- LUAUGPU=check finds iterations that depend on each other, and nothing else.
local N = 40000
local data, out = buffer.create(N * 4), buffer.create(N * 4)

local function case(name: string, loop: () -> ())
	local ok, message = pcall(loop)
	print(name, if ok then "fine" else string.match(message, "%-%-@gpu race: .*"))
end

case("own place", function()
	--@gpu
	for i = 0, N - 1 do
		buffer.writeu32(out, i * 4, buffer.readu32(data, (i + 1) % N * 4) + buffer.readu32(out, i * 4))
	end
end)
case("own place, read back", function()
	--@gpu
	for i = 0, N - 1 do
		buffer.writeu32(out, i * 4, i)
		buffer.writeu32(out, i * 4, buffer.readu32(out, i * 4) + 1)
	end
end)
case("one total", function()
	--@gpu
	for i = 0, N - 1 do
		buffer.writeu32(out, 0, buffer.readu32(out, 0) + i)
	end
end)
case("reads the place before", function()
	--@gpu
	for i = 1, N - 1 do
		buffer.writeu32(out, i * 4, buffer.readu32(out, (i - 1) * 4))
	end
end)
case("one place, read by all", function()
	--@gpu
	for i = 0, N - 1 do
		if i == 5 then
			buffer.writeu32(out, 20, 1)
		else
			buffer.writeu32(out, i * 4, buffer.readu32(out, 20))
		end
	end
end)
case("half over", function()
	--@gpu
	for i = 0, N // 2 - 1 do
		buffer.writeu32(out, i * 2, i)
	end
end)
case("only one iteration reads it", function()
	--@gpu 2
	for y = 0, 99 do
		for x = 0, 99 do
			buffer.writeu32(out, (y * 100 + x) * 4, if y == 3 and x == 4 then buffer.readu32(out, 4004) else 0)
		end
	end
end)
case("two names", function()
	local same = out
	--@gpu
	for i = 0, N - 2 do
		buffer.writeu32(same, i * 4, buffer.readu32(out, (i + 1) * 4))
	end
end)
