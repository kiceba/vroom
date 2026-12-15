--!native
-- Vector3, Vector2 and vector inside a --@gpu loop: every operation, written out as 32-bit floats.
-- Run with LUAUGPU=off and on the GPU; the output must be the same.

local N = 4096
local K = 116

local function put(out: buffer, o: number, v: vector): number
	buffer.writef32(out, o, v.X)
	buffer.writef32(out, o + 4, v.Y)
	buffer.writef32(out, o + 8, v.Z)
	return o + 12
end

local function reflect(v: vector, n: vector): vector
	return v - n * (2 * v:Dot(n))
end

local out = buffer.create(N * K * 4)
local up = Vector3.new(0.3, 1, -2)
local flat = Vector2.new(-1.5, 2.25)
--@gpu
for i = 0, N - 1 do
	local x = (i % 37) * 0.37 - 5
	local y = (i % 11) - 4.5
	local z = i / 7
	local a = Vector3.new(x, y, z)
	local b = Vector3.new(z, -x, y + 1)
	local o = i * K * 4
	o = put(out, o, a + b)
	o = put(out, o, a - b)
	o = put(out, o, a * b)
	o = put(out, o, a / b)
	o = put(out, o, a * 2.5)
	o = put(out, o, 1.1 * a)
	o = put(out, o, a / 3)
	o = put(out, o, 3 / a)
	o = put(out, o, -a)
	o = put(out, o, a // 2)
	o = put(out, o, a:Cross(b))
	o = put(out, o, a.Unit)
	o = put(out, o, a:Lerp(b, 0.3))
	o = put(out, o, a:Min(b))
	o = put(out, o, a:Max(b, Vector3.one))
	o = put(out, o, a:Abs())
	o = put(out, o, a:Floor())
	o = put(out, o, a:Ceil())
	o = put(out, o, a:Sign())
	o = put(out, o, a:Cross(b).Unit)
	o = put(out, o, reflect(a, Vector3.yAxis))
	o = put(out, o, vector.create(x, y))
	o = put(out, o, vector.normalize(b))
	o = put(out, o, vector.cross(a, b))
	o = put(out, o, vector.floor(b))
	o = put(out, o, vector.min(a, b, Vector3.zero))
	o = put(out, o, vector.max(a, b))
	o = put(out, o, vector.clamp(a, vector.create(-1, -2, -3), vector.one))
	o = put(out, o, vector.lerp(a, b, 0.7))
	local sum = Vector3.zero
	for k = 1, 3 do
		sum += a * k - up
	end
	o = put(out, o, sum)
	o = put(out, o, up:Cross(a) + flat)
	o = put(out, o, a:Lerp(up, flat.Y / 4))
	o = put(out, o, a * up.Z)
	buffer.writef32(out, o, a:Dot(b))
	buffer.writef32(out, o + 4, a.Magnitude)
	buffer.writef32(out, o + 8, (a - b).Magnitude)
	buffer.writef32(out, o + 12, vector.magnitude(b))
	buffer.writef32(out, o + 16, vector.dot(a, b))
	buffer.writef32(out, o + 20, Vector2.new(x, y).Magnitude)
	buffer.writef32(out, o + 24, Vector3.new(x, 1, 2):Dot(b))
	buffer.writef32(out, o + 28, a.X + a.y + b.Z)
	buffer.writef32(out, o + 32, if a == b then 1 elseif a ~= Vector3.zero then 2 else 3)
	buffer.writef32(out, o + 36, if a:FuzzyEq(a + Vector3.one * 1e-7) then 1 else 0)
	buffer.writef32(out, o + 40, if a:FuzzyEq(b, 0.1) then 1 else 0)
	buffer.writef32(out, o + 44, Vector2.one.X + Vector2.xAxis.Y + Vector3.zAxis.Z)
	buffer.writef32(out, o + 48, a:Angle(b))
end

-- One hash for each value, so a difference shows which operation it is in.
for j = 0, K - 1 do
	local hash = 0
	for i = 0, N - 1 do
		hash = (hash * 31 + buffer.readu32(out, (i * K + j) * 4)) % 4294967291
	end
	print(j, hash, string.format("%.9g", buffer.readf32(out, (5 * K + j) * 4)))
end
