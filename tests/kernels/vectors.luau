--!native
local a, b = Vector3.new(1, 2, 3), Vector3.new(4, 5)
print(a, b, a + b, a * 2, 2 * a, a / b, -a, a // 2, a == Vector3.new(1, 2, 3), a.X, b.Z)
print(a:Dot(b), a:Cross(b), a.Magnitude, a.Unit, a:Lerp(b, 0.5), a:Min(b), a:Max(b), a:FuzzyEq(a), a.Dot(a, b))
print(Vector2.new(3, 4).Magnitude, Vector2.one, pcall(function()
	return (a :: any).Nope
end))
local t = os.clock()
local sum = Vector3.zero
for i = 1, 5000000 do
	sum += (Vector3.new(i, 2, 3) - a) * 0.5
end
print(sum.X > 0, os.clock() - t < 10)
t = os.clock()
local d = 0
for i = 1, 5000000 do
	d += Vector2.new(i, 2):Dot(a)
end
print(d > 0)
print("dot loop ms", (os.clock() - t) * 1000)
