--!native
--!optimize 2
-- A bake of a place's size: 10,000 boxes, a million points on them.
local Lightbake = require("../../tools/lightbake/Lightbake")

local state = 1
local function random(): number
	state = (state * 48271) % 2147483647
	return state / 2147483647
end
local BOXES, POINTS = 10000, 1048576
local vertices, colors = buffer.create(BOXES * 12 * 36), buffer.create(BOXES * 12 * 16)
local o = 0
for b = 0, BOXES - 1 do
	local cx, cy, cz = random() * 512, random() * 64, random() * 512
	local angle = random() * 2 * math.pi
	local c, s = math.cos(angle), math.sin(angle)
	local hx, hy, hz = random() * 4 + 0.5, random() * 4 + 0.5, random() * 4 + 0.5
	local r, g, bl = random(), random(), random()
	for t = 0, 11 do
		buffer.writef32(colors, (b * 12 + t) * 16, r)
		buffer.writef32(colors, (b * 12 + t) * 16 + 4, g)
		buffer.writef32(colors, (b * 12 + t) * 16 + 8, bl)
	end
	for axis = 0, 2 do
		for side = -1, 1, 2 do
			for _, k in if side > 0 then { 0, 1, 2, 1, 3, 2 } else { 0, 2, 1, 1, 2, 3 } do
				local e = { 0, 0, 0 }
				e[axis + 1] = side
				e[(axis + 1) % 3 + 1] = if k % 2 == 1 then 1 else -1
				e[(axis + 2) % 3 + 1] = if k >= 2 then 1 else -1
				local x, y, z = e[1] * hx, e[2] * hy, e[3] * hz
				buffer.writef32(vertices, o, x * c + z * s + cx)
				buffer.writef32(vertices, o + 4, y + cy)
				buffer.writef32(vertices, o + 8, -x * s + z * c + cz)
				o += 12
			end
		end
	end
end
local points = buffer.create(POINTS * 32)
for i = 0, POINTS - 1 do
	local v = math.floor(random() * BOXES * 12) * 36
	local a, b = random(), random()
	if a + b > 1 then
		a, b = 1 - a, 1 - b
	end
	local ax, ay, az = buffer.readf32(vertices, v), buffer.readf32(vertices, v + 4), buffer.readf32(vertices, v + 8)
	local ex, ey, ez = buffer.readf32(vertices, v + 12) - ax, buffer.readf32(vertices, v + 16) - ay, buffer.readf32(vertices, v + 20) - az
	local fx, fy, fz = buffer.readf32(vertices, v + 24) - ax, buffer.readf32(vertices, v + 28) - ay, buffer.readf32(vertices, v + 32) - az
	local nx, ny, nz = ey * fz - ez * fy, ez * fx - ex * fz, ex * fy - ey * fx
	local m = math.sqrt(nx * nx + ny * ny + nz * nz)
	local p = i * 32
	buffer.writef32(points, p, ax + ex * a + fx * b)
	buffer.writef32(points, p + 4, ay + ey * a + fy * b)
	buffer.writef32(points, p + 8, az + ez * a + fz * b)
	buffer.writef32(points, p + 12, nx / m)
	buffer.writef32(points, p + 16, ny / m)
	buffer.writef32(points, p + 20, nz / m)
	buffer.writef32(points, p + 24, random())
end
local lights = {}
for _ = 1, 32 do
	table.insert(lights, { Position = { random() * 512, random() * 64, random() * 512 }, Range = 48, Color = { 1, 0.8, 0.6 }, Shadows = true })
end
for _, case in { { "occlusion 64", "Occlusion", false }, { "sky 64, sun 16, 32 lights", "Lighting", false }, { "the same + bounce", "Lighting", true } } do
	for _ = 1, 2 do
		local clock = os.clock()
		local light = Lightbake.bake({ Vertices = vertices, Colors = colors }, points, {
			Mode = case[2] :: any, Bounce = case[3] :: any, Sky = Lightbake.hemisphere(64), SkyDistance = 24, SkyColor = { 0.45, 0.45, 0.5 },
			Ambient = { 0.2, 0.2, 0.25 }, Sun = { 0.5, 0.8, 0.35 }, SunColor = { 0.84, 0.8, 0.75 }, SunDisc = Lightbake.disc(16), SunRadius = 0.035,
			Lights = lights, Reference = 1.5,
		})
		local sum = 0
		for i = 0, POINTS * 3 - 1 do
			sum += buffer.readf32(light, i * 4)
		end
		local took = os.clock() - clock
		print(string.format("%-26s %5.0f ms, mean %.4f", case[1] :: any, took * 1000, sum / POINTS / 3))
	end
end
