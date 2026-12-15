--!strict
--!optimize 2
-- Parts as triangles for ray tracing: world space, every three vertices a triangle,
-- counterclockwise from outside. Runs in Studio and, on places opened with @lune/roblox, in Lune.

local Scene = {}

export type Scene = {
	-- f32 x, y, z per vertex.
	Vertices: buffer,
	-- f32 r, g, b, glows (1 or 0) per triangle.
	Colors: buffer,
	Triangles: number,
	-- The number of the first triangle of each part (from 0), and how many it has.
	First: { number },
	Count: { number },
	-- Parts drawn as their box: their shape could not be read.
	Boxed: number,
}

-- x, y, z per vertex in a -0.5..0.5 box.
type Shape = { number }

-- Sides of a round shape. Its flat faces lie up to 0.5% of the radius inside the round ones.
const ROUND = 32

local function faces(points: { { number } }, list: { { number } }): Shape
	local out = {}
	for _, face in list do
		for i = 2, #face - 1 do
			for _, corner in { face[1], face[i], face[i + 1] } do
				for _, value in points[corner] do
					table.insert(out, value)
				end
			end
		end
	end
	return out
end

-- Corners of the box: 1 + (x ? 1) + (y ? 2) + (z ? 4).
local CORNERS: { { number } } = {}
for i = 0, 7 do
	table.insert(CORNERS, { i % 2 - 0.5, i // 2 % 2 - 0.5, i // 4 - 0.5 })
end

local BLOCK = { { 1, 3, 4, 2 }, { 5, 6, 8, 7 }, { 1, 5, 7, 3 }, { 2, 4, 8, 6 }, { 3, 7, 8, 4 }, { 1, 2, 6, 5 } }
-- Full height at the back (+Z), none at the front.
local WEDGE = { { 1, 2, 6, 5 }, { 5, 6, 8, 7 }, { 1, 7, 8, 2 }, { 1, 5, 7 }, { 2, 8, 6 } }
-- Full height at one corner (+X, -Z).
local CORNER = { { 1, 2, 6, 5 }, { 1, 4, 2 }, { 2, 4, 6 }, { 6, 4, 5 }, { 5, 4, 1 } }

-- Along X.
local function cylinder(): Shape
	local points, sides, left, right = {}, {}, {}, {}
	for i = 0, ROUND - 1 do
		local angle = i / ROUND * 2 * math.pi
		local y, z = math.cos(angle) / 2, math.sin(angle) / 2
		table.insert(points, { -0.5, y, z })
		table.insert(points, { 0.5, y, z })
		local l, r = i * 2 + 1, i * 2 + 2
		local nextL, nextR = (i + 1) % ROUND * 2 + 1, (i + 1) % ROUND * 2 + 2
		table.insert(sides, { l, r, nextR, nextL })
		table.insert(left, 1, l)
		table.insert(right, r)
	end
	-- Seen from +X, y to z goes counterclockwise; the sides follow from that.
	for i, side in sides do
		sides[i] = { side[1], side[4], side[3], side[2] }
	end
	table.insert(sides, left)
	table.insert(sides, right)
	return faces(points, sides)
end

local function ball(): Shape
	local rows = ROUND // 2
	local points, list = {}, {}
	for row = 0, rows do
		for column = 0, ROUND - 1 do
			local a, b = row / rows * math.pi, column / ROUND * 2 * math.pi
			table.insert(points, { math.sin(a) * math.cos(b) / 2, math.cos(a) / 2, math.sin(a) * math.sin(b) / 2 })
		end
	end
	for row = 0, rows - 1 do
		for column = 0, ROUND - 1 do
			local a, b = row * ROUND + column + 1, row * ROUND + (column + 1) % ROUND + 1
			local c, d = a + ROUND, b + ROUND
			if row > 0 then
				table.insert(list, { a, b, d })
			end
			if row < rows - 1 then
				table.insert(list, { a, d, c })
			end
		end
	end
	return faces(points, list)
end

local shapes: { [string]: Shape } = {
	Block = faces(CORNERS, BLOCK),
	Wedge = faces(CORNERS, WEDGE),
	CornerWedge = faces(CORNERS, CORNER),
	Cylinder = cylinder(),
	Ball = ball(),
}

-- The shape a part has, its size, and whether the shape is a stand-in.
local function shapeOf(part: any, readMesh: ((part: any) -> Shape?)?): (Shape, number, number, number, boolean)
	local size = part.Size
	local x, y, z = size.X, size.Y, size.Z
	if part:IsA("WedgePart") then
		return shapes.Wedge, x, y, z, false
	elseif part:IsA("CornerWedgePart") then
		return shapes.CornerWedge, x, y, z, false
	elseif part:IsA("MeshPart") or part:IsA("PartOperation") then
		local mesh = if readMesh then readMesh(part) else nil
		return mesh or shapes.Block, x, y, z, mesh == nil
	elseif part:IsA("Part") then
		local kind = part.Shape.Name
		if kind == "Ball" then
			local across = math.min(x, y, z)
			return shapes.Ball, across, across, across, false
		elseif kind == "Cylinder" then
			local across = math.min(y, z)
			return shapes.Cylinder, x, across, across, false
		end
		return shapes[kind] or shapes.Block, x, y, z, shapes[kind] == nil
	end
	return shapes.Block, x, y, z, false
end

-- The triangles of `parts`. `readMesh` gives the triangles of a MeshPart or union in its
-- -0.5..0.5 box (without it, or when it gives nil, the part is its box).
function Scene.build(parts: { any }, readMesh: ((part: any) -> Shape?)?): Scene
	local found = table.create(#parts)
	local first, count = table.create(#parts), table.create(#parts)
	local numbers, boxed = 0, 0
	for i, part in parts do
		local shape, x, y, z, standIn = shapeOf(part, readMesh)
		found[i] = { Shape = shape, X = x, Y = y, Z = z }
		first[i], count[i] = numbers // 9, #shape // 9
		numbers += #shape
		if standIn then
			boxed += 1
		end
	end
	local vertices, colors = buffer.create(numbers * 4), buffer.create(numbers // 9 * 16)
	local v, c = 0, 0
	for i, part in parts do
		local entry = found[i]
		local shape, sx, sy, sz = entry.Shape, entry.X, entry.Y, entry.Z
		local px, py, pz, xx, yx, zx, xy, yy, zy, xz, yz, zz = part.CFrame:GetComponents()
		for k = 1, #shape, 3 do
			local x, y, z = shape[k] * sx, shape[k + 1] * sy, shape[k + 2] * sz
			buffer.writef32(vertices, v, px + xx * x + yx * y + zx * z)
			buffer.writef32(vertices, v + 4, py + xy * x + yy * y + zy * z)
			buffer.writef32(vertices, v + 8, pz + xz * x + yz * y + zz * z)
			v += 12
		end
		local color = part.Color
		local r, g, b = color.R, color.G, color.B
		local glows = if part.Material.Name == "Neon" then 1 else 0
		for _ = 1, #shape // 9 do
			buffer.writef32(colors, c, r)
			buffer.writef32(colors, c + 4, g)
			buffer.writef32(colors, c + 8, b)
			buffer.writef32(colors, c + 12, glows)
			c += 16
		end
	end
	return { Vertices = vertices, Colors = colors, Triangles = numbers // 9, First = first, Count = count, Boxed = boxed }
end

return table.freeze(Scene)
