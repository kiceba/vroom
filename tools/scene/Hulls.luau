--!strict
--!native
-- The collision shape of MeshParts and unions, kept in place files: the shape Workspace:Raycast
-- hits. For Scene.build, on places opened with @lune/roblox.

local Hulls = {}

-- "CSGPHS" data: version, mass and inertia, then convex hulls (a place, a turn, f32 x, y, z points
-- and u32 triples) to the end. Triangles in the space of the part at its InitialSize, or nil.
function Hulls.decode(data: string): { number }?
	if #data < 10 or string.sub(data, 1, 6) ~= "CSGPHS" then
		return nil
	end
	local b = buffer.fromstring(data)
	local size = #data
	local version = buffer.readu32(b, 6)
	-- Version 7 has one more byte, 0 is a plain box.
	local at = if version == 7 then 11 elseif version == 6 then 10 else nil
	if not at then
		return nil
	end
	at += 40
	local function count(): number
		if at + 4 > size then
			return -1
		end
		local n = buffer.readu32(b, at)
		at += 4
		return n
	end
	local out: { number } = {}
	while at < size do
		-- The hull's place and turn (16 bytes each): always none, as far as seen.
		for _, w in { 0, 1 } do
			local bytes = count()
			if bytes ~= 16 or at + 16 > size then
				return nil
			end
			for k = 0, 3 do
				if buffer.readf32(b, at + k * 4) ~= (if k == 3 then w else 0) then
					return nil
				end
			end
			at += 16
		end
		local floats = count()
		local width = count()
		if floats < 0 or width ~= 4 or floats % 3 ~= 0 or at + floats * 4 > size then
			return nil
		end
		local points = at
		at += floats * 4
		local indices = count()
		if indices < 0 or indices % 3 ~= 0 or at + indices * 4 > size then
			return nil
		end
		for i = 0, indices - 1 do
			local vertex = buffer.readu32(b, at + i * 4)
			if vertex * 3 + 2 >= floats then
				return nil
			end
			for axis = 0, 2 do
				table.insert(out, buffer.readf32(b, points + (vertex * 3 + axis) * 4))
			end
		end
		at += indices * 4
	end
	return if #out > 0 then out else nil
end

-- A reader for Scene.build. Equal shapes are kept once.
function Hulls.reader(): (part: any) -> { number }?
	local known: { [string]: { number } | false } = {}
	return function(part)
		local data = part.PhysicalConfigData
		local size = part.InitialSize
		local key = `{size.X},{size.Y},{size.Z},{data}`
		local found = known[key]
		if found == nil then
			local shape = Hulls.decode(data)
			local x, y, z = size.X, size.Y, size.Z
			if shape and x > 0 and y > 0 and z > 0 then
				for i = 1, #shape, 3 do
					shape[i] /= x
					shape[i + 1] /= y
					shape[i + 2] /= z
				end
				found = shape
			else
				found = false
			end
			known[key] = found :: any
		end
		return found or nil
	end
end

return table.freeze(Hulls)
