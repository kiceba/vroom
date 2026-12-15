--!strict
--!native
--!optimize 2
-- What a light bake needs from a place opened with @lune/roblox: what casts shadows, the light
-- settings, and the faces that get light.

local Hulls = require("../scene/Hulls")
local Lightbake = require("../lightbake/Lightbake")
local Scene = require("../scene/Scene")

local Place = {}

type Vec = { number }

export type Face = {
	Part: any,
	-- The face a Decal or Texture uses ("Front"...).
	Name: string,
	-- In texels, and where its points start.
	Width: number,
	Height: number,
	First: number,
	-- The part's place, then what one texel across and down adds. See `points`.
	Kind: "Flat" | "Cylinder" | "Ball",
	Center: Vec,
	U: Vec,
	V: Vec,
	Out: Vec,
	Radius: number,
	-- In studs.
	StudsU: number,
	StudsV: number,
}

-- U to the right and V down as seen on the face, N out.
local AXES: { [string]: { U: Vec, V: Vec, N: Vec } } = {
	Front = { U = { -1, 0, 0 }, V = { 0, -1, 0 }, N = { 0, 0, -1 } },
	Back = { U = { 1, 0, 0 }, V = { 0, -1, 0 }, N = { 0, 0, 1 } },
	Right = { U = { 0, 0, -1 }, V = { 0, -1, 0 }, N = { 1, 0, 0 } },
	Left = { U = { 0, 0, 1 }, V = { 0, -1, 0 }, N = { -1, 0, 0 } },
	Top = { U = { -1, 0, 0 }, V = { 0, 0, -1 }, N = { 0, 1, 0 } },
	Bottom = { U = { 1, 0, 0 }, V = { 0, 0, -1 }, N = { 0, -1, 0 } },
}
local ORDER = { "Front", "Back", "Right", "Left", "Top", "Bottom" }

local function length(v: Vec): number
	return math.sqrt(v[1] * v[1] + v[2] * v[2] + v[3] * v[3])
end

local function times(a: Vec, b: Vec): Vec
	return { a[1] * b[1], a[2] * b[2], a[3] * b[3] }
end

local function scaled(v: Vec, by: number): Vec
	return { v[1] * by, v[2] * by, v[3] * by }
end

local function cross(a: Vec, b: Vec): Vec
	return { a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1] }
end

local function turned(frame: { number }, v: Vec): Vec
	return {
		frame[4] * v[1] + frame[5] * v[2] + frame[6] * v[3],
		frame[7] * v[1] + frame[8] * v[2] + frame[9] * v[3],
		frame[10] * v[1] + frame[11] * v[2] + frame[12] * v[3],
	}
end

local function moved(frame: { number }, v: Vec): Vec
	local t = turned(frame, v)
	return { frame[1] + t[1], frame[2] + t[2], frame[3] + t[3] }
end

-- The faces of a part, in its space: Center and half edges U, V (Flat), or a unit direction
-- Out with U and V round it.
local function facesOf(part: any): { any }
	local size = part.Size
	local half: Vec = { size.X / 2, size.Y / 2, size.Z / 2 }
	local hx, hy, hz = half[1], half[2], half[3]
	local kind = if part:IsA("WedgePart")
		then "Wedge"
		elseif part:IsA("CornerWedgePart") then "CornerWedge"
		elseif part:IsA("Part") then part.Shape.Name
		else "Block"
	local list: { any } = {}
	local function flat(name: string, center: Vec?, v: Vec?)
		local axes = AXES[name]
		table.insert(list, {
			Name = name,
			Kind = "Flat",
			Center = center or times(axes.N, half),
			U = times(axes.U, half),
			V = v or times(axes.V, half),
		})
	end
	if kind == "Wedge" then
		flat("Front", { 0, 0, 0 }, { 0, -hy, -hz })
		flat("Back")
		flat("Bottom")
		flat("Left")
		flat("Right")
	elseif kind == "CornerWedge" then
		flat("Back", { 0, 0, 0 }, { 0, -hy, hz })
		flat("Left", { 0, 0, 0 }, { -hx, -hy, 0 })
		flat("Bottom")
		flat("Right")
		flat("Front")
	elseif kind == "Cylinder" then
		flat("Left")
		flat("Right")
		for _, name in { "Front", "Back", "Top", "Bottom" } do
			local axes = AXES[name]
			table.insert(list, {
				Name = name,
				Kind = "Cylinder",
				Center = { 0, 0, 0 },
				U = scaled(axes.U, hx),
				V = axes.V,
				Out = axes.N,
				Radius = math.min(hy, hz),
			})
		end
	elseif kind == "Ball" then
		for _, name in ORDER do
			local axes = AXES[name]
			table.insert(list, {
				Name = name,
				Kind = "Ball",
				Center = { 0, 0, 0 },
				U = axes.U,
				V = axes.V,
				Out = axes.N,
				Radius = math.min(hx, hy, hz),
			})
		end
	else
		for _, name in ORDER do
			flat(name)
		end
	end
	return list
end

export type Options = {
	-- Texels per stud, and the largest side of a face.
	Density: number,
	Largest: number,
	Occlusion: boolean,
	Bounce: boolean,
	SunSamples: number,
	SkySamples: number,
	SkyDistance: number,
}

export type Result = {
	Scene: Scene.Scene,
	Faces: { Face },
	Points: number,
	Settings: Lightbake.Settings,
	Casters: number,
	Receivers: number,
}

local function frameOf(part: any): { number }
	return { part.CFrame:GetComponents() }
end

-- The direction to the sun and the moon, as Lighting gives them in Roblox.
function Place.sun(time: number, latitude: number): (Vec, Vec)
	local angle = time / 24 * 2 * math.pi
	local tilt = math.rad(latitude - 23.5)
	local x, y, z = math.sin(angle) * math.cos(tilt), -math.cos(angle) * math.cos(tilt), math.sin(tilt)
	return { x, y, z }, { -x, -y, z }
end

local function lightsOf(workspace: any): { Lightbake.Light }
	local list: { Lightbake.Light } = {}
	for _, light in workspace:GetDescendants() do
		if not light:IsA("Light") or not light.Enabled or light.Brightness <= 0 or light.Range <= 0 then
			continue
		end
		local holder = light.Parent
		local part = if holder and holder:IsA("Attachment") then holder.Parent else holder
		if not part or not part:IsA("BasePart") then
			continue
		end
		local frame = if holder == part then frameOf(part) else { (part.CFrame * holder.CFrame):GetComponents() }
		local color = light.Color
		local entry: Lightbake.Light = {
			Position = { frame[1], frame[2], frame[3] },
			Range = light.Range,
			Color = { color.R * light.Brightness, color.G * light.Brightness, color.B * light.Brightness },
			Shadows = light.Shadows,
		}
		if light:IsA("SpotLight") or light:IsA("SurfaceLight") then
			local facing = AXES[light.Face.Name].N
			local angle = if light:IsA("SurfaceLight") then math.min(light.Angle, 179) else light.Angle
			entry.Direction = turned(frame, facing)
			entry.Cone = math.cos(math.rad(angle / 2))
			if light:IsA("SurfaceLight") and holder == part then
				local size = part.Size
				entry.Position = moved(frame, times(facing, { size.X / 2, size.Y / 2, size.Z / 2 }))
			end
		end
		table.insert(list, entry)
	end
	return list
end

local function luminance(r: number, g: number, b: number): number
	return r * 0.2126 + g * 0.7152 + b * 0.0722
end

function Place.settings(place: any, options: Options): Lightbake.Settings
	local lighting = place:GetService("Lighting")
	local hours, minutes, seconds = string.match(tostring(lighting.TimeOfDay), "^(%d+):(%d+):(%d+)")
	local time = (tonumber(hours) or 14) + (tonumber(minutes) or 0) / 60 + (tonumber(seconds) or 0) / 3600
	local sun, moon = Place.sun(time, lighting.GeographicLatitude)
	local brightness = lighting.Brightness
	local day = brightness * 0.42
	local sr, sg, sb = 1, 0.96, 0.9
	local light = sun
	if sun[2] < -0.05 then
		light = moon
		brightness *= 0.12
		sr, sg, sb = 0.6, 0.7, 1
	end
	local shift, sky, ambient = lighting.ColorShift_Top, lighting.OutdoorAmbient, lighting.Ambient
	local scale = brightness * 0.42
	local reference = luminance(sky.R * 0.9, sky.G * 0.9, sky.B * 0.9)
		+ luminance(ambient.R * 0.6 + 0.12, ambient.G * 0.6 + 0.12, ambient.B * 0.6 + 0.12)
	if not options.Occlusion then
		reference += luminance((1 + shift.R) * day, (0.96 + shift.G) * day, (0.9 + shift.B) * day)
	end
	return {
		Mode = if options.Occlusion then "Occlusion" else "Lighting",
		Sun = if light[2] > -0.05 then light else nil,
		SunColor = { (sr + shift.R) * scale, (sg + shift.G) * scale, (sb + shift.B) * scale },
		SunDisc = Lightbake.disc(options.SunSamples),
		SunRadius = math.tan(math.rad(2)),
		Lights = if options.Occlusion then {} else lightsOf(place:GetService("Workspace")),
		Sky = Lightbake.hemisphere(options.SkySamples),
		SkyColor = { sky.R * 0.9, sky.G * 0.9, sky.B * 0.9 },
		SkyDistance = options.SkyDistance,
		Ambient = { ambient.R * 0.6 + 0.12, ambient.G * 0.6 + 0.12, ambient.B * 0.6 + 0.12 },
		Bounce = options.Bounce,
		Strength = 0.85,
		Reference = math.max(reference, 0.05),
	}
end

-- The parts in it that cast shadows.
function Place.casters(root: any): { any }
	local casters = {}
	for _, part in root:GetDescendants() do
		if
			part:IsA("BasePart")
			and not part:IsA("Terrain")
			and part.Transparency < 0.95
			and part.CastShadow
			and (part.CanQuery or part.CanCollide)
			and not part:FindFirstChildWhichIsA("Light")
		then
			table.insert(casters, part)
		end
	end
	return casters
end

function Place.read(place: any, options: Options): Result
	local workspace = place:GetService("Workspace")
	local casters, receivers = Place.casters(workspace), {}
	for _, part in workspace:GetDescendants() do
		if not part:IsA("BasePart") or part:IsA("Terrain") or part.Transparency >= 0.95 then
			continue
		end
		if
			part.Anchored
			and part.Material.Name ~= "Neon"
			and not part:IsA("MeshPart")
			and not part:IsA("PartOperation")
		then
			table.insert(receivers, part)
		end
	end
	local faces: { Face } = {}
	local points = 0
	for _, part in receivers do
		local frame = frameOf(part)
		for _, shape in facesOf(part) do
			local curve = if shape.Kind == "Flat" then nil else shape.Radius * math.pi / 2
			local studsU = if shape.Kind == "Ball" then curve else 2 * length(shape.U)
			local studsV = curve or 2 * length(shape.V)
			if studsU < 0.02 or studsV < 0.02 then
				continue
			end
			local width = math.clamp(math.ceil(studsU * options.Density), 2, options.Largest)
			local height = math.clamp(math.ceil(studsV * options.Density), 2, options.Largest)
			local u, v = turned(frame, shape.U), turned(frame, shape.V)
			local out = if shape.Out then turned(frame, shape.Out) else cross(v, u)
			local across = length(out)
			table.insert(faces, {
				Part = part,
				Name = shape.Name,
				Width = width,
				Height = height,
				First = points,
				Kind = shape.Kind,
				Center = moved(frame, shape.Center),
				U = u,
				V = v,
				Out = scaled(out, 1 / across),
				Radius = shape.Radius or 0,
				StudsU = studsU,
				StudsV = studsV,
			})
			points += width * height
		end
	end
	return {
		Scene = Scene.build(casters, Hulls.reader()),
		Faces = faces,
		Points = points,
		Settings = Place.settings(place, options),
		Casters = #casters,
		Receivers = #receivers,
	}
end

local function hash(x: number, y: number, seed: number): number
	local n = (x * 73856093 + y * 19349663 + seed * 83492791) % 2147483647
	n = (n * 48271) % 2147483647
	n = (n * 48271) % 2147483647
	return n / 2147483647
end

-- Where each texel is and which way it faces, as Lightbake takes them.
function Place.points(result: Result): buffer
	local out = buffer.create(result.Points * 32)
	local o = 0
	for index, face in result.Faces do
		local width, height = face.Width, face.Height
		local cx, cy, cz = face.Center[1], face.Center[2], face.Center[3]
		local ux, uy, uz = face.U[1], face.U[2], face.U[3]
		local vx, vy, vz = face.V[1], face.V[2], face.V[3]
		local nx, ny, nz = face.Out[1], face.Out[2], face.Out[3]
		local radius, flat, ball = face.Radius, face.Kind == "Flat", face.Kind == "Ball"
		for y = 0, height - 1 do
			local t = (y + 0.5) / height * 2 - 1
			for x = 0, width - 1 do
				local s = (x + 0.5) / width * 2 - 1
				local px, py, pz, mx, my, mz
				if flat then
					px, py, pz = cx + ux * s + vx * t, cy + uy * s + vy * t, cz + uz * s + vz * t
					mx, my, mz = nx, ny, nz
				else
					local dx, dy, dz = nx + vx * t, ny + vy * t, nz + vz * t
					if ball then
						dx, dy, dz = dx + ux * s, dy + uy * s, dz + uz * s
					end
					local m = 1 / math.sqrt(dx * dx + dy * dy + dz * dz)
					mx, my, mz = dx * m, dy * m, dz * m
					px, py, pz = cx + mx * radius, cy + my * radius, cz + mz * radius
					if not ball then
						px, py, pz = px + ux * s, py + uy * s, pz + uz * s
					end
				end
				buffer.writef32(out, o, px)
				buffer.writef32(out, o + 4, py)
				buffer.writef32(out, o + 8, pz)
				buffer.writef32(out, o + 12, mx)
				buffer.writef32(out, o + 16, my)
				buffer.writef32(out, o + 20, mz)
				buffer.writef32(out, o + 24, hash(x, y, index - 1))
				o += 32
			end
		end
	end
	return out
end

return table.freeze(Place)
