-- A picture of a saved place or model (.rbxl, .rbxlx, .rbxm, .rbxmx), without Studio.
--
--   lune run tools/render/render.luau FILE OUT.png [options]
--
--   --at X,Y,Z        where the camera is, and what it looks at (--look X,Y,Z). Without them:
--                     the camera saved in the place; with --all or --root, all of it
--   --root A.B        only what is in there, such as ServerStorage.Cars.Sedan
--   --fov 70          degrees, top to bottom
--   --size 1280x720
--   --samples 8       per pixel
--   --sky 64          rays to the sky, over all samples of a pixel
--   --noisy           without the denoiser
--   --time HOURS      the time of day, instead of the place's
--   --exposure 1      how much brighter than in the place; without it, dark pictures are made brighter
--   --nobounce        no light from one surface to the next
--   --list FILE       also writes what is in the picture: for every part its name, colour, how many
--                     pixels it covers and their rectangle
--
-- Colours, light and shadows; no textures, decals, particles or terrain. MeshParts and unions have
-- their collision shape.

local fs = require("@lune/fs")
local process = require("@lune/process")
local roblox = require("@lune/roblox")
local serde = require("@lune/serde")

local Hulls = require("../scene/Hulls")
local Place = require("../bake/Place")
local Scene = require("../scene/Scene")
local View = require("./View")
local png = require("../image/png")

local function fail(message: string)
	print(message)
	process.exit(1)
end

if not gpu or not gpu.ready() then
	fail("This needs the luaugpu runtime with ray tracing.")
end

local names, values, flags = {}, {}, {}
local VALUES = { at = true, look = true, fov = true, size = true, samples = true, sky = true, time = true, list = true, exposure = true, root = true }
local SWITCHES = { all = true, nobounce = true, noisy = true }
local i = 1
while i <= #process.args do
	local argument = process.args[i]
	local name = string.match(argument, "^%-%-(%a+)$")
	if not name then
		table.insert(names, argument)
	elseif SWITCHES[name] then
		flags[name] = true
	elseif VALUES[name] then
		i += 1
		values[name] = process.args[i] or fail(`--{name} needs a value`)
	else
		fail(`what is {argument}?`)
	end
	i += 1
end
if #names ~= 2 then
	fail("lune run tools/render/render.luau FILE OUT.png [options]: see the top of the file")
end

local function number(name: string, default: number): number
	if not values[name] then
		return default
	end
	local n = tonumber(values[name])
	if not n or n <= 0 then
		fail(`--{name} needs a number above 0`)
	end
	return n :: number
end

local function vector(name: string): { number }?
	if not values[name] then
		return nil
	end
	local x, y, z = string.match(values[name], "^%s*([^,]+),([^,]+),([^,]+)$")
	local v = { tonumber(x), tonumber(y), tonumber(z) }
	if not (v[1] and v[2] and v[3]) then
		fail(`--{name} needs X,Y,Z`)
	end
	return v :: any
end

local width, height = 1280, 720
if values.size then
	local w, h = string.match(values.size, "^(%d+)x(%d+)$")
	width, height = tonumber(w) or 0, tonumber(h) or 0
	if width < 16 or height < 16 or width * height > 64e6 then
		fail("--size needs WIDTHxHEIGHT, 16x16 to 64 million pixels")
	end
end
local samples = number("samples", 8) // 1

local started = os.clock()
local function lap(what: string)
	local now = os.clock()
	print(string.format("%-10s %7.0f ms", what, (now - started) * 1000))
	started = now
end

local place: any
local isModel = string.match(string.lower(names[1]), "%.rbxmx?$") ~= nil
if isModel then
	place = roblox.Instance.new("DataModel")
	local folder = roblox.Instance.new("Folder")
	for _, instance in roblox.deserializeModel(fs.readFile(names[1])) do
		instance.Parent = folder
	end
	folder.Parent = place:GetService("Workspace")
else
	place = roblox.deserializePlace(fs.readFile(names[1]))
end
local workspace = place:GetService("Workspace")
local root: any = if isModel then workspace:GetChildren()[1] else workspace
if values.root then
	root = if isModel then root else place
	for name in string.gmatch(values.root, "[^%.]+") do
		root = root:FindFirstChild(name) or fail(`there is no {name} in {root:GetFullName()}`)
	end
end
if values.time then
	local hours = tonumber(values.time) or fail("--time needs hours") :: any
	local seconds = math.floor(hours % 24 * 3600)
	place:GetService("Lighting").TimeOfDay =
		string.format("%02d:%02d:%02d", seconds // 3600, seconds // 60 % 60, seconds % 60)
end
lap("open")

local visible = {}
local within = root:GetDescendants()
table.insert(within, root)
for _, part in within do
	if part:IsA("BasePart") and not part:IsA("Terrain") and part.Transparency < 0.95 then
		table.insert(visible, part)
	end
end
if #visible == 0 then
	fail(`there are no visible parts in {if root == place then "it" else root:GetFullName()}: --root SERVICE looks elsewhere`)
end
local read = Hulls.reader()
local seen = Scene.build(visible, read)
local casters = Place.casters(root)
local shadows = if #casters > 0 then Scene.build(casters, read) else seen
local seeThrough = buffer.create(seen.Triangles * 4)
for k, part in visible do
	local clear = part.Transparency
	if clear > 0 then
		for t = seen.First[k], seen.First[k] + seen.Count[k] - 1 do
			buffer.writef32(seeThrough, t * 4, clear)
		end
	end
end
local settings = Place.settings(place, {
	Density = 1,
	Largest = 1,
	Occlusion = false,
	Bounce = not flags.nobounce,
	SunSamples = samples,
	SkySamples = number("sky", 64),
	SkyDistance = 24,
})

-- The corners of what is in the place, without its largest tenth of parts (baseplates and the like).
local function everything(): { { number } }
	local sizes, places = {}, { {}, {}, {} }
	for _, part in visible do
		table.insert(sizes, part.Size.Magnitude)
		local p = part.CFrame.Position
		for axis, value in { p.X, p.Y, p.Z } do
			table.insert(places[axis], value)
		end
	end
	table.sort(sizes)
	local limit = sizes[math.max(1, #sizes * 9 // 10)]
	-- Nor what is further from the middle 90% than they are wide.
	local least, most = {}, {}
	for axis = 1, 3 do
		local list = places[axis]
		table.sort(list)
		local from, to = list[math.max(1, #list // 20)], list[math.max(1, #list * 19 // 20)]
		least[axis], most[axis] = from - (to - from), to + (to - from)
	end
	local low, high = { math.huge, math.huge, math.huge }, { -math.huge, -math.huge, -math.huge }
	for _, part in visible do
		local size = part.Size
		if size.Magnitude <= limit then
			local c = { part.CFrame:GetComponents() }
			for axis = 1, 3 do
				if c[axis] < least[axis] or c[axis] > most[axis] then
					continue
				end
				local r = axis * 3
				local half = (
					math.abs(c[r + 1]) * size.X
					+ math.abs(c[r + 2]) * size.Y
					+ math.abs(c[r + 3]) * size.Z
				) / 2
				low[axis] = math.min(low[axis], c[axis] - half)
				high[axis] = math.max(high[axis], c[axis] + half)
			end
		end
	end
	local corners = {}
	for k = 0, 7 do
		table.insert(corners, {
			if k % 2 == 0 then low[1] else high[1],
			if k // 2 % 2 == 0 then low[2] else high[2],
			if k // 4 == 0 then low[3] else high[3],
		})
	end
	return corners
end

-- A camera that sees all of the corners.
local function around(corners: { { number } }, fieldOfView: number): View.Camera
	local center = {}
	for axis = 1, 3 do
		center[axis] = (corners[1][axis] + corners[8][axis]) / 2
	end
	local view = View.lookAt({ center[1] + 0.55, center[2] + 0.5, center[3] + 0.67 }, center, fieldOfView)
	local slope = math.tan(math.rad(fieldOfView) / 2) * 0.95
	local away = 4
	for _, corner in corners do
		local x, y, z = corner[1] - center[1], corner[2] - center[2], corner[3] - center[3]
		local function along(v: { number }): number
			return x * v[1] + y * v[2] + z * v[3]
		end
		local aside = math.max(math.abs(along(view.Right)) * height / width, math.abs(along(view.Up)))
		away = math.max(away, along(view.Back) + aside / slope)
	end
	for axis = 1, 3 do
		view.Position[axis] = center[axis] + view.Back[axis] * away
	end
	return view
end

local fov = values.fov and number("fov", 70)
local at, look = vector("at"), vector("look")
local saved = if flags.all or root ~= workspace then nil else workspace:FindFirstChildWhichIsA("Camera")
local camera
if at and look then
	camera = View.lookAt(at, look, fov or 70)
elseif at or look then
	fail("--at and --look go together")
elseif saved and saved.CFrame.Position.Magnitude < 1e6 then
	local c = { saved.CFrame:GetComponents() }
	camera = {
		Position = { c[1], c[2], c[3] },
		Right = { c[4], c[7], c[10] },
		Up = { c[5], c[8], c[11] },
		Back = { c[6], c[9], c[12] },
		FieldOfView = fov or saved.FieldOfView,
	}
else
	camera = around(everything(), fov or 70)
end
lap("read")

local picture = View.render(seen, seeThrough, shadows, settings, camera, {
	Width = width,
	Height = height,
	Passes = samples,
	Denoise = not flags.noisy,
	Exposure = values.exposure and number("exposure", 1),
})
buffer.readu8(picture.Pixels, 0)
lap("render")
fs.writeFile(names[2], png(picture.Pixels, width, height))
lap("write")

if values.list then
	local owner = table.create(seen.Triangles, 0)
	for k = 1, #visible do
		for t = seen.First[k], seen.First[k] + seen.Count[k] - 1 do
			owner[t + 1] = k
		end
	end
	local found: { [number]: { n: number, x0: number, y0: number, x1: number, y1: number } } = {}
	for y = 0, height - 1 do
		for x = 0, width - 1 do
			local t = buffer.readu32(picture.Triangles, (y * width + x) * 4)
			local k = owner[t + 1]
			if k then
				local entry = found[k]
				if not entry then
					entry = { n = 0, x0 = x, y0 = y, x1 = x, y1 = y }
					found[k] = entry
				end
				entry.n += 1
				entry.x0, entry.x1 = math.min(entry.x0, x), math.max(entry.x1, x)
				entry.y1 = y
			end
		end
	end
	local list = {}
	for k, entry in found do
		local part = visible[k]
		local p, color = part.CFrame.Position, part.Color
		table.insert(list, {
			part = part:GetFullName(),
			class = part.ClassName,
			pixels = entry.n,
			rectangle = { entry.x0, entry.y0, entry.x1, entry.y1 },
			position = { p.X, p.Y, p.Z },
			color = string.format("#%02x%02x%02x", color.R * 255 + 0.5, color.G * 255 + 0.5, color.B * 255 + 0.5),
		})
	end
	table.sort(list, function(a, b)
		return a.pixels > b.pixels
	end)
	fs.writeFile(values.list, serde.encode("json", list, true))
	lap("list")
end
local lights = #(settings.Lights or {})
print(`{#visible} parts, {seen.Triangles} triangles ({seen.Boxed} parts as their box), {lights} lights, {width}x{height}, {samples} samples, exposure {math.round(picture.Exposure * 100) / 100}`)
