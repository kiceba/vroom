-- Bakes the light of a saved place (.rbxl, .rbxlx) on the GPU, without Studio.
--
--   lune run tools/bake/bake.luau PLACE OUT_FOLDER [options]
--
--   --density 2       texels per stud
--   --largest 512     largest side of a face, in texels
--   --sky 64          rays per texel to the sky, and how far they look (--distance 24)
--   --sun 16          rays per texel to the sun
--   --bounce          one bounce of light
--   --occlusion       only how open to the sky each texel is
--   --light           pages hold the light itself (half of it, so 127.5 is unchanged: for a
--                     HardLight blend) instead of black that darkens what is under it
--
-- Writes page1.png... and faces.json: for every face, its part, page and rectangle. Baked: the
-- anchored blocks, wedges, cylinders and balls. MeshParts and unions cast shadows with their
-- collision shape but get none (a place file does not hold their texture layout), and terrain
-- does neither.

local fs = require("@lune/fs")
local process = require("@lune/process")
local roblox = require("@lune/roblox")
local serde = require("@lune/serde")

local Lightbake = require("../lightbake/Lightbake")
local Pages = require("./Pages")
local Place = require("./Place")
local png = require("../image/png")

local PAGE = 1024

if not gpu or not gpu.ready() then
	print("This needs the luaugpu runtime with ray tracing.")
	process.exit(1)
end

local names, flags = {}, {}
local NUMBERS = { density = 2, largest = 512, sky = 64, distance = 24, sun = 16 }
local SWITCHES = { bounce = true, occlusion = true, light = true }
local i = 1
while i <= #process.args do
	local argument = process.args[i]
	local name = string.match(argument, "^%-%-(%a+)$")
	if not name then
		table.insert(names, argument)
	elseif SWITCHES[name] then
		flags[name] = true
	elseif NUMBERS[name] then
		i += 1
		local value = tonumber(process.args[i])
		if not value or value <= 0 then
			print(`--{name} needs a number above 0`)
			process.exit(1)
		end
		NUMBERS[name] = value
	else
		print(`what is {argument}?`)
		process.exit(1)
	end
	i += 1
end
if #names ~= 2 then
	print("lune run tools/bake/bake.luau PLACE OUT_FOLDER [options]: see the top of the file")
	process.exit(1)
end

local started = os.clock()
local function lap(what: string)
	local now = os.clock()
	print(string.format("%-16s %7.0f ms", what, (now - started) * 1000))
	started = now
end

local place = roblox.deserializePlace(fs.readFile(names[1]))
lap("open")
local read = Place.read(place, {
	Density = NUMBERS.density,
	Largest = math.min(NUMBERS.largest // 1, PAGE - 4),
	Occlusion = flags.occlusion == true,
	Bounce = flags.bounce == true,
	SunSamples = NUMBERS.sun // 1,
	SkySamples = NUMBERS.sky // 1,
	SkyDistance = NUMBERS.distance,
})
lap("read")
if read.Points == 0 then
	print("no anchored parts to bake")
	process.exit(0)
end
if read.Scene.Triangles == 0 then
	print("nothing casts shadows")
	process.exit(0)
end
local points = Place.points(read)
lap("points")
local light = Lightbake.bake(read.Scene, points, read.Settings)
-- The light arrives here when it is read.
buffer.readf32(light, 0)
lap("light")
local spots, count = Pages.pack(read.Faces, PAGE)
local pages = Pages.draw(light, read.Faces, spots, count, PAGE, not flags.light)
lap("pages")
fs.writeDir(names[2])
for k, page in pages do
	fs.writeFile(`{names[2]}/page{k}.png`, png(page, PAGE, PAGE))
end
local list = {}
for k, face in read.Faces do
	local spot = spots[k]
	table.insert(list, {
		part = face.Part:GetFullName(),
		face = face.Name,
		page = spot.Page,
		x = spot.X,
		y = spot.Y,
		w = face.Width,
		h = face.Height,
	})
end
fs.writeFile(`{names[2]}/faces.json`, serde.encode("json", { page = PAGE, pages = count, faces = list }))
lap("write")
print(
	`{read.Receivers} parts, {#read.Faces} faces, {read.Points} texels, {count} pages; `
		.. `{read.Casters} parts cast shadows, {read.Scene.Triangles} triangles, {read.Scene.Boxed} parts as their box; `
		.. `{#(read.Settings.Lights or {})} lights`
)
