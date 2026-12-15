--!strict
--!native
--!optimize 2
-- Packs the light of faces into square pages.

local Place = require("./Place")

local Pages = {}

export type Spot = { Page: number, X: number, Y: number }

-- Texels round every face, repeating its edge, so filtering does not mix neighbours.
local PAD = 2

-- A place for every face (in the order of `faces`), and how many pages that takes.
function Pages.pack(faces: { Place.Face }, size: number): ({ Spot }, number)
	local order = table.create(#faces)
	for i = 1, #faces do
		table.insert(order, i)
	end
	table.sort(order, function(a, b)
		local fa, fb = faces[a], faces[b]
		if fa.Height ~= fb.Height then
			return fa.Height > fb.Height
		end
		return a < b
	end)
	local spots: { Spot } = table.create(#faces) :: any
	local shelves: { { Page: number, X: number, Y: number, Height: number } } = {}
	-- How far down each page is taken.
	local used: { number } = {}
	for _, index in order do
		local face = faces[index]
		local w, h = face.Width + PAD * 2, face.Height + PAD * 2
		assert(w <= size and h <= size, "face larger than a page")
		local shelf = nil
		-- Shelves get lower as faces do: the last ones waste the least height.
		for k = #shelves, math.max(1, #shelves - 64), -1 do
			local candidate = shelves[k]
			if candidate.Height >= h and candidate.X + w <= size then
				shelf = candidate
				break
			end
		end
		if not shelf then
			local page = nil
			for k, taken in used do
				if taken + h <= size then
					page = k
					break
				end
			end
			if not page then
				table.insert(used, 0)
				page = #used
			end
			assert(page)
			shelf = { Page = page, X = 0, Y = used[page], Height = h }
			used[page] += h
			table.insert(shelves, shelf :: any)
		end
		assert(shelf)
		spots[index] = { Page = shelf.Page, X = shelf.X + PAD, Y = shelf.Y + PAD }
		shelf.X += w
	end
	return spots, #used
end

-- Light (f32 r, g, b per texel) of the faces as RGBA pages. Overlay: black, as see-through as the
-- light is bright, to lay over a surface. Otherwise half the light, opaque.
function Pages.draw(light: buffer, faces: { Place.Face }, spots: { Spot }, count: number, size: number, overlay: boolean): { buffer }
	local pages = {}
	for _ = 1, count do
		local page = buffer.create(size * size * 4)
		if not overlay then
			buffer.fill(page, 0, 255)
		end
		table.insert(pages, page)
	end
	for index, face in faces do
		local spot = spots[index]
		local page = pages[spot.Page]
		local width, height = face.Width, face.Height
		for y = -PAD, height + PAD - 1 do
			local row = face.First + math.clamp(y, 0, height - 1) * width
			local o = ((spot.Y + y) * size + spot.X - PAD) * 4
			for x = -PAD, width + PAD - 1 do
				local i = (row + math.clamp(x, 0, width - 1)) * 12
				local r, g, b = buffer.readf32(light, i), buffer.readf32(light, i + 4), buffer.readf32(light, i + 8)
				local pixel
				if overlay then
					local dark = 1 - math.clamp(r * 0.2126 + g * 0.7152 + b * 0.0722, 0, 1)
					pixel = math.round(dark * 255) * 0x1000000
				else
					pixel = math.round(math.clamp(r * 127.5, 0, 255))
						+ math.round(math.clamp(g * 127.5, 0, 255)) * 0x100
						+ math.round(math.clamp(b * 127.5, 0, 255)) * 0x10000
						+ 0xFF000000
				end
				buffer.writeu32(page, o, pixel)
				o += 4
			end
		end
	end
	return pages
end

return table.freeze(Pages)
