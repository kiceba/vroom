-- Helpers with values of their own, for values.luau. No --@gpu here: the loops are elsewhere.
local Settings = require("./Settings")

local Noise = {}

local ORDER = table.create(256)
for i = 1, 256 do
	ORDER[i] = (i * 167 + 13) % 256
end
local GRADIENT = buffer.create(256 * 4)
for i = 0, 255 do
	buffer.writef32(GRADIENT, i * 4, math.sin(i))
end
local shape = { gain = 0.5, weights = { 1, 0.25, 0.125 } }
local seed = 3

local function order(i: number): number
	return ORDER[i % 256 + 1]
end

function Noise.at(x: number, y: number): number
	local a = order(x + order(y + seed))
	local g = buffer.readf32(GRADIENT, a * 4)
	return (g * shape.gain + shape.weights[x % 3 + 1]) * Settings.scale
end

function Noise.reseed(value: number)
	seed = value
end

-- Writes a buffer of its own module.
Noise.tally = buffer.create(40000 * 4)
local tally = Noise.tally
function Noise.mark(i: number)
	buffer.writeu32(tally, i * 4, i * 3 + seed)
end

return Noise
