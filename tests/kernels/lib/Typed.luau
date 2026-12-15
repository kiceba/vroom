-- Locals with a type and no value, which functions use: what is put after them must go after the type.
type Entry = { n: number }
local later: (entry: Entry) -> boolean
local count: number
local one: { [string]: Entry }, two: number?
local Typed = {}
function Typed.run(n: number): (number, boolean)
	count = math.floor(n)
	one, two = { a = { n = 1 } }, 2
	return count + one.a.n + (two :: number), later({ n = 1 })
end
function later(entry: Entry): boolean
	return entry.n == 1
end
return Typed
