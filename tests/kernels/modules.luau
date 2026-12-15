-- Modules the runtime has to leave as they are.
require("./lib/Own")
print(Vector3.new(1, 2, 3))
print(require("./lib/Typed").run(2.5))
-- A module that does not load fails each time it is required, and nothing waits for it.
for _ = 1, 2 do
	print((pcall(require, "./lib/Broken")))
end
