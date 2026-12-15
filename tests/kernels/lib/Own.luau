-- Puts its own Vector3 in place of the one of the runtime.
Vector3 = { new = function(x: number, y: number, z: number): string
	return `own {x} {y} {z}`
end }
return nil
