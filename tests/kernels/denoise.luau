-- gpu.denoise: a noisy ramp comes out closer to the ramp, and wrong calls are refused.
if not gpu or not gpu.ready() then
	print("no ray tracing here")
	return
end
local W, H = 256, 128
local state = 1
local function noise(): number
	state = (state * 48271) % 2147483647
	return state / 2147483647
end
local clean, noisy, out = buffer.create(W * H * 12), buffer.create(W * H * 12), buffer.create(W * H * 12)
for i = 0, W * H * 3 - 1 do
	local v = (i // 3 % W) / W
	buffer.writef32(clean, i * 4, v)
	buffer.writef32(noisy, i * 4, v * 2 * noise())
end
local function off(b: buffer): number
	local sum = 0
	for i = 0, W * H * 3 - 1 do
		sum += (buffer.readf32(b, i * 4) - buffer.readf32(clean, i * 4)) ^ 2
	end
	return math.sqrt(sum / (W * H * 3))
end
gpu.denoise(noisy, out, W, H)
print("plain", off(out) < off(noisy) / 4)
gpu.denoise(noisy, out, W, H, clean)
print("with colours", off(out) < off(noisy) / 4)
gpu.denoise(noisy, out, W, H, clean, clean)
print("with normals", off(out) < off(noisy) / 4)
-- What a loop wrote on the GPU is what it reads.
--@gpu
for i = 0, W * H * 3 - 1 do
	buffer.writef32(noisy, i * 4, buffer.readf32(clean, i * 4))
end
gpu.denoise(noisy, out, W, H)
print("after a loop", off(out) < 0.05)
for name, call in
	{
		small = function()
			gpu.denoise(noisy, out, W, H + 1)
		end,
		none = function()
			gpu.denoise(noisy, out, 0, H)
		end,
		same = function()
			gpu.denoise(noisy, noisy, W, H)
		end,
		nan = function()
			gpu.denoise(noisy, out, 0 / 0, H)
		end,
		negative = function()
			gpu.denoise(noisy, out, -4, H)
		end,
		guide = function()
			gpu.denoise(noisy, out, W, H, buffer.create(8))
		end,
		kind = function()
			gpu.denoise(noisy, out, W, H, 5)
		end,
	}
do
	print(name, (pcall(call)))
end
