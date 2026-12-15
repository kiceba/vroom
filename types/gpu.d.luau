-- Types of Vroom's `gpu` global, for luau-lsp (`vroom setup` installs this file). It is nil in other
-- runtimes (Studio, Lune), so check `if gpu and gpu.ready() then`.

type VroomScene = number

declare gpu: {
	-- Whether ray tracing works on this machine.
	ready: () -> boolean,
	-- Triangles to trace against: f32 x, y, z per vertex; u32 indices, every three a triangle.
	scene: (vertices: buffer, indices: buffer?) -> VroomScene,
	-- Rays are 32 bytes (f32 origin, tmin, direction, tmax); hits 16 bytes (f32 t, -1 for a miss;
	-- u32 triangle; f32 u, v). `any` stops at the first hit found.
	trace: (scene: VroomScene, rays: buffer, hits: buffer, any: boolean?) -> (),
	free: (scene: VroomScene) -> (),
	-- The NVIDIA driver's denoiser. All buffers f32 r, g, b (x, y, z) per pixel.
	denoise: (picture: buffer, out: buffer, width: number, height: number, albedo: buffer?, normals: buffer?) -> (),
	-- Waits for every `--@gpu async` loop.
	wait: () -> (),
}?
