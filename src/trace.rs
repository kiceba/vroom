//! Ray tracing on the RT cores (OptiX), as the Luau global `gpu`:
//!
//! - `gpu.ready()`: whether there is a GPU that can.
//! - `gpu.scene(vertices, indices?)`: a scene from triangles. `vertices` holds f32 x, y, z;
//!   `indices` u32 triples (without it every three vertices are a triangle). Returns its number.
//! - `gpu.trace(scene, rays, hits, any?)`: answers every ray in `rays`. A ray is 8 f32: origin,
//!   shortest, direction, longest (distances count in direction lengths). A hit is 16 bytes: f32
//!   distance (-1: none), u32 triangle (from 0), f32 u, f32 v. With `any`, the first triangle
//!   found will do, which is faster and enough for shadows.
//! - `gpu.free(scene)`
//! - `gpu.denoise(picture, out, width, height, albedo?, normals?)`: takes the noise out of a traced
//!   picture with the model in the NVIDIA driver. All are f32 r, g, b per pixel, row by row; the
//!   colours of the surfaces and their normals (x, y, z in the world) keep their edges sharp.
//! - `gpu.wait()`: until the GPU has done everything, async loops too.
//!
//! The buffers are the same as everywhere: `--@gpu` loops that fill the rays and read the hits
//! hand them over without a copy.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};

use anyhow::{Result, bail};
use mlua::ffi::{self, lua_State};

use crate::memory;
use crate::runtime::{self, Lent};

#[cfg(optix)]
unsafe extern "C" {
    fn lg_optix_params_size() -> c_int;
    fn lg_optix_record_size() -> c_int;
    fn lg_optix_open(cuda: *mut c_void, code: *const u8, size: usize, log: *mut c_char, log_size: usize, records: *mut u8) -> c_int;
    fn lg_optix_sizes(vertices: u64, count: u32, indices: u64, triangles: u32, scratch: *mut usize, output: *mut usize) -> c_int;
    fn lg_optix_build(
        vertices: u64,
        count: u32,
        indices: u64,
        triangles: u32,
        scratch: u64,
        scratch_size: usize,
        output: u64,
        output_size: usize,
        scene: *mut u64,
    ) -> c_int;
    fn lg_optix_launch(params: u64, records: u64, count: u32) -> c_int;
    fn lg_optix_denoiser(
        width: u32,
        height: u32,
        albedo: c_int,
        normal: c_int,
        denoiser: *mut *mut c_void,
        state: *mut usize,
        scratch: *mut usize,
    ) -> c_int;
    fn lg_optix_denoiser_setup(
        denoiser: *mut c_void,
        width: u32,
        height: u32,
        state: u64,
        state_size: usize,
        scratch: u64,
        scratch_size: usize,
    ) -> c_int;
    fn lg_optix_denoiser_free(denoiser: *mut c_void) -> c_int;
    fn lg_optix_denoise(
        denoiser: *mut c_void,
        width: u32,
        height: u32,
        state: u64,
        state_size: usize,
        scratch: u64,
        scratch_size: usize,
        input: u64,
        output: u64,
        albedo: u64,
        normal: u64,
    ) -> c_int;
}

/// OptiX's limit on rays in one launch.
const MOST: usize = 1 << 30;
const RAY: usize = 32;
const HIT: usize = 16;
/// OptixRayFlags: stop at the first hit.
const ANY: u32 = 1 << 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    scene: u64,
    rays: u64,
    hits: u64,
    flags: u32,
    pad: u32,
}

struct Scene {
    handle: u64,
    memory: u64,
}

/// What it was made for, and its memory.
#[derive(Clone, Copy)]
struct Denoiser {
    kind: (u32, u32, bool, bool),
    made: *mut c_void,
    state: u64,
    state_size: usize,
    scratch: u64,
    scratch_size: usize,
}

struct State {
    denoiser: Option<Denoiser>,
    records: u64,
    params: u64,
    scenes: HashMap<u32, Scene>,
    made: u32,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

fn check(what: &str, code: c_int) -> Result<()> {
    if code != 0 {
        bail!("{what} failed with OptiX code {code}");
    }
    Ok(())
}

#[cfg(optix)]
impl State {
    fn open() -> Result<Self> {
        runtime::start()?;
        let cuda = memory::CUDA.get().unwrap();
        let optix = crate::optix_include().ok_or_else(|| anyhow::anyhow!("OptiX headers not found: run `vroom setup`"))?;
        let include = CString::new(format!("-I{}", optix.display()))?;
        let cuda_include = CString::new(format!("-I{}", cuda.include.display()))?;
        let options: [&CStr; 5] = [c"--gpu-architecture=compute_86", c"-std=c++17", c"--optix-ir", &include, &cuda_include];
        let code = cuda.compile(include_str!("trace.cu"), &options, true)?;
        unsafe {
            assert_eq!(lg_optix_params_size() as usize, size_of::<Params>());
            let mut records = vec![0u64; 3 * lg_optix_record_size() as usize / 8];
            let mut log = vec![0u8; 4096];
            let result = lg_optix_open(
                cuda.context(),
                code.as_ptr(),
                code.len(),
                log.as_mut_ptr().cast(),
                log.len(),
                records.as_mut_ptr().cast(),
            );
            if result != 0 {
                let log = CStr::from_bytes_until_nul(&log).map(|l| l.to_string_lossy().into_owned()).unwrap_or_default();
                bail!("OptiX did not start (code {result}): {log}");
            }
            let size = records.len() * 8;
            let on_device = cuda.alloc(size)?;
            cuda.upload(on_device, records.as_ptr().cast(), size)?;
            let params = cuda.alloc(size_of::<Params>())?;
            Ok(State { denoiser: None, records: on_device, params, scenes: HashMap::new(), made: 0 })
        }
    }

    fn scene(&mut self, vertices: (*mut u8, usize), indices: Option<(*mut u8, usize)>) -> Result<u32> {
        let cuda = memory::CUDA.get().unwrap();
        let count = vertices.1 / 12;
        let triangles = indices.map_or(count / 3, |i| i.1 / 12);
        if triangles == 0 {
            bail!("gpu.scene: no triangles");
        }
        if let Some((data, size)) = indices {
            // OptiX reads them unchecked.
            let list = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), size / 12 * 3) };
            if let Some(bad) = list.iter().find(|&&i| i as usize >= count) {
                bail!("gpu.scene: index {bad} is past the last vertex ({count} vertices)");
            }
        }
        memory::begin();
        let vertices = runtime::lend(vertices.0, vertices.1, false, false)?;
        let indices = indices.map(|(data, size)| runtime::lend(data, size, false, false)).transpose()?;
        let made = self.build(&vertices, count as u32, indices.as_ref(), triangles as u32);
        cuda.wait()?;
        for lent in [Some(vertices), indices].into_iter().flatten() {
            runtime::settle(lent)?;
        }
        self.made += 1;
        self.scenes.insert(self.made, made?);
        Ok(self.made)
    }

    fn build(&self, vertices: &Lent, count: u32, indices: Option<&Lent>, triangles: u32) -> Result<Scene> {
        let cuda = memory::CUDA.get().unwrap();
        let indices = indices.map_or(0, |i| i.device);
        let (mut scratch_size, mut size, mut handle) = (0, 0, 0);
        unsafe {
            check("sizing the scene", lg_optix_sizes(vertices.device, count, indices, triangles, &mut scratch_size, &mut size))?;
            let scratch = cuda.alloc(scratch_size)?;
            let memory = match cuda.alloc(size) {
                Ok(memory) => memory,
                Err(error) => {
                    cuda.free(scratch)?;
                    return Err(error);
                }
            };
            let result =
                lg_optix_build(vertices.device, count, indices, triangles, scratch, scratch_size, memory, size, &mut handle);
            cuda.wait()?;
            cuda.free(scratch)?;
            if result != 0 {
                cuda.free(memory)?;
            }
            check("building the scene", result)?;
            Ok(Scene { handle, memory })
        }
    }

    fn trace(&mut self, scene: u32, rays: (*mut u8, usize), hits: (*mut u8, usize), any: bool) -> Result<()> {
        let cuda = memory::CUDA.get().unwrap();
        let Some(scene) = self.scenes.get(&scene) else { bail!("gpu.trace: there is no scene {scene}") };
        let count = rays.1 / RAY;
        if count == 0 {
            return Ok(());
        }
        if count > MOST {
            bail!("gpu.trace: {count} rays at once, at most {MOST}");
        }
        if hits.1 < count * HIT {
            bail!("gpu.trace: the hits buffer holds {} hits, {count} rays", hits.1 / HIT);
        }
        if rays.0 == hits.0 {
            bail!("gpu.trace: rays and hits are the same buffer");
        }
        memory::begin();
        let rays = runtime::lend(rays.0, rays.1, false, false)?;
        let hits = runtime::lend(hits.0, hits.1, true, hits.1 == count * HIT)?;
        let params =
            Params { scene: scene.handle, rays: rays.device, hits: hits.device, flags: if any { ANY } else { 0 }, pad: 0 };
        unsafe {
            cuda.upload(self.params, (&raw const params).cast(), size_of::<Params>())?;
            let result = lg_optix_launch(self.params, self.records, count as u32);
            cuda.wait()?;
            runtime::settle(rays)?;
            runtime::settle(hits)?;
            check("tracing", result)
        }
    }
}

#[cfg(optix)]
impl State {
    fn denoiser(&mut self, kind: (u32, u32, bool, bool)) -> Result<Denoiser> {
        if let Some(kept) = self.denoiser {
            if kept.kind == kind {
                return Ok(kept);
            }
            self.denoiser = None;
            release(kept)?;
        }
        let cuda = memory::CUDA.get().unwrap();
        let (width, height, albedo, normal) = kind;
        let mut new = Denoiser { kind, made: std::ptr::null_mut(), state: 0, state_size: 0, scratch: 0, scratch_size: 0 };
        let made = (|| unsafe {
            let code = lg_optix_denoiser(
                width,
                height,
                albedo as c_int,
                normal as c_int,
                &mut new.made,
                &mut new.state_size,
                &mut new.scratch_size,
            );
            check("making the denoiser", code)?;
            new.state = cuda.alloc(new.state_size)?;
            new.scratch = cuda.alloc(new.scratch_size)?;
            let code =
                lg_optix_denoiser_setup(new.made, width, height, new.state, new.state_size, new.scratch, new.scratch_size);
            check("setting up the denoiser", code)
        })();
        if let Err(error) = made {
            release(new)?;
            return Err(error);
        }
        self.denoiser = Some(new);
        Ok(new)
    }

    fn denoise(&mut self, buffers: [Option<(*mut u8, usize)>; 4], width: u32, height: u32) -> Result<()> {
        let cuda = memory::CUDA.get().unwrap();
        let size = width as usize * height as usize * 12;
        if size == 0 || width > 16384 || height > 16384 {
            bail!("gpu.denoise: the picture is {width} x {height}; it can be 1 to 16384 each way");
        }
        let [Some(input), Some(output), albedo, normal] = buffers else { unreachable!() };
        for (name, buffer) in ["picture", "out", "albedo", "normals"].iter().zip(buffers) {
            if let Some((_, has)) = buffer.filter(|b| b.1 < size) {
                bail!("gpu.denoise: {name} holds {has} bytes; {width} x {height} pixels of 12 bytes are {size}");
            }
        }
        if [Some(input), albedo, normal].iter().flatten().any(|b| b.0 == output.0) {
            bail!("gpu.denoise: out is one of the other buffers");
        }
        let denoiser = self.denoiser((width, height, albedo.is_some(), normal.is_some()))?;
        memory::begin();
        let lend = |b: Option<(*mut u8, usize)>| b.map(|(data, size)| runtime::lend(data, size, false, false)).transpose();
        let (input, albedo, normal) = (lend(Some(input))?.unwrap(), lend(albedo)?, lend(normal)?);
        let output = runtime::lend(output.0, output.1, true, output.1 == size)?;
        let at = |lent: &Option<Lent>| lent.as_ref().map_or(0, |l| l.device);
        let result = unsafe {
            lg_optix_denoise(
                denoiser.made,
                width,
                height,
                denoiser.state,
                denoiser.state_size,
                denoiser.scratch,
                denoiser.scratch_size,
                input.device,
                output.device,
                at(&albedo),
                at(&normal),
            )
        };
        cuda.wait()?;
        for lent in [Some(input), Some(output), albedo, normal].into_iter().flatten() {
            runtime::settle(lent)?;
        }
        check("denoising", result)
    }
}

#[cfg(optix)]
fn release(denoiser: Denoiser) -> Result<()> {
    let cuda = memory::CUDA.get().unwrap();
    for memory in [denoiser.state, denoiser.scratch] {
        if memory != 0 {
            cuda.free(memory)?;
        }
    }
    if !denoiser.made.is_null() {
        check("ending the denoiser", unsafe { lg_optix_denoiser_free(denoiser.made) })?;
    }
    Ok(())
}

#[cfg(not(optix))]
impl State {
    fn denoise(&mut self, _: [Option<(*mut u8, usize)>; 4], _: u32, _: u32) -> Result<()> {
        unreachable!()
    }
    fn open() -> Result<Self> {
        bail!("built without the OptiX headers")
    }
    fn scene(&mut self, _: (*mut u8, usize), _: Option<(*mut u8, usize)>) -> Result<u32> {
        unreachable!()
    }
    fn trace(&mut self, _: u32, _: (*mut u8, usize), _: (*mut u8, usize), _: bool) -> Result<()> {
        unreachable!()
    }
}

fn with<T>(f: impl FnOnce(&mut State) -> Result<T>) -> Result<T> {
    STATE.with_borrow_mut(|state| {
        if state.is_none() {
            *state = Some(State::open()?);
        }
        f(state.as_mut().unwrap())
    })
}

unsafe fn buffer(state: *mut lua_State, index: c_int, what: &str) -> Result<(*mut u8, usize)> {
    unsafe {
        if ffi::lua_type(state, index) != ffi::LUA_TBUFFER {
            bail!("{what} must be a buffer");
        }
        let mut size = 0;
        let data = ffi::lua_tobuffer(state, index, &mut size);
        Ok((data.cast(), size))
    }
}

unsafe fn number(state: *mut lua_State, index: c_int) -> Result<u32> {
    unsafe {
        if ffi::lua_type(state, index) != ffi::LUA_TNUMBER {
            bail!("the scene must be what gpu.scene gave");
        }
        Ok(ffi::lua_tonumber(state, index) as u32)
    }
}

/// Raises an error or leaves the stack as it is.
unsafe fn raise<T: Copy>(state: *mut lua_State, result: Result<T>) -> T {
    let error = match result {
        Ok(value) => return value,
        Err(error) => error,
    };
    unsafe {
        {
            let text = format!("{error:#}");
            ffi::lua_pushlstring(state, text.as_ptr().cast(), text.len());
            drop(error);
        }
        ffi::lua_error(state)
    }
}

unsafe extern "C-unwind" fn ready_call(state: *mut lua_State) -> c_int {
    let ready = match with(|_| Ok(())) {
        Ok(()) => true,
        Err(error) => {
            if crate::setting_os("_STATS").is_some() {
                eprintln!("[gpu] no ray tracing: {error:#}");
            }
            false
        }
    };
    unsafe { ffi::lua_pushboolean(state, ready as c_int) };
    1
}

unsafe extern "C-unwind" fn scene_call(state: *mut lua_State) -> c_int {
    unsafe {
        let result = buffer(state, 1, "gpu.scene: vertices").and_then(|vertices| {
            let indices = if ffi::lua_isnoneornil(state, 2) != 0 { None } else { Some(buffer(state, 2, "gpu.scene: indices")?) };
            with(|s| s.scene(vertices, indices))
        });
        let scene = raise(state, result);
        ffi::lua_pushnumber(state, scene as f64);
    }
    1
}

unsafe extern "C-unwind" fn trace_call(state: *mut lua_State) -> c_int {
    unsafe {
        let result = number(state, 1).and_then(|scene| {
            let rays = buffer(state, 2, "gpu.trace: rays")?;
            let hits = buffer(state, 3, "gpu.trace: hits")?;
            let any = ffi::lua_toboolean(state, 4) != 0;
            with(|s| s.trace(scene, rays, hits, any))
        });
        raise(state, result);
    }
    0
}

unsafe extern "C-unwind" fn denoise_call(state: *mut lua_State) -> c_int {
    unsafe {
        let result = (|| {
            let mut buffers = [None; 4];
            for (slot, (index, name)) in [(1, "picture"), (2, "out"), (5, "albedo"), (6, "normals")].into_iter().enumerate() {
                if slot < 2 || ffi::lua_isnoneornil(state, index) == 0 {
                    buffers[slot] = Some(buffer(state, index, &format!("gpu.denoise: {name}"))?);
                }
            }
            let mut sides = [0; 2];
            for (side, index) in sides.iter_mut().zip([3, 4]) {
                if ffi::lua_type(state, index) != ffi::LUA_TNUMBER {
                    bail!("gpu.denoise: width and height must be numbers");
                }
                *side = ffi::lua_tonumber(state, index) as u32;
            }
            with(|s| s.denoise(buffers, sides[0], sides[1]))
        })();
        raise(state, result);
    }
    0
}

unsafe extern "C-unwind" fn free_call(state: *mut lua_State) -> c_int {
    unsafe {
        let result = number(state, 1).and_then(|scene| {
            with(|s| {
                if let Some(scene) = s.scenes.remove(&scene) {
                    memory::CUDA.get().unwrap().free(scene.memory)?;
                }
                Ok(())
            })
        });
        raise(state, result);
    }
    0
}

pub fn install(lua: &mlua::Lua) -> mlua::Result<()> {
    if crate::setting("").is_ok_and(|v| v == "off" || v == "0") {
        return Ok(());
    }
    let gpu = lua.create_table()?;
    unsafe {
        gpu.set("ready", lua.create_c_function(ready_call)?)?;
        gpu.set("scene", lua.create_c_function(scene_call)?)?;
        gpu.set("trace", lua.create_c_function(trace_call)?)?;
        gpu.set("denoise", lua.create_c_function(denoise_call)?)?;
        gpu.set("free", lua.create_c_function(free_call)?)?;
        gpu.set("wait", lua.create_c_function(runtime::wait_call)?)?;
    }
    lua.globals().set("gpu", gpu)
}
