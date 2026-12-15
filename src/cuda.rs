//! Minimal CUDA driver + NVRTC binding, loaded at run time (nothing is linked, so the binary
//! still starts on a machine without an NVIDIA GPU).

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use libloading::Library;

type Res = c_int;
type Handle = *mut c_void;

/// One kernel argument. Every kind is 8 bytes wide on the device side.
#[derive(Clone, Copy)]
pub enum Arg {
    Ptr(u64),
    I64(i64),
    F64(f64),
}

pub struct Cuda {
    driver: Library,
    /// Kept loaded: NVRTC opens it by name, which only finds it once it is in the process.
    _builtins: Option<Library>,
    nvrtc: Library,
    cache: PathBuf,
    /// CUDA's own headers, which the OptiX ones need.
    pub include: PathBuf,
    context: usize,
}

macro_rules! call {
    ($lib:expr, $name:literal, ($($ty:ty),*), ($($arg:expr),*)) => {{
        let f: libloading::Symbol<unsafe extern "C" fn($($ty),*) -> Res> = unsafe { $lib.get($name)? };
        unsafe { f($($arg),*) }
    }};
}

macro_rules! cu {
    ($self:expr, $name:literal, ($($ty:ty),*), ($($arg:expr),*)) => {{
        let code = call!($self.driver, $name, ($($ty),*), ($($arg),*));
        if code != 0 {
            bail!("CUDA {} failed with code {code}", String::from_utf8_lossy($name));
        }
    }};
}

/// nvrtc64_*.dll, from VROOM_NVRTC, where `vroom setup` put it, or a .cuda-venv folder beside or
/// above the executable or the working directory.
fn find_nvrtc() -> Result<PathBuf> {
    if let Ok(path) = crate::setting("_NVRTC") {
        return Ok(path.into());
    }
    let mut starts = vec![crate::home().join("cuda")];
    if let Ok(exe) = std::env::current_exe() {
        starts.push(exe);
    }
    starts.push(std::env::current_dir()?);
    for start in starts {
        for dir in start.ancestors() {
            for bin in [dir.join(".cuda-venv/Lib/site-packages/nvidia/cu13/bin/x86_64"), dir.join("nvidia/cu13/bin/x86_64")] {
                let Ok(entries) = std::fs::read_dir(&bin) else { continue };
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().to_lowercase();
                    if name.starts_with("nvrtc64") && name.ends_with(".dll") {
                        return Ok(entry.path());
                    }
                }
            }
        }
    }
    Err(anyhow!("NVRTC not found: run `vroom setup`, or set VROOM_NVRTC to nvrtc64_*.dll"))
}

/// Loads a DLL so that its own folder is searched for the DLLs it needs (nvrtc-builtins).
fn load(path: &Path) -> Result<Library> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{LOAD_WITH_ALTERED_SEARCH_PATH, Library as Win};
        let lib = unsafe { Win::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH) };
        Ok(lib.with_context(|| format!("loading {}", path.display()))?.into())
    }
    #[cfg(not(windows))]
    Ok(unsafe { Library::new(path)? })
}

impl Cuda {
    pub fn new() -> Result<Self> {
        let driver = load(Path::new("nvcuda.dll"))?;
        let path = find_nvrtc()?;
        let builtins = std::fs::read_dir(path.parent().unwrap_or(Path::new(".")))?
            .flatten()
            .find(|entry| entry.file_name().to_string_lossy().starts_with("nvrtc-builtins"))
            .and_then(|entry| load(&entry.path()).ok());
        let nvrtc = load(&path)?;
        let cache = std::env::temp_dir().join("vroom-cache");
        std::fs::create_dir_all(&cache)?;
        let include = path.ancestors().nth(3).unwrap_or(Path::new(".")).join("include");
        let mut this = Cuda { driver, _builtins: builtins, nvrtc, cache, include, context: 0 };
        cu!(this, b"cuInit", (c_uint), (0));
        let mut device: c_int = 0;
        cu!(this, b"cuDeviceGet", (*mut c_int, c_int), (&mut device, 0));
        let mut context: Handle = std::ptr::null_mut();
        cu!(this, b"cuDevicePrimaryCtxRetain", (*mut Handle, c_int), (&mut context, device));
        this.context = context as usize;
        this.bind()?;
        Ok(this)
    }

    /// Lets the calling thread use CUDA.
    pub fn bind(&self) -> Result<()> {
        cu!(self, b"cuCtxSetCurrent", (Handle), (self.context as Handle));
        Ok(())
    }

    /// Page-locks host memory, so transfers run at full speed.
    pub fn pin(&self, data: *mut u8, size: usize) -> Result<()> {
        cu!(self, b"cuMemHostRegister_v2", (*mut u8, usize, c_uint), (data, size, 0));
        Ok(())
    }

    /// PTX for a kernel source.
    fn ptx(&self, source: &str, fast: bool) -> Result<Vec<u8>> {
        // No fused multiply-add unless asked for: it rounds once where Luau rounds twice.
        let options = [c"--gpu-architecture=compute_86", if fast { c"-fmad=true" } else { c"-fmad=false" }, c"-std=c++17"];
        self.compile(source, &options, false)
    }

    /// The driver context, for OptiX.
    pub fn context(&self) -> *mut c_void {
        self.context as Handle
    }

    /// PTX (or OptiX IR) for a source, kept on disk by the hash of source and options.
    pub fn compile(&self, source: &str, options: &[&CStr], optix: bool) -> Result<Vec<u8>> {
        let mut hasher = DefaultHasher::new();
        (source, options, optix, env!("CARGO_PKG_VERSION")).hash(&mut hasher);
        let file = self.cache.join(format!("{:016x}.{}", hasher.finish(), if optix { "optixir" } else { "ptx" }));
        if let Ok(made) = std::fs::read(&file)
            && (optix || made.ends_with(&[0]))
        {
            return Ok(made);
        }
        let text = CString::new(source)?;
        let mut program: Handle = std::ptr::null_mut();
        let code = call!(
            self.nvrtc,
            b"nvrtcCreateProgram",
            (*mut Handle, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char),
            (&mut program, text.as_ptr(), c"kernel.cu".as_ptr(), 0, std::ptr::null(), std::ptr::null())
        );
        if code != 0 {
            bail!("nvrtcCreateProgram failed with code {code}");
        }
        let options: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
        let code = call!(
            self.nvrtc,
            b"nvrtcCompileProgram",
            (Handle, c_int, *const *const c_char),
            (program, options.len() as c_int, options.as_ptr())
        );
        if code != 0 {
            let mut size = 0usize;
            call!(self.nvrtc, b"nvrtcGetProgramLogSize", (Handle, *mut usize), (program, &mut size));
            let mut log = vec![0u8; size.max(1)];
            call!(self.nvrtc, b"nvrtcGetProgramLog", (Handle, *mut u8), (program, log.as_mut_ptr()));
            bail!("kernel did not compile:\n{}", String::from_utf8_lossy(&log));
        }
        let mut size = 0usize;
        let code;
        let mut made;
        if optix {
            call!(self.nvrtc, b"nvrtcGetOptiXIRSize", (Handle, *mut usize), (program, &mut size));
            made = vec![0u8; size];
            code = call!(self.nvrtc, b"nvrtcGetOptiXIR", (Handle, *mut u8), (program, made.as_mut_ptr()));
        } else {
            call!(self.nvrtc, b"nvrtcGetPTXSize", (Handle, *mut usize), (program, &mut size));
            made = vec![0u8; size];
            code = call!(self.nvrtc, b"nvrtcGetPTX", (Handle, *mut u8), (program, made.as_mut_ptr()));
        }
        call!(self.nvrtc, b"nvrtcDestroyProgram", (*mut Handle), (&mut program));
        if code != 0 {
            bail!("reading the compiled kernel failed with code {code}");
        }
        std::fs::write(file, &made).ok();
        Ok(made)
    }

    /// Compiles `source` and returns its kernel called `kernel` (kept loaded for good).
    pub fn kernel(&self, source: &str, fast: bool) -> Result<usize> {
        let ptx = self.ptx(source, fast)?;
        let mut module: Handle = std::ptr::null_mut();
        cu!(
            self,
            b"cuModuleLoadDataEx",
            (*mut Handle, *const c_void, c_uint, *mut c_int, *mut Handle),
            (&mut module, ptx.as_ptr().cast(), 0, std::ptr::null_mut(), std::ptr::null_mut())
        );
        let mut function: Handle = std::ptr::null_mut();
        cu!(
            self,
            b"cuModuleGetFunction",
            (*mut Handle, Handle, *const c_char),
            (&mut function, module, c"kernel".as_ptr())
        );
        Ok(function as usize)
    }

    pub fn alloc(&self, size: usize) -> Result<u64> {
        let mut ptr = 0u64;
        cu!(self, b"cuMemAlloc_v2", (*mut u64, usize), (&mut ptr, size.max(8)));
        Ok(ptr)
    }

    pub fn free(&self, ptr: u64) -> Result<()> {
        cu!(self, b"cuMemFree_v2", (u64), (ptr));
        Ok(())
    }

    /// # Safety
    /// `from` must be readable for `size` bytes.
    pub unsafe fn upload(&self, to: u64, from: *const u8, size: usize) -> Result<()> {
        if size > 0 {
            cu!(self, b"cuMemcpyHtoD_v2", (u64, *const u8, usize), (to, from, size));
        }
        Ok(())
    }

    /// # Safety
    /// `to` must be writable for `size` bytes.
    pub unsafe fn download(&self, to: *mut u8, from: u64, size: usize) -> Result<()> {
        if size > 0 {
            cu!(self, b"cuMemcpyDtoH_v2", (*mut u8, u64, usize), (to, from, size));
        }
        Ok(())
    }

    pub fn zero(&self, at: u64, size: usize) -> Result<()> {
        cu!(self, b"cuMemsetD8_v2", (u64, u8, usize), (at, 0, size));
        Ok(())
    }

    /// Starts a kernel over `count` iterations, after everything started before.
    pub fn launch(&self, function: usize, count: i64, args: &[Arg]) -> Result<()> {
        const GROUP: i64 = 256;
        let groups = c_uint::try_from((count + GROUP - 1) / GROUP).context("too many iterations")?;
        let values: Vec<u64> = args
            .iter()
            .map(|arg| match *arg {
                Arg::Ptr(p) => p,
                Arg::I64(i) => i as u64,
                Arg::F64(f) => f.to_bits(),
            })
            .collect();
        let mut pointers: Vec<*const u64> = values.iter().map(|v| v as *const u64).collect();
        cu!(
            self,
            b"cuLaunchKernel",
            (Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *const u64, *mut Handle),
            (
                function as Handle,
                groups,
                1,
                1,
                GROUP as c_uint,
                1,
                1,
                0,
                std::ptr::null_mut(),
                pointers.as_mut_ptr(),
                std::ptr::null_mut()
            )
        );
        Ok(())
    }

    pub fn wait(&self) -> Result<()> {
        cu!(self, b"cuCtxSynchronize", (), ());
        Ok(())
    }
}
