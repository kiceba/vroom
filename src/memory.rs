//! Big Luau buffers that live on both sides. The Luau allocator takes its big blocks from here,
//! laid out so a buffer's bytes start on a page of their own. After a kernel writes a buffer its
//! pages become unreadable and the bytes stay on the GPU; the first touch from Luau faults and
//! brings them back. Pages the GPU only read become read-only until Luau writes them. So loops
//! that follow each other on the GPU move nothing.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::{Mutex, Once, OnceLock};

use anyhow::Result;

use crate::cuda::Cuda;

/// Blocks of at least this many bytes come from here.
pub const BIG: usize = 64 * 1024;
const PAGE: usize = 4096;
/// Luau's page and buffer headers (lua_Page, Buffer), which sit at the end of the page before the bytes.
const HEADER: usize = 72;
/// Page-locked memory stays below this, so the rest of the machine keeps working.
const PINNED_LIMIT: usize = 3 << 30;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Owner {
    /// Only the host has the bytes.
    Host,
    /// Both have them; the pages are read-only.
    Both,
    /// Only the GPU has them; the pages cannot be touched.
    Gpu,
}

struct Block {
    /// Bytes after the lead page, a whole number of pages.
    size: usize,
    owner: Owner,
    device: u64,
    pinned: bool,
    /// Bytes moved between host and GPU: the part Luau uses.
    used: usize,
    /// The last launch that needed it (see `begin`).
    launch: u64,
}

#[derive(Default)]
struct Heap {
    /// Counts launches.
    launch: u64,
    /// Every block by the address of its bytes.
    blocks: BTreeMap<usize, Block>,
    free: HashMap<usize, Vec<usize>>,
    pinned: usize,
}

static HEAP: Mutex<Option<Heap>> = Mutex::new(None);
pub static CUDA: OnceLock<Cuda> = OnceLock::new();

#[derive(Default, Clone, Copy)]
pub struct Counters {
    pub uploaded: usize,
    pub downloaded: usize,
}
static COUNTERS: Mutex<Counters> = Mutex::new(Counters { uploaded: 0, downloaded: 0 });

pub fn counters() -> Counters {
    *COUNTERS.lock().unwrap()
}

fn with<T>(f: impl FnOnce(&mut Heap) -> T) -> T {
    let mut heap = HEAP.lock().unwrap_or_else(|e| e.into_inner());
    f(heap.get_or_insert_default())
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(address: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
    fn VirtualProtect(address: *mut c_void, size: usize, protect: u32, old: *mut u32) -> i32;
    fn AddVectoredExceptionHandler(first: u32, handler: unsafe extern "system" fn(*mut Pointers) -> i32) -> *mut c_void;
}

const NO_ACCESS: u32 = 1;
const READ_ONLY: u32 = 2;
const READ_WRITE: u32 = 4;

#[repr(C)]
struct Record {
    code: u32,
    flags: u32,
    next: *mut Record,
    address: *mut c_void,
    count: u32,
    /// For an access violation: the kind of access (0 read, 1 write), then the address.
    information: [usize; 15],
}

#[repr(C)]
struct Pointers {
    record: *mut Record,
    context: *mut c_void,
}

unsafe extern "system" fn on_fault(pointers: *mut Pointers) -> i32 {
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    let record = unsafe { &*(*pointers).record };
    if record.code != 0xC000_0005 || record.count < 2 {
        return CONTINUE_SEARCH;
    }
    let (write, address) = (record.information[0] == 1, record.information[1]);
    // A fault while the heap is locked is not one of ours.
    let Ok(mut heap) = HEAP.try_lock() else { return CONTINUE_SEARCH };
    let Some(heap) = heap.as_mut() else { return CONTINUE_SEARCH };
    let Some((&at, block)) = heap.blocks.range_mut(..=address).next_back() else { return CONTINUE_SEARCH };
    if address >= at + block.size {
        return CONTINUE_SEARCH;
    }
    match block.owner {
        // Another thread has brought the bytes back meanwhile.
        Owner::Host => CONTINUE_EXECUTION,
        Owner::Both if !write => CONTINUE_EXECUTION,
        Owner::Both => {
            protect(at, block.size, READ_WRITE);
            block.owner = Owner::Host;
            CONTINUE_EXECUTION
        }
        Owner::Gpu => match bring_back(at, block) {
            Ok(()) => {
                if write {
                    block.owner = Owner::Host;
                } else {
                    protect(at, block.size, READ_ONLY);
                }
                CONTINUE_EXECUTION
            }
            Err(error) => {
                eprintln!("[gpu] reading a buffer back failed: {error:#}");
                CONTINUE_SEARCH
            }
        },
    }
}

fn protect(at: usize, size: usize, to: u32) {
    let mut old = 0;
    let done = unsafe { VirtualProtect(at as *mut c_void, size, to, &mut old) };
    assert!(done != 0, "VirtualProtect failed");
}

/// Copies a GPU-owned block to the host. Leaves it writable and owned by both.
fn bring_back(at: usize, block: &mut Block) -> Result<()> {
    let cuda = CUDA.get().unwrap();
    cuda.bind()?;
    protect(at, block.size, READ_WRITE);
    unsafe { cuda.download(at as *mut u8, block.device, block.used)? };
    COUNTERS.lock().unwrap().downloaded += block.used;
    block.owner = Owner::Both;
    Ok(())
}

/// Memory for a Luau block, or null.
pub unsafe extern "C" fn allocate(size: usize) -> *mut c_void {
    static WATCH: Once = Once::new();
    WATCH.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, on_fault);
    });
    // Sizes are rounded up to eight steps per power of two, so freed blocks fit again.
    let data = size - HEADER;
    let step = (data.next_power_of_two() / 16).max(PAGE);
    let data = data.div_ceil(step) * step;
    with(|heap| {
        if let Some(at) = heap.free.get_mut(&data).and_then(Vec::pop) {
            return (at - HEADER) as *mut c_void;
        }
        let base = unsafe { VirtualAlloc(std::ptr::null_mut(), data + PAGE, 0x3000, READ_WRITE) };
        if base.is_null() {
            return base;
        }
        let at = base as usize + PAGE;
        let block = Block { size: data, owner: Owner::Host, device: 0, pinned: false, used: 0, launch: 0 };
        heap.blocks.insert(at, block);
        (at - HEADER) as *mut c_void
    })
}

/// Gives a block back. Its pages, and its place on the GPU, are kept for the next one its size.
pub unsafe extern "C" fn release(ptr: *mut c_void) {
    with(|heap| {
        let at = ptr as usize + HEADER;
        let block = heap.blocks.get_mut(&at).expect("not a block of this heap");
        if block.owner != Owner::Host {
            protect(at, block.size, READ_WRITE);
            block.owner = Owner::Host;
        }
        heap.free.entry(block.size).or_default().push(at);
    });
}

/// Starts getting ready for a launch: what `to_device` gives from here on stays until the next.
pub fn begin() {
    with(|heap| heap.launch += 1);
}

/// The device address of a buffer's bytes, uploaded if the GPU does not have them (unless they are
/// all about to be overwritten: `fresh`). None when the buffer is not in this heap.
pub fn to_device(data: *mut u8, used: usize, writes: bool, fresh: bool) -> Result<Option<u64>> {
    let cuda = CUDA.get().unwrap();
    with(|heap| {
        let at = data as usize;
        if !heap.blocks.contains_key(&at) {
            return Ok(None);
        }
        let (idle, launch) = (heap.pinned, heap.launch);
        let block = heap.blocks.get_mut(&at).unwrap();
        block.launch = launch;
        if !block.pinned && idle + block.size <= PINNED_LIMIT && cuda.pin(data, block.size).is_ok() {
            block.pinned = true;
            heap.pinned += block.size;
        }
        if block.device == 0 {
            let size = block.size;
            let device = match cuda.alloc(size) {
                Ok(device) => device,
                Err(_) => {
                    cuda.wait()?;
                    drop_idle(heap, cuda)?;
                    cuda.alloc(size)?
                }
            };
            heap.blocks.get_mut(&at).unwrap().device = device;
        }
        let block = heap.blocks.get_mut(&at).unwrap();
        block.used = used;
        if block.owner == Owner::Host && !fresh {
            unsafe { cuda.upload(block.device, data, used)? };
            COUNTERS.lock().unwrap().uploaded += used;
            block.owner = Owner::Both;
            if !writes {
                protect(at, block.size, READ_ONLY);
            }
        }
        Ok(Some(block.device))
    })
}

/// Who has a buffer's bytes now.
pub fn owner(data: *mut u8) -> Owner {
    with(|heap| heap.blocks.get(&(data as usize)).map_or(Owner::Host, |block| block.owner))
}

/// After a kernel wrote a buffer: the host copy is old.
pub fn written(data: *mut u8) {
    with(|heap| {
        let at = data as usize;
        let block = heap.blocks.get_mut(&at).unwrap();
        if block.owner != Owner::Gpu {
            block.owner = Owner::Gpu;
            protect(at, block.size, NO_ACCESS);
        }
    });
}

/// Frees GPU memory that only copies what the host has and the coming launch does not need.
fn drop_idle(heap: &mut Heap, cuda: &Cuda) -> Result<()> {
    for (&at, block) in &mut heap.blocks {
        if block.device == 0 || block.owner == Owner::Gpu || block.launch == heap.launch {
            continue;
        }
        if block.owner == Owner::Both {
            protect(at, block.size, READ_WRITE);
            block.owner = Owner::Host;
        }
        cuda.free(block.device)?;
        block.device = 0;
    }
    Ok(())
}
