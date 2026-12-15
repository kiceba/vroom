//! A sampling profiler for scripts (LUAUGPU_PROFILE=1, or a file for the collapsed stacks that
//! flame graph tools read). A thread asks for a sample every millisecond; Luau takes it at the
//! next loop or call, so a script that is not being sampled pays nothing.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use mlua::ffi::{self, lua_State};

#[derive(Default)]
struct Samples {
    total: u64,
    stacks: HashMap<String, u64>,
    lines: HashMap<(String, i32), u64>,
}

static SAMPLES: Mutex<Option<Samples>> = Mutex::new(None);
static TARGET: OnceLock<String> = OnceLock::new();

unsafe extern "C-unwind" fn sample(state: *mut lua_State, gc: c_int) {
    unsafe {
        (*ffi::lua_callbacks(state)).interrupt = None;
        let mut samples = SAMPLES.lock().unwrap();
        let samples = samples.get_or_insert_default();
        samples.total += 1;
        let mut frames = vec![];
        let mut level = 0;
        let mut info: ffi::lua_Debug = std::mem::zeroed();
        while ffi::lua_getinfo(state, level, c"snl".as_ptr(), &mut info) != 0 {
            let read = |p: *const c_char| if p.is_null() { "".into() } else { CStr::from_ptr(p).to_string_lossy() };
            let source = read(info.short_src);
            let file = source.rsplit(['/', '\\']).next().unwrap_or("").to_string();
            let name = read(info.name);
            let name = if name.is_empty() { "?" } else { &name };
            if level == 0 && info.currentline > 0 {
                *samples.lines.entry((file.clone(), info.currentline)).or_default() += 1;
            }
            frames.push(format!("{name} {file}:{}", info.linedefined));
            level += 1;
        }
        if gc >= 0 {
            frames.insert(0, "(garbage collection)".into());
        }
        frames.reverse();
        *samples.stacks.entry(frames.join(";")).or_default() += 1;
    }
}

struct Shared(AtomicPtr<ffi::lua_Callbacks>);
static CALLBACKS: Shared = Shared(AtomicPtr::new(std::ptr::null_mut()));

pub fn start(lua: &mlua::Lua) -> mlua::Result<()> {
    let Ok(target) = std::env::var("LUAUGPU_PROFILE") else { return Ok(()) };
    if TARGET.set(target).is_err() {
        return Ok(());
    }
    unsafe {
        lua.exec_raw::<()>((), |state| {
            CALLBACKS.0.store(ffi::lua_callbacks(state), Ordering::Release);
        })?;
    }
    std::thread::spawn(|| {
        loop {
            std::thread::sleep(Duration::from_millis(1));
            let callbacks = CALLBACKS.0.load(Ordering::Acquire);
            if callbacks.is_null() {
                return;
            }
            // A pointer-sized store the interpreter reads on its own thread, as Luau's own
            // command line profiler does it.
            unsafe { std::ptr::write_volatile(&raw mut (*callbacks).interrupt, Some(sample)) };
        }
    });
    Ok(())
}

pub fn report() {
    CALLBACKS.0.store(std::ptr::null_mut(), Ordering::Release);
    let Some(target) = TARGET.get() else { return };
    let samples = SAMPLES.lock().unwrap().take().unwrap_or_default();
    if target.contains('.') {
        let mut text = String::new();
        for (stack, count) in &samples.stacks {
            text.push_str(&format!("{stack} {count}\n"));
        }
        std::fs::write(target, text).ok();
    }
    let (mut own, mut within) = (HashMap::<&str, u64>::new(), HashMap::<&str, u64>::new());
    for (stack, count) in &samples.stacks {
        let mut seen = vec![];
        for frame in stack.split(';') {
            if !seen.contains(&frame) {
                seen.push(frame);
                *within.entry(frame).or_default() += count;
            }
        }
        *own.entry(stack.rsplit(';').next().unwrap()).or_default() += count;
    }
    let share = |n: u64| n as f64 * 100.0 / samples.total.max(1) as f64;
    let top = |map: HashMap<&str, u64>| {
        let mut list: Vec<_> = map.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        list.sort_by(|a, b| b.1.cmp(&a.1));
        list.truncate(18);
        list
    };
    eprintln!("[profile] {} samples", samples.total);
    eprintln!("[profile] own time:");
    for (name, count) in top(own) {
        eprintln!("  {:5.1}%  {name}", share(count));
    }
    eprintln!("[profile] with what it calls:");
    for (name, count) in top(within) {
        eprintln!("  {:5.1}%  {name}", share(count));
    }
    eprintln!("[profile] lines:");
    let mut lines: Vec<_> = samples.lines.into_iter().collect();
    lines.sort_by(|a, b| b.1.cmp(&a.1));
    for ((file, line), count) in lines.into_iter().take(18) {
        eprintln!("  {:5.1}%  {file}:{line}", share(count));
    }
}
