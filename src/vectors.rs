//! Roblox's Vector2 and Vector3 on Luau's own vector type: 32-bit floats as in Roblox, and no
//! memory taken per value. Both are the same type here, so a Vector2 is a Vector3 with Z = 0, and
//! `Cross` is always the 3D one.

use std::ffi::{CStr, c_int};

use mlua::ffi::{self, lua_State};

type V = [f32; 3];

unsafe fn vector(state: *mut lua_State, index: c_int) -> V {
    unsafe {
        let p = ffi::lua_tovector(state, index);
        if p.is_null() {
            ffi::luaL_typeerror(state, index, c"vector".as_ptr());
        }
        [*p, *p.add(1), *p.add(2)]
    }
}

unsafe fn push(state: *mut lua_State, v: V) -> c_int {
    unsafe { ffi::lua_pushvector(state, v[0], v[1], v[2]) };
    1
}

unsafe fn push_number(state: *mut lua_State, n: f32) -> c_int {
    unsafe { ffi::lua_pushnumber(state, n as f64) };
    1
}

fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `v:Method(...)`: the arguments are on the stack, the vector first. -1 for an unknown name.
unsafe fn method(state: *mut lua_State, name: &[u8]) -> c_int {
    unsafe {
        let a = vector(state, 1);
        let each = |f: fn(f32) -> f32| push(state, a.map(f));
        let fold = |f: fn(f32, f32) -> f32| {
            let mut out = a;
            for i in 2..=ffi::lua_gettop(state) {
                let b = vector(state, i);
                out = std::array::from_fn(|k| f(out[k], b[k]));
            }
            push(state, out)
        };
        match name {
            b"Dot" => push_number(state, dot(a, vector(state, 2))),
            b"Cross" => {
                let b = vector(state, 2);
                push(state, [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
            }
            b"Lerp" => {
                let (b, t) = (vector(state, 2), ffi::luaL_checknumber(state, 3) as f32);
                push(state, std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t))
            }
            b"Min" => fold(f32::min),
            b"Max" => fold(f32::max),
            b"Abs" => each(f32::abs),
            b"Floor" => each(f32::floor),
            b"Ceil" => each(f32::ceil),
            b"Sign" => each(|x| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }),
            b"Angle" => {
                let b = vector(state, 2);
                let c: V = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
                // atan2 in double, then float: the same bits as the GPU's atan2 nearly always.
                push_number(state, (dot(c, c).sqrt() as f64).atan2(dot(a, b) as f64) as f32)
            }
            b"FuzzyEq" => {
                let b = vector(state, 2);
                let e = ffi::luaL_optnumber(state, 3, 1e-5) as f32;
                let same = (0..3).all(|k| (a[k] - b[k]).abs() <= e * (1.0 + a[k].abs()));
                ffi::lua_pushboolean(state, same as c_int);
                1
            }
            _ => -1,
        }
    }
}

unsafe extern "C-unwind" fn namecall(state: *mut lua_State) -> c_int {
    unsafe {
        let name = CStr::from_ptr(ffi::lua_namecallatom(state, std::ptr::null_mut()));
        let count = method(state, name.to_bytes());
        if count < 0 {
            ffi::luaL_error(state, c"%s is not a valid member of a vector".as_ptr(), name.as_ptr());
        }
        count
    }
}

/// `v.Dot` taken as a value: upvalue 1 is its name.
unsafe extern "C-unwind" fn bound(state: *mut lua_State) -> c_int {
    unsafe {
        let name = CStr::from_ptr(ffi::lua_tostring(state, ffi::lua_upvalueindex(1)));
        method(state, name.to_bytes())
    }
}

unsafe extern "C-unwind" fn index(state: *mut lua_State) -> c_int {
    unsafe {
        let a = vector(state, 1);
        let name = CStr::from_ptr(ffi::luaL_checkstring(state, 2));
        match name.to_bytes() {
            // The VM reads these itself, but not in an import such as `Vector2.one.X`.
            [c @ (b'x' | b'y' | b'z' | b'X' | b'Y' | b'Z')] => push_number(state, a[((c | b' ') - b'x') as usize]),
            b"Magnitude" => push_number(state, dot(a, a).sqrt()),
            b"Unit" => {
                let length = dot(a, a).sqrt();
                push(state, a.map(|x| x / length))
            }
            b"Dot" | b"Cross" | b"Lerp" | b"Min" | b"Max" | b"Abs" | b"Floor" | b"Ceil" | b"Sign" | b"Angle" | b"FuzzyEq" => {
                ffi::lua_pushvalue(state, 2);
                ffi::lua_pushcclosure(state, bound, 1);
                1
            }
            _ => {
                ffi::luaL_error(state, c"%s is not a valid member of a vector".as_ptr(), name.as_ptr());
            }
        }
    }
}

unsafe extern "C-unwind" fn new(state: *mut lua_State) -> c_int {
    unsafe {
        let part = |i| ffi::luaL_optnumber(state, i, 0.0) as f32;
        push(state, [part(1), part(2), part(3)])
    }
}

pub fn install(lua: &mlua::Lua) -> mlua::Result<()> {
    let meta = lua.create_table()?;
    unsafe {
        meta.raw_set("__index", lua.create_c_function(index)?)?;
        meta.raw_set("__namecall", lua.create_c_function(namecall)?)?;
    }
    lua.set_type_metatable::<mlua::Vector>(Some(meta));
    Ok(())
}

pub fn globals(lua: &mlua::Lua) -> mlua::Result<()> {
    let new = unsafe { lua.create_c_function(new)? };
    for (name, fields) in [
        ("Vector3", &[("zero", [0.0; 3]), ("one", [1.0; 3]), ("xAxis", [1.0, 0.0, 0.0]), ("yAxis", [0.0, 1.0, 0.0]), ("zAxis", [0.0, 0.0, 1.0])][..]),
        ("Vector2", &[("zero", [0.0; 3]), ("one", [1.0, 1.0, 0.0]), ("xAxis", [1.0, 0.0, 0.0]), ("yAxis", [0.0, 1.0, 0.0])][..]),
    ] {
        let table = lua.create_table()?;
        table.raw_set("new", new.clone())?;
        for (key, v) in fields {
            table.raw_set(*key, mlua::Vector::new(v[0], v[1], v[2]))?;
        }
        lua.globals().set(name, table)?;
    }
    Ok(())
}
