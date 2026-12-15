//! Vroom: fetches what `--@gpu` loops and ray tracing need from NVIDIA's own downloads, so none of
//! NVIDIA's files have to ship with Vroom. NVRTC and the CUDA headers come from NVIDIA's Python
//! wheels on PyPI (checked against PyPI's SHA-256), the OptiX headers from NVIDIA/optix-dev on
//! GitHub. Everything goes to `vroom::home()` (`%LOCALAPPDATA%\vroom`).

use std::{
    collections::HashMap,
    io::{Cursor, Read},
    path::Path,
};

use anyhow::{Context, Result, bail};
use serde_json::Value as JsonValue;
use sha2::{Digest, Sha256};

/// The versions Vroom is tested with.
const WHEELS: &[(&str, &str)] = &[
    ("nvidia-cuda-nvrtc", "13.5.37"),
    ("nvidia-cuda-runtime", "13.5.37"),
    ("nvidia-cuda-cccl", "13.3.5.0.6"),
];
const OPTIX_TAG: &str = "v9.1.0";

/// Types of the `gpu` global, for luau-lsp.
const GPU_TYPES: &str = include_str!("../../../../../../types/gpu.d.luau");

/// Writes the types of the `gpu` global next to NVIDIA's files, and returns where.
pub fn write_types() -> Result<std::path::PathBuf> {
    let path = vroom::home().join("gpu.d.luau");
    std::fs::create_dir_all(vroom::home())?;
    std::fs::write(&path, GPU_TYPES)?;
    Ok(path)
}

/// Adds the `gpu` types to this folder's `.vscode/settings.json` for luau-lsp. A settings file
/// with comments is left alone, with a note.
pub fn add_types_to_editor(types: &Path) -> Result<()> {
    let settings = Path::new(".vscode").join("settings.json");
    let mut json: JsonValue = match std::fs::read_to_string(&settings) {
        Ok(text) => match serde_json::from_str(&text) {
            Ok(json) => json,
            Err(_) => {
                println!(
                    "Add {} to \"luau-lsp.types.definitionFiles\" in {} for the types of `gpu`.",
                    types.display(),
                    settings.display()
                );
                return Ok(());
            }
        },
        Err(_) => serde_json::json!({}),
    };
    let key = "luau-lsp.types.definitionFiles";
    let path = types.display().to_string().replace('\\', "/");
    let Some(object) = json.as_object_mut() else { return Ok(()) };
    match object.entry(key).or_insert_with(|| serde_json::json!([])) {
        JsonValue::Array(list) => {
            if !list.iter().any(|v| v.as_str() == Some(path.as_str())) {
                list.push(JsonValue::String(path));
            }
        }
        JsonValue::Object(map) => {
            map.insert("vroom".into(), JsonValue::String(path));
        }
        _ => return Ok(()),
    }
    std::fs::create_dir_all(".vscode")?;
    std::fs::write(&settings, serde_json::to_string_pretty(&json)? + "\n")?;
    Ok(())
}

pub async fn run() -> Result<()> {
    let home = vroom::home();
    println!("Setting up the GPU in {}", home.display());

    let cuda = home.join("cuda");
    for (name, version) in WHEELS {
        let marker = cuda.join(format!(".{name}-{version}"));
        if marker.exists() {
            println!("  {name} {version}: already there");
            continue;
        }
        println!("  {name} {version}: downloading");
        let wheel = wheel(name, version).await?;
        unzip(&wheel, "nvidia/", &cuda).with_context(|| format!("unpacking {name}"))?;
        std::fs::write(&marker, b"")?;
    }

    let optix = home.join("optix-dev");
    let marker = optix.join(format!(".{OPTIX_TAG}"));
    if marker.exists() {
        println!("  OptiX headers {OPTIX_TAG}: already there");
    } else {
        println!("  OptiX headers {OPTIX_TAG}: downloading");
        let url = format!("https://github.com/NVIDIA/optix-dev/archive/refs/tags/{OPTIX_TAG}.zip");
        let zip = get(&url).await?;
        let prefix = format!("optix-dev-{}/", OPTIX_TAG.trim_start_matches('v'));
        if optix.exists() {
            std::fs::remove_dir_all(&optix)?;
        }
        unzip(&zip, &prefix, &optix).context("unpacking the OptiX headers")?;
        std::fs::write(&marker, b"")?;
    }

    print!("  Checking the GPU: ");
    match vroom::check_gpu() {
        Ok(()) => println!("works"),
        Err(error) => {
            println!("failed");
            bail!(
                "{error:#}\nVroom needs an NVIDIA GPU with a driver for CUDA 13 (version 580 or newer)."
            );
        }
    }
    if vroom::optix_include().is_none() {
        bail!("the OptiX headers are not where they were put");
    }
    Ok(())
}

/// The Windows wheel of a package, checked against the SHA-256 PyPI gives for it.
async fn wheel(name: &str, version: &str) -> Result<Vec<u8>> {
    let info: JsonValue = serde_json::from_slice(
        &get(&format!("https://pypi.org/pypi/{name}/{version}/json")).await?,
    )?;
    let file = info["urls"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|file| {
            file["filename"]
                .as_str()
                .is_some_and(|f| f.ends_with("win_amd64.whl"))
        })
        .with_context(|| format!("PyPI has no Windows wheel of {name} {version}"))?;
    let url = file["url"].as_str().context("wheel without a url")?;
    let expected = file["digests"]["sha256"]
        .as_str()
        .context("wheel without a sha256")?;
    let bytes = get(url).await?;
    let actual: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if actual != expected {
        bail!("{name} {version}: SHA-256 is {actual}, PyPI says {expected}");
    }
    Ok(bytes)
}

async fn get(url: &str) -> Result<Vec<u8>> {
    let headers = HashMap::from([(
        "User-Agent".to_string(),
        format!("Vroom/{}", vroom::VERSION),
    )]);
    let response = lune_std_net::fetch(url.parse()?, None, Some(headers), None)
        .await
        .map_err(|e| anyhow::anyhow!("{url}: {e}"))?;
    let (parts, body) = response.into_inner().into_parts();
    if !parts.status.is_success() {
        bail!("{url}: {}", parts.status);
    }
    Ok(body.into_bytes().to_vec())
}

/// Writes the entries under `prefix` to `to`, without the prefix.
fn unzip(bytes: &[u8], prefix: &str, to: &Path) -> Result<()> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes))?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some(path) = entry.enclosed_name() else {
            continue;
        };
        let Ok(rest) = path.strip_prefix(prefix.trim_end_matches('/')) else {
            continue;
        };
        let target = if prefix == "nvidia/" {
            to.join("nvidia").join(rest)
        } else {
            to.join(rest)
        };
        if entry.is_dir() {
            std::fs::create_dir_all(&target)?;
            continue;
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut data = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut data)?;
        std::fs::write(&target, data)?;
    }
    Ok(())
}
