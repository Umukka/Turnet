//! Model file conversion and C header generation for the desktop app and CLI.

use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};
use turnet::hosted::MainModel;
use turnet::training::TrainingDevice;

pub fn save_model(model: &MainModel, dir: &Path) -> Result<(), Box<dyn Error>> {
    fs::write(dir.join("model.bpk"), model.weight_bytes()?)?;
    Ok(())
}

pub fn supported(path: &Path) -> bool {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some("bpk") => true,
        #[cfg(feature = "safetensors")]
        Some("safetensors") => true,
        _ => false,
    }
}

fn unsupported(path: &Path) -> Box<dyn Error> {
    #[cfg(not(feature = "safetensors"))]
    if path.extension().is_some_and(|ext| ext == "safetensors") {
        return "SafeTensors support is disabled. Build with --features safetensors.".into();
    }
    format!(
        "Missing or unsupported Turnet weights at {}",
        path.display()
    )
    .into()
}

pub fn model_file(path: &Path) -> crate::Result<PathBuf> {
    let mut file = path.to_owned();
    if path.is_dir() {
        file = path.join("model.bpk");
        if !file.is_file() && path.join("model.safetensors").is_file() {
            file = path.join("model.safetensors");
        }
    }
    if supported(&file) && file.is_file() {
        Ok(file)
    } else {
        Err(unsupported(&file))
    }
}

pub fn load_model(path: &Path, device: &TrainingDevice) -> crate::Result<MainModel> {
    let file = model_file(path)?;
    let bytes = fs::read(&file)?;
    let model = device.model();
    #[cfg(feature = "safetensors")]
    if file.extension().is_some_and(|ext| ext == "safetensors") {
        return Ok(model.restore_safetensors(bytes)?.for_inference());
    }
    Ok(model.restore_weights(bytes)?.for_inference())
}

pub fn export_model(path: &Path, out: &Path) -> crate::Result<()> {
    use std::io::Write;
    let device = crate::training::TrainingConfig::default().device()?;
    let model = load_model(path, &device)?;
    let bytes = match out.extension().and_then(|ext| ext.to_str()) {
        Some("bpk") => model.weight_bytes()?,
        #[cfg(feature = "safetensors")]
        Some("safetensors") => model.safetensors_bytes()?,
        _ => return Err(unsupported(out)),
    };
    fs::File::create_new(out)?.write_all(&bytes)?;
    Ok(())
}

/// Emit a static array with round-trippable float literals for the matching C API.
pub fn export_c(dir: &Path, out: &Path) -> crate::Result<()> {
    use std::io::Write;
    let device = crate::training::TrainingConfig::default().device()?;
    let model = load_model(dir, &device)?;
    let values = model.turnet_weights()?;
    let guard = "TURNET_PARAMETERS_H";
    let mut bytes = Vec::new();
    writeln!(
        bytes,
        "#ifndef {guard}\n#define {guard}\n#include \"turnet.h\""
    )?;
    writeln!(
        bytes,
        "static const float turnet_weights[{}] = {{",
        values.len()
    )?;
    for row in values.chunks(8) {
        for x in row {
            write!(bytes, " {x:e}f,")?;
        }
        writeln!(bytes)?;
    }
    writeln!(bytes, "}};\n#endif")?;
    fs::File::create_new(out)?.write_all(&bytes)?;
    Ok(())
}
