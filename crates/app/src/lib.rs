//! What the window and the command line program share.

use std::path::PathBuf;

/// Where projects are kept.
pub fn home() -> PathBuf {
    if let Some(home) = std::env::var_os("REFLEXWRIGHT_HOME") {
        return home.into();
    }
    let user = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from).unwrap_or_default();
    let documents = user.join("Documents");
    if documents.is_dir() { documents.join("Reflexwright") } else { user.join("Reflexwright") }
}
