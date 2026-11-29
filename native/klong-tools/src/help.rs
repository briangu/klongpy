//! Offline keyword lookup in the help tables shipped with Klong.
use crate::{big_stack, ToolError};
use klong_core::{Config, Value};
use klong_host::{Console, Files, HostPlatform};
use klong_rt::{memfs::MemFs, Runtime};

/// An empty result means no entry matched. Only bundled library files are loaded.
pub fn lookup(topic: String) -> Result<String, ToolError> {
    big_stack(move || {
        let mut host = HostPlatform::new(Console::Buffer(Vec::new()));
        host.fs = Files::Mem(MemFs::new());
        let mut rt = Runtime::new(host, Config::default(), None);
        rt.interp.define_global("topic", Value::text(&topic)?)?;
        rt.run(r#".l("help");.l("math");.l("nstat");.l("eigenv");help(topic)"#, "<help>")?;
        let host = rt.shared.platform.borrow();
        let Console::Buffer(bytes) = &host.console else { unreachable!() };
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }).unwrap_or_else(|| Err(ToolError::system("cannot start the help thread")))
}
