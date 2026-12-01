//! A local Parquet file supplies the columns of an ordinary read-only Klong table.
use super::{db, join_sql, quote_ident, Connection};
use klong_core::{
    error::Result,
    table::Table,
    value::{try_push_char, try_push_str, try_str, try_string, try_vec},
    Error, Value,
};
use std::{
    ffi::CStr,
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

#[derive(PartialEq)]
struct FileVersion {
    bytes: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64),
}

impl FileVersion {
    fn read(path: &Path) -> Result<Self> {
        let meta = fs::metadata(path).map_err(|e| Error::system(format!("Parquet file: {e}")))?;
        if !meta.is_file() {
            return Err(Error::typ(".table expects one local Parquet file"));
        }
        Ok(Self {
            bytes: meta.len(),
            modified: meta.modified().map_err(|e| Error::system(e.to_string()))?,
            #[cfg(unix)]
            identity: (
                std::os::unix::fs::MetadataExt::dev(&meta),
                std::os::unix::fs::MetadataExt::ino(&meta),
            ),
        })
    }

    fn check(&self, path: &Path) -> Result<()> {
        if *self != Self::read(path)? {
            return Err(Error::system("Parquet file changed; reopen the table"));
        }
        Ok(())
    }
}

fn absolute_path(path: &str) -> Result<PathBuf> {
    if Path::new(path).is_absolute() {
        return Ok(PathBuf::from(try_str(path)?));
    }
    #[cfg(unix)]
    {
        let buf: Vec<u8> = try_vec(4096)?;
        let cwd = rustix::process::getcwd(buf).map_err(|e| {
            Error::system(std::io::Error::from_raw_os_error(e.raw_os_error()).to_string())
        })?;
        let cwd_str = cwd
            .to_str()
            .map_err(|_| Error::typ("current directory requires UTF-8"))?;
        let mut out = try_string(cwd_str.len() + 1 + path.len())?;
        try_push_str(&mut out, cwd_str)?;
        if !path.is_empty() {
            if !cwd_str.ends_with('/') {
                try_push_char(&mut out, '/')?;
            }
            try_push_str(&mut out, path)?;
        }
        Ok(PathBuf::from(out))
    }
    #[cfg(not(unix))]
    {
        std::path::absolute(path).map_err(|e| Error::system(e.to_string()))
    }
}

/// DuckDB accepts SQL string literals containing glob patterns. Quote both layers
/// so a file named e.g. tape[1].parquet never selects a different tape.
fn literal_path(path: &Path) -> Result<String> {
    let raw = path
        .to_str()
        .ok_or_else(|| Error::typ("Parquet path requires UTF-8"))?;
    let mut literal = try_string(raw.len() + 2)?;
    try_push_char(&mut literal, '\'')?;
    for c in raw.chars() {
        match c {
            '\'' => try_push_str(&mut literal, "''")?,
            '[' => try_push_str(&mut literal, "[[]")?,
            '*' => try_push_str(&mut literal, "[*]")?,
            '?' => try_push_str(&mut literal, "[?]")?,
            _ => try_push_char(&mut literal, c)?,
        }
    }
    try_push_char(&mut literal, '\'')?;
    Ok(literal)
}

pub(crate) fn open(path: &str, threads: Option<usize>) -> Result<Value> {
    let path = absolute_path(path)?;
    let version = FileVersion::read(&path)?;
    let literal = literal_path(&path)?;
    let from = join_sql(&["read_parquet(", &literal, ", hive_partitioning=false)"])?;
    let conn = Connection::open(":memory:", threads)?;
    let schema_sql = join_sql(&["SELECT * FROM ", &from, " LIMIT 0"])?;
    let mut schema = conn.query(&schema_sql)?;
    let count = unsafe { db::duckdb_column_count(&mut schema.0) };
    let mut names = try_vec(count as usize)?;
    let mut projections = try_vec(count as usize)?;
    for i in 0..count {
        let raw = unsafe { db::duckdb_column_name(&mut schema.0, i) };
        if raw.is_null() {
            return Err(Error::system("missing Parquet column name"));
        }
        let name = unsafe { CStr::from_ptr(raw) }
            .to_str()
            .map_err(|_| Error::typ("invalid UTF-8 column name"))?;
        let ident = quote_ident(name)?;
        let kind = unsafe { db::duckdb_column_type(&mut schema.0, i) };
        let projection = match kind {
            db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP_NS
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP_MS
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP_S
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP_TZ
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP_TZ_NS => join_sql(&["epoch_ns(", &ident, ")"])?,
            db::DUCKDB_TYPE_DUCKDB_TYPE_DATE
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIME
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIME_NS
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIME_TZ
            | db::DUCKDB_TYPE_DUCKDB_TYPE_INTERVAL => join_sql(&["CAST(", &ident, " AS VARCHAR)"])?,
            _ => ident,
        };
        names.push(Value::text(name)?);
        projections.push(projection);
    }
    let meta_sql = join_sql(&["SELECT num_rows FROM parquet_file_metadata(", &literal, ")"])?;
    let Value::Int(count) = conn.query(&meta_sql)?.values()? else {
        return Err(Error::range("Parquet row count exceeds the build width"));
    };
    let rows = usize::try_from(count).map_err(|_| Error::range("invalid Parquet row count"))?;
    version.check(&path)?;
    let table = Table::from_source(names, rows, move |index| {
        version.check(&path)?;
        let expr = &projections[index];
        let col_sql = join_sql(&["SELECT ", expr, " FROM ", &from])?;
        let column = conn.query(&col_sql)?.values()?;
        version.check(&path)?;
        // SQL returns a scalar for one result cell; table columns are always vectors.
        if count == 1 {
            let mut items = try_vec(1)?;
            items.push(column);
            Value::from_items(items)
        } else {
            Ok(column)
        }
    })?;
    Ok(table.into_value())
}
