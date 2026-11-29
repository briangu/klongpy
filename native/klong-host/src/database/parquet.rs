//! A local Parquet file supplies the columns of an ordinary read-only Klong table.
use super::{db, Connection};
use klong_core::{error::Result, table::Table, value::try_vec, Error, Value};
use std::{ffi::CStr, fs, path::Path, time::SystemTime};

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

/// DuckDB accepts SQL string literals containing glob patterns. Quote both layers
/// so a file named e.g. tape[1].parquet never selects a different tape.
fn literal_path(path: &Path) -> Result<String> {
    let mut literal = String::from("'");
    for c in path
        .to_str()
        .ok_or_else(|| Error::typ("Parquet path requires UTF-8"))?
        .chars()
    {
        match c {
            '\'' => literal.push_str("''"),
            '[' => literal.push_str("[[]"),
            '*' => literal.push_str("[*]"),
            '?' => literal.push_str("[?]"),
            _ => literal.push(c),
        }
    }
    literal.push('\'');
    Ok(literal)
}

pub(crate) fn open(path: &str, threads: Option<usize>) -> Result<Value> {
    let path = std::path::absolute(path).map_err(|e| Error::system(e.to_string()))?;
    let version = FileVersion::read(&path)?;
    let literal = literal_path(&path)?;
    let from = format!("read_parquet({literal}, hive_partitioning=false)");
    let conn = Connection::open(":memory:", threads)?;
    let mut schema = conn.query(&format!("SELECT * FROM {from} LIMIT 0"))?;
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
        let ident = format!("\"{}\"", name.replace('"', "\"\""));
        let kind = unsafe { db::duckdb_column_type(&mut schema.0, i) };
        let projection = match kind {
            db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP_NS
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP_MS
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP_S
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP_TZ
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIMESTAMP_TZ_NS => format!("epoch_ns({ident})"),
            db::DUCKDB_TYPE_DUCKDB_TYPE_DATE
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIME
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIME_NS
            | db::DUCKDB_TYPE_DUCKDB_TYPE_TIME_TZ
            | db::DUCKDB_TYPE_DUCKDB_TYPE_INTERVAL => format!("CAST({ident} AS VARCHAR)"),
            _ => ident,
        };
        names.push(Value::text(name)?);
        projections.push(projection);
    }
    let Value::Int(count) = conn
        .query(&format!(
            "SELECT num_rows FROM parquet_file_metadata({literal})"
        ))?
        .values()?
    else {
        return Err(Error::range("Parquet row count exceeds the build width"));
    };
    let rows = usize::try_from(count).map_err(|_| Error::range("invalid Parquet row count"))?;
    version.check(&path)?;
    let table = Table::from_source(names, rows, move |index| {
        version.check(&path)?;
        let expr = &projections[index];
        let column = conn
            .query(&format!("SELECT {expr} FROM {from}"))?
            .values()?;
        version.check(&path)?;
        // SQL returns a scalar for one result cell; table columns are always vectors.
        if count == 1 {
            Value::from_items(vec![column])
        } else {
            Ok(column)
        }
    })?;
    Ok(table.into_value())
}
