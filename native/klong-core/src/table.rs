//! Ordered columnar tables shared by the runtime and host integrations.
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::any::Any;
use core::cell::{Ref, RefCell};
use core::cmp::Ordering;

use crate::error::Result;
use crate::value::{bad_key, hash_bytes, hash_int, key_eq, key_hash, mix, take_deferred, try_push, try_vec, Ext, ExtBox, List};
use crate::{Error, Flt, Int, Interp, Value};

type ColumnLoader = Box<dyn Fn(usize) -> Result<Value>>;

pub struct Table {
    data: RefCell<TableData>,
    load_column: Option<ColumnLoader>,
}

pub struct TableData {
    columns: Vec<(Value, Value)>,
    key_columns: Vec<usize>,
    /// Open-addressed hash table mapping composite key hashes to row indices (`usize::MAX` = empty).
    /// Empty when unindexed or invalidated (rebuilt lazily on keyed insert).
    key_index: Vec<usize>,
    rows: usize,
    revision: u64,
    last_rewrite_revision: u64,
    symbol_lookup: bool,
    metadata: Option<Rc<dyn Any>>,
}

const EMPTY_SLOT: usize = usize::MAX;

fn index_capacity(entries: usize) -> Result<usize> {
    let min = entries.saturating_mul(2).max(16);
    min.checked_next_power_of_two().ok_or_else(Error::memory)
}

fn combine_key_hash(mut hash: u32, part: u32) -> u32 {
    hash = hash.wrapping_mul(0x9e37_79b9).wrapping_add(part);
    hash
}

fn build_key_index_from_table(columns: &[(Value, Value)], keys: &[usize], rows: usize, target_entries: usize) -> Result<Vec<usize>> {
    let cap = index_capacity(target_entries)?;
    let mask = cap - 1;
    let mut table = try_vec(cap)?;
    table.resize(cap, EMPTY_SLOT);
    for row in 0..rows {
        let mut hash = 0u32;
        for &key in keys {
            let cell = columns[key].1.item(row);
            if let Some(e) = take_deferred() {
                return Err(e);
            }
            let part = key_hash(&cell).ok_or_else(|| bad_key(&cell))?;
            hash = combine_key_hash(hash, part);
        }
        let mut slot = (hash as usize) & mask;
        while table[slot] != EMPTY_SLOT {
            slot = (slot + 1) & mask;
        }
        table[slot] = row;
    }
    Ok(table)
}

fn build_key_index_from_vecs(columns: &[Vec<Value>], keys: &[usize], rows: usize, target_entries: usize) -> Result<Vec<usize>> {
    let cap = index_capacity(target_entries)?;
    let mask = cap - 1;
    let mut table = try_vec(cap)?;
    table.resize(cap, EMPTY_SLOT);
    for row in 0..rows {
        let mut hash = 0u32;
        for &key in keys {
            let cell = &columns[key][row];
            let part = key_hash(cell).ok_or_else(|| bad_key(cell))?;
            hash = combine_key_hash(hash, part);
        }
        let mut slot = (hash as usize) & mask;
        while table[slot] != EMPTY_SLOT {
            slot = (slot + 1) & mask;
        }
        table[slot] = row;
    }
    Ok(table)
}

fn probe_key_index<F>(table: &[usize], hash: u32, mut matches_row: F) -> core::result::Result<usize, usize>
where
    F: FnMut(usize) -> bool,
{
    let mask = table.len() - 1;
    let mut slot = (hash as usize) & mask;
    loop {
        let entry = table[slot];
        if entry == EMPTY_SLOT {
            return Err(slot);
        }
        if matches_row(entry) {
            return Ok(entry);
        }
        slot = (slot + 1) & mask;
    }
}

enum AppendColumn<'a> {
    Ints(&'a mut Vec<Int>),
    Flts(&'a mut Vec<Flt>),
    List(&'a mut List),
}

impl TableData {
    /// The names (strings) and arrays of values, in schema order.
    pub fn columns(&self) -> &[(Value, Value)] {
        &self.columns
    }

    /// Positions of key columns, in key order.
    pub fn key_columns(&self) -> &[usize] {
        &self.key_columns
    }

    pub fn row_count(&self) -> usize {
        self.rows
    }

    /// Changes whenever the data, schema or key changes.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Last revision that could have changed an earlier row or the schema.
    pub fn last_rewrite_revision(&self) -> u64 {
        self.last_rewrite_revision
    }

    /// Host-supplied metadata about the original columns, which may predate the current revision.
    pub fn metadata(&self) -> Option<&dyn Any> {
        self.metadata.as_deref()
    }

    fn column_index(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|(key, _)| matches!(key, Value::Str(s) if s.as_str() == name))
    }

    fn check_unique_keys(&self, keys: &[usize], replacement: Option<(usize, &Value)>) -> Result<()> {
        let key_column = |index: usize| match replacement {
            Some((key, column)) if key == index => column,
            _ => &self.columns[index].1,
        };
        let mut fingerprints = try_vec(self.rows)?;
        for row in 0..self.rows {
            let mut hash = 0u32;
            for &key in keys {
                let cell = key_column(key).item(row);
                if let Some(e) = take_deferred() {
                    return Err(e);
                }
                let part = key_hash(&cell).ok_or_else(|| bad_key(&cell))?;
                hash = hash.wrapping_mul(0x9e37_79b9).wrapping_add(part);
            }
            fingerprints.push((hash, row));
        }
        fingerprints.sort_unstable_by_key(|&(hash, _)| hash);
        let mut start = 0;
        for (i, &(hash, row)) in fingerprints.iter().enumerate() {
            if fingerprints[start].0 != hash {
                start = i;
            }
            for &(_, other) in &fingerprints[start..i] {
                if keys.iter().all(|&key| {
                    let column = key_column(key);
                    key_eq(&column.item(row), &column.item(other))
                }) {
                    return Err(Error::shape("table rows have duplicate index keys"));
                }
            }
        }
        Ok(())
    }

    // A table owns its arrays until an evaluated column escapes. Reserve every
    // column before writing, then append in place to retain capacity for the next batch.
    fn append_in_place(&mut self, rows: &[Value], count: usize) -> Result<bool> {
        // Reading rank-one rows and mixed lists is allocation-free. Higher-rank
        // rows need materialization before mutating any column.
        if !self.key_columns.is_empty()
            || !rows.iter().all(|row| match row {
                Value::Ints(row) => row.rank() == 1,
                Value::Flts(row) => row.rank() == 1,
                Value::List(_) => true,
                _ => false,
            })
        {
            return Ok(false);
        }
        let mut targets = try_vec(self.columns.len())?;
        for (i, (_, column)) in self.columns.iter_mut().enumerate() {
            let target = match column {
                Value::Ints(a) if a.rank() == 1 && rows.iter().all(|row| matches!(row.item(i), Value::Int(_))) => {
                    let Some(a) = Rc::get_mut(a) else { return Ok(false) };
                    a.data.try_reserve(rows.len()).map_err(|_| Error::memory())?;
                    AppendColumn::Ints(&mut a.data)
                }
                Value::Flts(a) if a.rank() == 1 && rows.iter().all(|row| matches!(row.item(i), Value::Flt(_))) => {
                    let Some(a) = Rc::get_mut(a) else { return Ok(false) };
                    a.data.try_reserve(rows.len()).map_err(|_| Error::memory())?;
                    AppendColumn::Flts(&mut a.data)
                }
                Value::List(list) => {
                    let Some(list) = Rc::get_mut(list) else { return Ok(false) };
                    list.reserve_append(rows.iter().map(|row| row.item(i)))?;
                    AppendColumn::List(list)
                }
                _ => return Ok(false),
            };
            targets.push(target);
        }
        for (i, target) in targets.into_iter().enumerate() {
            match target {
                AppendColumn::Ints(a) => a.extend(rows.iter().filter_map(|row| row.item(i).as_int())),
                AppendColumn::Flts(a) => a.extend(rows.iter().filter_map(|row| row.item(i).as_flt())),
                AppendColumn::List(list) => list.append_reserved(rows.iter().map(|row| row.item(i))),
            }
        }
        self.rows = count;
        self.revision += 1;
        Ok(true)
    }

    // O(1) keyed upsert when every column is uniquely owned and no column needs widening.
    // All validations, hash-index sizing and column reservations finish before any mutation.
    fn upsert_in_place(&mut self, rows: &[Value], capacity: usize) -> Result<bool> {
        if self.key_columns.is_empty()
            || !rows.iter().all(|row| match row {
                Value::Ints(row) => row.rank() == 1,
                Value::Flts(row) => row.rank() == 1,
                Value::List(_) => true,
                _ => false,
            })
        {
            return Ok(false);
        }
        // Pre-compute and validate incoming key hashes before borrowing columns mutably.
        let mut row_hashes = try_vec(rows.len())?;
        for row in rows {
            let mut hash = 0u32;
            for &key in &self.key_columns {
                let cell = row.item(key);
                if let Some(e) = take_deferred() {
                    return Err(e);
                }
                let part = key_hash(&cell).ok_or_else(|| bad_key(&cell))?;
                hash = combine_key_hash(hash, part);
            }
            row_hashes.push(hash);
        }
        // Check ownership and storage-type compatibility for every column.
        for (i, (_, column)) in self.columns.iter().enumerate() {
            let ok = match column {
                Value::Ints(a) => a.rank() == 1 && Rc::strong_count(a) == 1 && rows.iter().all(|row| matches!(row.item(i), Value::Int(_))),
                Value::Flts(a) => a.rank() == 1 && Rc::strong_count(a) == 1 && rows.iter().all(|row| matches!(row.item(i), Value::Flt(_))),
                Value::List(list) => Rc::strong_count(list) == 1,
                _ => false,
            };
            if !ok {
                return Ok(false);
            }
        }
        // Ensure hash index is populated and has < 50% load factor even if every row is new.
        let needed_cap = index_capacity(capacity)?;
        if self.key_index.len() < needed_cap {
            self.key_index = build_key_index_from_table(&self.columns, &self.key_columns, self.rows, capacity)?;
        }
        // Reserve capacity in every column before mutating anything.
        for (i, (_, column)) in self.columns.iter_mut().enumerate() {
            match column {
                Value::Ints(a) => {
                    let Some(a) = Rc::get_mut(a) else { return Ok(false) };
                    a.data.try_reserve(rows.len()).map_err(|_| Error::memory())?;
                }
                Value::Flts(a) => {
                    let Some(a) = Rc::get_mut(a) else { return Ok(false) };
                    a.data.try_reserve(rows.len()).map_err(|_| Error::memory())?;
                }
                Value::List(list) => {
                    let Some(list) = Rc::get_mut(list) else { return Ok(false) };
                    list.reserve_append(rows.iter().map(|row| row.item(i)))?;
                }
                _ => return Ok(false),
            }
        }
        // All fallible steps succeeded; apply O(1) upserts in place.
        let mut count = self.rows;
        for (row, hash) in rows.iter().zip(row_hashes) {
            let found = probe_key_index(&self.key_index, hash, |idx| {
                self.key_columns.iter().all(|&j| key_eq(&self.columns[j].1.item(idx), &row.item(j)))
            });
            match found {
                Ok(pos) => {
                    for (i, (_, column)) in self.columns.iter_mut().enumerate() {
                        match column {
                            Value::Ints(a) => {
                                if let Some(a) = Rc::get_mut(a) {
                                    if let Some(v) = row.item(i).as_int() {
                                        a.data[pos] = v;
                                    }
                                }
                            }
                            Value::Flts(a) => {
                                if let Some(a) = Rc::get_mut(a) {
                                    if let Some(v) = row.item(i).as_flt() {
                                        a.data[pos] = v;
                                    }
                                }
                            }
                            Value::List(list) => {
                                if let Some(list) = Rc::get_mut(list) {
                                    list.set_reserved(pos, row.item(i));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Err(slot) => {
                    for (i, (_, column)) in self.columns.iter_mut().enumerate() {
                        match column {
                            Value::Ints(a) => {
                                if let Some(a) = Rc::get_mut(a) {
                                    if let Some(v) = row.item(i).as_int() {
                                        a.data.push(v);
                                    }
                                }
                            }
                            Value::Flts(a) => {
                                if let Some(a) = Rc::get_mut(a) {
                                    if let Some(v) = row.item(i).as_flt() {
                                        a.data.push(v);
                                    }
                                }
                            }
                            Value::List(list) => {
                                if let Some(list) = Rc::get_mut(list) {
                                    list.append_reserved(core::iter::once(row.item(i)));
                                }
                            }
                            _ => {}
                        }
                    }
                    self.key_index[slot] = count;
                    count += 1;
                }
            }
        }
        self.rows = count;
        self.revision += 1;
        self.last_rewrite_revision = self.revision;
        Ok(true)
    }

    fn append_ints_matrix_in_place(&mut self, data: &[Int], nrows: usize, width: usize, capacity: usize) -> Result<bool> {
        if !self.key_columns.is_empty()
            || !self.columns.iter().all(|(_, col)| matches!(col, Value::Ints(a) if a.rank() == 1 && Rc::strong_count(a) == 1))
        {
            return Ok(false);
        }
        for (_, column) in &mut self.columns {
            if let Value::Ints(a) = column {
                let Some(a) = Rc::get_mut(a) else { return Ok(false) };
                a.data.try_reserve(nrows).map_err(|_| Error::memory())?;
            }
        }
        for r in 0..nrows {
            let row = &data[r * width..(r + 1) * width];
            for (i, (_, column)) in self.columns.iter_mut().enumerate() {
                if let Value::Ints(a) = column {
                    if let Some(a) = Rc::get_mut(a) {
                        a.data.push(row[i]);
                    }
                }
            }
        }
        self.rows = capacity;
        self.revision += 1;
        Ok(true)
    }

    fn upsert_ints_matrix_in_place(&mut self, data: &[Int], nrows: usize, width: usize, capacity: usize) -> Result<bool> {
        if self.key_columns.is_empty()
            || !self.columns.iter().all(|(_, col)| matches!(col, Value::Ints(a) if a.rank() == 1 && Rc::strong_count(a) == 1))
        {
            return Ok(false);
        }
        let mut row_hashes = try_vec(nrows)?;
        for r in 0..nrows {
            let row = &data[r * width..(r + 1) * width];
            let mut hash = 0u32;
            for &key in &self.key_columns {
                hash = combine_key_hash(hash, hash_int(i64::from(row[key])));
            }
            row_hashes.push(hash);
        }
        let needed_cap = index_capacity(capacity)?;
        if self.key_index.len() < needed_cap {
            self.key_index = build_key_index_from_table(&self.columns, &self.key_columns, self.rows, capacity)?;
        }
        for (_, column) in &mut self.columns {
            if let Value::Ints(a) = column {
                let Some(a) = Rc::get_mut(a) else { return Ok(false) };
                a.data.try_reserve(nrows).map_err(|_| Error::memory())?;
            }
        }
        let mut count = self.rows;
        for (r, hash) in row_hashes.into_iter().enumerate() {
            let row = &data[r * width..(r + 1) * width];
            let found = probe_key_index(&self.key_index, hash, |idx| {
                self.key_columns.iter().all(|&j| match &self.columns[j].1 {
                    Value::Ints(a) => a.data[idx] == row[j],
                    _ => false,
                })
            });
            match found {
                Ok(pos) => {
                    for (i, (_, column)) in self.columns.iter_mut().enumerate() {
                        if let Value::Ints(a) = column {
                            if let Some(a) = Rc::get_mut(a) {
                                a.data[pos] = row[i];
                            }
                        }
                    }
                }
                Err(slot) => {
                    for (i, (_, column)) in self.columns.iter_mut().enumerate() {
                        if let Value::Ints(a) = column {
                            if let Some(a) = Rc::get_mut(a) {
                                a.data.push(row[i]);
                            }
                        }
                    }
                    self.key_index[slot] = count;
                    count += 1;
                }
            }
        }
        self.rows = count;
        self.revision += 1;
        self.last_rewrite_revision = self.revision;
        Ok(true)
    }

    fn append_flts_matrix_in_place(&mut self, data: &[Flt], nrows: usize, width: usize, capacity: usize) -> Result<bool> {
        if !self.key_columns.is_empty()
            || !self.columns.iter().all(|(_, col)| matches!(col, Value::Flts(a) if a.rank() == 1 && Rc::strong_count(a) == 1))
        {
            return Ok(false);
        }
        for (_, column) in &mut self.columns {
            if let Value::Flts(a) = column {
                let Some(a) = Rc::get_mut(a) else { return Ok(false) };
                a.data.try_reserve(nrows).map_err(|_| Error::memory())?;
            }
        }
        for r in 0..nrows {
            let row = &data[r * width..(r + 1) * width];
            for (i, (_, column)) in self.columns.iter_mut().enumerate() {
                if let Value::Flts(a) = column {
                    if let Some(a) = Rc::get_mut(a) {
                        a.data.push(row[i]);
                    }
                }
            }
        }
        self.rows = capacity;
        self.revision += 1;
        Ok(true)
    }

    fn upsert_flts_matrix_in_place(&mut self, data: &[Flt], nrows: usize, width: usize, capacity: usize) -> Result<bool> {
        if self.key_columns.is_empty()
            || !self.columns.iter().all(|(_, col)| matches!(col, Value::Flts(a) if a.rank() == 1 && Rc::strong_count(a) == 1))
        {
            return Ok(false);
        }
        let mut row_hashes = try_vec(nrows)?;
        for r in 0..nrows {
            let row = &data[r * width..(r + 1) * width];
            let mut hash = 0u32;
            for &key in &self.key_columns {
                let cell = Value::Flt(row[key]);
                let part = key_hash(&cell).ok_or_else(|| bad_key(&cell))?;
                hash = combine_key_hash(hash, part);
            }
            row_hashes.push(hash);
        }
        let needed_cap = index_capacity(capacity)?;
        if self.key_index.len() < needed_cap {
            self.key_index = build_key_index_from_table(&self.columns, &self.key_columns, self.rows, capacity)?;
        }
        for (_, column) in &mut self.columns {
            if let Value::Flts(a) = column {
                let Some(a) = Rc::get_mut(a) else { return Ok(false) };
                a.data.try_reserve(nrows).map_err(|_| Error::memory())?;
            }
        }
        let mut count = self.rows;
        for (r, hash) in row_hashes.into_iter().enumerate() {
            let row = &data[r * width..(r + 1) * width];
            let found = probe_key_index(&self.key_index, hash, |idx| {
                self.key_columns.iter().all(|&j| match &self.columns[j].1 {
                    Value::Flts(a) => a.data[idx] == row[j],
                    _ => false,
                })
            });
            match found {
                Ok(pos) => {
                    for (i, (_, column)) in self.columns.iter_mut().enumerate() {
                        if let Value::Flts(a) = column {
                            if let Some(a) = Rc::get_mut(a) {
                                a.data[pos] = row[i];
                            }
                        }
                    }
                }
                Err(slot) => {
                    for (i, (_, column)) in self.columns.iter_mut().enumerate() {
                        if let Value::Flts(a) = column {
                            if let Some(a) = Rc::get_mut(a) {
                                a.data.push(row[i]);
                            }
                        }
                    }
                    self.key_index[slot] = count;
                    count += 1;
                }
            }
        }
        self.rows = count;
        self.revision += 1;
        self.last_rewrite_revision = self.revision;
        Ok(true)
    }
}

fn column_name(v: &Value) -> Result<&str> {
    match v {
        Value::Str(s) => Ok(s.as_str()),
        _ => Err(Error::typ("table column names must be strings")),
    }
}

fn column_len(v: &Value) -> Result<usize> {
    v.len().filter(|_| v.is_list()).ok_or_else(|| Error::typ("a table column must be a list of values"))
}

fn has_list_items(value: &Value, first_only: bool) -> bool {
    match value {
        Value::Ints(array) => array.rank() > 1,
        Value::Flts(array) => array.rank() > 1,
        Value::List(list) if first_only => list.first().is_some_and(Value::is_list),
        Value::List(list) => list.iter().any(Value::is_list),
        _ => false,
    }
}

// Reading a row of a native numeric array can defer an allocation error. A mutation
// must observe that error before committing anything to the shared table.
fn checked_items(value: &Value) -> Result<Vec<Value>> {
    let items = value.items()?;
    match take_deferred() {
        Some(e) => Err(e),
        None => Ok(items),
    }
}

// Columns have equal lengths, and the caller validates row width, key cells and
// capacity before applying this update to its temporary batch.
fn update_columns_with<T>(columns: &mut [Vec<T>], keys: &[usize], row: Vec<T>, same: impl Fn(&T, &T) -> bool) {
    let position = if keys.is_empty() {
        None
    } else {
        (0..columns[0].len()).find(|&i| keys.iter().all(|&j| same(&columns[j][i], &row[j])))
    };
    for (column, cell) in columns.iter_mut().zip(row) {
        match position {
            Some(i) => column[i] = cell,
            None => column.push(cell),
        }
    }
}

fn update_columns(columns: &mut [Vec<Value>], keys: &[usize], row: Vec<Value>) {
    update_columns_with(columns, keys, row, key_eq);
}

impl Table {
    pub fn new(columns: Vec<(Value, Value)>) -> Result<Self> {
        Self::from_columns(columns, 0, false)
    }

    /// Construct a table with the first `key_count` columns as keys, in input order.
    pub fn from_ipc(columns: Vec<(Value, Value)>, key_count: usize) -> Result<Self> {
        Self::from_columns(columns, key_count, true)
    }

    fn from_columns(columns: Vec<(Value, Value)>, key_count: usize, symbol_lookup: bool) -> Result<Self> {
        if key_count > columns.len() {
            return Err(Error::shape("a table cannot have more keys than columns"));
        }
        let mut rows = 0;
        for (i, (name, values)) in columns.iter().enumerate() {
            let name = column_name(name)?;
            let len = column_len(values)?;
            if columns[..i].iter().any(|(key, _)| matches!(key, Value::Str(s) if s.as_str() == name)) {
                return Err(Error::shape("table column names must be unique"));
            }
            if i == 0 {
                rows = len;
            } else if len != rows {
                return Err(Error::shape("table columns have different lengths"));
            }
        }
        let mut key_columns = try_vec(key_count)?;
        key_columns.extend(0..key_count);
        Ok(Self {
            data: RefCell::new(TableData { columns, key_columns, key_index: Vec::new(), rows, revision: 0, last_rewrite_revision: 0, symbol_lookup, metadata: None }),
            load_column: None,
        })
    }

    /// A read-only table. An undefined column slot means its array has yet to be read.
    pub fn from_source(names: Vec<Value>, rows: usize, load: impl Fn(usize) -> Result<Value> + 'static) -> Result<Self> {
        let mut columns = try_vec(names.len())?;
        for name in names {
            column_name(&name)?;
            if columns.iter().any(|(existing, _)| key_eq(existing, &name)) {
                return Err(Error::shape("table column names must be unique"));
            }
            columns.push((name, Value::Undefined));
        }
        Ok(Self {
            data: RefCell::new(TableData { columns, rows, key_columns: Vec::new(), key_index: Vec::new(), revision: 0, last_rewrite_revision: 0, symbol_lookup: false, metadata: None }),
            load_column: Some(Box::new(load)),
        })
    }

    fn require_writable(&self) -> Result<()> {
        if self.load_column.is_some() {
            return Err(Error::typ("file-backed table is read-only"));
        }
        Ok(())
    }

    fn column_at(&self, index: usize) -> Result<Value> {
        let (value, rows) = {
            let data = self.data();
            (data.columns[index].1.clone(), data.rows)
        };
        if let Some(load) = &self.load_column {
            if matches!(value, Value::Undefined) {
                let column = load(index)?;
                if column_len(&column)? != rows {
                    return Err(Error::shape("file-backed column length changed; reopen the table"));
                }
                let mut data = self.data.borrow_mut();
                if matches!(data.columns[index].1, Value::Undefined) {
                    data.columns[index].1 = column.clone();
                }
                return Ok(data.columns[index].1.clone());
            }
        }
        Ok(value)
    }

    pub fn column(&self, name: &str) -> Result<Value> {
        let index = self.data().column_index(name);
        match index {
            Some(i) => self.column_at(i),
            None => Ok(Value::Undefined),
        }
    }

    /// Consumers that serialize or publish a complete table need every column.
    pub fn materialized_data(&self) -> Result<Ref<'_, TableData>> {
        if self.load_column.is_some() {
            let count = self.data().columns.len();
            for i in 0..count {
                self.column_at(i)?;
            }
        }
        Ok(self.data())
    }

    pub fn from_value(value: &Value) -> Option<&Self> {
        match value {
            Value::Ext(e) => e.0.as_any().downcast_ref(),
            _ => None,
        }
    }

    pub fn into_value(self) -> Value {
        Value::Ext(Rc::new(ExtBox(Box::new(self))))
    }

    /// Resident slots and schema. Use materialized_data when reading all column values.
    pub fn data(&self) -> Ref<'_, TableData> {
        self.data.borrow()
    }

    pub fn set_metadata(&self, metadata: Rc<dyn Any>) {
        self.data.borrow_mut().metadata = Some(metadata);
    }

    pub fn set_index(&self, names: &Value) -> Result<Value> {
        self.require_writable()?;
        if !names.is_list() || names.is_empty() {
            return Err(Error::typ(".index: expected a nonempty list of column names"));
        }
        let mut data = self.data.borrow_mut();
        if !data.key_columns.is_empty() {
            return Err(Error::typ(".index: the table already has an index"));
        }
        let names = checked_items(names)?;
        let mut keys = try_vec(names.len())?;
        for name in &names {
            let index = data.column_index(column_name(name)?).ok_or_else(|| Error::range(".index: unknown table column"))?;
            if keys.contains(&index) {
                return Err(Error::shape(".index: a key column may only be named once"));
            }
            keys.push(index);
        }
        data.check_unique_keys(&keys, None)?;
        let result = Value::raw_list(names)?;
        data.key_columns = keys;
        data.key_index.clear();
        data.revision += 1;
        Ok(result)
    }

    pub fn try_reset_index(&self) -> Result<bool> {
        self.require_writable()?;
        Ok(self.reset_index())
    }

    pub fn reset_index(&self) -> bool {
        let mut data = self.data.borrow_mut();
        if data.key_columns.is_empty() {
            return false;
        }
        data.key_columns.clear();
        data.key_index.clear();
        data.revision += 1;
        true
    }

    pub fn join_column(&self, pair: &Value) -> Result<()> {
        self.require_writable()?;
        if !pair.is_list() || pair.len() != Some(2) {
            return Err(Error::typ(",: a table can be joined with a [name values] pair"));
        }
        let name = pair.item(0);
        let values = pair.item(1).unhost("table column")?;
        if let Some(e) = take_deferred() {
            return Err(e);
        }
        self.set_column(name, values)
    }

    pub fn set_column(&self, name: Value, values: Value) -> Result<()> {
        self.require_writable()?;
        let column = column_name(&name)?;
        let len = column_len(&values)?;
        let mut data = self.data.borrow_mut();
        if !data.columns.is_empty() && len != data.rows {
            return Err(Error::shape("table columns have different lengths"));
        }
        if let Some(i) = data.column_index(column) {
            if data.key_columns.contains(&i) {
                data.check_unique_keys(&data.key_columns, Some((i, &values)))?;
                data.key_index.clear();
            }
            data.columns[i].1 = values;
        } else {
            try_push(&mut data.columns, (name, values))?;
        }
        data.rows = len;
        data.revision += 1;
        data.last_rewrite_revision = data.revision;
        Ok(())
    }

    pub fn insert(&self, input: &Value) -> Result<()> {
        self.require_writable()?;
        if !input.is_list() {
            return Err(Error::typ(".insert: expected a row or a list of rows"));
        }
        if input.is_empty() {
            return Ok(());
        }
        let mut data = self.data.borrow_mut();
        let width = data.columns.len();
        if width == 0 {
            return Err(Error::shape(".insert: a table needs columns before inserting rows"));
        }
        match input {
            Value::Ints(mat) if mat.rank() == 2 && mat.dim(1) == width => {
                let single_nested_row = mat.len() == width && data.rows != 0
                    && data.columns.iter().all(|(_, column)| has_list_items(column, true));
                if !single_nested_row {
                    let nrows = mat.len();
                    let capacity = data.rows.checked_add(nrows).ok_or_else(Error::memory)?;
                    if data.append_ints_matrix_in_place(&mat.data, nrows, width, capacity)?
                        || data.upsert_ints_matrix_in_place(&mat.data, nrows, width, capacity)?
                    {
                        return Ok(());
                    }
                }
            }
            Value::Flts(mat) if mat.rank() == 2 && mat.dim(1) == width => {
                let single_nested_row = mat.len() == width && data.rows != 0
                    && data.columns.iter().all(|(_, column)| has_list_items(column, true));
                if !single_nested_row {
                    let nrows = mat.len();
                    let capacity = data.rows.checked_add(nrows).ok_or_else(Error::memory)?;
                    if data.append_flts_matrix_in_place(&mat.data, nrows, width, capacity)?
                        || data.upsert_flts_matrix_in_place(&mat.data, nrows, width, capacity)?
                    {
                        return Ok(());
                    }
                }
            }
            _ => {}
        }
        let items = checked_items(input)?;
        let all_lists = items.first().is_some_and(Value::is_list) && items.iter().all(Value::is_list);
        let batch_has_row_widths = all_lists && items.iter().all(|row| row.len() == Some(width));
        // A mixture of scalar and list cells is a single row. With only lists,
        // the first stored row can distinguish cells from candidate batch rows.
        let single_nested_row = all_lists && items.len() == width && data.rows != 0
            && (!batch_has_row_widths || !items.iter().any(|row| has_list_items(row, false)))
            && data.columns.iter().all(|(_, column)| has_list_items(column, true));
        let rows = if all_lists && !single_nested_row {
            if !batch_has_row_widths {
                return Err(Error::shape(".insert: row width differs from the number of columns"));
            }
            items.as_slice()
        } else {
            if items.len() != width {
                return Err(Error::shape(".insert: row width differs from the number of columns"));
            }
            core::slice::from_ref(input)
        };

        // Work in temporary columns. All shape checks and allocations must finish
        // before any alias can observe the replacement.
        let capacity = data.rows.checked_add(rows.len()).ok_or_else(Error::memory)?;
        if data.append_in_place(rows, capacity)? || data.upsert_in_place(rows, capacity)? {
            return Ok(());
        }
        let mut columns = try_vec(width)?;
        for (_, column) in &data.columns {
            let mut values = try_vec(capacity)?;
            values.extend(checked_items(column)?);
            columns.push(values);
        }
        let mut new_key_index = if !data.key_columns.is_empty() {
            build_key_index_from_vecs(&columns, &data.key_columns, data.rows, capacity)?
        } else {
            Vec::new()
        };
        for row in rows {
            let row = checked_items(row)?;
            if data.key_columns.is_empty() {
                update_columns(&mut columns, &data.key_columns, row);
            } else {
                let mut hash = 0u32;
                for &key in &data.key_columns {
                    let cell = &row[key];
                    let part = key_hash(cell).ok_or_else(|| bad_key(cell))?;
                    hash = combine_key_hash(hash, part);
                }
                let found = probe_key_index(&new_key_index, hash, |idx| {
                    data.key_columns.iter().all(|&j| key_eq(&columns[j][idx], &row[j]))
                });
                match found {
                    Ok(pos) => {
                        for (column, cell) in columns.iter_mut().zip(row) {
                            column[pos] = cell;
                        }
                    }
                    Err(slot) => {
                        let new_pos = columns[0].len();
                        for (column, cell) in columns.iter_mut().zip(row) {
                            column.push(cell);
                        }
                        new_key_index[slot] = new_pos;
                    }
                }
            }
        }
        let count = columns[0].len();
        let mut updates = try_vec(width)?;
        for (i, column) in columns.into_iter().enumerate() {
            // A floating key can widen an integer column without changing the
            // identity of any exactly representable integer.
            let lossy_keys = data.key_columns.contains(&i)
                && column.iter().any(|cell| matches!(cell, Value::Flt(_)))
                && column.iter().any(|cell| matches!(cell, Value::Int(n) if !key_eq(cell, &Value::Flt(*n as Flt))));
            updates.push(if lossy_keys { Value::raw_list(column)? } else { Value::from_items(column)? });
        }
        let mut rewrote_rows = !data.key_columns.is_empty();
        for ((_, column), update) in data.columns.iter_mut().zip(updates) {
            rewrote_rows |= core::mem::discriminant(column) != core::mem::discriminant(&update);
            *column = update;
        }
        data.key_index = new_key_index;
        data.rows = count;
        data.revision += 1;
        if rewrote_rows {
            data.last_rewrite_revision = data.revision;
        }
        Ok(())
    }

    /// O(1) keyed row lookup returning values in schema order (or `:undefined` if absent).
    /// Lazily builds `key_index` when the table is indexed and has rows.
    pub fn get_row(&self, key: &Value) -> Result<Value> {
        let data = self.data.borrow();
        let nkeys = data.key_columns.len();
        if nkeys == 0 {
            return Err(Error::typ(".tget: table has no index"));
        }

        let mut single_buf = [Value::Undefined];
        let owned_cells: Vec<Value>;
        let cells: &[Value] = if nkeys == 1 {
            if key.is_list() {
                if key.len() != Some(1) {
                    return Err(Error::shape(".tget: expected 1 key value"));
                }
                let cell = key.item(0);
                if let Some(e) = take_deferred() {
                    return Err(e);
                }
                single_buf[0] = cell;
            } else {
                single_buf[0] = key.clone();
            }
            &single_buf
        } else {
            if !key.is_list() {
                return Err(Error::typ(".tget: composite key must be a list"));
            }
            if key.len() != Some(nkeys) {
                return Err(Error::shape(".tget: key length differs from index key count"));
            }
            owned_cells = checked_items(key)?;
            &owned_cells
        };

        let mut hash = 0u32;
        for cell in cells {
            let part = key_hash(cell).ok_or_else(|| bad_key(cell))?;
            hash = combine_key_hash(hash, part);
        }

        if data.rows == 0 {
            return Ok(Value::Undefined);
        }

        let data = if data.key_index.is_empty() {
            drop(data);
            let mut mut_data = self.data.borrow_mut();
            if !mut_data.key_columns.is_empty() && mut_data.rows > 0 && mut_data.key_index.is_empty() {
                mut_data.key_index = build_key_index_from_table(
                    &mut_data.columns,
                    &mut_data.key_columns,
                    mut_data.rows,
                    mut_data.rows,
                )?;
            }
            drop(mut_data);
            self.data.borrow()
        } else {
            data
        };

        let found = probe_key_index(&data.key_index, hash, |idx| {
            data.key_columns.iter().zip(cells.iter()).all(|(&col_idx, kcell)| {
                match &data.columns[col_idx].1 {
                    Value::Ints(a) if a.rank() == 1 => key_eq(&Value::Int(a.data[idx]), kcell),
                    Value::Flts(a) if a.rank() == 1 => key_eq(&Value::Flt(a.data[idx]), kcell),
                    Value::List(l) => key_eq(&l[idx], kcell),
                    col => key_eq(&col.item(idx), kcell),
                }
            })
        });

        let Ok(row_idx) = found else {
            return Ok(Value::Undefined);
        };

        let ncols = data.columns.len();
        if data.columns.iter().all(|(_, col)| matches!(col, Value::Ints(a) if a.rank() == 1)) {
            let mut row = try_vec(ncols)?;
            for (_, col) in &data.columns {
                if let Value::Ints(a) = col {
                    row.push(a.data[row_idx]);
                }
            }
            return Ok(Value::ints(row));
        }

        let mut vals = try_vec(ncols)?;
        for (_, col) in &data.columns {
            match col {
                Value::Ints(a) if a.rank() == 1 => vals.push(Value::Int(a.data[row_idx])),
                Value::Flts(a) if a.rank() == 1 => vals.push(Value::Flt(a.data[row_idx])),
                Value::List(l) => vals.push(l[row_idx].clone()),
                _ => {
                    vals.push(col.item(row_idx));
                    if let Some(e) = take_deferred() {
                        return Err(e);
                    }
                }
            }
        }
        Value::from_items(vals)
    }

    /// As-of join (`left` enriched with the latest matching `right` row where `right[timecol] <= left[timecol]`).
    /// Preserves `left`'s row order and columns; shared non-key/non-time left columns are overridden by `right`,
    /// remaining `right` columns are appended, and unmatched right-side cells are `:undefined`.
    pub fn asof_join(&self, right: &Table, on: &[&str], timecol: &str) -> Result<Table> {
        let left_data = self.materialized_data()?;
        let right_data = if core::ptr::eq(self, right) {
            None
        } else {
            Some(right.materialized_data()?)
        };
        let rdata: &TableData = right_data.as_deref().unwrap_or(&*left_data);

        let (left_on, right_on, left_time_idx, right_time_idx) =
            resolve_join_columns(&left_data, rdata, on, timecol, ".aj")?;

        let lrows = left_data.rows;
        let rrows = rdata.rows;

        let (ltime, left_sorted) = TimeSlice::from_col(&left_data.columns[left_time_idx].1, lrows, ".aj")?;
        let (rtime, right_sorted) = TimeSlice::from_col(&rdata.columns[right_time_idx].1, rrows, ".aj")?;

        let keys = KeySlice::from_cols(&left_data, rdata, &left_on, &right_on)?;
        if let KeySlice::Generic { left_cols, right_cols } = &keys {
            if lrows == 0 || rrows == 0 {
                validate_generic_keys(right_cols, rrows)?;
                validate_generic_keys(left_cols, lrows)?;
            } else if left_sorted && right_sorted {
                validate_generic_keys(right_cols, rrows)?;
            }
        }

        let (matched, unmatched) = if lrows == 0 {
            (Vec::new(), 0usize)
        } else if rrows == 0 {
            let mut m = try_vec(lrows)?;
            m.resize(lrows, EMPTY_SLOT);
            (m, lrows)
        } else if left_sorted && right_sorted {
            asof_match_sorted(lrows, rrows, &keys, &ltime, &rtime)?
        } else {
            asof_match_general(lrows, rrows, &keys, &ltime, &rtime, left_sorted, right_sorted)?
        };

        let all_matched = unmatched == 0;
        let mut out_cols: Vec<(Value, Value)> = try_vec(left_data.columns.len() + rdata.columns.len())?;
        let mut handled_right = try_vec(rdata.columns.len())?;
        handled_right.resize(rdata.columns.len(), false);
        for &rk in &right_on {
            handled_right[rk] = true;
        }
        handled_right[right_time_idx] = true;

        for (li, (name, col)) in left_data.columns.iter().enumerate() {
            let cname = column_name(name)?;
            if li != left_time_idx && !left_on.contains(&li) {
                if let Some(ri) = rdata.column_index(cname) {
                    handled_right[ri] = true;
                    let gathered = gather_right_column(&rdata.columns[ri].1, &matched, all_matched, lrows)?;
                    out_cols.push((name.clone(), gathered));
                    continue;
                }
            }
            out_cols.push((name.clone(), col.clone()));
        }
        for (ri, (name, rcol)) in rdata.columns.iter().enumerate() {
            if handled_right[ri] {
                continue;
            }
            let gathered = gather_right_column(rcol, &matched, all_matched, lrows)?;
            out_cols.push((name.clone(), gathered));
        }
        Table::new(out_cols)
    }

    /// Window join (`.wj(left; right; keys; windows; aggs)`).
    pub fn window_join(
        &self,
        ip: &mut Interp,
        right: &Table,
        on: &[&str],
        timecol: &str,
        windows: &Value,
        aggs: &Value,
    ) -> Result<Table> {
        let (left_cols_owned, right_cols_owned, lrows, win_ranges, flat_rows, left_on, left_time_idx, specs) = {
            let left_data = self.materialized_data()?;
            let right_data = if core::ptr::eq(self, right) {
                None
            } else {
                Some(right.materialized_data()?)
            };
            let rdata: &TableData = right_data.as_deref().unwrap_or(&*left_data);

            let (left_on, right_on, left_time_idx, right_time_idx) =
                resolve_join_columns(&left_data, rdata, on, timecol, ".wj")?;

            let lrows = left_data.rows;
            let rrows = rdata.rows;

            let (ltime, _left_sorted) = TimeSlice::from_col(&left_data.columns[left_time_idx].1, lrows, ".wj")?;
            let (rtime, right_sorted) = TimeSlice::from_col(&rdata.columns[right_time_idx].1, rrows, ".wj")?;

            let win_spec = WindowSpec::parse(windows, lrows)?;
            let specs = parse_agg_specs(ip, aggs, rdata, on, timecol)?;

            let keys = KeySlice::from_cols(&left_data, rdata, &left_on, &right_on)?;
            if let KeySlice::Generic { left_cols, right_cols } = &keys {
                if lrows == 0 || rrows == 0 {
                    validate_generic_keys(right_cols, rrows)?;
                    validate_generic_keys(left_cols, lrows)?;
                }
            }

            let (flat_rows, win_ranges) = if lrows == 0 || rrows == 0 {
                let mut ranges = try_vec(lrows)?;
                ranges.resize(lrows, (0usize, 0usize));
                (Vec::new(), ranges)
            } else {
                wj_compute_ranges(lrows, rrows, &keys, &ltime, &rtime, right_sorted, &win_spec)?
            };

            let mut left_cols_owned = try_vec(left_data.columns.len())?;
            left_cols_owned.extend(left_data.columns.iter().cloned());
            let mut right_cols_owned = try_vec(rdata.columns.len())?;
            right_cols_owned.extend(rdata.columns.iter().cloned());

            (left_cols_owned, right_cols_owned, lrows, win_ranges, flat_rows, left_on, left_time_idx, specs)
        };

        let mut agg_results: Vec<(Value, Value)> = try_vec(specs.len())?;
        for spec in &specs {
            let rcol = &right_cols_owned[spec.right_col_idx].1;
            let col_val = eval_wj_agg(ip, &spec.op, rcol, &win_ranges, &flat_rows, lrows)?;
            agg_results.push((spec.out_name.clone(), col_val));
        }

        let mut out_cols: Vec<(Value, Value)> = try_vec(left_cols_owned.len() + agg_results.len())?;
        let mut handled_agg = try_vec(agg_results.len())?;
        handled_agg.resize(agg_results.len(), false);

        for (li, (name, col)) in left_cols_owned.into_iter().enumerate() {
            let cname = column_name(&name)?;
            if li != left_time_idx && !left_on.contains(&li) {
                if let Some(ai) = agg_results.iter().position(|(aname, _)| matches!(aname, Value::Str(s) if s.as_str() == cname)) {
                    handled_agg[ai] = true;
                    out_cols.push((name, agg_results[ai].1.clone()));
                    continue;
                }
            }
            out_cols.push((name, col));
        }
        for (ai, (name, val)) in agg_results.into_iter().enumerate() {
            if !handled_agg[ai] {
                out_cols.push((name, val));
            }
        }
        Table::new(out_cols)
    }
}

#[derive(Clone, Copy)]
enum TimeVal {
    Int(Int),
    Flt(Flt),
}

enum TimeSlice<'a> {
    Ints(&'a [Int]),
    Flts(&'a [Flt]),
    Mixed(Vec<TimeVal>),
}

fn extract_time(v: &Value, fn_name: &str) -> Result<TimeVal> {
    match v {
        Value::Int(i) => Ok(TimeVal::Int(*i)),
        Value::Flt(f) if !f.is_nan() => Ok(TimeVal::Flt(*f)),
        Value::Flt(_) => Err(Error::range(crate::msg!("{}: NaN timestamp is not allowed", fn_name))),
        _ => Err(Error::typ(crate::msg!("{}: time column must hold integers or finite reals", fn_name))),
    }
}

#[inline(always)]
fn cmp_non_nan_flt(a: Flt, b: Flt) -> Ordering {
    if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

#[inline(always)]
fn cmp_i64_flt(i: i64, f: Flt) -> Ordering {
    let ff = f64::from(f);
    // -(i64::MIN as f64) == 2^63 (exact in f64); i64::MIN as f64 == -2^63 (exact in f64).
    const TWO_POW_63: f64 = 9223372036854775808.0;
    if ff >= TWO_POW_63 {
        Ordering::Less
    } else if ff < -TWO_POW_63 {
        Ordering::Greater
    } else {
        let tr = libm::trunc(ff);
        let ti = tr as i64;
        match i.cmp(&ti) {
            Ordering::Equal => {
                if ff > tr {
                    Ordering::Less
                } else if ff < tr {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            }
            ord => ord,
        }
    }
}

#[inline(always)]
fn cmp_time(a: TimeVal, b: TimeVal) -> Ordering {
    match (a, b) {
        (TimeVal::Int(x), TimeVal::Int(y)) => x.cmp(&y),
        (TimeVal::Flt(x), TimeVal::Flt(y)) => cmp_non_nan_flt(x, y),
        (TimeVal::Int(x), TimeVal::Flt(y)) => cmp_i64_flt(i64::from(x), y),
        (TimeVal::Flt(x), TimeVal::Int(y)) => cmp_i64_flt(i64::from(y), x).reverse(),
    }
}

impl<'a> TimeSlice<'a> {
    fn from_col(col: &'a Value, rows: usize, fn_name: &str) -> Result<(Self, bool)> {
        match col {
            Value::Ints(a) if a.rank() == 1 => {
                let slice = &a.data;
                let sorted = slice.windows(2).all(|w| w[0] <= w[1]);
                Ok((TimeSlice::Ints(slice), sorted))
            }
            Value::Flts(a) if a.rank() == 1 => {
                let slice = &a.data;
                let mut sorted = true;
                for (i, &f) in slice.iter().enumerate() {
                    if f.is_nan() {
                        return Err(Error::range(crate::msg!("{}: NaN timestamp is not allowed", fn_name)));
                    }
                    if i > 0 && slice[i - 1] > f {
                        sorted = false;
                    }
                }
                Ok((TimeSlice::Flts(slice), sorted))
            }
            Value::List(list) => {
                let mut vals = try_vec(rows)?;
                let mut sorted = true;
                for i in 0..rows {
                    let tv = extract_time(&list[i], fn_name)?;
                    if i > 0 && cmp_time(vals[i - 1], tv) == Ordering::Greater {
                        sorted = false;
                    }
                    vals.push(tv);
                }
                Ok((TimeSlice::Mixed(vals), sorted))
            }
            _ => {
                let mut vals = try_vec(rows)?;
                let mut sorted = true;
                for i in 0..rows {
                    let v = col.item(i);
                    if let Some(e) = take_deferred() {
                        return Err(e);
                    }
                    let tv = extract_time(&v, fn_name)?;
                    if i > 0 && cmp_time(vals[i - 1], tv) == Ordering::Greater {
                        sorted = false;
                    }
                    vals.push(tv);
                }
                Ok((TimeSlice::Mixed(vals), sorted))
            }
        }
    }

    #[inline(always)]
    fn get(&self, row: usize) -> TimeVal {
        match self {
            TimeSlice::Ints(s) => TimeVal::Int(s[row]),
            TimeSlice::Flts(s) => TimeVal::Flt(s[row]),
            TimeSlice::Mixed(v) => v[row],
        }
    }

    #[inline(always)]
    fn le(&self, row: usize, target: TimeVal) -> bool {
        cmp_time(self.get(row), target) != Ordering::Greater
    }

    #[inline(always)]
    fn cmp_rows(&self, a: usize, b: usize) -> Ordering {
        cmp_time(self.get(a), self.get(b))
    }
}

fn resolve_join_columns(
    left_data: &TableData,
    rdata: &TableData,
    on: &[&str],
    timecol: &str,
    fn_name: &str,
) -> Result<(Vec<usize>, Vec<usize>, usize, usize)> {
    let mut left_on = try_vec(on.len())?;
    let mut right_on = try_vec(on.len())?;
    for &name in on {
        let li = left_data
            .column_index(name)
            .ok_or_else(|| Error::range(crate::msg!("{}: unknown key column in left table", fn_name)))?;
        let ri = rdata
            .column_index(name)
            .ok_or_else(|| Error::range(crate::msg!("{}: unknown key column in right table", fn_name)))?;
        if left_on.contains(&li) {
            return Err(Error::shape(crate::msg!("{}: duplicate key column", fn_name)));
        }
        left_on.push(li);
        right_on.push(ri);
    }
    let left_time_idx = left_data
        .column_index(timecol)
        .ok_or_else(|| Error::range(crate::msg!("{}: unknown time column in left table", fn_name)))?;
    let right_time_idx = rdata
        .column_index(timecol)
        .ok_or_else(|| Error::range(crate::msg!("{}: unknown time column in right table", fn_name)))?;
    Ok((left_on, right_on, left_time_idx, right_time_idx))
}

enum KeySlice<'a> {
    Empty,
    SingleInt(&'a [Int], &'a [Int]),
    SingleSym(&'a [Value], &'a [Value]),
    SingleStr(&'a [Value], &'a [Value]),
    Generic {
        left_cols: Vec<&'a Value>,
        right_cols: Vec<&'a Value>,
    },
}

enum CellRef<'a> {
    Borrowed(&'a Value),
    Owned(Value),
}

impl<'a> CellRef<'a> {
    #[inline(always)]
    fn as_ref(&self) -> &Value {
        match self {
            CellRef::Borrowed(v) => v,
            CellRef::Owned(v) => v,
        }
    }
}

#[inline(always)]
fn col_cell<'a>(col: &'a Value, row: usize) -> Result<CellRef<'a>> {
    match col {
        Value::Ints(a) if a.rank() == 1 => Ok(CellRef::Owned(Value::Int(a.data[row]))),
        Value::Flts(a) if a.rank() == 1 => Ok(CellRef::Owned(Value::Flt(a.data[row]))),
        Value::List(l) => Ok(CellRef::Borrowed(&l[row])),
        _ => {
            let v = col.item(row);
            if let Some(e) = take_deferred() {
                return Err(e);
            }
            Ok(CellRef::Owned(v))
        }
    }
}

#[inline(always)]
fn col_cell_unchecked<'a>(col: &'a Value, row: usize) -> CellRef<'a> {
    match col {
        Value::Ints(a) if a.rank() == 1 => CellRef::Owned(Value::Int(a.data[row])),
        Value::Flts(a) if a.rank() == 1 => CellRef::Owned(Value::Flt(a.data[row])),
        Value::List(l) => CellRef::Borrowed(&l[row]),
        _ => CellRef::Owned(col.item(row)),
    }
}

#[inline(always)]
fn sym_at(slice: &[Value], i: usize) -> crate::SymId {
    match &slice[i] {
        Value::Sym(s) => *s,
        _ => crate::SymId(0),
    }
}

#[inline(always)]
fn str_at(slice: &[Value], i: usize) -> &str {
    match &slice[i] {
        Value::Str(s) => s.as_str(),
        _ => "",
    }
}

fn validate_generic_keys(cols: &[&Value], rows: usize) -> Result<()> {
    for r in 0..rows {
        for &col in cols {
            let cell = col_cell(col, r)?;
            if key_hash(cell.as_ref()).is_none() {
                return Err(bad_key(cell.as_ref()));
            }
        }
    }
    Ok(())
}

impl<'a> KeySlice<'a> {
    fn from_cols(
        left_data: &'a TableData,
        rdata: &'a TableData,
        left_on: &[usize],
        right_on: &[usize],
    ) -> Result<Self> {
        if left_on.is_empty() {
            return Ok(KeySlice::Empty);
        }
        if left_on.len() == 1 {
            let lcol = &left_data.columns[left_on[0]].1;
            let rcol = &rdata.columns[right_on[0]].1;
            match (lcol, rcol) {
                (Value::Ints(la), Value::Ints(ra)) if la.rank() == 1 && ra.rank() == 1 => {
                    return Ok(KeySlice::SingleInt(&la.data, &ra.data));
                }
                (Value::List(ll), Value::List(rl))
                    if ll.iter().all(|v| matches!(v, Value::Sym(_)))
                        && rl.iter().all(|v| matches!(v, Value::Sym(_))) =>
                {
                    return Ok(KeySlice::SingleSym(ll, rl));
                }
                (Value::List(ll), Value::List(rl))
                    if ll.iter().all(|v| matches!(v, Value::Str(_)))
                        && rl.iter().all(|v| matches!(v, Value::Str(_))) =>
                {
                    return Ok(KeySlice::SingleStr(ll, rl));
                }
                _ => {}
            }
        }
        let mut left_cols = try_vec(left_on.len())?;
        for &li in left_on {
            left_cols.push(&left_data.columns[li].1);
        }
        let mut right_cols = try_vec(right_on.len())?;
        for &ri in right_on {
            right_cols.push(&rdata.columns[ri].1);
        }
        Ok(KeySlice::Generic { left_cols, right_cols })
    }

    #[inline(always)]
    fn left_hash(&self, row: usize) -> Result<u32> {
        match self {
            KeySlice::Empty => Ok(0),
            KeySlice::SingleInt(lk, _) => Ok(hash_int(i64::from(lk[row]))),
            KeySlice::SingleSym(lk, _) => Ok(mix(sym_at(lk, row).0 ^ 0x5bd1_e995)),
            KeySlice::SingleStr(lk, _) => Ok(hash_bytes(str_at(lk, row).as_bytes())),
            KeySlice::Generic { left_cols, .. } => {
                let mut hash = 0u32;
                for &col in left_cols {
                    let cell = col_cell(col, row)?;
                    let part = key_hash(cell.as_ref()).ok_or_else(|| bad_key(cell.as_ref()))?;
                    hash = combine_key_hash(hash, part);
                }
                Ok(hash)
            }
        }
    }

    #[inline(always)]
    fn right_hash(&self, row: usize) -> Result<u32> {
        match self {
            KeySlice::Empty => Ok(0),
            KeySlice::SingleInt(_, rk) => Ok(hash_int(i64::from(rk[row]))),
            KeySlice::SingleSym(_, rk) => Ok(mix(sym_at(rk, row).0 ^ 0x5bd1_e995)),
            KeySlice::SingleStr(_, rk) => Ok(hash_bytes(str_at(rk, row).as_bytes())),
            KeySlice::Generic { right_cols, .. } => {
                let mut hash = 0u32;
                for &col in right_cols {
                    let cell = col_cell(col, row)?;
                    let part = key_hash(cell.as_ref()).ok_or_else(|| bad_key(cell.as_ref()))?;
                    hash = combine_key_hash(hash, part);
                }
                Ok(hash)
            }
        }
    }

    #[inline(always)]
    fn eq_right_right(&self, a: usize, b: usize) -> bool {
        match self {
            KeySlice::Empty => true,
            KeySlice::SingleInt(_, rk) => rk[a] == rk[b],
            KeySlice::SingleSym(_, rk) => sym_at(rk, a) == sym_at(rk, b),
            KeySlice::SingleStr(_, rk) => str_at(rk, a) == str_at(rk, b),
            KeySlice::Generic { right_cols, .. } => right_cols
                .iter()
                .all(|&col| key_eq(col_cell_unchecked(col, a).as_ref(), col_cell_unchecked(col, b).as_ref())),
        }
    }

    #[inline(always)]
    fn eq_left_right(&self, l: usize, r: usize) -> bool {
        match self {
            KeySlice::Empty => true,
            KeySlice::SingleInt(lk, rk) => lk[l] == rk[r],
            KeySlice::SingleSym(lk, rk) => sym_at(lk, l) == sym_at(rk, r),
            KeySlice::SingleStr(lk, rk) => str_at(lk, l) == str_at(rk, r),
            KeySlice::Generic { left_cols, right_cols } => left_cols
                .iter()
                .zip(right_cols.iter())
                .all(|(&lc, &rc)| key_eq(col_cell_unchecked(lc, l).as_ref(), col_cell_unchecked(rc, r).as_ref())),
        }
    }

    #[inline(always)]
    fn eq_left_left(&self, a: usize, b: usize) -> bool {
        match self {
            KeySlice::Empty => true,
            KeySlice::SingleInt(lk, _) => lk[a] == lk[b],
            KeySlice::SingleSym(lk, _) => sym_at(lk, a) == sym_at(lk, b),
            KeySlice::SingleStr(lk, _) => str_at(lk, a) == str_at(lk, b),
            KeySlice::Generic { left_cols, .. } => left_cols
                .iter()
                .all(|&col| key_eq(col_cell_unchecked(col, a).as_ref(), col_cell_unchecked(col, b).as_ref())),
        }
    }
}

const EMPTY_U32: u32 = u32::MAX;

struct FlatKeyMap {
    slots: Vec<u32>,
    hashes: Vec<u32>,
    reps: Vec<usize>,
}

impl FlatKeyMap {
    fn new() -> Result<Self> {
        let mut slots = try_vec(64)?;
        slots.resize(64, EMPTY_U32);
        Ok(Self {
            slots,
            hashes: try_vec(0)?,
            reps: try_vec(0)?,
        })
    }

    fn grow(&mut self) -> Result<()> {
        let new_cap = self.slots.len().checked_mul(2).ok_or_else(Error::memory)?;
        let mut new_slots = try_vec(new_cap)?;
        new_slots.resize(new_cap, EMPTY_U32);
        let mask = new_cap - 1;
        for (g, &h) in self.hashes.iter().enumerate() {
            let mut slot = (h as usize) & mask;
            while new_slots[slot] != EMPTY_U32 {
                slot = (slot + 1) & mask;
            }
            new_slots[slot] = g as u32;
        }
        self.slots = new_slots;
        Ok(())
    }

    #[inline(always)]
    fn get_or_insert(&mut self, hash: u32, row: usize, mut eq_rep: impl FnMut(usize) -> bool) -> Result<(usize, bool)> {
        let mask = self.slots.len() - 1;
        let mut slot = (hash as usize) & mask;
        loop {
            let entry = self.slots[slot];
            if entry == EMPTY_U32 {
                let g = self.reps.len();
                if g >= EMPTY_U32 as usize {
                    return Err(Error::memory());
                }
                if (g + 1) * 2 > self.slots.len() {
                    self.grow()?;
                    let new_mask = self.slots.len() - 1;
                    slot = (hash as usize) & new_mask;
                    while self.slots[slot] != EMPTY_U32 {
                        slot = (slot + 1) & new_mask;
                    }
                }
                try_push(&mut self.reps, row)?;
                try_push(&mut self.hashes, hash)?;
                self.slots[slot] = g as u32;
                return Ok((g, true));
            }
            let g = entry as usize;
            if self.hashes[g] == hash && eq_rep(self.reps[g]) {
                return Ok((g, false));
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline(always)]
    fn find(&self, hash: u32, mut eq_rep: impl FnMut(usize) -> bool) -> Option<usize> {
        let mask = self.slots.len() - 1;
        let mut slot = (hash as usize) & mask;
        loop {
            let entry = self.slots[slot];
            if entry == EMPTY_U32 {
                return None;
            }
            let g = entry as usize;
            if self.hashes[g] == hash && eq_rep(self.reps[g]) {
                return Some(g);
            }
            slot = (slot + 1) & mask;
        }
    }
}

fn asof_sorted_kernel<K: Copy + Eq>(
    lrows: usize,
    rrows: usize,
    lkey: impl Fn(usize) -> K,
    rkey: impl Fn(usize) -> K,
    hash_k: impl Fn(K) -> u32,
    le_time: impl Fn(usize, usize) -> bool,
) -> Result<(Vec<usize>, usize)> {
    let mut cap = 64usize;
    let mut slots = try_vec(cap)?;
    slots.resize(cap, EMPTY_U32);
    let mut rep_keys: Vec<K> = try_vec(0)?;
    let mut left_group: Vec<u32> = try_vec(lrows)?;

    for l in 0..lrows {
        let k = lkey(l);
        let h = hash_k(k);
        let mask = cap - 1;
        let mut slot = (h as usize) & mask;
        let g = loop {
            let entry = slots[slot];
            if entry == EMPTY_U32 {
                let new_g = rep_keys.len();
                if new_g >= EMPTY_U32 as usize {
                    return Err(Error::memory());
                }
                if (new_g + 1) * 2 > cap {
                    let new_cap = cap.checked_mul(2).ok_or_else(Error::memory)?;
                    let mut new_slots = try_vec(new_cap)?;
                    new_slots.resize(new_cap, EMPTY_U32);
                    let new_mask = new_cap - 1;
                    for (idx, &rk) in rep_keys.iter().enumerate() {
                        let mut s = (hash_k(rk) as usize) & new_mask;
                        while new_slots[s] != EMPTY_U32 {
                            s = (s + 1) & new_mask;
                        }
                        new_slots[s] = idx as u32;
                    }
                    slots = new_slots;
                    cap = new_cap;
                    slot = (h as usize) & new_mask;
                    while slots[slot] != EMPTY_U32 {
                        slot = (slot + 1) & new_mask;
                    }
                }
                try_push(&mut rep_keys, k)?;
                slots[slot] = new_g as u32;
                break new_g;
            }
            let idx = entry as usize;
            if rep_keys[idx] == k {
                break idx;
            }
            slot = (slot + 1) & mask;
        };
        left_group.push(g as u32);
    }

    let num_groups = rep_keys.len();
    let mut latest_row = try_vec(num_groups)?;
    latest_row.resize(num_groups, EMPTY_SLOT);
    let mut matched = try_vec(lrows)?;
    let mask = cap - 1;
    let mut rp = 0usize;
    let mut unmatched = 0usize;

    for l in 0..lrows {
        while rp < rrows && le_time(rp, l) {
            let rk = rkey(rp);
            let rh = hash_k(rk);
            let mut slot = (rh as usize) & mask;
            loop {
                let entry = slots[slot];
                if entry == EMPTY_U32 {
                    break;
                }
                let g = entry as usize;
                if rep_keys[g] == rk {
                    latest_row[g] = rp;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            rp += 1;
        }
        let m = latest_row[left_group[l] as usize];
        if m == EMPTY_SLOT {
            unmatched += 1;
        }
        matched.push(m);
    }

    Ok((matched, unmatched))
}

fn asof_sorted_dispatch<K: Copy + Eq>(
    lrows: usize,
    rrows: usize,
    lkey: impl Fn(usize) -> K,
    rkey: impl Fn(usize) -> K,
    hash_k: impl Fn(K) -> u32,
    ltime: &TimeSlice<'_>,
    rtime: &TimeSlice<'_>,
) -> Result<(Vec<usize>, usize)> {
    match (ltime, rtime) {
        (TimeSlice::Ints(lt), TimeSlice::Ints(rt)) => {
            asof_sorted_kernel(lrows, rrows, lkey, rkey, hash_k, |r, l| rt[r] <= lt[l])
        }
        (TimeSlice::Flts(lt), TimeSlice::Flts(rt)) => {
            asof_sorted_kernel(lrows, rrows, lkey, rkey, hash_k, |r, l| rt[r] <= lt[l])
        }
        _ => asof_sorted_kernel(lrows, rrows, lkey, rkey, hash_k, |r, l| rtime.le(r, ltime.get(l))),
    }
}

fn asof_match_sorted(
    lrows: usize,
    rrows: usize,
    keys: &KeySlice<'_>,
    ltime: &TimeSlice<'_>,
    rtime: &TimeSlice<'_>,
) -> Result<(Vec<usize>, usize)> {
    match keys {
        KeySlice::Empty => {
            let mut matched = try_vec(lrows)?;
            let mut rp = 0usize;
            let mut unmatched = 0usize;
            for l in 0..lrows {
                let lt = ltime.get(l);
                while rp < rrows && rtime.le(rp, lt) {
                    rp += 1;
                }
                if rp == 0 {
                    unmatched += 1;
                    matched.push(EMPTY_SLOT);
                } else {
                    matched.push(rp - 1);
                }
            }
            Ok((matched, unmatched))
        }
        KeySlice::SingleInt(lk, rk) => {
            asof_sorted_dispatch(lrows, rrows, |l| lk[l], |r| rk[r], |k| hash_int(i64::from(k)), ltime, rtime)
        }
        KeySlice::SingleSym(lk, rk) => {
            asof_sorted_dispatch(lrows, rrows, |l| sym_at(lk, l), |r| sym_at(rk, r), |s| mix(s.0 ^ 0x5bd1_e995), ltime, rtime)
        }
        KeySlice::SingleStr(_, _) | KeySlice::Generic { .. } => {
            let mut map = FlatKeyMap::new()?;
            let mut left_group = try_vec(lrows)?;
            for l in 0..lrows {
                let h = keys.left_hash(l)?;
                let (g, _) = map.get_or_insert(h, l, |rep| keys.eq_left_left(l, rep))?;
                left_group.push(g as u32);
            }
            let num_groups = map.reps.len();
            let mut latest_row = try_vec(num_groups)?;
            latest_row.resize(num_groups, EMPTY_SLOT);
            let mut matched = try_vec(lrows)?;
            let mut rp = 0usize;
            let mut unmatched = 0usize;
            for l in 0..lrows {
                let lt = ltime.get(l);
                while rp < rrows && rtime.le(rp, lt) {
                    let rh = keys.right_hash(rp)?;
                    if let Some(g) = map.find(rh, |rep| keys.eq_left_right(rep, rp)) {
                        latest_row[g] = rp;
                    }
                    rp += 1;
                }
                let m = latest_row[left_group[l] as usize];
                if m == EMPTY_SLOT {
                    unmatched += 1;
                }
                matched.push(m);
            }
            Ok((matched, unmatched))
        }
    }
}

fn build_right_csr(
    rrows: usize,
    keys: &KeySlice<'_>,
    rtime: &TimeSlice<'_>,
    right_sorted: bool,
) -> Result<(Option<FlatKeyMap>, Vec<usize>, Vec<usize>)> {
    if matches!(keys, KeySlice::Empty) {
        let mut flat_rows = try_vec(rrows)?;
        flat_rows.extend(0..rrows);
        if !right_sorted {
            let sorted = flat_rows.windows(2).all(|w| rtime.cmp_rows(w[0], w[1]) != Ordering::Greater);
            if !sorted {
                flat_rows.sort_by(|&a, &b| rtime.cmp_rows(a, b));
            }
        }
        let mut offsets = try_vec(2)?;
        offsets.push(0);
        offsets.push(rrows);
        return Ok((None, flat_rows, offsets));
    }

    let mut map = FlatKeyMap::new()?;
    let mut right_group: Vec<u32> = try_vec(rrows)?;
    let mut counts: Vec<usize> = try_vec(0)?;

    for r in 0..rrows {
        let h = keys.right_hash(r)?;
        let (g, is_new) = map.get_or_insert(h, r, |rep| keys.eq_right_right(rep, r))?;
        if is_new {
            try_push(&mut counts, 1)?;
        } else {
            counts[g] += 1;
        }
        right_group.push(g as u32);
    }

    let num_groups = counts.len();
    let mut offsets = try_vec(num_groups + 1)?;
    let mut write_pos = try_vec(num_groups)?;
    let mut total = 0usize;
    for &c in &counts {
        offsets.push(total);
        write_pos.push(total);
        total += c;
    }
    offsets.push(total);

    let mut flat_rows = try_vec(rrows)?;
    flat_rows.resize(rrows, 0);
    for (r, g) in right_group.into_iter().enumerate() {
        let gi = g as usize;
        flat_rows[write_pos[gi]] = r;
        write_pos[gi] += 1;
    }

    if !right_sorted {
        for g in 0..num_groups {
            let slice = &mut flat_rows[offsets[g]..offsets[g + 1]];
            let grp_sorted = slice.windows(2).all(|w| rtime.cmp_rows(w[0], w[1]) != Ordering::Greater);
            if !grp_sorted {
                slice.sort_by(|&a, &b| rtime.cmp_rows(a, b));
            }
        }
    }

    Ok((Some(map), flat_rows, offsets))
}

fn asof_match_general(
    lrows: usize,
    rrows: usize,
    keys: &KeySlice<'_>,
    ltime: &TimeSlice<'_>,
    rtime: &TimeSlice<'_>,
    left_sorted: bool,
    right_sorted: bool,
) -> Result<(Vec<usize>, usize)> {
    let (map_opt, flat_rows, offsets) = build_right_csr(rrows, keys, rtime, right_sorted)?;
    let num_groups = offsets.len() - 1;
    let mut matched = try_vec(lrows)?;
    let mut unmatched = 0usize;

    if left_sorted {
        let mut cursors = try_vec(num_groups)?;
        cursors.extend_from_slice(&offsets[..num_groups]);
        for l in 0..lrows {
            let lt = ltime.get(l);
            let grp_opt = match &map_opt {
                None => Some(0),
                Some(map) => {
                    let lh = keys.left_hash(l)?;
                    map.find(lh, |rep| keys.eq_left_right(l, rep))
                }
            };
            let m = match grp_opt {
                Some(g) => {
                    let end = offsets[g + 1];
                    let mut c = cursors[g];
                    while c < end && rtime.le(flat_rows[c], lt) {
                        c += 1;
                    }
                    cursors[g] = c;
                    if c == offsets[g] { EMPTY_SLOT } else { flat_rows[c - 1] }
                }
                None => EMPTY_SLOT,
            };
            if m == EMPTY_SLOT {
                unmatched += 1;
            }
            matched.push(m);
        }
    } else {
        for l in 0..lrows {
            let lt = ltime.get(l);
            let grp_opt = match &map_opt {
                None => Some(0),
                Some(map) => {
                    let lh = keys.left_hash(l)?;
                    map.find(lh, |rep| keys.eq_left_right(l, rep))
                }
            };
            let m = match grp_opt {
                Some(g) => {
                    let grp = &flat_rows[offsets[g]..offsets[g + 1]];
                    let pos = grp.partition_point(|&r| rtime.le(r, lt));
                    if pos == 0 { EMPTY_SLOT } else { grp[pos - 1] }
                }
                None => EMPTY_SLOT,
            };
            if m == EMPTY_SLOT {
                unmatched += 1;
            }
            matched.push(m);
        }
    }

    Ok((matched, unmatched))
}

fn gather_right_column(rcol: &Value, matched: &[usize], all_matched: bool, lrows: usize) -> Result<Value> {
    if lrows == 0 {
        return Ok(Value::empty());
    }
    if all_matched {
        match rcol {
            Value::Ints(a) if a.rank() == 1 => {
                let mut out = try_vec(lrows)?;
                for &r in matched {
                    out.push(a.data[r]);
                }
                return Ok(Value::ints(out));
            }
            Value::Flts(a) if a.rank() == 1 => {
                let mut out = try_vec(lrows)?;
                for &r in matched {
                    out.push(a.data[r]);
                }
                return Ok(Value::flts(out));
            }
            Value::List(list) => {
                let mut out = try_vec(lrows)?;
                for &r in matched {
                    out.push(list[r].clone());
                }
                return Value::from_items(out);
            }
            _ => {}
        }
        let mut out = try_vec(lrows)?;
        for &r in matched {
            out.push(rcol.item(r));
            if let Some(e) = take_deferred() {
                return Err(e);
            }
        }
        return Value::from_items(out);
    }

    match rcol {
        Value::Ints(a) if a.rank() == 1 => {
            let mut out = try_vec(lrows)?;
            for &r in matched {
                out.push(if r == EMPTY_SLOT { Value::Undefined } else { Value::Int(a.data[r]) });
            }
            Value::raw_list(out)
        }
        Value::Flts(a) if a.rank() == 1 => {
            let mut out = try_vec(lrows)?;
            for &r in matched {
                out.push(if r == EMPTY_SLOT { Value::Undefined } else { Value::Flt(a.data[r]) });
            }
            Value::raw_list(out)
        }
        Value::List(list) => {
            let mut out = try_vec(lrows)?;
            for &r in matched {
                out.push(if r == EMPTY_SLOT { Value::Undefined } else { list[r].clone() });
            }
            Value::raw_list(out)
        }
        _ => {
            let mut out = try_vec(lrows)?;
            for &r in matched {
                if r == EMPTY_SLOT {
                    out.push(Value::Undefined);
                } else {
                    out.push(rcol.item(r));
                    if let Some(e) = take_deferred() {
                        return Err(e);
                    }
                }
            }
            Value::raw_list(out)
        }
    }
}

#[derive(Clone, Copy)]
enum BoundVal {
    I128(i128),
    Flt(Flt),
}

fn cmp_i128_flt(i: i128, f: Flt) -> Ordering {
    let ff = f64::from(f);
    // i128::MIN as f64 == -2^127 (exact in f64); -min_i128_f == 2^127 (exact in f64).
    let min_i128_f = i128::MIN as f64;
    let max_i128_bound = -min_i128_f;
    if ff >= max_i128_bound {
        Ordering::Less
    } else if ff < min_i128_f {
        Ordering::Greater
    } else {
        let trunc_f = libm::trunc(ff);
        let ti = trunc_f as i128;
        match i.cmp(&ti) {
            Ordering::Equal => {
                if ff > trunc_f {
                    Ordering::Less
                } else if ff < trunc_f {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            }
            ord => ord,
        }
    }
}

#[inline(always)]
fn cmp_bounds(a: BoundVal, b: BoundVal) -> Ordering {
    match (a, b) {
        (BoundVal::I128(x), BoundVal::I128(y)) => x.cmp(&y),
        (BoundVal::Flt(x), BoundVal::Flt(y)) => cmp_non_nan_flt(x, y),
        (BoundVal::I128(x), BoundVal::Flt(y)) => cmp_i128_flt(x, y),
        (BoundVal::Flt(x), BoundVal::I128(y)) => cmp_i128_flt(y, x).reverse(),
    }
}

#[inline(always)]
fn cmp_time_bound(t: TimeVal, b: BoundVal) -> Ordering {
    match (t, b) {
        (TimeVal::Int(x), BoundVal::I128(y)) => i128::from(x).cmp(&y),
        (TimeVal::Flt(x), BoundVal::Flt(y)) => cmp_non_nan_flt(x, y),
        (TimeVal::Int(x), BoundVal::Flt(y)) => cmp_i128_flt(i128::from(x), y),
        (TimeVal::Flt(x), BoundVal::I128(y)) => cmp_i128_flt(y, x).reverse(),
    }
}

enum WindowSpec<'a> {
    Relative(TimeVal, TimeVal),
    ExplicitInts(&'a [Int], &'a [Int]),
    ExplicitFlts(&'a [Flt], &'a [Flt]),
    ExplicitMixed(Vec<TimeVal>, Vec<TimeVal>),
}

fn extract_bound_num(v: &Value) -> Result<TimeVal> {
    match v {
        Value::Int(i) => Ok(TimeVal::Int(*i)),
        Value::Flt(f) if !f.is_nan() => Ok(TimeVal::Flt(*f)),
        Value::Flt(_) => Err(Error::range(".wj: NaN window bound is not allowed")),
        _ => Err(Error::typ(".wj: window bounds must be integers or finite reals")),
    }
}

fn extract_bound_vec(v: &Value, lrows: usize) -> Result<Vec<TimeVal>> {
    let n = v.len().ok_or_else(|| Error::typ(".wj: window bounds must be lists of numbers"))?;
    if n != lrows {
        return Err(Error::shape(".wj: explicit window vector length must match left table row count"));
    }
    let mut out = try_vec(lrows)?;
    match v {
        Value::Ints(a) if a.rank() == 1 => {
            for &x in &a.data {
                out.push(TimeVal::Int(x));
            }
        }
        Value::Flts(a) if a.rank() == 1 => {
            for &f in &a.data {
                if f.is_nan() {
                    return Err(Error::range(".wj: NaN window bound is not allowed"));
                }
                out.push(TimeVal::Flt(f));
            }
        }
        Value::List(l) => {
            for item in l.iter() {
                out.push(extract_bound_num(item)?);
            }
        }
        _ => {
            for i in 0..lrows {
                let item = v.item(i);
                if let Some(e) = take_deferred() {
                    return Err(e);
                }
                out.push(extract_bound_num(&item)?);
            }
        }
    }
    Ok(out)
}

impl<'a> WindowSpec<'a> {
    fn parse(windows: &'a Value, lrows: usize) -> Result<Self> {
        if !windows.is_list() {
            return Err(Error::typ(".wj: windows must be [lo hi] or [starts ends]"));
        }
        match windows {
            Value::Ints(a) => {
                if a.rank() == 1 {
                    if a.len() != 2 {
                        return Err(Error::shape(".wj: relative window must have 2 elements [lo hi]"));
                    }
                    return Ok(WindowSpec::Relative(TimeVal::Int(a.data[0]), TimeVal::Int(a.data[1])));
                }
                if a.rank() == 2 && a.dim(0) == 2 && a.dim(1) == lrows {
                    return Ok(WindowSpec::ExplicitInts(&a.data[..lrows], &a.data[lrows..]));
                }
                Err(Error::shape(".wj: windows matrix must have shape [2, left_rows]"))
            }
            Value::Flts(a) => {
                if a.rank() == 1 {
                    if a.len() != 2 {
                        return Err(Error::shape(".wj: relative window must have 2 elements [lo hi]"));
                    }
                    if a.data[0].is_nan() || a.data[1].is_nan() {
                        return Err(Error::range(".wj: NaN window bound is not allowed"));
                    }
                    return Ok(WindowSpec::Relative(TimeVal::Flt(a.data[0]), TimeVal::Flt(a.data[1])));
                }
                if a.rank() == 2 && a.dim(0) == 2 && a.dim(1) == lrows {
                    for &f in &a.data {
                        if f.is_nan() {
                            return Err(Error::range(".wj: NaN window bound is not allowed"));
                        }
                    }
                    return Ok(WindowSpec::ExplicitFlts(&a.data[..lrows], &a.data[lrows..]));
                }
                Err(Error::shape(".wj: windows matrix must have shape [2, left_rows]"))
            }
            Value::List(l) => {
                if l.len() != 2 {
                    return Err(Error::shape(".wj: windows must have 2 elements"));
                }
                let (w0, w1) = (&l[0], &l[1]);
                if w0.is_list() || w1.is_list() {
                    if !w0.is_list() || !w1.is_list() {
                        return Err(Error::typ(".wj: explicit windows must be a pair of numeric vectors"));
                    }
                    let s = extract_bound_vec(w0, lrows)?;
                    let e = extract_bound_vec(w1, lrows)?;
                    return Ok(WindowSpec::ExplicitMixed(s, e));
                }
                Ok(WindowSpec::Relative(extract_bound_num(w0)?, extract_bound_num(w1)?))
            }
            _ => Err(Error::typ(".wj: windows must be [lo hi] or [starts ends]")),
        }
    }

    #[inline(always)]
    fn bounds(&self, l: usize, ltime: &TimeSlice<'_>) -> Result<(BoundVal, BoundVal)> {
        let to_bound = |t: TimeVal| match t {
            TimeVal::Int(i) => BoundVal::I128(i128::from(i)),
            TimeVal::Flt(f) => BoundVal::Flt(f),
        };
        let add_rel = |t: TimeVal, d: TimeVal| -> Result<BoundVal> {
            match (t, d) {
                (TimeVal::Int(lt), TimeVal::Int(w)) => Ok(BoundVal::I128(i128::from(lt) + i128::from(w))),
                (TimeVal::Int(lt), TimeVal::Flt(w)) => {
                    let v = (lt as Flt) + w;
                    if v.is_nan() {
                        return Err(Error::range(".wj: window bound produced NaN"));
                    }
                    Ok(BoundVal::Flt(v))
                }
                (TimeVal::Flt(lt), TimeVal::Int(w)) => {
                    let v = lt + (w as Flt);
                    if v.is_nan() {
                        return Err(Error::range(".wj: window bound produced NaN"));
                    }
                    Ok(BoundVal::Flt(v))
                }
                (TimeVal::Flt(lt), TimeVal::Flt(w)) => {
                    let v = lt + w;
                    if v.is_nan() {
                        return Err(Error::range(".wj: window bound produced NaN"));
                    }
                    Ok(BoundVal::Flt(v))
                }
            }
        };
        match self {
            WindowSpec::Relative(d0, d1) => {
                let lt = ltime.get(l);
                Ok((add_rel(lt, *d0)?, add_rel(lt, *d1)?))
            }
            WindowSpec::ExplicitInts(s, e) => Ok((BoundVal::I128(i128::from(s[l])), BoundVal::I128(i128::from(e[l])))),
            WindowSpec::ExplicitFlts(s, e) => Ok((BoundVal::Flt(s[l]), BoundVal::Flt(e[l]))),
            WindowSpec::ExplicitMixed(s, e) => Ok((to_bound(s[l]), to_bound(e[l]))),
        }
    }
}

enum AggOp {
    Sum,
    Avg,
    Min,
    Max,
    Count,
    First,
    Last,
    Std,
    Custom(Value),
}

struct AggSpec {
    out_name: Value,
    right_col_idx: usize,
    op: AggOp,
}

fn str_of(v: &Value) -> &str {
    match v {
        Value::Str(s) => s.as_str(),
        _ => "",
    }
}

fn parse_agg_op(ip: &Interp, v: &Value) -> Result<AggOp> {
    let name = match v {
        Value::Sym(s) => ip.syms.name(*s),
        Value::Str(s) => s.as_str(),
        Value::Fn(_) | Value::Prim(_) => return Ok(AggOp::Custom(v.clone())),
        _ => return Err(Error::typ(".wj: aggregate must be a symbol, string, or function")),
    };
    match name {
        "sum" => Ok(AggOp::Sum),
        "avg" | "mean" => Ok(AggOp::Avg),
        "min" => Ok(AggOp::Min),
        "max" => Ok(AggOp::Max),
        "count" => Ok(AggOp::Count),
        "first" => Ok(AggOp::First),
        "last" => Ok(AggOp::Last),
        "std" => Ok(AggOp::Std),
        _ => Err(Error::range(crate::msg!(
            ".wj: unknown aggregate :{} (expected :sum, :avg, :mean, :min, :max, :count, :first, :last, or :std)",
            name
        ))),
    }
}

fn parse_agg_specs(
    ip: &Interp,
    aggs: &Value,
    rdata: &TableData,
    on: &[&str],
    timecol: &str,
) -> Result<Vec<AggSpec>> {
    let mut specs: Vec<AggSpec> = try_vec(0)?;
    let mut push_spec = |out_name: Value, right_name: Value, op_val: &Value| -> Result<()> {
        let out_str = match &out_name {
            Value::Str(s) => s.as_str(),
            _ => return Err(Error::typ(".wj: aggregate output column name must be a string")),
        };
        let right_str = match &right_name {
            Value::Str(s) => s.as_str(),
            _ => return Err(Error::typ(".wj: aggregate input column name must be a string")),
        };
        if out_str == timecol || on.contains(&out_str) {
            return Err(Error::shape(".wj: aggregate cannot overwrite key or time column"));
        }
        if specs.iter().any(|s| str_of(&s.out_name) == out_str) {
            return Err(Error::shape(".wj: duplicate aggregate output column"));
        }
        let right_col_idx = rdata
            .column_index(right_str)
            .ok_or_else(|| Error::range(crate::msg!(".wj: unknown right column {}", right_str)))?;
        let op = parse_agg_op(ip, op_val)?;
        try_push(&mut specs, AggSpec { out_name, right_col_idx, op })
    };

    match aggs {
        Value::Dict(d) => {
            let d = d.borrow();
            for (k, v) in d.keys().iter().zip(d.vals().iter()) {
                if !matches!(k, Value::Str(_)) {
                    return Err(Error::typ(".wj: aggregate dictionary keys must be strings"));
                }
                if !v.is_list() {
                    push_spec(k.clone(), k.clone(), v)?;
                } else if v.len() == Some(2) {
                    let v0 = v.item(0);
                    let v1 = v.item(1);
                    if let Some(e) = take_deferred() {
                        return Err(e);
                    }
                    if matches!(v0, Value::Str(_)) && matches!(v1, Value::Sym(_) | Value::Str(_) | Value::Fn(_) | Value::Prim(_)) {
                        push_spec(k.clone(), v0, &v1)?;
                    } else if matches!(v0, Value::Sym(_) | Value::Fn(_) | Value::Prim(_)) && matches!(v1, Value::Str(_)) {
                        push_spec(k.clone(), v1, &v0)?;
                    } else {
                        return Err(Error::typ(".wj: aggregate pair must be [fn \"col\"] or [\"col\" fn]"));
                    }
                } else {
                    return Err(Error::shape(".wj: aggregate dictionary entry list must have 2 elements"));
                }
            }
        }
        _ if aggs.is_list() => {
            let items = checked_items(aggs)?;
            for item in items {
                if !item.is_list() {
                    return Err(Error::typ(".wj: each aggregate specification must be a list"));
                }
                match item.len() {
                    Some(3) => {
                        let i0 = item.item(0);
                        let i1 = item.item(1);
                        let i2 = item.item(2);
                        if let Some(e) = take_deferred() {
                            return Err(e);
                        }
                        push_spec(i0, i2, &i1)?;
                    }
                    Some(2) => {
                        let i0 = item.item(0);
                        let i1 = item.item(1);
                        if let Some(e) = take_deferred() {
                            return Err(e);
                        }
                        if matches!(i0, Value::Str(_)) && matches!(i1, Value::Sym(_) | Value::Str(_) | Value::Fn(_) | Value::Prim(_)) {
                            push_spec(i0.clone(), i0, &i1)?;
                        } else if matches!(i0, Value::Sym(_) | Value::Fn(_) | Value::Prim(_)) && matches!(i1, Value::Str(_)) {
                            push_spec(i1.clone(), i1, &i0)?;
                        } else {
                            return Err(Error::typ(".wj: aggregate spec must be [\"col\" fn], [fn \"col\"], or [\"out\" fn \"col\"]"));
                        }
                    }
                    _ => return Err(Error::shape(".wj: aggregate specification must have 2 or 3 elements")),
                }
            }
        }
        _ => return Err(Error::typ(".wj: aggs must be a list of aggregate specs or a dictionary")),
    }
    Ok(specs)
}

fn wj_compute_ranges(
    lrows: usize,
    rrows: usize,
    keys: &KeySlice<'_>,
    ltime: &TimeSlice<'_>,
    rtime: &TimeSlice<'_>,
    right_sorted: bool,
    win_spec: &WindowSpec<'_>,
) -> Result<(Vec<usize>, Vec<(usize, usize)>)> {
    let (map_opt, flat_rows, offsets) = build_right_csr(rrows, keys, rtime, right_sorted)?;
    let num_groups = offsets.len() - 1;
    let mut cursors: Vec<(usize, usize, Option<(BoundVal, BoundVal)>)> = try_vec(num_groups)?;
    for g in 0..num_groups {
        cursors.push((offsets[g], offsets[g], None));
    }

    let mut win_ranges = try_vec(lrows)?;
    for l in 0..lrows {
        let (lo, hi) = win_spec.bounds(l, ltime)?;
        let grp_opt = match &map_opt {
            None => Some(0),
            Some(map) => {
                let lh = keys.left_hash(l)?;
                map.find(lh, |rep| keys.eq_left_right(l, rep))
            }
        };
        let Some(g) = grp_opt else {
            win_ranges.push((0, 0));
            continue;
        };
        if cmp_bounds(lo, hi) == Ordering::Greater {
            win_ranges.push((0, 0));
            continue;
        }
        let grp_start = offsets[g];
        let grp_end = offsets[g + 1];
        let (mut lp, mut hp, prev) = cursors[g];
        let monotonic = matches!(
            prev,
            Some((plo, phi)) if cmp_bounds(lo, plo) != Ordering::Less && cmp_bounds(hi, phi) != Ordering::Less
        );
        if monotonic {
            while lp < grp_end && cmp_time_bound(rtime.get(flat_rows[lp]), lo) == Ordering::Less {
                lp += 1;
            }
            while hp < grp_end && cmp_time_bound(rtime.get(flat_rows[hp]), hi) != Ordering::Greater {
                hp += 1;
            }
        } else {
            let slice = &flat_rows[grp_start..grp_end];
            let rel_lo = slice.partition_point(|&r| cmp_time_bound(rtime.get(r), lo) == Ordering::Less);
            let rel_hi = rel_lo + slice[rel_lo..].partition_point(|&r| cmp_time_bound(rtime.get(r), hi) != Ordering::Greater);
            lp = grp_start + rel_lo;
            hp = grp_start + rel_hi;
        }
        cursors[g] = (lp, hp, Some((lo, hi)));
        win_ranges.push((lp.min(hp), hp));
    }
    Ok((flat_rows, win_ranges))
}

#[inline(always)]
fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    if !sum.is_finite() || !x.is_finite() {
        *sum += x;
        *comp = 0.0;
        return;
    }
    let t = *sum + x;
    if !t.is_finite() {
        *sum = t;
        *comp = 0.0;
        return;
    }
    let abs_s = f64::from_bits(sum.to_bits() & 0x7fff_ffff_ffff_ffff);
    let abs_x = f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff);
    let c = if abs_s >= abs_x { (*sum - t) + x } else { (x - t) + *sum };
    *sum = t;
    *comp += c;
}

fn eval_wj_agg(
    ip: &mut Interp,
    op: &AggOp,
    rcol: &Value,
    win_ranges: &[(usize, usize)],
    flat_rows: &[usize],
    lrows: usize,
) -> Result<Value> {
    if lrows == 0 {
        return Ok(Value::empty());
    }
    if matches!(op, AggOp::Count) {
        let mut out = try_vec(lrows)?;
        for &(start, end) in win_ranges {
            out.push(end.saturating_sub(start) as Int);
        }
        return Ok(Value::ints(out));
    }
    if let AggOp::Custom(f) = op {
        let mut out = try_vec(lrows)?;
        for &(start, end) in win_ranges {
            let slice_val = if start >= end {
                Value::empty()
            } else {
                match rcol {
                    Value::Ints(a) if a.rank() == 1 => {
                        let mut v = try_vec(end - start)?;
                        for &r in &flat_rows[start..end] {
                            v.push(a.data[r]);
                        }
                        Value::ints(v)
                    }
                    Value::Flts(a) if a.rank() == 1 => {
                        let mut v = try_vec(end - start)?;
                        for &r in &flat_rows[start..end] {
                            v.push(a.data[r]);
                        }
                        Value::flts(v)
                    }
                    Value::List(list) => {
                        let mut v = try_vec(end - start)?;
                        for &r in &flat_rows[start..end] {
                            v.push(list[r].clone());
                        }
                        Value::from_items(v)?
                    }
                    _ => {
                        let mut v = try_vec(end - start)?;
                        for &r in &flat_rows[start..end] {
                            v.push(rcol.item(r));
                            if let Some(e) = take_deferred() {
                                return Err(e);
                            }
                        }
                        Value::from_items(v)?
                    }
                }
            };
            out.push(ip.apply(f, alloc::vec![slice_val], Some(1))?);
        }
        return Value::from_items(out);
    }

    let any_empty = win_ranges.iter().any(|&(s, e)| s >= e);
    match rcol {
        Value::Ints(a) if a.rank() == 1 => {
            if !any_empty {
                match op {
                    AggOp::First => {
                        let mut out = try_vec(lrows)?;
                        for &(s, _) in win_ranges {
                            out.push(a.data[flat_rows[s]]);
                        }
                        return Ok(Value::ints(out));
                    }
                    AggOp::Last => {
                        let mut out = try_vec(lrows)?;
                        for &(_, e) in win_ranges {
                            out.push(a.data[flat_rows[e - 1]]);
                        }
                        return Ok(Value::ints(out));
                    }
                    AggOp::Min => {
                        let mut out = try_vec(lrows)?;
                        for &(s, e) in win_ranges {
                            let mut m = a.data[flat_rows[s]];
                            for &r in &flat_rows[s + 1..e] {
                                if a.data[r] < m {
                                    m = a.data[r];
                                }
                            }
                            out.push(m);
                        }
                        return Ok(Value::ints(out));
                    }
                    AggOp::Max => {
                        let mut out = try_vec(lrows)?;
                        for &(s, e) in win_ranges {
                            let mut m = a.data[flat_rows[s]];
                            for &r in &flat_rows[s + 1..e] {
                                if a.data[r] > m {
                                    m = a.data[r];
                                }
                            }
                            out.push(m);
                        }
                        return Ok(Value::ints(out));
                    }
                    AggOp::Avg => {
                        let mut out = try_vec(lrows)?;
                        for &(s, e) in win_ranges {
                            let mut sum: i128 = 0;
                            for &r in &flat_rows[s..e] {
                                sum += i128::from(a.data[r]);
                            }
                            out.push((sum as f64 / ((e - s) as f64)) as Flt);
                        }
                        return Ok(Value::flts(out));
                    }
                    AggOp::Std => {
                        let mut out = try_vec(lrows)?;
                        for &(s, e) in win_ranges {
                            let mut count = 0usize;
                            let mut mean = 0.0f64;
                            let mut m2 = 0.0f64;
                            for &r in &flat_rows[s..e] {
                                count += 1;
                                let x = a.data[r] as f64;
                                let delta = x - mean;
                                mean += delta / (count as f64);
                                let delta2 = x - mean;
                                m2 += delta * delta2;
                            }
                            let std = if count <= 1 { 0.0 } else { libm::sqrt((m2 / (count as f64)).max(0.0)) };
                            out.push(std as Flt);
                        }
                        return Ok(Value::flts(out));
                    }
                    AggOp::Sum => {}
                    AggOp::Count | AggOp::Custom(_) => {}
                }
            }
            let mut out = try_vec(lrows)?;
            for &(s, e) in win_ranges {
                if s >= e {
                    out.push(Value::Undefined);
                    continue;
                }
                let val = match op {
                    AggOp::First => Value::Int(a.data[flat_rows[s]]),
                    AggOp::Last => Value::Int(a.data[flat_rows[e - 1]]),
                    AggOp::Min => {
                        let mut m = a.data[flat_rows[s]];
                        for &r in &flat_rows[s + 1..e] {
                            if a.data[r] < m {
                                m = a.data[r];
                            }
                        }
                        Value::Int(m)
                    }
                    AggOp::Max => {
                        let mut m = a.data[flat_rows[s]];
                        for &r in &flat_rows[s + 1..e] {
                            if a.data[r] > m {
                                m = a.data[r];
                            }
                        }
                        Value::Int(m)
                    }
                    AggOp::Sum => {
                        let mut sum: i128 = 0;
                        for &r in &flat_rows[s..e] {
                            sum += i128::from(a.data[r]);
                        }
                        match Int::try_from(sum) {
                            Ok(v) => Value::Int(v),
                            Err(_) => {
                                #[cfg(feature = "bigint")]
                                {
                                    crate::big::from_i128(sum)
                                }
                                #[cfg(not(feature = "bigint"))]
                                {
                                    return Err(Error::range(".wj: integer sum exceeds machine integer width"));
                                }
                            }
                        }
                    }
                    AggOp::Avg => {
                        let mut sum: i128 = 0;
                        for &r in &flat_rows[s..e] {
                            sum += i128::from(a.data[r]);
                        }
                        Value::Flt((sum as f64 / ((e - s) as f64)) as Flt)
                    }
                    AggOp::Std => {
                        let mut count = 0usize;
                        let mut mean = 0.0f64;
                        let mut m2 = 0.0f64;
                        for &r in &flat_rows[s..e] {
                            count += 1;
                            let x = a.data[r] as f64;
                            let delta = x - mean;
                            mean += delta / (count as f64);
                            let delta2 = x - mean;
                            m2 += delta * delta2;
                        }
                        let std = if count <= 1 { 0.0 } else { libm::sqrt((m2 / (count as f64)).max(0.0)) };
                        Value::Flt(std as Flt)
                    }
                    AggOp::Count | AggOp::Custom(_) => Value::Undefined,
                };
                out.push(val);
            }
            Value::from_items(out)
        }
        Value::Flts(a) if a.rank() == 1 => {
            let eval_flt_win = |s: usize, e: usize| -> Flt {
                match op {
                    AggOp::First => a.data[flat_rows[s]],
                    AggOp::Last => a.data[flat_rows[e - 1]],
                    AggOp::Min => {
                        let mut m = a.data[flat_rows[s]];
                        for &r in &flat_rows[s + 1..e] {
                            let x = a.data[r];
                            if m.is_nan() || x.is_nan() {
                                m = Flt::NAN;
                            } else if x < m {
                                m = x;
                            }
                        }
                        m
                    }
                    AggOp::Max => {
                        let mut m = a.data[flat_rows[s]];
                        for &r in &flat_rows[s + 1..e] {
                            let x = a.data[r];
                            if m.is_nan() || x.is_nan() {
                                m = Flt::NAN;
                            } else if x > m {
                                m = x;
                            }
                        }
                        m
                    }
                    AggOp::Sum | AggOp::Avg => {
                        let mut sum = f64::from(a.data[flat_rows[s]]);
                        let mut comp = 0.0f64;
                        for &r in &flat_rows[s + 1..e] {
                            neumaier_add(&mut sum, &mut comp, f64::from(a.data[r]));
                        }
                        let tot = if !sum.is_finite() || comp == 0.0 { sum } else { sum + comp };
                        if matches!(op, AggOp::Avg) { (tot / ((e - s) as f64)) as Flt } else { tot as Flt }
                    }
                    AggOp::Std => {
                        let mut count = 0usize;
                        let mut mean = 0.0f64;
                        let mut m2 = 0.0f64;
                        let mut non_finite = false;
                        for &r in &flat_rows[s..e] {
                            let x = f64::from(a.data[r]);
                            if !x.is_finite() {
                                non_finite = true;
                                break;
                            }
                            count += 1;
                            let delta = x - mean;
                            mean += delta / (count as f64);
                            let delta2 = x - mean;
                            m2 += delta * delta2;
                            if !delta.is_finite() || !mean.is_finite() || !m2.is_finite() {
                                non_finite = true;
                                break;
                            }
                        }
                        if non_finite {
                            Flt::NAN
                        } else if count <= 1 {
                            0.0
                        } else {
                            let var = m2 / (count as f64);
                            if !var.is_finite() { Flt::NAN } else { libm::sqrt(var.max(0.0)) as Flt }
                        }
                    }
                    AggOp::Count | AggOp::Custom(_) => 0.0,
                }
            };
            if !any_empty {
                let mut out = try_vec(lrows)?;
                for &(s, e) in win_ranges {
                    out.push(eval_flt_win(s, e));
                }
                return Ok(Value::flts(out));
            }
            let mut out = try_vec(lrows)?;
            for &(s, e) in win_ranges {
                out.push(if s >= e { Value::Undefined } else { Value::Flt(eval_flt_win(s, e)) });
            }
            Value::raw_list(out)
        }
        _ => {
            let mut out = try_vec(lrows)?;
            for &(s, e) in win_ranges {
                if s >= e {
                    out.push(Value::Undefined);
                    continue;
                }
                let val = match op {
                    AggOp::First => {
                        let v = rcol.item(flat_rows[s]);
                        if let Some(err) = take_deferred() {
                            return Err(err);
                        }
                        v
                    }
                    AggOp::Last => {
                        let v = rcol.item(flat_rows[e - 1]);
                        if let Some(err) = take_deferred() {
                            return Err(err);
                        }
                        v
                    }
                    AggOp::Min | AggOp::Max => {
                        let is_max = matches!(op, AggOp::Max);
                        let mut best: Option<Value> = None;
                        let mut nan = false;
                        for &r in &flat_rows[s..e] {
                            let v = match rcol {
                                Value::List(l) => l[r].clone(),
                                _ => {
                                    let item = rcol.item(r);
                                    if let Some(err) = take_deferred() {
                                        return Err(err);
                                    }
                                    item
                                }
                            };
                            match &v {
                                Value::Undefined => continue,
                                Value::Int(i) => {
                                    if !nan {
                                        best = Some(match best {
                                            None => Value::Int(*i),
                                            Some(Value::Int(b)) => {
                                                let take = if is_max { *i > b } else { *i < b };
                                                Value::Int(if take { *i } else { b })
                                            }
                                            Some(Value::Flt(b)) => {
                                                let take = match cmp_time(TimeVal::Int(*i), TimeVal::Flt(b)) {
                                                    Ordering::Greater => is_max,
                                                    Ordering::Less => !is_max,
                                                    Ordering::Equal => false,
                                                };
                                                if take { Value::Int(*i) } else { Value::Flt(b) }
                                            }
                                            Some(other) => other,
                                        });
                                    }
                                }
                                Value::Flt(f) => {
                                    if f.is_nan() {
                                        nan = true;
                                        best = Some(Value::Flt(Flt::NAN));
                                    } else if !nan {
                                        best = Some(match best {
                                            None => Value::Flt(*f),
                                            Some(Value::Flt(b)) => {
                                                let take = if is_max { *f > b } else { *f < b };
                                                Value::Flt(if take { *f } else { b })
                                            }
                                            Some(Value::Int(b)) => {
                                                let take = match cmp_time(TimeVal::Flt(*f), TimeVal::Int(b)) {
                                                    Ordering::Greater => is_max,
                                                    Ordering::Less => !is_max,
                                                    Ordering::Equal => false,
                                                };
                                                if take { Value::Flt(*f) } else { Value::Int(b) }
                                            }
                                            Some(other) => other,
                                        });
                                    }
                                }
                                _ => return Err(Error::typ(".wj: numeric aggregate requires numbers or :undefined")),
                            }
                        }
                        best.unwrap_or(Value::Undefined)
                    }
                    AggOp::Sum | AggOp::Avg | AggOp::Std => {
                        let mut count = 0usize;
                        let mut all_ints = true;
                        let mut int_sum: i128 = 0;
                        let mut flt_sum = 0.0f64;
                        let mut flt_comp = 0.0f64;
                        let mut mean = 0.0f64;
                        let mut m2 = 0.0f64;
                        let mut std_non_finite = false;
                        for &r in &flat_rows[s..e] {
                            let v = match rcol {
                                Value::List(l) => &l[r],
                                _ => {
                                    // For non-List columns, handled via owned below.
                                    &Value::Undefined
                                }
                            };
                            let owned;
                            let cell = if matches!(rcol, Value::List(_)) {
                                v
                            } else {
                                owned = rcol.item(r);
                                if let Some(err) = take_deferred() {
                                    return Err(err);
                                }
                                &owned
                            };
                            match cell {
                                Value::Undefined => continue,
                                Value::Int(i) => {
                                    if all_ints {
                                        int_sum += i128::from(*i);
                                    }
                                    let x = *i as f64;
                                    if count == 0 {
                                        flt_sum = x;
                                        flt_comp = 0.0;
                                    } else {
                                        neumaier_add(&mut flt_sum, &mut flt_comp, x);
                                    }
                                    count += 1;
                                    if matches!(op, AggOp::Std) && !std_non_finite {
                                        let delta = x - mean;
                                        mean += delta / (count as f64);
                                        let delta2 = x - mean;
                                        m2 += delta * delta2;
                                        if !delta.is_finite() || !mean.is_finite() || !m2.is_finite() {
                                            std_non_finite = true;
                                        }
                                    }
                                }
                                Value::Flt(f) => {
                                    if all_ints {
                                        all_ints = false;
                                    }
                                    let x = f64::from(*f);
                                    if count == 0 {
                                        flt_sum = x;
                                        flt_comp = 0.0;
                                    } else {
                                        neumaier_add(&mut flt_sum, &mut flt_comp, x);
                                    }
                                    count += 1;
                                    if matches!(op, AggOp::Std) && !std_non_finite {
                                        if !x.is_finite() {
                                            std_non_finite = true;
                                        } else {
                                            let delta = x - mean;
                                            mean += delta / (count as f64);
                                            let delta2 = x - mean;
                                            m2 += delta * delta2;
                                            if !delta.is_finite() || !mean.is_finite() || !m2.is_finite() {
                                                std_non_finite = true;
                                            }
                                        }
                                    }
                                }
                                _ => return Err(Error::typ(".wj: numeric aggregate requires numbers or :undefined")),
                            }
                        }
                        if count == 0 {
                            Value::Undefined
                        } else if matches!(op, AggOp::Sum) {
                            if all_ints {
                                match Int::try_from(int_sum) {
                                    Ok(v) => Value::Int(v),
                                    Err(_) => {
                                        #[cfg(feature = "bigint")]
                                        {
                                            crate::big::from_i128(int_sum)
                                        }
                                        #[cfg(not(feature = "bigint"))]
                                        {
                                            return Err(Error::range(".wj: integer sum exceeds machine integer width"));
                                        }
                                    }
                                }
                            } else {
                                let tot = if !flt_sum.is_finite() || flt_comp == 0.0 { flt_sum } else { flt_sum + flt_comp };
                                Value::Flt(tot as Flt)
                            }
                        } else if matches!(op, AggOp::Avg) {
                            let tot = if all_ints {
                                int_sum as f64
                            } else if !flt_sum.is_finite() || flt_comp == 0.0 {
                                flt_sum
                            } else {
                                flt_sum + flt_comp
                            };
                            Value::Flt((tot / (count as f64)) as Flt)
                        } else if std_non_finite {
                            Value::Flt(Flt::NAN)
                        } else if count <= 1 {
                            Value::Flt(0.0)
                        } else {
                            let var = m2 / (count as f64);
                            Value::Flt(if !var.is_finite() { Flt::NAN } else { libm::sqrt(var.max(0.0)) as Flt })
                        }
                    }
                    AggOp::Count | AggOp::Custom(_) => Value::Undefined,
                };
                out.push(val);
            }
            Value::from_items(out)
        }
    }
}

impl Ext for Table {
    fn type_name(&self) -> &str {
        "table"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn schema(&self) -> Option<Result<Value>> {
        let data = self.data();
        Some((|| {
            let mut names = try_vec(data.columns.len())?;
            names.extend(data.columns.iter().map(|(name, _)| name.clone()));
            Value::from_items(names)
        })())
    }

    fn find(&self, ip: &mut Interp, name: &Value) -> Option<Result<Value>> {
        let column = |name: &Value| match name {
            Value::Str(s) => self.column(s.as_str()),
            Value::Sym(s) if self.data().symbol_lookup => self.column(ip.syms.name(*s)),
            _ => Ok(Value::Undefined),
        };
        Some(if name.is_list() {
            (|| {
                let names = checked_items(name)?;
                let mut columns = try_vec(names.len())?;
                for name in &names { columns.push(column(name)?); }
                Value::from_items(columns)
            })()
        } else {
            column(name)
        })
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;
    use crate::error::Kind;
    use core::mem::ManuallyDrop;

    fn coarse_hash(cell: &Value) -> Option<u32> {
        let Value::Int(n) = cell else { panic!("integer key required") };
        Some((*n as u32) & 1)
    }

    fn integer_cell(column: &Value, row: usize) -> Value {
        let Value::Ints(array) = column else { panic!("integer column required") };
        assert_eq!(array.rank(), 1);
        Value::Int(array.data[row])
    }

    #[kani::proof]
    fn indexed_update_replaces_matching_row_or_appends() {
        let stored: [Int; 2] = kani::any();
        kani::assume(stored[0] != stored[1]);
        let prior: [Int; 2] = kani::any();
        let id: Int = kani::any();
        let payload: Int = kani::any();
        let mut columns = [
            alloc::vec![stored[0], stored[1]],
            alloc::vec![prior[0], prior[1]],
        ];
        update_columns_with(&mut columns[..], &[0], alloc::vec![id, payload], |a, b| a == b);
        let fresh = !stored.contains(&id);
        for col in columns.iter() {
            assert_eq!(col.len(), if fresh { 3 } else { 2 });
        }
        for i in 0..2 {
            assert_eq!(columns[0][i], stored[i]);
            let expected = if stored[i] == id { payload } else { prior[i] };
            assert_eq!(columns[1][i], expected);
        }
        if fresh {
            assert_eq!(columns[0][2], id);
            assert_eq!(columns[1][2], payload);
        }
    }

    #[kani::proof]
    #[kani::stub(Value::item, integer_cell)]
    #[kani::stub(key_hash, coarse_hash)]
    fn colliding_composite_keys_reject_only_equal_rows() {
        // Two stored columns, three rows, and an optional candidate replacement.
        // Only parity enters each fingerprint, so distinct keys can collide.
        let account: [Int; 3] = kani::any();
        let instrument: [Int; 3] = kani::any();
        let updated: [Int; 3] = kani::any();
        let replacing = kani::any::<bool>();
        let table = ManuallyDrop::new(TableData {
            columns: alloc::vec![
                (Value::Undefined, Value::ints(account.to_vec())),
                (Value::Undefined, Value::ints(instrument.to_vec())),
            ],
            key_columns: Vec::new(),
            key_index: Vec::new(),
            rows: 3,
            revision: 0,
            last_rewrite_revision: 0,
            symbol_lookup: false,
            metadata: None,
        });
        let update = ManuallyDrop::new(Value::ints(updated.to_vec()));
        let result = table.check_unique_keys(&[0, 1], replacing.then_some((1, &*update)));
        let second = if replacing { updated } else { instrument };
        let duplicate = |i: usize, j: usize| account[i] == account[j] && second[i] == second[j];
        if duplicate(0, 1) || duplicate(0, 2) || duplicate(1, 2) {
            assert!(matches!(result, Err(ref e) if e.kind == Kind::Shape));
        } else {
            assert!(result.is_ok());
        }
    }

    #[kani::proof]
    fn probe_key_index_matches_linear_lookup_under_collisions() {
        let keys: [Int; 2] = kani::any();
        kani::assume(keys[0] != keys[1]);
        let query: Int = kani::any();
        // Force collisions with a 1-bit hash inside a 4-slot open-addressed table.
        let mut table = [EMPTY_SLOT; 4];
        for i in 0..2 {
            let h = (keys[i] as u32) & 1;
            let Err(slot) = probe_key_index(&table, h, |idx| keys[idx] == keys[i]) else {
                panic!("distinct keys must not match");
            };
            table[slot] = i;
        }
        let qh = (query as u32) & 1;
        let expected = keys.iter().position(|&k| k == query);
        match probe_key_index(&table, qh, |idx| keys[idx] == query) {
            Ok(pos) => assert_eq!(Some(pos), expected),
            Err(slot) => {
                assert_eq!(expected, None);
                assert_eq!(table[slot], EMPTY_SLOT);
            }
        }
    }
}
