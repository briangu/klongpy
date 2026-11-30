//! Ordered columnar tables shared by the runtime and host integrations.
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::any::Any;
use core::cell::{Ref, RefCell};

use crate::error::Result;
use crate::value::{bad_key, key_eq, key_hash, take_deferred, try_push, try_vec, Ext, ExtBox, List};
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
        let data = self.data();
        let value = &data.columns[index].1;
        if let Some(load) = &self.load_column {
            if matches!(value, Value::Undefined) {
                let column = load(index)?;
                if column_len(&column)? != data.rows {
                    return Err(Error::shape("file-backed column length changed; reopen the table"));
                }
                drop(data);
                self.data.borrow_mut().columns[index].1 = column.clone();
                return Ok(column);
            }
        }
        Ok(value.clone())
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

    /// As-of join (`left` enriched with the latest matching `right` row where `right[timecol] <= left[timecol]`).
    /// Preserves `left`'s row order and columns; unmatched right-side cells are `:undefined`.
    pub fn asof_join(&self, right: &Table, on: &[&str], timecol: &str) -> Result<Table> {
        let left_data = self.materialized_data()?;
        let right_data = if core::ptr::eq(self, right) {
            None
        } else {
            Some(right.materialized_data()?)
        };
        let rdata: &TableData = right_data.as_deref().unwrap_or(&*left_data);

        let mut left_on = try_vec(on.len())?;
        let mut right_on = try_vec(on.len())?;
        for &name in on {
            let li = left_data.column_index(name).ok_or_else(|| Error::range(".aj: unknown key column in left table"))?;
            let ri = rdata.column_index(name).ok_or_else(|| Error::range(".aj: unknown key column in right table"))?;
            if left_on.contains(&li) {
                return Err(Error::shape(".aj: duplicate key column"));
            }
            left_on.push(li);
            right_on.push(ri);
        }
        let left_time_idx = left_data.column_index(timecol).ok_or_else(|| Error::range(".aj: unknown time column in left table"))?;
        let right_time_idx = rdata.column_index(timecol).ok_or_else(|| Error::range(".aj: unknown time column in right table"))?;

        #[derive(Clone, Copy)]
        enum TimeVal {
            Int(Int),
            Flt(Flt),
        }
        fn extract_time(v: &Value) -> Result<TimeVal> {
            match v {
                Value::Int(i) => Ok(TimeVal::Int(*i)),
                Value::Flt(f) if !f.is_nan() => Ok(TimeVal::Flt(*f)),
                Value::Flt(_) => Err(Error::range(".aj: NaN timestamp is not allowed")),
                _ => Err(Error::typ(".aj: time column must hold integers or finite reals")),
            }
        }
        fn cmp_time(a: TimeVal, b: TimeVal) -> core::cmp::Ordering {
            match (a, b) {
                (TimeVal::Int(x), TimeVal::Int(y)) => x.cmp(&y),
                (TimeVal::Flt(x), TimeVal::Flt(y)) => x.total_cmp(&y),
                (TimeVal::Int(x), TimeVal::Flt(y)) => {
                    if let Some(yi) = crate::value::exact_i64(y as f64) {
                        (x as i64).cmp(&yi)
                    } else {
                        (x as f64).total_cmp(&(y as f64))
                    }
                }
                (TimeVal::Flt(x), TimeVal::Int(y)) => {
                    if let Some(xi) = crate::value::exact_i64(x as f64) {
                        xi.cmp(&(y as i64))
                    } else {
                        (x as f64).total_cmp(&(y as f64))
                    }
                }
            }
        }

        // Group right rows by `on` key using an open-addressed hash table.
        let rrows = rdata.rows;
        let lrows = left_data.rows;
        let mut group_reps: Vec<usize> = try_vec(0)?;
        let mut group_rows: Vec<Vec<(TimeVal, usize)>> = try_vec(0)?;
        let cap = index_capacity(rrows.max(1))?;
        let mut group_index = try_vec(cap)?;
        group_index.resize(cap, EMPTY_SLOT);

        for r in 0..rrows {
            let t = extract_time(&rdata.columns[right_time_idx].1.item(r))?;
            let mut hash = 0u32;
            for &rk in &right_on {
                let cell = rdata.columns[rk].1.item(r);
                if let Some(e) = take_deferred() {
                    return Err(e);
                }
                let part = key_hash(&cell).ok_or_else(|| bad_key(&cell))?;
                hash = combine_key_hash(hash, part);
            }
            let found = probe_key_index(&group_index, hash, |g| {
                let rep = group_reps[g];
                right_on.iter().all(|&rk| key_eq(&rdata.columns[rk].1.item(rep), &rdata.columns[rk].1.item(r)))
            });
            match found {
                Ok(g) => try_push(&mut group_rows[g], (t, r))?,
                Err(slot) => {
                    let g = group_reps.len();
                    try_push(&mut group_reps, r)?;
                    let mut v = try_vec(1)?;
                    v.push((t, r));
                    try_push(&mut group_rows, v)?;
                    group_index[slot] = g;
                }
            }
        }

        // Ensure each group's timeline is stably sorted by timestamp (O(n) check when already sorted).
        for grp in &mut group_rows {
            let sorted = grp.windows(2).all(|w| cmp_time(w[0].0, w[1].0) != core::cmp::Ordering::Greater);
            if !sorted {
                grp.sort_by(|a, b| cmp_time(a.0, b.0));
            }
        }

        // Match each left row against its right-side group via binary search.
        let mut matched: Vec<Option<usize>> = try_vec(lrows)?;
        for l in 0..lrows {
            let lt = extract_time(&left_data.columns[left_time_idx].1.item(l))?;
            let mut hash = 0u32;
            for &lk in &left_on {
                let cell = left_data.columns[lk].1.item(l);
                if let Some(e) = take_deferred() {
                    return Err(e);
                }
                let part = key_hash(&cell).ok_or_else(|| bad_key(&cell))?;
                hash = combine_key_hash(hash, part);
            }
            let found = probe_key_index(&group_index, hash, |g| {
                let rep = group_reps[g];
                left_on.iter().zip(&right_on).all(|(&lk, &rk)| {
                    key_eq(&left_data.columns[lk].1.item(l), &rdata.columns[rk].1.item(rep))
                })
            });
            let hit = match found {
                Ok(g) => {
                    let grp = &group_rows[g];
                    let pos = grp.partition_point(|&(rt, _)| cmp_time(rt, lt) != core::cmp::Ordering::Greater);
                    if pos == 0 { None } else { Some(grp[pos - 1].1) }
                }
                Err(_) => None,
            };
            matched.push(hit);
        }

        // Assemble output columns: left columns (with right overrides for shared non-key/non-time names) + extra right columns.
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
                    let mut vals = try_vec(lrows)?;
                    let rcol = &rdata.columns[ri].1;
                    for &m in &matched {
                        vals.push(match m {
                            Some(r) => rcol.item(r),
                            None => Value::Undefined,
                        });
                    }
                    out_cols.push((name.clone(), Value::from_items(vals)?));
                    continue;
                }
            }
            out_cols.push((name.clone(), col.clone()));
        }
        for (ri, (name, rcol)) in rdata.columns.iter().enumerate() {
            if handled_right[ri] {
                continue;
            }
            let mut vals = try_vec(lrows)?;
            for &m in &matched {
                vals.push(match m {
                    Some(r) => rcol.item(r),
                    None => Value::Undefined,
                });
            }
            out_cols.push((name.clone(), Value::from_items(vals)?));
        }
        Table::new(out_cols)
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
