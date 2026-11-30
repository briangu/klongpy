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
    rows: usize,
    revision: u64,
    last_rewrite_revision: u64,
    symbol_lookup: bool,
    metadata: Option<Rc<dyn Any>>,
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
            data: RefCell::new(TableData { columns, key_columns, rows, revision: 0, last_rewrite_revision: 0, symbol_lookup, metadata: None }),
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
            data: RefCell::new(TableData { columns, rows, key_columns: Vec::new(), revision: 0, last_rewrite_revision: 0, symbol_lookup: false, metadata: None }),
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
        if data.append_in_place(rows, capacity)? {
            return Ok(());
        }
        let mut columns = try_vec(width)?;
        for (_, column) in &data.columns {
            let mut values = try_vec(capacity)?;
            values.extend(checked_items(column)?);
            columns.push(values);
        }
        for row in rows {
            let row = checked_items(row)?;
            for &key in &data.key_columns {
                let cell = &row[key];
                key_hash(cell).ok_or_else(|| bad_key(cell))?;
            }
            update_columns(&mut columns, &data.key_columns, row);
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
        data.rows = count;
        data.revision += 1;
        if rewrote_rows {
            data.last_rewrite_revision = data.revision;
        }
        Ok(())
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
}
