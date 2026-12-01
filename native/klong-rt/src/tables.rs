//! System functions for portable Klong tables.
use alloc::rc::Rc;
use alloc::vec::Vec;

use klong_core::error::Result;
use klong_core::table::Table;
use klong_core::value::{take_deferred, try_vec};
use klong_core::{Error, Interp, Value};

use crate::one;

fn table_arg<'a>(value: &'a Value, name: &str) -> Result<&'a Table> {
    Table::from_value(value).ok_or_else(|| Error::typ(klong_core::msg!("{}: expected a table", name)))
}

fn two<'a>(args: &'a [Value], name: &str) -> Result<(&'a Value, &'a Value)> {
    match args {
        [x, y, ..] => Ok((x, y)),
        _ => Err(Error::arity(klong_core::msg!("{} takes 2 arguments, got {}", name, args.len()))),
    }
}

fn columns(value: &Value) -> Result<Vec<(Value, Value)>> {
    if let Value::Dict(dict) = value {
        let dict = dict.borrow();
        let mut columns = try_vec(dict.len())?;
        for (name, column) in dict.keys().iter().zip(dict.vals()) {
            columns.push((name.clone(), column.unhost(".table")?));
        }
        return Ok(columns);
    }

    let value = value.unhost(".table")?;
    let count = value.len().filter(|_| value.is_list()).ok_or_else(|| Error::typ(".table: expected a dictionary or list of [name values] pairs"))?;
    let mut columns = try_vec(count)?;
    for i in 0..count {
        let pair = value.item(i);
        if let Some(e) = take_deferred() {
            return Err(e);
        }
        if !pair.is_list() || pair.len() != Some(2) {
            return Err(Error::shape(".table: expected [name values] pairs"));
        }
        columns.push((pair.item(0), pair.item(1).unhost(".table")?));
        if let Some(e) = take_deferred() {
            return Err(e);
        }
    }
    Ok(columns)
}

fn parse_join_keys(keys: &Value, fn_name: &str) -> Result<Vec<Value>> {
    let items = if keys.is_list() {
        keys.items()?
    } else if matches!(keys, Value::Str(_)) {
        alloc::vec![keys.clone()]
    } else {
        return Err(Error::typ(klong_core::msg!(
            "{}: keys must be a time column name or a list of [key... time] column names",
            fn_name
        )));
    };
    if items.is_empty() {
        return Err(Error::range(klong_core::msg!(
            "{}: keys must name at least the time column",
            fn_name
        )));
    }
    Ok(items)
}

pub fn register(interp: &mut Interp) {
    register_with_open(interp, |_| None);
}

pub(crate) fn register_with_open(interp: &mut Interp, open: impl Fn(&str) -> Option<Result<Value>> + 'static) {
    interp.register(
        ".table",
        1,
        Rc::new(move |ip: &mut Interp, a: &[Value]| {
            let source = one(a, ".table")?;
            if let Value::Str(path) = source {
                if let Some(result) = open(path.as_str()) {
                    return result;
                }
            }
            if let Some(result) = source.host_table(ip) {
                return result;
            }
            Ok(Table::new(columns(source)?)?.into_value())
        }),
    );
    interp.register(
        ".insert",
        2,
        Rc::new(|_: &mut Interp, a: &[Value]| {
            let (table, rows) = two(a, ".insert")?;
            table_arg(table, ".insert")?.insert(&rows.unhost(".insert")?)?;
            Ok(table.clone())
        }),
    );
    interp.register(
        ".index",
        2,
        Rc::new(|_: &mut Interp, a: &[Value]| {
            let (table, names) = two(a, ".index")?;
            table_arg(table, ".index")?.set_index(&names.unhost(".index")?)
        }),
    );
    interp.register(".rindex", 1, Rc::new(|_: &mut Interp, a: &[Value]| Ok(Value::bool(table_arg(one(a, ".rindex")?, ".rindex")?.try_reset_index()?))));
    interp.register(
        ".schema",
        1,
        Rc::new(|_: &mut Interp, a: &[Value]| {
            if let Value::Ext(e) = one(a, ".schema")? {
                if let Some(result) = e.0.schema() {
                    return result;
                }
            }
            Err(Error::typ(".schema: expected a table or database"))
        }),
    );
    interp.register(
        ".tget",
        2,
        Rc::new(|_: &mut Interp, a: &[Value]| {
            let (table, key) = two(a, ".tget")?;
            table_arg(table, ".tget")?.get_row(&key.unhost(".tget")?)
        }),
    );
    interp.register(
        ".aj",
        3,
        Rc::new(|_: &mut Interp, a: &[Value]| {
            let [left, right, keys] = a else {
                return Err(Error::arity(klong_core::msg!(".aj takes 3 arguments (left; right; keys), got {}", a.len())));
            };
            let left = table_arg(left, ".aj")?;
            let right = table_arg(right, ".aj")?;
            let keys = keys.unhost(".aj")?;
            let key_items = parse_join_keys(&keys, ".aj")?;
            let mut names = try_vec(key_items.len())?;
            for item in &key_items {
                match item {
                    Value::Str(s) => names.push(s.as_str()),
                    _ => return Err(Error::typ(".aj: key column names must be strings")),
                }
            }
            let Some((&time_name, on_names)) = names.split_last() else {
                return Err(Error::range(".aj: keys must name at least the time column"));
            };
            Ok(left.asof_join(right, on_names, time_name)?.into_value())
        }),
    );
    interp.register(
        ".wj",
        klong_core::value::WILDCARD,
        Rc::new(|ip: &mut Interp, a: &[Value]| {
            let [left, right, keys, windows, aggs] = a else {
                return Err(Error::arity(klong_core::msg!(
                    ".wj takes 5 arguments (left; right; keys; windows; aggs), got {}",
                    a.len()
                )));
            };
            let left = table_arg(left, ".wj")?;
            let right = table_arg(right, ".wj")?;
            let keys = keys.unhost(".wj")?;
            let key_items = parse_join_keys(&keys, ".wj")?;
            let mut names = try_vec(key_items.len())?;
            for item in &key_items {
                match item {
                    Value::Str(s) => names.push(s.as_str()),
                    _ => return Err(Error::typ(".wj: key column names must be strings")),
                }
            }
            let Some((&time_name, on_names)) = names.split_last() else {
                return Err(Error::range(".wj: keys must name at least the time column"));
            };
            let windows = windows.unhost(".wj")?;
            let aggs = aggs.unhost(".wj")?;
            Ok(left.window_join(ip, right, on_names, time_name, &windows, &aggs)?.into_value())
        }),
    );
}
