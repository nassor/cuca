//! The files an eval reads and writes: traces and cases as JSON Lines, and
//! the label sheet, a CSV a person fills with `PASS` and `FAIL`.
//!
//! The CSV codec is RFC 4180: a field holding a comma, a double quote or a
//! line break is quoted, with its quotes doubled; a reader accepts `\n` and
//! `\r\n`, a UTF-8 byte-order mark (spreadsheets write one) and line breaks
//! inside quoted fields. The writer prefixes an `input` or `output` cell
//! that a spreadsheet would run as a formula (`=`, `+`, `-`, `@`, tab or
//! carriage return first) with `'`; the reader ignores those two columns.
//! Both JSON Lines readers accept a byte-order mark too.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, Read, Write};

use serde::de::DeserializeOwned;

use super::check::{EvalCase, EvalResults};
use super::stats::{self, Label};
use super::trace::{EvalLimits, EvalTrace};
use crate::error::PluginError;

fn refuse(schema: &str, message: String) -> PluginError {
    PluginError::Validation {
        schema: schema.to_string(),
        message,
    }
}

/// Write `traces` as JSON Lines, one trace per line.
///
/// # Errors
///
/// [`PluginError::Io`] when writing fails.
pub fn write_traces_jsonl<W: Write>(writer: W, traces: &[EvalTrace]) -> Result<(), PluginError> {
    let mut writer = std::io::BufWriter::new(writer);
    for trace in traces {
        serde_json::to_writer(&mut writer, trace).map_err(|e| PluginError::Io(e.to_string()))?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

/// Read traces from JSON Lines; blank lines are skipped.
///
/// # Errors
///
/// [`PluginError::Io`] when reading fails; [`PluginError::Validation`] for a
/// line that is not a trace (`line {n}: ...`), more than `max_traces`
/// traces, a repeated id or a trace over `max_spans`, each refused at its
/// line.
pub fn read_traces_jsonl<R: BufRead>(
    reader: R,
    limits: &EvalLimits,
) -> Result<Vec<EvalTrace>, PluginError> {
    read_jsonl(reader, limits, |t: &EvalTrace| {
        if t.spans.len() > limits.max_spans {
            return Err((
                "max_spans",
                format!(
                    "trace `{}` has {} spans, above max_spans of {}",
                    t.id,
                    t.spans.len(),
                    limits.max_spans
                ),
            ));
        }
        Ok(&t.id)
    })
}

/// Read cases from JSON Lines; blank lines are skipped.
///
/// # Errors
///
/// [`PluginError::Io`] when reading fails; [`PluginError::Validation`] for a
/// line that is not a case (`line {n}: ...`), more than `max_traces` cases
/// or a repeated id.
pub fn read_cases_jsonl<R: BufRead>(
    reader: R,
    limits: &EvalLimits,
) -> Result<Vec<EvalCase>, PluginError> {
    read_jsonl(reader, limits, |c: &EvalCase| Ok(&c.id))
}

/// Read JSON Lines; `id_of` gives an item's id or refuses it with a schema
/// and a message, which gets the line number.
fn read_jsonl<R: BufRead, T: DeserializeOwned>(
    reader: R,
    limits: &EvalLimits,
    id_of: impl Fn(&T) -> Result<&str, (&'static str, String)>,
) -> Result<Vec<T>, PluginError> {
    let mut items: Vec<T> = Vec::new();
    let mut ids = HashSet::new();
    for (n, line) in reader.lines().enumerate() {
        let line = line?;
        let line = if n == 0 {
            line.strip_prefix('\u{feff}').unwrap_or(&line)
        } else {
            &line
        };
        if line.trim().is_empty() {
            continue;
        }
        if items.len() == limits.max_traces {
            return Err(refuse(
                "max_traces",
                format!("more than max_traces of {} lines", limits.max_traces),
            ));
        }
        let item: T = serde_json::from_str(line)
            .map_err(|e| refuse("jsonl", format!("line {}: {e}", n + 1)))?;
        let id =
            id_of(&item).map_err(|(schema, e)| refuse(schema, format!("line {}: {e}", n + 1)))?;
        if !ids.insert(id.to_string()) {
            return Err(refuse(
                "id",
                format!("line {}: id `{id}` appears twice", n + 1),
            ));
        }
        items.push(item);
    }
    Ok(items)
}

/// A label sheet: the grid in which a person records, for each trace and
/// each named check or judge, a `PASS`, a `FAIL` or nothing yet.
///
/// The CSV header is `trace_id,input,output,<columns...>`; `input` and
/// `output` are there for the person labelling and are ignored on reading
/// in the second and third places only, so a check may be named `input` or
/// `output` too.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelSheet {
    /// The trace ids, in row order.
    pub ids: Vec<String>,
    /// The label columns, in header order.
    pub columns: Vec<String>,
    /// `cells[row][column]`.
    cells: Vec<Vec<Option<Label>>>,
}

impl LabelSheet {
    /// Write a sheet of `traces` with label `columns`, each cell filled from
    /// `prefill` (an earlier run's results) when given, else left empty for
    /// a person.
    ///
    /// # Errors
    ///
    /// [`PluginError::Io`] when writing fails.
    pub fn write<W: Write>(
        writer: W,
        traces: &[EvalTrace],
        columns: &[String],
        prefill: Option<&EvalResults>,
    ) -> Result<(), PluginError> {
        let mut writer = std::io::BufWriter::new(writer);
        let mut line = String::new();
        let header = ["trace_id", "input", "output"]
            .into_iter()
            .chain(columns.iter().map(String::as_str));
        write_row(&mut writer, &mut line, header)?;
        let labels: Vec<BTreeMap<&str, Label>> = columns
            .iter()
            .map(|c| prefill.map(|r| r.labels(c)).unwrap_or_default())
            .collect();
        for trace in traces {
            let cells = labels.iter().map(|by_id| {
                by_id
                    .get(trace.id.as_str())
                    .map_or("", |label| label.as_str())
            });
            let (input, output) = (inert(&trace.input), inert(&trace.output));
            let fields = [trace.id.as_str(), &input, &output]
                .into_iter()
                .chain(cells);
            write_row(&mut writer, &mut line, fields)?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Read a sheet.
    ///
    /// # Errors
    ///
    /// [`PluginError::Io`] when reading fails; [`PluginError::Validation`]
    /// for a first header other than `trace_id`, a repeated column or trace
    /// id, a row whose field count differs from the header's, more than
    /// `max_traces` rows, a cell that is not `PASS`, `FAIL` or empty (named
    /// by row and column) or an unterminated quote.
    pub fn read<R: Read>(mut reader: R, limits: &EvalLimits) -> Result<Self, PluginError> {
        let mut text = String::new();
        reader.read_to_string(&mut text)?;
        let mut width = None;
        let mut label_at = Vec::new();
        let mut columns = Vec::new();
        let mut ids = Vec::new();
        let mut seen = HashSet::new();
        let mut cells = Vec::new();
        parse_csv(&text, |line, fields| {
            let Some(width) = width else {
                (label_at, columns) = header_columns(&fields)?;
                width = Some(fields.len());
                return Ok(());
            };
            let row = ids.len() + 1;
            if ids.len() == limits.max_traces {
                return Err(refuse(
                    "max_traces",
                    format!("more than max_traces of {} rows", limits.max_traces),
                ));
            }
            if fields.len() != width {
                return Err(refuse(
                    "label_sheet",
                    format!(
                        "row {row} (line {line}) has {} fields, the header {width}",
                        fields.len(),
                    ),
                ));
            }
            let id = fields[0].clone();
            if !seen.insert(id.clone()) {
                return Err(refuse(
                    "label_sheet",
                    format!("trace id `{id}` appears twice"),
                ));
            }
            let mut labels = Vec::with_capacity(label_at.len());
            for (&i, column) in label_at.iter().zip(&columns) {
                let cell = fields[i].trim();
                labels.push(if cell.is_empty() {
                    None
                } else {
                    Some(Label::parse(cell).ok_or_else(|| {
                        refuse(
                            "label_sheet",
                            format!(
                                "row {row} (line {line}), column `{column}`: `{cell}` is not PASS, FAIL or empty"
                            ),
                        )
                    })?)
                });
            }
            ids.push(id);
            cells.push(labels);
            Ok(())
        })?;
        if width.is_none() {
            return Err(refuse("label_sheet", "the sheet is empty".to_string()));
        }
        Ok(Self {
            ids,
            columns,
            cells,
        })
    }

    /// Trace id to label for one column; empty cells are left out.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] for a column the sheet does not have,
    /// listing the ones it has.
    pub fn labels(&self, column: &str) -> Result<BTreeMap<&str, Label>, PluginError> {
        let at = self
            .columns
            .iter()
            .position(|c| c == column)
            .ok_or_else(|| {
                refuse(
                    "label_sheet",
                    format!(
                        "no column `{column}`; the sheet has: {}",
                        self.columns.join(", ")
                    ),
                )
            })?;
        Ok(self
            .ids
            .iter()
            .zip(&self.cells)
            .filter_map(|(id, row)| row[at].map(|label| (id.as_str(), label)))
            .collect())
    }
}

/// How two labellers agree on one column.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Agreement {
    /// Traces both labelled.
    pub rows: u64,
    /// The fraction of those traces given the same label
    /// ([`stats::observed_agreement`]).
    pub observed: f64,
    /// Cohen's kappa.
    pub kappa: f64,
    /// The trace ids given different labels, in id order.
    pub mismatches: Vec<String>,
}

/// Agreement between sheets `a` and `b` on `column`, over the traces both
/// labelled.
///
/// # Errors
///
/// [`PluginError::Validation`] when a sheet lacks the column or no trace is
/// labelled in both.
pub fn agreement(a: &LabelSheet, b: &LabelSheet, column: &str) -> Result<Agreement, PluginError> {
    let left = a.labels(column)?;
    let right = b.labels(column)?;
    let mut ids = Vec::new();
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (id, label) in &left {
        if let Some(other) = right.get(id) {
            ids.push(*id);
            x.push(*label);
            y.push(*other);
        }
    }
    if ids.is_empty() {
        return Err(refuse(
            "label_sheet",
            format!("no trace is labelled in column `{column}` of both sheets"),
        ));
    }
    Ok(Agreement {
        rows: ids.len() as u64,
        observed: stats::observed_agreement(&x, &y)?,
        kappa: stats::cohens_kappa(&x, &y)?,
        mismatches: stats::mismatches(&x, &y)
            .into_iter()
            .map(|i| ids[i].to_string())
            .collect(),
    })
}

/// The label columns of a sheet's header: their places and names.
fn header_columns(header: &[String]) -> Result<(Vec<usize>, Vec<String>), PluginError> {
    if header.first().map(String::as_str) != Some("trace_id") {
        return Err(refuse(
            "label_sheet",
            "the first header must be `trace_id`".to_string(),
        ));
    }
    let mut label_at = Vec::new();
    let mut columns: Vec<String> = Vec::new();
    for (i, name) in header.iter().enumerate().skip(1) {
        if (i, name.as_str()) == (1, "input") || (i, name.as_str()) == (2, "output") {
            continue;
        }
        if columns.contains(name) {
            return Err(refuse(
                "label_sheet",
                format!("column `{name}` appears twice"),
            ));
        }
        label_at.push(i);
        columns.push(name.clone());
    }
    Ok((label_at, columns))
}

/// `text`, with a `'` before it when a spreadsheet would run it as a
/// formula.
fn inert(text: &str) -> std::borrow::Cow<'_, str> {
    if text.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        format!("'{text}").into()
    } else {
        text.into()
    }
}

/// Write one CSV row through the reusable `line` buffer.
fn write_row<'a, W: Write>(
    writer: &mut W,
    line: &mut String,
    fields: impl Iterator<Item = &'a str>,
) -> Result<(), PluginError> {
    line.clear();
    for (i, field) in fields.enumerate() {
        if i > 0 {
            line.push(',');
        }
        if field.contains([',', '"', '\r', '\n']) {
            line.push('"');
            line.push_str(&field.replace('"', "\"\""));
            line.push('"');
        } else {
            line.push_str(field);
        }
    }
    line.push('\n');
    writer.write_all(line.as_bytes())?;
    Ok(())
}

/// Hand each record of a CSV text to `record`, with the 1-based line it
/// starts on, one at a time, so a caller can stop at its bound; one empty
/// trailing line is not a record.
fn parse_csv(
    text: &str,
    mut record: impl FnMut(usize, Vec<String>) -> Result<(), PluginError>,
) -> Result<(), PluginError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    // Held back one record, so an empty last one can be dropped.
    let mut pending: Option<(usize, Vec<String>)> = None;
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut line = 1;
    let mut start = 1;
    let mut opened = 1;
    let mut started = false;
    let mut quoted = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if quoted {
            match c {
                '"' if chars.peek() == Some(&'"') => {
                    chars.next();
                    field.push('"');
                }
                '"' => quoted = false,
                '\n' => {
                    line += 1;
                    field.push(c);
                }
                _ => field.push(c),
            }
            continue;
        }
        if !started {
            started = true;
            start = line;
        }
        match c {
            '"' if field.is_empty() => {
                quoted = true;
                opened = line;
            }
            ',' => fields.push(std::mem::take(&mut field)),
            '\r' if chars.peek() == Some(&'\n') => {}
            '\n' => {
                fields.push(std::mem::take(&mut field));
                if let Some((at, fields)) = pending.replace((start, std::mem::take(&mut fields))) {
                    record(at, fields)?;
                }
                line += 1;
                started = false;
            }
            _ => field.push(c),
        }
    }
    if quoted {
        return Err(refuse(
            "csv",
            format!("a quoted field opened on line {opened} is never closed"),
        ));
    }
    if started {
        fields.push(field);
        if let Some((at, fields)) = pending.replace((start, fields)) {
            record(at, fields)?;
        }
    }
    match pending {
        Some((_, fields)) if fields.len() == 1 && fields[0].is_empty() => Ok(()),
        Some((at, fields)) => record(at, fields),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::evals::check::{CheckResult, Outcome};
    use crate::services::evals::trace::Span;

    fn trace(id: &str, input: &str, output: &str) -> EvalTrace {
        let mut t = EvalTrace::new(id, input);
        t.output = output.into();
        t
    }

    #[test]
    fn the_csv_round_trips_awkward_fields() {
        let traces = [
            trace("a", "one, two", "say \"hi\"\nthen bye"),
            trace("b", "plain", "x\r\ny"),
        ];
        let mut results = EvalResults::default();
        results.rows.push(CheckResult {
            case: "a".into(),
            check: "tone".into(),
            outcome: Outcome::Fail,
            detail: String::new(),
        });
        let mut out = Vec::new();
        LabelSheet::write(&mut out, &traces, &["tone".to_string()], Some(&results)).unwrap();
        let text = String::from_utf8(out.clone()).unwrap();
        let mut records = Vec::new();
        parse_csv(&text, |line, fields| {
            records.push((line, fields));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            records[1].1,
            ["a", "one, two", "say \"hi\"\nthen bye", "FAIL"]
        );
        assert_eq!(records[2].1, ["b", "plain", "x\r\ny", ""]);
        assert_eq!(records[2].0, 4);
        let sheet = LabelSheet::read(out.as_slice(), &EvalLimits::default()).unwrap();
        assert_eq!(sheet.ids, ["a", "b"]);
        assert_eq!(sheet.columns, ["tone"]);
        let labels = sheet.labels("tone").unwrap();
        assert_eq!(labels.len(), 1);
        assert_eq!(labels["a"], Label::Fail);
        assert!(
            sheet
                .labels("nope")
                .unwrap_err()
                .to_string()
                .contains("tone")
        );
    }

    #[test]
    fn a_formula_cell_is_written_inert_and_a_check_may_be_named_output() {
        let traces = [trace("a", "=1+1", "@SUM(A1)"), trace("b", "-x", "fine")];
        let mut out = Vec::new();
        let columns = ["output".to_string()];
        LabelSheet::write(&mut out, &traces, &columns, None).unwrap();
        let text = String::from_utf8(out.clone()).unwrap();
        assert!(text.contains("a,'=1+1,'@SUM(A1),"), "{text}");
        assert!(text.contains("b,'-x,fine,"), "{text}");
        let sheet = LabelSheet::read(out.as_slice(), &EvalLimits::default()).unwrap();
        assert_eq!(sheet.columns, ["output"]);
    }

    #[test]
    fn an_unclosed_quote_names_the_line_it_opened_on() {
        let text = "trace_id,input,tone\na,\"multi\nline\",\"PASS\nb,x,FAIL\n";
        let err = LabelSheet::read(text.as_bytes(), &EvalLimits::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 3"), "{err}");
    }

    #[test]
    fn a_bom_and_crlf_are_read() {
        let text = "\u{feff}trace_id,input,output,tone\r\na,q,r,pass\r\nb,q,r,\r\n\r\n";
        let sheet = LabelSheet::read(text.as_bytes(), &EvalLimits::default()).unwrap();
        assert_eq!(sheet.ids, ["a", "b"]);
        assert_eq!(sheet.labels("tone").unwrap()["a"], Label::Pass);
    }

    #[test]
    fn bad_sheets_are_refused() {
        let limits = EvalLimits::default();
        let err = LabelSheet::read("trace_id,tone\na,PASS\nb,maybe\n".as_bytes(), &limits)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("row 2") && err.contains("`tone`") && err.contains("maybe"),
            "{err}"
        );
        assert!(LabelSheet::read("id,tone\na,PASS\n".as_bytes(), &limits).is_err());
        assert!(LabelSheet::read("trace_id,tone\na,PASS,x\n".as_bytes(), &limits).is_err());
        assert!(LabelSheet::read("trace_id,tone\na,PASS\na,FAIL\n".as_bytes(), &limits).is_err());
        let err = LabelSheet::read("trace_id,tone\n\"a,PASS\n".as_bytes(), &limits)
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 2"), "{err}");
        let tight = EvalLimits::new(1, 1).unwrap();
        assert!(LabelSheet::read("trace_id,tone\na,PASS\nb,PASS\n".as_bytes(), &tight).is_err());
    }

    #[test]
    fn agreement_of_two_sheets() {
        // Rows out of id order; `dns-slow` is blank in `a` and
        // `storage-token` only in `b`, so neither counts.
        let a = "trace_id,no_next_step\n\
                 missing-invoices,FAIL\n\
                 api-latency,PASS\n\
                 cert-expiry,FAIL\n\
                 api-rollback,PASS\n\
                 dns-slow,\n\
                 billing-blind-rollback,FAIL\n\
                 replica-lag,PASS\n";
        let b = "trace_id,no_next_step\n\
                 api-rollback,FAIL\n\
                 api-latency,PASS\n\
                 billing-blind-rollback,FAIL\n\
                 cert-expiry,FAIL\n\
                 dns-slow,FAIL\n\
                 replica-lag,PASS\n\
                 missing-invoices,PASS\n\
                 storage-token,PASS\n";
        let limits = EvalLimits::default();
        let a = LabelSheet::read(a.as_bytes(), &limits).unwrap();
        let b = LabelSheet::read(b.as_bytes(), &limits).unwrap();
        let agreement = agreement(&a, &b, "no_next_step").unwrap();
        // Six shared rows in id order: P/P, P/F, F/F, F/F, F/P, P/P.
        assert_eq!(agreement.rows, 6);
        assert!((agreement.observed - 4.0 / 6.0).abs() < 1e-12);
        assert!((agreement.kappa - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(agreement.mismatches, ["api-rollback", "missing-invoices"]);
        assert!(super::agreement(&a, &b, "tone").is_err());
    }

    #[test]
    fn jsonl_round_trip_and_errors() {
        let traces = [trace("a", "q", "r"), trace("b", "q", "s")];
        let mut out = Vec::new();
        write_traces_jsonl(&mut out, &traces).unwrap();
        let back = read_traces_jsonl(out.as_slice(), &EvalLimits::default()).unwrap();
        assert_eq!(back, traces);
        let bad = "{\"id\":\"a\"}\n\n{\"id\":\"b\"\n";
        let err = read_traces_jsonl(bad.as_bytes(), &EvalLimits::default()).unwrap_err();
        let PluginError::Validation { message, .. } = err else {
            panic!("{err}");
        };
        assert!(message.starts_with("line 3:"), "{message}");
        let dup = "{\"id\":\"a\",\"input\":\"x\"}\n{\"id\":\"a\",\"input\":\"y\"}\n";
        assert!(read_cases_jsonl(dup.as_bytes(), &EvalLimits::default()).is_err());
        let tight = EvalLimits::new(1, 4).unwrap();
        assert!(read_traces_jsonl(out.as_slice(), &tight).is_err());

        let bom = "\u{feff}{\"id\":\"a\",\"input\":\"x\"}\n";
        assert_eq!(
            read_cases_jsonl(bom.as_bytes(), &EvalLimits::default()).unwrap()[0].id,
            "a"
        );
        let mut long = trace("b", "q", "r");
        let limits = EvalLimits::default();
        long.push_span(Span::model("", "1"), &limits).unwrap();
        long.push_span(Span::model("", "2"), &limits).unwrap();
        let mut spans = Vec::new();
        write_traces_jsonl(&mut spans, &[trace("a", "q", "r"), long]).unwrap();
        let err =
            read_traces_jsonl(spans.as_slice(), &EvalLimits::new(10, 1).unwrap()).unwrap_err();
        let PluginError::Validation { schema, message } = err else {
            panic!("{err}");
        };
        assert_eq!(schema, "max_spans");
        assert!(message.starts_with("line 2:"), "{message}");
    }
}
