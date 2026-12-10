//! The engine forms of [`lexis`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// One time scale: the value at the start of every row, and its breaks.
#[derive(Debug, Clone, Copy)]
pub struct TimeScale<'a> {
    /// The value of the scale at the start of each row, finite, as many as
    /// the data has rows. Time since entry is a scale whose entry is the
    /// start of the row, or 0.
    pub entry: &'a [f64],
    /// The breaks, finite, in any order. They are sorted and made unique.
    /// Empty is allowed: the scale then only advances.
    pub breaks: &'a [f64],
}

/// What [`expand`] does besides the data and the scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LexisOptions {
    /// Keep only the follow-up inside the first and last break of every scale
    /// with at least two breaks, see the module documentation. `splitMulti`'s
    /// `drop = TRUE`. The default is no cropping, as `splitLexis`.
    pub crop: bool,
}

/// Split the follow-up of `data` at the breaks of `scales`.
///
/// The duration of a row is its stop minus its start, with the start taken as
/// 0 without a start column. The output is in input order, by row and then in
/// time.
///
/// # Errors
///
/// An input error when a scale's entry has not as many values as the data
/// has rows, an entry or a break is not finite, a stop is below its start (or
/// below 0 without a start column), there are more rows than `u32::MAX`,
/// the pieces cannot be indexed, or [`LexisOptions::crop`] is set and a scale
/// has exactly one break.
pub fn expand(
    data: &SurvData<'_>,
    scales: &[TimeScale<'_>],
    options: &LexisOptions,
) -> Result<Lexis> {
    let walk = Walk::new(data, scales, *options)?;
    let n = data.n_rows();
    let s = scales.len();

    // Pass one: the pieces of each chunk.
    let chunks = n.div_ceil(CHUNK);
    let counts: Vec<usize> = (0..chunks)
        .into_par_iter()
        .map(|c| {
            let mut state = State::new(s);
            let mut count = 0_usize;
            for i in c * CHUNK..((c + 1) * CHUNK).min(n) {
                walk.row(i, &mut state, &mut |_, _| count += 1);
            }
            count
        })
        .collect();
    let mut total = 0_usize;
    for &c in &counts {
        total = total
            .checked_add(c)
            .ok_or_else(|| Error::out_of_range("too many pieces to index"))?;
    }

    let mut out = Lexis {
        entry: vec![vec![0.0; total]; s],
        interval: vec![vec![0; total]; s],
        length: vec![0.0; total],
        status: vec![0; total],
        row: vec![0; total],
        breaks: walk.breaks.clone(),
    };

    // Pass two: every chunk writes its own stretch of every column.
    {
        let mut rest_entry: Vec<&mut [f64]> = out.entry.iter_mut().map(Vec::as_mut_slice).collect();
        let mut rest_interval: Vec<&mut [u32]> =
            out.interval.iter_mut().map(Vec::as_mut_slice).collect();
        let mut rest_length = out.length.as_mut_slice();
        let mut rest_status = out.status.as_mut_slice();
        let mut rest_row = out.row.as_mut_slice();
        let mut jobs = Vec::with_capacity(chunks);
        for (c, &count) in counts.iter().enumerate() {
            let entry: Vec<&mut [f64]> = rest_entry
                .iter_mut()
                .map(|r| {
                    let (head, tail) = std::mem::take(r).split_at_mut(count);
                    *r = tail;
                    head
                })
                .collect();
            let interval: Vec<&mut [u32]> = rest_interval
                .iter_mut()
                .map(|r| {
                    let (head, tail) = std::mem::take(r).split_at_mut(count);
                    *r = tail;
                    head
                })
                .collect();
            let (length, tail) = std::mem::take(&mut rest_length).split_at_mut(count);
            rest_length = tail;
            let (status, tail) = std::mem::take(&mut rest_status).split_at_mut(count);
            rest_status = tail;
            let (row, tail) = std::mem::take(&mut rest_row).split_at_mut(count);
            rest_row = tail;
            jobs.push(ChunkOut {
                first: c * CHUNK,
                entry,
                interval,
                length,
                status,
                row,
            });
        }
        jobs.par_iter_mut().for_each(|job| {
            let mut state = State::new(s);
            let mut at = 0;
            let end = (job.first + CHUNK).min(n);
            for i in job.first..end {
                walk.row(i, &mut state, &mut |state, piece| {
                    for j in 0..s {
                        job.entry[j][at] = if state.at_break[j].is_nan() {
                            state.x0[j] + piece.from
                        } else {
                            state.at_break[j]
                        };
                        job.interval[j][at] = u32::try_from(state.above[j]).unwrap_or(u32::MAX);
                    }
                    job.length[at] = piece.length;
                    job.status[at] = piece.status;
                    // The row count was checked against u32 above.
                    job.row[at] = u32::try_from(i).unwrap_or(u32::MAX);
                    at += 1;
                });
            }
            debug_assert_eq!(at, job.length.len());
        });
    }
    Ok(out)
}

/// Split the follow-up of `data` and sum the pieces into cells in one pass,
/// without keeping the pieces.
///
/// The cells are the combinations of the interval on every scale of `scales`
/// (the first keys, in order, with `breaks.len() + 1` levels each) and the
/// categorical `keys` of the rows (as many codes as the data has rows). A
/// cell has the person-time of the pieces in it, the number of events, which
/// is the number of rows whose status is `cause`, counted on their last piece,
/// and the number of pieces. Only cells with a piece are returned, in the order of
/// their combined key, the first key varying fastest.
///
/// `cause` is as in [`crate::pyears::PyearsOptions::cause`]: `None` is allowed
/// only when the data has one event code.
///
/// This is what [`expand`] followed by [`cells::aggregate`] gives, without
/// the memory of the pieces, which is 52 bytes per piece for three scales. The
/// sums are not the same bits as theirs: a block of 8192 rows is summed in row
/// order into its own table, and the tables are added in block order, so the
/// association of the additions differs, up to rounding of the sums. The
/// result does not depend on the number of threads.
///
/// # Memory
///
/// The table of a block takes 24 bytes per possible cell, `K`, the product of
/// the numbers of levels. Thirty-two tables are held at once, so the memory is
/// about $24 \times 33 \times K$ bytes, whatever the number of rows or pieces. For
/// $K$ above a few hundred thousand, sum the pieces of [`expand`]
/// instead.
///
/// # Errors
///
/// As [`expand`], and an input error when a key has the wrong length,
/// no levels or a code outside its levels, the cause is missing with several
/// event codes or is not one of them, or the number of possible cells is too
/// large to index.
pub fn split_cells(
    data: &SurvData<'_>,
    scales: &[TimeScale<'_>],
    keys: &[CellKey<'_>],
    cause: Option<u32>,
    options: &LexisOptions,
) -> Result<Cells> {
    let surv = data.followup();
    let code = match cause {
        Some(code) => data.cause(code)?.code(),
        None if surv.n_codes() == 1 => 1,
        None => {
            return Err(Error::missing(format!(
                "the status has {} event codes, so the cause to count must be given",
                surv.n_codes()
            )));
        }
    };
    let code = i32::try_from(code).map_err(|_| Error::out_of_range("cause does not fit an i32"))?;
    let walk = Walk::new(data, scales, *options)?;
    let n = data.n_rows();
    let mut levels: Vec<usize> = walk.breaks.iter().map(|b| b.len() + 1).collect();
    for (k, key) in keys.iter().enumerate() {
        if key.codes.len() != n {
            return Err(InputError::Length {
                what: "keys",
                expected: n,
                found: key.codes.len(),
            }
            .into());
        }
        if key.levels == 0 {
            return Err(Error::value(format!("key {k} has no levels")));
        }
        if let Some(i) = key
            .codes
            .iter()
            .position(|&c| usize::try_from(c).map_or(true, |c| c >= key.levels))
        {
            return Err(Error::out_of_range(format!(
                "key {k}: the code {} of row {i} is not below its {} levels",
                key.codes[i], key.levels
            )));
        }
        levels.push(key.levels);
    }
    let s = scales.len();
    let mut strides = Vec::with_capacity(levels.len());
    let mut possible = 1_usize;
    for &l in &levels {
        strides.push(possible);
        possible = possible
            .checked_mul(l)
            .filter(|&p| p <= (isize::MAX as usize) / 24 / (WAVE + 1))
            .ok_or_else(|| {
                Error::out_of_range("the number of possible cells is too large to index")
            })?;
    }
    let size = possible;

    let make = |rows: Range<usize>| -> Table {
        let mut t = Table {
            length: vec![0.0; size],
            events: vec![0.0; size],
            count: vec![0; size],
        };
        let mut state = State::new(s);
        for i in rows {
            let base: usize = keys
                .iter()
                .enumerate()
                .map(|(k, key)| key.codes[i] as usize * strides[s + k])
                .sum();
            walk.row(i, &mut state, &mut |state, piece| {
                let cell = base + (0..s).map(|j| state.above[j] * strides[j]).sum::<usize>();
                t.length[cell] += piece.length;
                t.events[cell] += f64::from(piece.status == code);
                t.count[cell] += 1;
            });
        }
        t
    };
    let Table {
        length,
        events,
        count,
    } = par::ordered_reduce(n, CHUNK, WAVE, make, |total, part| {
        for cell in 0..size {
            total.length[cell] += part.length[cell];
            total.events[cell] += part.events[cell];
            total.count[cell] += part.count[cell];
        }
    });
    let mut ids = Vec::new();
    let (mut l, mut e, mut c) = (Vec::new(), Vec::new(), Vec::new());
    let mut pieces = 0_u64;
    for cell in 0..size {
        pieces += count[cell];
        if count[cell] > 0 {
            ids.push(cell);
            l.push(length[cell]);
            e.push(events[cell]);
            c.push(count[cell]);
        }
    }
    let pieces =
        usize::try_from(pieces).map_err(|_| Error::out_of_range("too many pieces to count"))?;
    Ok(cells::finish(&levels, &strides, &ids, l, e, c, pieces))
}
