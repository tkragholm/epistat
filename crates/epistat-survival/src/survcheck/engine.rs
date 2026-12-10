//! The engine forms of [`survcheck`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Check the follow-up structure of each subject.
///
/// See the [module documentation](crate::survcheck) for the flags, the transitions and
/// the algorithm.
///
/// # Errors
///
/// An input error when the data have no id column.
///
/// # Panics
///
/// Only when a [`SurvData`] invariant is broken: a row or id count above
/// `u32::MAX`, or a time that is not finite.
pub fn check(data: &SurvData<'_>) -> Result<SurvcheckReport> {
    let ids = data.id().ok_or_else(|| {
        Error::missing("survcheck needs an id column to know which rows belong together".to_owned())
    })?;
    let surv = data.followup();
    let (stop, start, status) = (surv.stop(), surv.start(), surv.status());
    let given = data.istate();
    let n = ids.len();

    let mut order: Vec<u32> = (0..n)
        .map(|row| u32::try_from(row).expect("the builder limits rows to u32::MAX"))
        .collect();
    order.par_sort_unstable_by(|&a, &b| {
        let (a, b) = (a as usize, b as usize);
        ids[a]
            .cmp(&ids[b])
            .then_with(|| compare_times(stop[a], stop[b]))
            .then_with(|| start.map_or(Ordering::Equal, |s| compare_times(s[a], s[b])))
            .then(a.cmp(&b))
    });

    let mut label = vec![Label::None; n];
    let mut resolved = vec![0_u32; n];
    let mut table = Table::new(surv.n_codes());
    let mut previous: Option<usize> = None;
    for &position in &order {
        let row = position as usize;
        let (reached, comparison) = match previous {
            Some(p) if ids[p] == ids[row] => {
                let reached = match status[p] {
                    0 => resolved[p],
                    code => u32::try_from(code).expect("status is at least 0"),
                };
                let begin = start.map_or(0.0, |s| s[row]);
                (reached, compare_times(begin, stop[p]))
            }
            _ => {
                if let Some(p) = previous {
                    table.end_of_subject(status[p], from_state(given, start, &resolved, p));
                }
                (given.map_or(0, |g| g[row]), Ordering::Equal)
            }
        };
        resolved[row] = reached;
        let from = from_state(given, start, &resolved, row);
        let mismatch = from != reached;
        label[row] = match comparison {
            Ordering::Less => Label::Overlap,
            Ordering::Greater if mismatch => Label::Jump,
            Ordering::Greater => Label::Gap,
            Ordering::Equal if mismatch => Label::Teleport,
            Ordering::Equal => Label::None,
        };
        if status[row] > 0 {
            table.add(from, status[row]);
        }
        previous = Some(row);
    }
    if let Some(p) = previous {
        table.end_of_subject(status[p], from_state(given, start, &resolved, p));
    }

    let n_ids = data.n_ids();
    let mut seen = vec![0_u8; n_ids];
    let mut flags: [Flagged; 4] = Default::default();
    for (row, &mark) in label.iter().enumerate() {
        let Some(slot) = mark.slot() else { continue };
        let id = ids[row];
        let flag = &mut flags[slot];
        if flag.rows.is_empty() {
            flag.first_id = id;
        }
        flag.rows
            .push(u32::try_from(row).expect("the builder limits rows to u32::MAX"));
        seen[id as usize] |= 1 << slot;
    }
    for (id, &bits) in seen.iter().enumerate() {
        for (slot, flag) in flags.iter_mut().enumerate() {
            if bits >> slot & 1 == 1 {
                flag.ids
                    .push(u32::try_from(id).expect("the builder limits ids to u32::MAX"));
            }
        }
    }
    // The dense level of an id is its rank among the caller's codes, so the
    // mapping keeps every list ascending. Data with no rows has no levels.
    if let Some(levels) = data.id_levels().filter(|_| n_ids > 0) {
        let original = |level: u32| {
            levels
                .code(level as usize)
                .expect("every dense id is a level of the id column")
        };
        for flag in &mut flags {
            flag.first_id = original(flag.first_id);
            for id in &mut flag.ids {
                *id = original(*id);
            }
        }
    }
    let [overlap, gap, jump, teleport] = flags;
    Ok(SurvcheckReport {
        overlap,
        gap,
        jump,
        teleport,
        transitions: table.into_sorted(),
        istate: resolved,
        n_ids,
    })
}
