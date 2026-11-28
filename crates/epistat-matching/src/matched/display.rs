//! The summary `Display` prints for a [`Matched`], laid out as
//! `summary.matchit()`: the design, one line per pass, the sample sizes by
//! role and the unmatched units by reason.

use std::collections::BTreeMap;
use std::fmt;

use super::{GroupSizes, Matched, UnmatchedUnit};

impl Matched {
    /// The unmatched units that `keep` takes, counted by reason, most first,
    /// as "none at risk 41, below ratio 37".
    fn tally(&self, keep: impl Fn(&UnmatchedUnit) -> bool) -> String {
        let mut by_reason: BTreeMap<String, usize> = BTreeMap::new();
        for unit in self.unmatched.iter().filter(|unit| keep(unit)) {
            *by_reason.entry(unit.reason.to_string()).or_insert(0) += 1;
        }
        let mut counts: Vec<(String, usize)> = by_reason.into_iter().collect();
        counts.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
        counts
            .iter()
            .map(|(reason, count)| format!("{reason} {count}"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn write_passes(&self, f: &mut fmt::Formatter<'_>, role: &str) -> fmt::Result {
        let width = self
            .passes
            .iter()
            .map(|pass| pass.name.len())
            .max()
            .unwrap_or(0)
            .max(4);
        let mut sizes: Vec<usize> = self
            .passes
            .iter()
            .flat_map(|pass| pass.set_sizes.iter().map(|&(size, _)| size))
            .collect();
        sizes.sort_unstable_by(|left, right| right.cmp(left));
        sizes.dedup();
        let roles = format!("{role}s");
        write!(f, "{:<width$}  {roles:>8}  {:>8}", "pass", "matched")?;
        for size in &sizes {
            write!(f, "  {:>6}", format!("{size}:1"))?;
        }
        writeln!(f, "  {:>9}", "unmatched")?;
        for pass in &self.passes {
            if !pass.ran {
                writeln!(f, "{:<width$}  not run, no {role} left", pass.name)?;
                continue;
            }
            write!(
                f,
                "{:<width$}  {:>8}  {:>8}",
                pass.name, pass.cases, pass.matched
            )?;
            for size in &sizes {
                let sets = pass
                    .set_sizes
                    .iter()
                    .find(|(seen, _)| seen == size)
                    .map_or(0, |&(_, sets)| sets);
                write!(f, "  {sets:>6}")?;
            }
            writeln!(f, "  {:>9}", pass.unmatched + pass.discarded)?;
        }
        Ok(())
    }
}

fn write_sizes(f: &mut fmt::Formatter<'_>, focal: &str, sizes: [&GroupSizes; 2]) -> fmt::Result {
    let [first, second] = sizes;
    writeln!(f, "Sample sizes:")?;
    writeln!(f, "{:<14}{focal:>10}{:>10}", "", "controls")?;
    let ess = |value: Option<f64>| value.map_or_else(|| "0".to_string(), |ess| format!("{ess:.2}"));
    writeln!(f, "{:<14}{:>10}{:>10}", "All", first.all, second.all)?;
    writeln!(
        f,
        "{:<14}{:>10}{:>10}",
        "Matched (ESS)",
        ess(first.matched_ess),
        ess(second.matched_ess)
    )?;
    writeln!(
        f,
        "{:<14}{:>10}{:>10}",
        "Matched", first.matched, second.matched
    )?;
    writeln!(
        f,
        "{:<14}{:>10}{:>10}",
        "Unmatched", first.unmatched, second.unmatched
    )?;
    writeln!(
        f,
        "{:<14}{:>10}{:>10}",
        "Discarded", first.discarded, second.discarded
    )
}

/// The design, one line per pass with the sets by size, the sample sizes by
/// role, and the unmatched focal units by reason. When no focal unit was
/// tried at all, the first line says so.
impl fmt::Display for Matched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let role = self.focal_role.as_str();
        if self.attempted() == 0 && self.unlisted == 0 {
            writeln!(
                f,
                "0 of {} {role}s attempted: {}",
                self.n_focal,
                self.tally(|unit| unit.pass.is_none())
            )?;
        }
        for line in &self.header {
            writeln!(f, "{line}")?;
        }
        writeln!(f)?;
        self.write_passes(f, role)?;
        writeln!(f)?;
        let sizes = self.sample_sizes();
        write_sizes(f, &format!("{role}s"), [&sizes.focal, &sizes.control])?;
        if !self.unmatched.is_empty() || self.unlisted > 0 {
            let tally = self.tally(|_| true);
            write!(f, "\nUnmatched {role}s by reason: {tally}")?;
            if self.unlisted > 0 {
                let comma = if tally.is_empty() { "" } else { ", " };
                write!(f, "{comma}not named by the outcome {}", self.unlisted)?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}
