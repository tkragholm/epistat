//! Connected components of rows that share a key.
//!
//! Each row carries one label in each of several key columns, or none. Two rows
//! with the same label in the same column are joined, and the joins are
//! transitive, so a component is a connected component of that graph. A label
//! in one column is unrelated to the same label in another, so a caller keeps
//! two kinds of link apart by putting them in two columns. For siblings, the rows
//! are people and the columns their mother and their father, and two people who
//! share either parent end up in one group.
//!
//! # Algorithm
//!
//! Each column's labels are coded as their positions among the column's
//! distinct labels, sorted. A disjoint-set forest over the row indices \[1\]
//! with path halving \[2\] then scans each column once. The first row seen
//! with a code is remembered and every later row with the same code is joined
//! to it. A union points the
//! larger root at the smaller, and path halving only moves a row's parent to an
//! ancestor, so `parent[row] <= row` throughout, and the root of a set is its
//! first row. The work is near-linear in the number of rows and columns.
//!
//! Components are then numbered from 0 in the order of their first row: a row
//! that is a root takes the next number, and any other row takes the number of
//! its root, which is already numbered. The numbering depends only on the row
//! order the caller fixes, not on the order of the columns or on how the unions
//! were made.
//!
//! # Edge cases
//!
//! - A row with no label in a column joins nothing through that column.
//! - No rows give no components. No key columns, columns of different lengths
//!   and more than `u32::MAX` rows are refused.
//!
//! # Sibling groups as bootstrap clusters
//!
//! [`sibling_groups`] builds sibling groups from parent links with this union-find
//! and labels them for use as the resampling cluster of a cluster bootstrap.
//! Its rule has three parts, each a choice that decides the clusters:
//!
//! 1. Each person keeps one mother and one father: for each role, the smallest
//!    identifier in byte order among the person's rows, where an empty
//!    identifier means no parent. A person has no parent in a role only when no
//!    row names one.
//! 2. Persons are sorted by identifier in byte order. Two persons who share a
//!    mother, or share a father, are joined, and a sibling group is a component
//!    of two or more persons. Mothers and fathers are separate key columns, so an
//!    identifier recorded as the mother of one person and the father of another
//!    joins nothing.
//! 3. Groups are numbered from 0 in order of their smallest member, and
//!    [`sibling_group_label`] writes number `k` as `sibgrp_` and `k` in eight or
//!    more digits. A person's cluster is the label of the group, or the person's
//!    own identifier when the person has no sibling.
//!
//! The result depends only on the set of rows: row order and repeated rows
//! change nothing. A bootstrap that sorts the distinct cluster labels and draws
//! from that list with a seeded generator gives other resamples for other
//! labels of the same partition, so all three parts are fixed here.
//!
//! [`consistent_clusters`] merges clusters that share a unit, such as a parent
//! with children in two sibling clusters, and labels the merged cluster by its
//! smallest original label in byte order.
//!
//! # References
//!
//! 1. Tarjan RE. Efficiency of a good but not linear set union algorithm.
//!    J ACM. 1975;22(2):215-25. doi:10.1145/321879.321884
//! 2. Tarjan RE, van Leeuwen J. Worst-case analysis of set union algorithms.
//!    J ACM. 1984;31(2):245-81. doi:10.1145/62.2160

#![expect(
    clippy::cast_possible_truncation,
    reason = "row numbers are checked against the u32 limit before they are narrowed"
)]

use std::borrow::Cow;
use std::collections::HashMap;

use crate::Error;
use crate::error::{length, row_count};
use epistat_core::InputError;

/// Disjoint-set forest over row indices whose root is the smallest index in
/// the set.
///
/// A union points the larger root at the smaller, and path halving only moves
/// a row's parent to an ancestor, so `parent[row] <= row` throughout and each
/// root is its set's first row.
pub(crate) struct DisjointSets {
    parent: Vec<u32>,
}

impl DisjointSets {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
        }
    }

    pub(crate) fn find(&mut self, mut row: u32) -> u32 {
        while self.parent[row as usize] != row {
            let grandparent = self.parent[self.parent[row as usize] as usize];
            self.parent[row as usize] = grandparent;
            row = grandparent;
        }
        row
    }

    pub(crate) fn union(&mut self, left: u32, right: u32) {
        let left = self.find(left);
        let right = self.find(right);
        if left != right {
            let (low, high) = if left < right {
                (left, right)
            } else {
                (right, left)
            };
            self.parent[high as usize] = low;
        }
    }
}

/// The component of each row, joining rows that share a label in a key
/// column.
///
/// `keys` holds one or more columns, each with one entry per row: a label,
/// or `None` for no key. Returns one component number per row. Components
/// are numbered from 0 in order of their first row, so a row whose component
/// has not appeared at an earlier row starts the next number. The numbers do
/// not depend on the labels' values, only on which rows share them.
///
/// # Errors
///
/// [`Error::Input`] when there are no key columns, when the columns differ in
/// length or when there are more than `u32::MAX` rows.
///
/// # Examples
///
/// ```
/// use epistat_register::relations::connected_components;
///
/// // Rows 0 and 2 share a mother, rows 2 and 3 a father.
/// let mother = [Some("m1"), Some("m2"), Some("m1"), None];
/// let father = [None, None, Some("f1"), Some("f1")];
/// assert_eq!(connected_components(&[&mother, &father])?, [0, 1, 0, 0]);
/// # Ok::<(), epistat_register::Error>(())
/// ```
pub fn connected_components<L: Ord>(keys: &[&[Option<L>]]) -> Result<Vec<u32>, Error> {
    let Some(first_column) = keys.first() else {
        return Err(InputError::Empty { what: "keys" }.into());
    };
    let n = first_column.len();
    for column in keys {
        length("key column", n, column.len())?;
    }
    row_count("key column", n)?;
    let coded: Vec<Vec<Option<u32>>> = keys.iter().map(|column| sorted_codes(column)).collect();
    let columns: Vec<&[Option<u32>]> = coded.iter().map(Vec::as_slice).collect();
    Ok(components_of_codes(&columns, n))
}

/// Codes each label of `column` as its position among the column's distinct
/// labels, sorted.
fn sorted_codes<L: Ord>(column: &[Option<L>]) -> Vec<Option<u32>> {
    let mut distinct: Vec<&L> = column.iter().flatten().collect();
    distinct.sort_unstable();
    distinct.dedup();
    column
        .iter()
        .map(|label| {
            label.as_ref().map(|label| {
                // Every label of the column is among the distinct labels.
                distinct.binary_search(&label).unwrap_or_else(|at| at) as u32
            })
        })
        .collect()
}

/// [`connected_components`] on columns of `n` rows whose codes are below
/// `n`.
pub(crate) fn components_of_codes(keys: &[&[Option<u32>]], n: usize) -> Vec<u32> {
    let mut sets = DisjointSets::new(n);
    // The first row seen with each code, reused across columns.
    let mut first_row = vec![u32::MAX; n];
    for column in keys {
        first_row.fill(u32::MAX);
        for (row, code) in column.iter().enumerate() {
            let Some(code) = *code else { continue };
            let slot = &mut first_row[code as usize];
            if *slot == u32::MAX {
                *slot = row as u32;
            } else {
                sets.union(*slot, row as u32);
            }
        }
    }

    let mut component = vec![0_u32; n];
    let mut next = 0_u32;
    for row in 0..n as u32 {
        let root = sets.find(row);
        component[row as usize] = if root == row {
            next += 1;
            next - 1
        } else {
            // The root is the set's first row, so it is numbered already.
            component[root as usize]
        };
    }
    component
}

/// Each person's canonical parents, sibling group and bootstrap cluster, from
/// [`sibling_groups`].
///
/// The columns have one entry per distinct person, sorted by identifier in
/// byte order.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SiblingGroups<'a> {
    /// The distinct persons, in byte order.
    pub person: Vec<&'a str>,
    /// The smallest non-empty mother identifier of the person's rows, or
    /// `None` when no row names one.
    pub mother: Vec<Option<&'a str>>,
    /// The smallest non-empty father identifier of the person's rows, or
    /// `None` when no row names one.
    pub father: Vec<Option<&'a str>>,
    /// The number of the person's sibling group, from 0 in order of the
    /// groups' smallest members, or `None` for a person with no sibling.
    pub group: Vec<Option<u32>>,
    /// The number of other persons in the person's group, 0 for a person with
    /// no sibling.
    pub siblings: Vec<u32>,
    /// The number of input rows of the person.
    pub rows: Vec<u32>,
}

impl<'a> SiblingGroups<'a> {
    /// The number of distinct persons.
    #[must_use]
    pub fn len(&self) -> usize {
        self.person.len()
    }

    /// Whether there are no persons.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.person.is_empty()
    }

    /// The label of the sibling group of person `i`, or `None` for a person
    /// with no sibling.
    ///
    /// # Panics
    ///
    /// When `i` is not below [`len`](Self::len).
    #[must_use]
    pub fn group_label(&self, i: usize) -> Option<String> {
        self.group[i].map(sibling_group_label)
    }

    /// The bootstrap cluster of person `i`: the label of the sibling group,
    /// or the person's own identifier for a person with no sibling.
    ///
    /// # Panics
    ///
    /// When `i` is not below [`len`](Self::len).
    #[must_use]
    pub fn cluster(&self, i: usize) -> Cow<'a, str> {
        match self.group[i] {
            Some(number) => Cow::Owned(sibling_group_label(number)),
            None => Cow::Borrowed(self.person[i]),
        }
    }
}

/// The label of sibling group `number`: `sibgrp_` and the number in at least
/// eight digits, so `sibgrp_00000012` for group 12.
///
/// Below $10^8$ groups the labels sort in the order of their numbers.
#[must_use]
pub fn sibling_group_label(number: u32) -> String {
    format!("sibgrp_{number:08}")
}

/// Sibling groups and bootstrap clusters from rows of parent links.
///
/// `person`, `mother` and `father` hold one row each; a person may have
/// several rows, which may disagree. The rule is in the
/// [module](self#sibling-groups-as-bootstrap-clusters): the smallest
/// non-empty identifier per role, groups of persons who share a mother or a
/// father, numbered by their smallest member. `Some("")` and `None` both mean
/// no parent.
///
/// Siblings are found only among the persons given. Two persons linked
/// through a sibling who is not among them are in separate groups.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or there are more than
/// `u32::MAX` rows.
///
/// # Examples
///
/// ```
/// use epistat_register::relations::sibling_groups;
///
/// // b and c share a mother; a has two rows that disagree on the mother.
/// let person = ["c", "a", "b", "a"];
/// let mother = [Some("m1"), Some("m3"), Some("m1"), Some("m2")];
/// let father = [None, Some(""), Some("f1"), None];
/// let groups = sibling_groups(&person, &mother, &father)?;
/// assert_eq!(groups.person, ["a", "b", "c"]);
/// assert_eq!(groups.mother, [Some("m2"), Some("m1"), Some("m1")]);
/// assert_eq!(groups.father, [None, Some("f1"), None]);
/// assert_eq!(groups.group, [None, Some(0), Some(0)]);
/// assert_eq!(groups.cluster(0), "a");
/// assert_eq!(groups.cluster(1), "sibgrp_00000000");
/// # Ok::<(), epistat_register::Error>(())
/// ```
pub fn sibling_groups<'a>(
    person: &[&'a str],
    mother: &[Option<&'a str>],
    father: &[Option<&'a str>],
) -> Result<SiblingGroups<'a>, Error> {
    let n = person.len();
    length("mother", n, mother.len())?;
    length("father", n, father.len())?;
    row_count("parent links", n)?;

    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_by_key(|&row| person[row as usize]);

    let present = |id: Option<&'a str>| id.filter(|id| !id.is_empty());
    let mut out = SiblingGroups {
        person: Vec::new(),
        mother: Vec::new(),
        father: Vec::new(),
        group: Vec::new(),
        siblings: Vec::new(),
        rows: Vec::new(),
    };
    for run in order.chunk_by(|&a, &b| person[a as usize] == person[b as usize]) {
        let smallest = |role: &[Option<&'a str>]| {
            run.iter()
                .filter_map(|&row| present(role[row as usize]))
                .min()
        };
        out.person.push(person[run[0] as usize]);
        out.mother.push(smallest(mother));
        out.father.push(smallest(father));
        out.rows.push(run.len() as u32);
    }

    let mothers = dense_codes(&out.mother);
    let fathers = dense_codes(&out.father);
    let component = components_of_codes(&[&mothers, &fathers], out.person.len());
    let mut size = vec![0_u32; out.person.len()];
    for &c in &component {
        size[c as usize] += 1;
    }
    // Components are numbered in order of their first person, so in order of
    // their smallest member, and so are the groups numbered from them.
    let mut number = vec![None; out.person.len()];
    let mut next = 0_u32;
    for &c in &component {
        let c = c as usize;
        if size[c] > 1 && number[c].is_none() {
            number[c] = Some(next);
            next += 1;
        }
        out.group.push(number[c]);
        out.siblings.push(size[c] - 1);
    }
    Ok(out)
}

/// Codes each distinct identifier from 0 in order of first appearance.
fn dense_codes(ids: &[Option<&str>]) -> Vec<Option<u32>> {
    let mut codes: HashMap<&str, u32> = HashMap::new();
    ids.iter()
        .map(|id| {
            id.map(|id| {
                let next = codes.len() as u32;
                *codes.entry(id).or_insert(next)
            })
        })
        .collect()
}

/// One cluster per unit, from [`consistent_clusters`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct UnitClusters<'a> {
    /// The distinct units, in byte order.
    pub unit: Vec<&'a str>,
    /// The merged cluster of each unit.
    pub cluster: Vec<&'a str>,
}

/// Merges clusters that share a unit, so that no unit is in two.
///
/// Each row pairs a unit with a cluster it belongs to, such as a parent with
/// the sibling cluster of one of the parent's children. Clusters are merged
/// along the components of the bipartite graph of units and clusters, and
/// each merged cluster is labelled by the smallest original cluster in it, in
/// byte order. Units and clusters are separate spaces: a unit identifier equal
/// to a cluster identifier joins nothing. The result depends only on the set
/// of pairs.
///
/// Merging rather than choosing one cluster per unit makes clusters fewer and
/// larger, which tends to widen a cluster bootstrap's interval rather than
/// narrow it.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or there are more than
/// `u32::MAX` rows.
///
/// # Examples
///
/// ```
/// use epistat_register::relations::consistent_clusters;
///
/// // p is in clusters x and y, so x and y merge; q stays in z.
/// let unit = ["p", "q", "p"];
/// let cluster = ["y", "z", "x"];
/// let merged = consistent_clusters(&unit, &cluster)?;
/// assert_eq!(merged.unit, ["p", "q"]);
/// assert_eq!(merged.cluster, ["x", "z"]);
/// # Ok::<(), epistat_register::Error>(())
/// ```
pub fn consistent_clusters<'a>(
    unit: &[&'a str],
    cluster: &[&'a str],
) -> Result<UnitClusters<'a>, Error> {
    length("cluster", unit.len(), cluster.len())?;
    row_count("unit clusters", unit.len())?;
    let mut pairs: Vec<(&'a str, &'a str)> =
        unit.iter().copied().zip(cluster.iter().copied()).collect();
    pairs.sort_unstable();
    pairs.dedup();

    let units = dense_codes(&pairs.iter().map(|&(u, _)| Some(u)).collect::<Vec<_>>());
    let clusters = dense_codes(&pairs.iter().map(|&(_, c)| Some(c)).collect::<Vec<_>>());
    let component = components_of_codes(&[&units, &clusters], pairs.len());
    let mut label: Vec<Option<&'a str>> = vec![None; pairs.len()];
    for (&c, &(_, cluster)) in component.iter().zip(&pairs) {
        let slot = &mut label[c as usize];
        if slot.is_none_or(|held| cluster < held) {
            *slot = Some(cluster);
        }
    }
    let mut out = UnitClusters {
        unit: Vec::new(),
        cluster: Vec::new(),
    };
    for (&c, &(unit, _)) in component.iter().zip(&pairs) {
        if out.unit.last() != Some(&unit) {
            out.unit.push(unit);
            out.cluster.push(label[c as usize].unwrap_or_default());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use crate::test_days::*;
    use super::*;

    fn components(keys: &[&[Option<u32>]]) -> Vec<u32> {
        connected_components(keys).expect("valid keys")
    }

    #[test]
    fn rows_sharing_a_code_are_joined_and_numbered_by_first_row() {
        let mother = [Some(1), Some(0), Some(1), None];
        assert_eq!(components(&[&mother]), [0, 1, 0, 2]);
    }

    #[test]
    fn links_in_two_columns_chain_transitively() {
        // Rows 0 and 1 share a mother, rows 1 and 2 a father, row 3 neither.
        let mother = [Some(0), Some(0), Some(1), Some(2)];
        let father = [Some(0), Some(1), Some(1), Some(3)];
        assert_eq!(components(&[&mother, &father]), [0, 0, 0, 1]);
    }

    #[test]
    fn a_code_in_one_column_does_not_join_the_same_code_in_another() {
        let mother = [Some(0), None];
        let father = [None, Some(0)];
        assert_eq!(components(&[&mother, &father]), [0, 1]);
    }

    #[test]
    fn a_late_union_renumbers_nothing_already_numbered() {
        // Row 3 joins rows 0 and 2 through two different codes; row 1 stays alone.
        let left = [Some(0), Some(1), Some(2), Some(0)];
        let right = [None, None, Some(3), Some(3)];
        assert_eq!(components(&[&left, &right]), [0, 1, 0, 0]);
    }

    #[test]
    fn no_rows_gives_no_components() {
        assert_eq!(components(&[&[]]), Vec::<u32>::new());
    }

    #[test]
    fn bad_input_is_refused() {
        assert!(connected_components::<i64>(&[]).is_err());
        assert!(connected_components(&[&[Some(0)], &[Some(0), None]]).is_err());
        // Labels are any ordered values, not codes from 0.
        assert_eq!(connected_components(&[&[Some(7_i64)]]).unwrap(), [0]);
    }

    /// The forest against a quadratic label propagation, on random chains.
    #[test]
    fn matches_label_propagation() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut draw = |bound: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % u64::from(bound)) as u32
        };
        for _ in 0..200 {
            let n = 1 + draw(60) as usize;
            let spread = 1 + draw(n as u32);
            let columns: Vec<Vec<Option<u32>>> = (0..2)
                .map(|_| {
                    (0..n)
                        .map(|_| (draw(4) != 0).then(|| draw(spread)))
                        .collect()
                })
                .collect();
            let keys: Vec<&[Option<u32>]> = columns.iter().map(Vec::as_slice).collect();

            let mut label: Vec<usize> = (0..n).collect();
            loop {
                let mut changed = false;
                for column in &columns {
                    for a in 0..n {
                        for b in 0..n {
                            if column[a].is_some() && column[a] == column[b] && label[b] < label[a]
                            {
                                label[a] = label[b];
                                changed = true;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            let mut numbered = std::collections::HashMap::new();
            let expected: Vec<u32> = label
                .iter()
                .map(|root| {
                    let next = numbered.len() as u32;
                    *numbered.entry(*root).or_insert(next)
                })
                .collect();
            assert_eq!(components(&keys), expected);
        }
    }

    /// Person, mother, father, group label, cluster, siblings and rows.
    type PersonRow = (
        String,
        Option<String>,
        Option<String>,
        Option<String>,
        String,
        u32,
        u32,
    );

    fn draw_state(seed: u64) -> impl FnMut(u32) -> u32 {
        let mut state = seed | 1;
        move |bound: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % u64::from(bound)) as u32
        }
    }

    /// The sibling rule written out directly: maps for the canonical parents,
    /// label propagation for the groups, and groups numbered by their smallest
    /// member.
    fn naive_groups(rows: &[(String, Option<String>, Option<String>)]) -> Vec<PersonRow> {
        use std::collections::BTreeMap;
        let mut canonical: BTreeMap<&str, (Option<&str>, Option<&str>, u32)> = BTreeMap::new();
        for (person, mother, father) in rows {
            let entry = canonical.entry(person.as_str()).or_insert((None, None, 0));
            for (slot, id) in [(&mut entry.0, mother), (&mut entry.1, father)] {
                if let Some(id) = id.as_deref().filter(|id| !id.is_empty())
                    && slot.is_none_or(|held| id < held)
                {
                    *slot = Some(id);
                }
            }
            entry.2 += 1;
        }
        let people: Vec<_> = canonical.into_iter().collect();
        let n = people.len();
        let mut label: Vec<usize> = (0..n).collect();
        loop {
            let mut changed = false;
            for a in 0..n {
                for b in 0..n {
                    let shares = (people[a].1.0.is_some() && people[a].1.0 == people[b].1.0)
                        || (people[a].1.1.is_some() && people[a].1.1 == people[b].1.1);
                    if shares && label[b] < label[a] {
                        label[a] = label[b];
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let size = |root: usize| label.iter().filter(|&&l| l == root).count() as u32;
        let mut roots: Vec<usize> = label.iter().copied().filter(|&r| size(r) > 1).collect();
        roots.sort_unstable();
        roots.dedup();
        people
            .iter()
            .zip(&label)
            .map(|((person, (mother, father, count)), &root)| {
                let group = roots
                    .iter()
                    .position(|&r| r == root)
                    .map(|k| format!("sibgrp_{k:08}"));
                let cluster = group.clone().unwrap_or_else(|| (*person).to_owned());
                (
                    (*person).to_owned(),
                    mother.map(str::to_owned),
                    father.map(str::to_owned),
                    group,
                    cluster,
                    size(root) - 1,
                    *count,
                )
            })
            .collect()
    }

    fn fast_groups(rows: &[(String, Option<String>, Option<String>)]) -> Vec<PersonRow> {
        let person: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
        let mother: Vec<Option<&str>> = rows.iter().map(|r| r.1.as_deref()).collect();
        let father: Vec<Option<&str>> = rows.iter().map(|r| r.2.as_deref()).collect();
        let groups = sibling_groups(&person, &mother, &father).expect("valid links");
        (0..groups.len())
            .map(|i| {
                (
                    groups.person[i].to_owned(),
                    groups.mother[i].map(str::to_owned),
                    groups.father[i].map(str::to_owned),
                    groups.group_label(i),
                    groups.cluster(i).into_owned(),
                    groups.siblings[i],
                    groups.rows[i],
                )
            })
            .collect()
    }

    /// Random links with ties, empty and missing parents, persons alone,
    /// repeated rows that disagree, a child under two families, identifiers
    /// used as a mother and as a father, and identifiers outside ASCII.
    fn random_links(seed: u64) -> Vec<(String, Option<String>, Option<String>)> {
        let mut draw = draw_state(seed);
        let alphabet = ["a", "b", "B", "é", "Ø", "1", "10", "2", " ", "z"];
        let id = |draw: &mut dyn FnMut(u32) -> u32, spread: u32| -> String {
            let k = draw(spread);
            format!("{}{}", alphabet[(k % 10) as usize], k / 10)
        };
        let n = draw(40) as usize;
        let spread = 1 + draw(30);
        let mut rows = Vec::new();
        for _ in 0..n {
            let person = id(&mut draw, 60);
            let repeats = 1 + usize::from(draw(4) == 0) + usize::from(draw(8) == 0);
            for _ in 0..repeats {
                let parent = |draw: &mut dyn FnMut(u32) -> u32| match draw(10) {
                    0 => None,
                    1 => Some(String::new()),
                    _ => Some(id(draw, spread)),
                };
                let mother = parent(&mut draw);
                let father = parent(&mut draw);
                rows.push((person.clone(), mother, father));
            }
        }
        rows
    }

    #[test]
    fn sibling_groups_match_the_rule_written_out() {
        for seed in 1..=2_000 {
            let mut rows = random_links(seed);
            let expected = naive_groups(&rows);
            assert_eq!(fast_groups(&rows), expected, "seed {seed}");
            rows.reverse();
            assert_eq!(fast_groups(&rows), expected, "seed {seed}, reversed");
        }
    }

    #[test]
    fn the_smallest_non_empty_parent_is_kept() {
        let person = ["a", "a", "a"];
        let mother = [Some("m2"), Some(""), Some("m10")];
        let father = [None, None, Some("")];
        let groups = sibling_groups(&person, &mother, &father).expect("valid links");
        assert_eq!(groups.mother, [Some("m10")]);
        assert_eq!(groups.father, [None]);
        assert_eq!(groups.rows, [3]);
        assert_eq!(groups.group, [None]);
        assert_eq!(groups.siblings, [0]);
    }

    #[test]
    fn a_mother_of_one_and_father_of_another_joins_nothing() {
        let person = ["a", "b"];
        let mother = [Some("x"), None];
        let father = [None, Some("x")];
        let groups = sibling_groups(&person, &mother, &father).expect("valid links");
        assert_eq!(groups.group, [None, None]);
        assert_eq!(groups.cluster(1), "b");
    }

    #[test]
    fn half_siblings_chain_into_one_group() {
        let person = ["c", "b", "a", "d"];
        let mother = [Some("m2"), Some("m1"), Some("m1"), Some("m3")];
        let father = [Some("f1"), Some("f1"), None, Some("f3")];
        let groups = sibling_groups(&person, &mother, &father).expect("valid links");
        assert_eq!(groups.group, [Some(0), Some(0), Some(0), None]);
        assert_eq!(groups.siblings, [2, 2, 2, 0]);
    }

    #[test]
    fn group_labels_keep_eight_digits_and_grow_past_them() {
        assert_eq!(sibling_group_label(0), "sibgrp_00000000");
        assert_eq!(sibling_group_label(12), "sibgrp_00000012");
        assert_eq!(sibling_group_label(123_456_789), "sibgrp_123456789");
    }

    #[test]
    fn sibling_groups_refuse_columns_of_other_lengths() {
        assert!(sibling_groups(&["a"], &[None, None], &[None]).is_err());
        assert!(sibling_groups(&["a"], &[None], &[]).is_err());
        assert!(sibling_groups(&[], &[], &[]).expect("no rows").is_empty());
    }

    /// The merge written out: label propagation over pairs that share a unit
    /// or a cluster, each labelled by its smallest cluster.
    fn naive_merge(pairs: &[(String, String)]) -> Vec<(String, String)> {
        let mut pairs = pairs.to_vec();
        pairs.sort();
        pairs.dedup();
        let n = pairs.len();
        let mut label: Vec<String> = pairs.iter().map(|p| p.1.clone()).collect();
        loop {
            let mut changed = false;
            for a in 0..n {
                for b in 0..n {
                    let shares = pairs[a].0 == pairs[b].0 || pairs[a].1 == pairs[b].1;
                    if shares && label[b] < label[a] {
                        label[a] = label[b].clone();
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut out: Vec<(String, String)> = Vec::new();
        for (pair, label) in pairs.iter().zip(label) {
            if out.last().is_none_or(|last| last.0 != pair.0) {
                out.push((pair.0.clone(), label));
            }
        }
        out
    }

    #[test]
    fn consistent_clusters_match_the_rule_written_out() {
        for seed in 1..=2_000 {
            let mut draw = draw_state(seed);
            let n = draw(30) as usize;
            let spread = 1 + draw(15);
            let mut pairs: Vec<(String, String)> = (0..n)
                .map(|_| (format!("{}", draw(spread)), format!("{}", draw(spread))))
                .collect();
            let expected = naive_merge(&pairs);
            for _ in 0..2 {
                let unit: Vec<&str> = pairs.iter().map(|p| p.0.as_str()).collect();
                let cluster: Vec<&str> = pairs.iter().map(|p| p.1.as_str()).collect();
                let merged = consistent_clusters(&unit, &cluster).expect("valid pairs");
                let got: Vec<(String, String)> = merged
                    .unit
                    .iter()
                    .zip(&merged.cluster)
                    .map(|(u, c)| ((*u).to_owned(), (*c).to_owned()))
                    .collect();
                assert_eq!(got, expected, "seed {seed}");
                pairs.reverse();
            }
        }
    }

    #[test]
    fn consistent_clusters_refuse_columns_of_other_lengths() {
        assert!(consistent_clusters(&["a"], &[]).is_err());
        let empty = consistent_clusters(&[], &[]).expect("no rows");
        assert_eq!(empty.unit, Vec::<&str>::new());
    }
}
