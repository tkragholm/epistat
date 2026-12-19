//! Danish municipality codes across the reforms of 2003, 2006 and 2007, and
//! the province (landsdel) and region of a municipality.
//!
//! The reform of 1 January 2007 merged 270 municipalities into 98. Bornholm's
//! five had merged on 1 January 2003 and Ærø's two on 1 January 2006. A
//! register keeps the code (`KOM`) a person had in the year of the record, so
//! a place of residence is comparable over the years only when every code is
//! read as one classification. [`municipality_2007`] reads it as that of 2007.
//!
//! A code never changed its meaning: a number that is in use both before and
//! after 2007 is the same municipality, possibly enlarged. The translation
//! therefore needs no year. [`in_force`] tells whether a code was in use in a
//! year, for checking a register's codes.
//!
//! Two municipalities that ended on 1 April 1974, Sengeløse and Store Magleby,
//! are in none of the classifications and so not here.
//!
//! # Divided municipalities
//!
//! Thirteen municipalities were divided between two or three new ones
//! ([`DIVIDED`]). Their code alone does not say which a person lived in.
//! [`municipality_2007`] gives the one that took the larger part, by the notes
//! of the correspondence table \[1\]. Sønderhald was divided four parishes to
//! four, and there it is Norddjurs, which took Auning. [`successors_2007`]
//! gives them all.
//!
//! # What has no municipality
//!
//! Christiansø (411) belongs to no municipality. The classifications list it
//! with a code of its own, in the province of Bornholm, and so do the
//! functions here. The codes of 901 to 961, Greenland's and "outside the
//! municipal division", are in none of them and give `None`.
//!
//! # References
//!
//! The tables are those of Statistics Denmark, compared with the files of
//! December 2026 row by row.
//!
//! 1. Statistics Denmark. Korrespondancetabel mellem kommuner før og efter
//!    kommunalreformen i 2007. Attached to 2.
//! 2. Statistics Denmark. Regioner, landsdele og kommuner, v1:2007-.
//!    <https://www.dst.dk/da/Statistik/dokumentation/nomenklaturer/nuts>
//! 3. Statistics Denmark. Amter og kommuner, v1:1970, v2:2003 and v3:2006.
//!    <https://www.dst.dk/da/Statistik/dokumentation/nomenklaturer/amt-kom>

/// Each municipality of 2007 with the codes merged into it, its own excepted.
/// A code of [`DIVIDED`] is listed under the municipality that took the larger
/// part.
#[rustfmt::skip]
pub const MERGED: &[(u16, &[u16])] = &[
    (190, &[189, 207]), // Furesø
    (210, &[208, 227]), // Fredensborg
    (219, &[231]), // Hillerød
    (230, &[181, 205]), // Rudersdal
    (240, &[171, 235, 237]), // Egedal
    (250, &[209, 225, 229, 233]), // Frederikssund
    (259, &[267]), // Køge
    (260, &[211, 221]), // Halsnæs
    (265, &[255, 263]), // Roskilde
    (270, &[213, 215]), // Gribskov
    (306, &[305, 327, 343]), // Odsherred
    (316, &[315, 321, 339, 341, 345]), // Holbæk
    (320, &[313, 351, 385]), // Faxe
    (326, &[301, 309, 317, 319, 323]), // Kalundborg
    (330, &[311, 325, 331, 333]), // Slagelse
    (336, &[271, 389]), // Stevns
    (340, &[303, 335, 337]), // Sorø
    (350, &[251, 257, 261]), // Lejre
    (360, &[355, 359, 363, 367, 379, 381, 383]), // Lolland
    (370, &[307, 353, 357, 373, 393]), // Næstved
    (376, &[369, 371, 375, 387, 391, 395]), // Guldborgsund
    (390, &[361, 365, 377, 397]), // Vordingborg
    (400, &[401, 403, 405, 407, 409]), // Bornholm
    (410, &[429, 445, 451]), // Middelfart
    (420, &[421, 433, 437, 485, 491, 499]), // Assens
    (430, &[425, 431, 473, 477, 497]), // Faaborg-Midtfyn
    (440, &[439, 441, 447]), // Kerteminde
    (450, &[449, 489, 495]), // Nyborg
    (479, &[427, 435]), // Svendborg
    (480, &[423, 471, 483]), // Nordfyns
    (482, &[475, 481, 487]), // Langeland
    (492, &[443, 493]), // Ærø
    (510, &[511, 515, 543]), // Haderslev
    (530, &[551, 565]), // Billund
    (540, &[501, 507, 513, 523, 533, 535, 537]), // Sønderborg
    (550, &[505, 517, 521, 525, 531, 541]), // Tønder
    (561, &[557, 571]), // Esbjerg
    (573, &[553, 555, 567, 577]), // Varde
    (575, &[527, 559, 569]), // Vejen
    (580, &[503, 519, 529, 539, 545]), // Aabenraa
    (615, &[601, 609]), // Horsens
    (621, &[509, 623, 629]), // Kolding
    (630, &[603, 605, 611, 617, 631]), // Vejle
    (657, &[651, 677, 685]), // Herning
    (661, &[679, 683]), // Holstebro
    (665, &[673]), // Lemvig
    (671, &[675]), // Struer
    (706, &[701, 721, 733, 739]), // Syddjurs
    (707, &[725, 735, 747]), // Norddjurs
    (710, &[709, 711, 713, 767]), // Favrskov
    (730, &[717, 723, 729, 731]), // Randers
    (740, &[705, 743, 749, 771]), // Silkeborg
    (746, &[703, 715, 737, 745]), // Skanderborg
    (756, &[625, 653, 663]), // Ikast-Brande
    (760, &[655, 659, 667, 669, 681]), // Ringkøbing-Skjern
    (766, &[613, 619, 627]), // Hedensted
    (779, &[777, 781, 783]), // Skive
    (787, &[765, 785]), // Thisted
    (791, &[761, 763, 769, 775, 789]), // Viborg
    (810, &[805, 807]), // Brønderslev
    (813, &[841, 847]), // Frederikshavn
    (820, &[793, 809, 827, 861]), // Vesthimmerlands
    (840, &[833, 843, 845]), // Rebild
    (846, &[719, 801, 815, 823]), // Mariagerfjord
    (849, &[803, 811, 835]), // Jammerbugt
    (851, &[817, 831, 837]), // Aalborg
    (860, &[819, 821, 829, 839]), // Hjørring
];

/// The municipalities that were divided in 2007, each with those of 2007 that
/// took a part, the larger part first.
#[rustfmt::skip]
pub const DIVIDED: &[(u16, &[u16])] = &[
    (233, &[250, 219]), // Slangerup
    (509, &[621, 510]), // Christiansfeld
    (525, &[550, 510]), // Nørre Rangstrup
    (567, &[573, 561]), // Helle
    (601, &[615, 746]), // Brædstrup
    (605, &[630, 621]), // Egtved
    (611, &[630, 530]), // Give
    (627, &[766, 630]), // Tørring-Uldum
    (717, &[730, 710]), // Langå
    (719, &[846, 730]), // Mariager
    (747, &[707, 730]), // Sønderhald
    (793, &[820, 791, 846]), // Aalestrup
    (833, &[840, 846]), // Nørager
];

/// The codes of 2007 that were not in use in 1970.
#[rustfmt::skip]
const INTRODUCED: &[u16] = &[
    190, 210, 230, 240, 250, 260, 270, 306, 316, 320, 326, 330,
    336, 340, 350, 360, 370, 376, 390, 400, 410, 420, 430, 440,
    450, 480, 482, 492, 510, 530, 540, 550, 580, 630, 706, 710,
    730, 740, 746, 756, 760, 766, 810, 820, 840, 846, 860,
];

/// A province of Denmark (landsdel), the level between region and municipality
/// in the classification of 2007 and level 3 of NUTS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Province {
    /// Byen København.
    CopenhagenCity,
    /// Københavns omegn.
    CopenhagenSurroundings,
    /// Nordsjælland.
    NorthZealand,
    /// Bornholm.
    Bornholm,
    /// Østsjælland.
    EastZealand,
    /// Vest- og Sydsjælland.
    WestAndSouthZealand,
    /// Fyn.
    Funen,
    /// Sydjylland.
    SouthJutland,
    /// Østjylland.
    EastJutland,
    /// Vestjylland.
    WestJutland,
    /// Nordjylland.
    NorthJutland,
}

impl Province {
    /// The provinces in the order of their codes.
    pub const ALL: [Self; 11] = [
        Self::CopenhagenCity,
        Self::CopenhagenSurroundings,
        Self::NorthZealand,
        Self::Bornholm,
        Self::EastZealand,
        Self::WestAndSouthZealand,
        Self::Funen,
        Self::SouthJutland,
        Self::EastJutland,
        Self::WestJutland,
        Self::NorthJutland,
    ];

    /// The code of the classification, 1 to 11.
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8 + 1
    }

    /// The Danish name, without the word "Landsdel".
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::CopenhagenCity => "Byen København",
            Self::CopenhagenSurroundings => "Københavns omegn",
            Self::NorthZealand => "Nordsjælland",
            Self::Bornholm => "Bornholm",
            Self::EastZealand => "Østsjælland",
            Self::WestAndSouthZealand => "Vest- og Sydsjælland",
            Self::Funen => "Fyn",
            Self::SouthJutland => "Sydjylland",
            Self::EastJutland => "Østjylland",
            Self::WestJutland => "Vestjylland",
            Self::NorthJutland => "Nordjylland",
        }
    }

    /// The region the province lies in.
    #[must_use]
    pub const fn region(self) -> Region {
        match self {
            Self::CopenhagenCity
            | Self::CopenhagenSurroundings
            | Self::NorthZealand
            | Self::Bornholm => Region::Hovedstaden,
            Self::EastZealand | Self::WestAndSouthZealand => Region::Sjaelland,
            Self::Funen | Self::SouthJutland => Region::Syddanmark,
            Self::EastJutland | Self::WestJutland => Region::Midtjylland,
            Self::NorthJutland => Region::Nordjylland,
        }
    }

    /// The municipalities of the province, in the classification of 2007.
    #[must_use]
    pub const fn municipalities(self) -> &'static [u16] {
        match self {
            Self::CopenhagenCity => &[101, 147, 155, 185],
            Self::CopenhagenSurroundings => &[
                151, 153, 157, 159, 161, 163, 165, 167, 169, 173, 175, 183, 187,
            ],
            Self::NorthZealand => &[190, 201, 210, 217, 219, 223, 230, 240, 250, 260, 270],
            Self::Bornholm => &[400, 411],
            Self::EastZealand => &[253, 259, 265, 269, 350],
            Self::WestAndSouthZealand => {
                &[306, 316, 320, 326, 329, 330, 336, 340, 360, 370, 376, 390]
            }
            Self::Funen => &[410, 420, 430, 440, 450, 461, 479, 480, 482, 492],
            Self::SouthJutland => &[510, 530, 540, 550, 561, 563, 573, 575, 580, 607, 621, 630],
            Self::EastJutland => &[615, 706, 707, 710, 727, 730, 740, 741, 746, 751, 766],
            Self::WestJutland => &[657, 661, 665, 671, 756, 760, 779, 791],
            Self::NorthJutland => &[773, 787, 810, 813, 820, 825, 840, 846, 849, 851, 860],
        }
    }
}

/// One of the five regions of Denmark.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Region {
    /// The North Denmark Region, 81.
    Nordjylland,
    /// The Central Denmark Region, 82.
    Midtjylland,
    /// The Region of Southern Denmark, 83.
    Syddanmark,
    /// The Capital Region of Denmark, 84.
    Hovedstaden,
    /// Region Zealand, 85.
    Sjaelland,
}

impl Region {
    /// The regions in the order of their codes.
    pub const ALL: [Self; 5] = [
        Self::Nordjylland,
        Self::Midtjylland,
        Self::Syddanmark,
        Self::Hovedstaden,
        Self::Sjaelland,
    ];

    /// The code of the classification, 81 to 85.
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8 + 81
    }

    /// The Danish name, without the word "Region".
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Nordjylland => "Nordjylland",
            Self::Midtjylland => "Midtjylland",
            Self::Syddanmark => "Syddanmark",
            Self::Hovedstaden => "Hovedstaden",
            Self::Sjaelland => "Sjælland",
        }
    }
}

/// The province of a municipality of 2007, or `None` for any other code. A
/// code from before 2007 is translated by [`municipality_2007`] first.
#[must_use]
pub fn province(municipality: u16) -> Option<Province> {
    Province::ALL.into_iter().find(|province| {
        province
            .municipalities()
            .binary_search(&municipality)
            .is_ok()
    })
}

/// The region of a municipality of 2007, or `None` for any other code.
///
/// ```
/// use epistat_register::municipality::{Region, municipality_2007, region};
///
/// // Ledøje-Smørum (171) became a part of Egedal (240).
/// assert_eq!(municipality_2007(171), Some(240));
/// assert_eq!(region(240), Some(Region::Hovedstaden));
/// assert_eq!(region(171), None);
/// ```
#[must_use]
pub fn region(municipality: u16) -> Option<Region> {
    province(municipality).map(Province::region)
}

/// The municipality of 2007 that a municipality code of 1970 or later belongs
/// to, or `None` for a number that was never one.
///
/// A code of 2007 gives itself. A municipality that was divided gives the one
/// that took the larger part.
///
/// ```
/// use epistat_register::municipality::municipality_2007;
///
/// assert_eq!(municipality_2007(101), Some(101));
/// assert_eq!(municipality_2007(403), Some(400));
/// assert_eq!(municipality_2007(233), Some(250));
/// assert_eq!(municipality_2007(1101), None);
/// ```
#[must_use]
pub fn municipality_2007(code: u16) -> Option<u16> {
    if province(code).is_some() {
        return Some(code);
    }
    MERGED
        .iter()
        .find(|(_, old)| old.contains(&code))
        .map(|&(new, _)| new)
}

/// Every municipality of 2007 that took a part of the municipality `code`,
/// the larger part first. Empty for a number that was never a municipality
/// code.
///
/// ```
/// use epistat_register::municipality::successors_2007;
///
/// assert_eq!(successors_2007(171), [240]);
/// assert_eq!(successors_2007(793), [820, 791, 846]);
/// assert!(successors_2007(999).is_empty());
/// ```
#[must_use]
pub fn successors_2007(code: u16) -> Vec<u16> {
    DIVIDED.iter().find(|&&(old, _)| old == code).map_or_else(
        || municipality_2007(code).into_iter().collect(),
        |&(_, new)| new.to_vec(),
    )
}

/// Whether `code` was a municipality code in the calendar year `year`.
///
/// False for every code before 1970, when the codes were introduced. A register
/// that gives residence on 1 January has the codes of that year, and one that
/// gives it at the end of a year can have those of the year after.
///
/// ```
/// use epistat_register::municipality::in_force;
///
/// assert!(in_force(171, 2006) && !in_force(171, 2007));
/// assert!(in_force(400, 2003) && !in_force(400, 2002));
/// ```
#[must_use]
pub fn in_force(code: u16, year: i32) -> bool {
    let first = match code {
        400 => 2003,
        492 => 2006,
        _ if INTRODUCED.contains(&code) => 2007,
        _ => 1970,
    };
    let end = match municipality_2007(code) {
        None => return false,
        Some(new) if new == code => return year >= first,
        Some(400) => 2003,
        Some(492) => 2006,
        Some(_) => 2007,
    };
    (first..end).contains(&year)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The codes in force in `year`.
    fn codes(year: i32) -> Vec<u16> {
        (0..=u16::MAX)
            .filter(|&code| in_force(code, year))
            .collect()
    }

    #[test]
    fn each_classification_has_its_number_of_municipalities() {
        // Those of reference 3 and 98 from 2007, each with Christiansø.
        let count = |year| codes(year).len() - 1;
        assert_eq!(count(1970), 275);
        assert_eq!(count(2002), 275);
        assert_eq!(count(2003), 271);
        assert_eq!(count(2005), 271);
        assert_eq!(count(2006), 270);
        assert_eq!(count(2007), 98);
        assert_eq!(codes(2026), codes(2007));
        assert!((0..1000).all(|code| !in_force(code, 1969)));
    }

    #[test]
    fn every_code_ever_in_force_has_a_municipality_a_province_and_a_region() {
        for year in [1970, 2003, 2006, 2007] {
            for code in codes(year) {
                let new = municipality_2007(code).unwrap();
                assert!(in_force(new, 2007), "{code}");
                assert!(province(new).is_some() && region(new).is_some());
                assert_eq!(successors_2007(code)[0], new);
            }
        }
        for code in [0, 901, 961, 999, 1101, 1400, 2101] {
            assert_eq!(municipality_2007(code), None);
            assert_eq!(successors_2007(code), [0_u16; 0]);
            assert!(!in_force(code, 2000));
        }
    }

    #[test]
    fn an_old_code_is_merged_into_one_municipality() {
        let mut old: Vec<u16> = MERGED.iter().flat_map(|(_, old)| *old).copied().collect();
        old.sort_unstable();
        assert!(old.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(old.iter().all(|&code| province(code).is_none()));
        for &(code, new) in DIVIDED {
            assert_eq!(municipality_2007(code), Some(new[0]));
            assert!(new.len() > 1 && new.iter().all(|&code| province(code).is_some()));
        }
    }

    #[test]
    fn the_provinces_are_disjoint_and_carry_their_codes() {
        let mut all = Vec::new();
        for (at, province) in (1..).zip(Province::ALL) {
            assert_eq!(province.code(), at);
            assert!(province.municipalities().is_sorted());
            all.extend_from_slice(province.municipalities());
        }
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 99);
        assert_eq!(Region::ALL.map(Region::code), [81, 82, 83, 84, 85]);
        assert_eq!(region(101), Some(Region::Hovedstaden));
        assert_eq!(region(851), Some(Region::Nordjylland));
        assert_eq!(province(411), Some(Province::Bornholm));
        assert_eq!(Province::WestAndSouthZealand.name(), "Vest- og Sydsjælland");
    }
}
