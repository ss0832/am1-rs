// SPDX-License-Identifier: GPL-3.0-or-later

//! Geometry and XYZ I/O.
//!
//! Positions are stored in **Bohr** internally. `from_xyz_*` reads Ångström by
//! default (the XYZ convention) and converts on input.
//!
//! A [`Molecule`] optionally carries a [`Lattice`], so the same type describes a molecule, a
//! chain, a slab and a crystal. `cell: None` is the molecular case and is what every
//! non-periodic entry point produces.

use crate::constants::ANGSTROM_TO_BOHR;
use crate::error::{Am1Error, Result};
use crate::lattice::Lattice;
use crate::math::Vec3;
use std::fs;
use std::path::Path;

/// The longest lattice vector accepted, Bohr: a tenth of a millimetre.
const LONGEST_VECTOR: f64 = 2.0e6;

/// Atoms farther from the origin than this many cells are refused.
const FARTHEST_CELL: f64 = 1.0e6;

/// Shortest lattice translation accepted, Bohr.
const MIN_TRANSLATION: f64 = 1.0;

#[derive(Clone, Debug)]
pub struct Atom {
    pub z: u8,
    /// Position in Bohr.
    pub position: Vec3,
}

#[derive(Clone, Debug)]
pub struct Molecule {
    pub atoms: Vec<Atom>,
    /// Total molecular charge (electrons removed = positive).
    pub charge: f64,
    /// Spin multiplicity (2S+1). 1 = closed-shell singlet.
    pub multiplicity: usize,
    /// Periodic cell, if this is a chain, slab or crystal rather than a molecule.
    ///
    /// `None` is the molecular case and is what every existing entry point produces, so the
    /// non-periodic path is unchanged. The lattice carries its own per-axis periodicity flags,
    /// so one field covers 1D, 2D and 3D.
    pub cell: Option<Lattice>,
}

impl Molecule {
    pub fn new(atoms: Vec<Atom>) -> Self {
        Self {
            atoms,
            charge: 0.0,
            multiplicity: 1,
            cell: None,
        }
    }

    pub fn with_charge(mut self, charge: f64) -> Self {
        self.charge = charge;
        self
    }

    pub fn with_multiplicity(mut self, multiplicity: usize) -> Self {
        self.multiplicity = multiplicity.max(1);
        self
    }

    pub fn with_cell(mut self, cell: Lattice) -> Self {
        self.cell = Some(cell);
        self
    }

    /// An error naming `what` if this is a periodic cell: it is only there for a molecule.
    pub(crate) fn require_molecule(&self, what: &str) -> Result<()> {
        if self.is_periodic() {
            return Err(Am1Error::InvalidInput(format!(
                "{what} can only be had for a molecule, and this structure has a periodic cell"
            )));
        }
        Ok(())
    }

    /// Whether this system has a periodic cell with at least one periodic direction.
    pub fn is_periodic(&self) -> bool {
        self.cell.map(|c| c.n_periodic() > 0).unwrap_or(false)
    }

    pub fn len(&self) -> usize {
        self.atoms.len()
    }
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// Sum of atomic numbers (used to derive the electron count).
    pub fn total_nuclear_charge(&self) -> u32 {
        self.atoms.iter().map(|a| a.z as u32).sum()
    }

    pub fn from_xyz_file(path: impl AsRef<Path>, charge: f64) -> Result<Self> {
        // Lossy, because the only place non-UTF-8 bytes occur in practice is the comment line, and
        // an accented name there is no reason to refuse the structure below it.
        let bytes = fs::read(path)?;
        Self::from_xyz_str(&String::from_utf8_lossy(&bytes), charge)
    }

    /// Reject a structure no calculation can be run on: no atoms, or a position that is not a
    /// number.
    pub fn validate(&self) -> Result<()> {
        if self.atoms.is_empty() {
            return Err(Am1Error::InvalidInput(
                "the structure has no atoms".to_string(),
            ));
        }
        for (i, a) in self.atoms.iter().enumerate() {
            if !a.position.to_array().iter().all(|v| v.is_finite()) {
                return Err(Am1Error::InvalidInput(format!(
                    "atom {i} has a position that is not finite: ({}, {}, {})",
                    a.position.x, a.position.y, a.position.z
                )));
            }
        }
        if let Some(cell) = self.cell {
            for axis in cell.periodic_axes() {
                if cell.plane_height(axis) < 0.2 {
                    return Err(Am1Error::InvalidInput(format!(
                        "lattice vector {axis} is almost parallel to the others or almost zero: \
                         its lattice planes are only {:.2e} angstrom apart. Use the reduced cell",
                        cell.plane_height(axis) * crate::constants::BOHR_TO_ANGSTROM
                    )));
                }
                if cell.cell.col[axis].norm() > LONGEST_VECTOR {
                    return Err(Am1Error::InvalidInput(format!(
                        "lattice vector {axis} is {:.2e} angstrom long",
                        cell.cell.col[axis].norm() * crate::constants::BOHR_TO_ANGSTROM
                    )));
                }
            }
            for (i, a) in self.atoms.iter().enumerate() {
                let f = cell.frac_of(a.position).to_array();
                if (0..3).any(|k| cell.periodic[k] && f[k].abs() > FARTHEST_CELL) {
                    return Err(Am1Error::InvalidInput(format!(
                        "atom {i} is more than a million cells away from the origin"
                    )));
                }
            }
        }
        if let Some(shortest) = self.cell.and_then(|c| c.shortest_translation()) {
            // Shorter than any chemical bond, so no crystal repeats like this; and the number of
            // images within a cutoff grows as its inverse cube.
            if shortest < MIN_TRANSLATION {
                return Err(Am1Error::InvalidInput(format!(
                    "the cell repeats every {:.4} angstrom, closer than any two atoms can be. \
                     Lattice vectors are in angstrom in files and on the command line, in Bohr in \
                     the Rust API",
                    shortest * crate::constants::BOHR_TO_ANGSTROM
                )));
            }
        }
        Ok(())
    }

    /// Parse an XYZ block. Coordinates are Ångström and converted to Bohr.
    ///
    /// The comment line is read as extended XYZ, so a periodic structure round-trips through
    /// the ordinary file format: `Lattice="ax ay az bx by bz cx cy cz"` (Ångström, three
    /// lattice vectors in order) sets the cell, an optional `pbc="T T F"` sets which axes are
    /// periodic — defaulting to all three when a lattice is present — and an optional
    /// `Properties=species:S:1:pos:R:3:…` says which columns hold the element and the position.
    /// A comment line without `Lattice=` is an ordinary comment, so plain XYZ is unaffected.
    ///
    /// Whatever names a cell must be readable: an unterminated quote, a flag that is neither
    /// true nor false, a number that is not finite, a `Lattice=` inside the quotes of something else
    /// or a `pbc=` without a lattice is an error, because the alternative is a crystal silently run
    /// as a molecule. Only the first frame of a multi-frame file is read; see
    /// [`Self::more_xyz_frames`].
    ///
    /// The charge is the one given here: a `charge=` or `multiplicity=` in the comment line is not
    /// applied. [`Self::xyz_charge_and_multiplicity`] reads them.
    pub fn from_xyz_str(text: &str, charge: f64) -> Result<Self> {
        Self::from_xyz_comment(text, charge, false)
    }

    /// [`Self::from_xyz_str`], where `elsewhere` says that the cell or that there is none is known from
    /// another source, so that a comment line which has lost its cell is no error.
    pub(crate) fn from_xyz_comment(text: &str, charge: f64, elsewhere: bool) -> Result<Self> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut lines = text.lines();
        let natoms_line = lines
            .next()
            .ok_or_else(|| Am1Error::InvalidInput("empty XYZ".to_string()))?;
        let natoms = natoms_line.trim().parse::<usize>().map_err(|_| {
            Am1Error::InvalidInput(format!("invalid XYZ atom count: {natoms_line}"))
        })?;
        let comment = lines.next().unwrap_or_default();
        let fields = extxyz_fields(comment);
        if !elsewhere {
            refuse_lost_cell(comment, &fields)?;
        }
        let cell = parse_extxyz_cell(&fields)?;
        let (species, pos) = parse_extxyz_columns(&fields)?;
        // Grown as lines arrive, never reserved from the header: the count is only a claim, and
        // a corrupt one used to abort the process on allocation.
        let mut atoms = Vec::new();
        for idx in 0..natoms {
            let line_no = idx + 3;
            let line = lines
                .next()
                .ok_or_else(|| Am1Error::InvalidInput(format!("XYZ ended before atom {idx}")))?;
            atoms.push(parse_atom(line, line_no, species, pos)?);
        }
        if let Some(extra) = lines.next() {
            if parse_atom(extra, natoms + 3, species, pos).is_ok() {
                return Err(Am1Error::InvalidInput(format!(
                    "the XYZ header says {natoms} atoms but line {} is another one",
                    natoms + 3
                )));
            }
        }
        if !charge.is_finite() {
            return Err(Am1Error::InvalidInput(format!(
                "the total charge must be finite, got {charge}"
            )));
        }
        Ok(Self {
            atoms,
            charge,
            multiplicity: 1,
            cell,
        })
    }

    /// The `charge=` and `multiplicity=` of an extended-XYZ comment line, where it has them.
    ///
    /// ASE writes what is in `Atoms.info` there, and [`Self::to_xyz_string`] does the same for
    /// anything but a neutral singlet.
    pub fn xyz_charge_and_multiplicity(text: &str) -> Result<(Option<f64>, Option<usize>)> {
        Ok((Self::xyz_charge(text)?, Self::xyz_multiplicity(text)?))
    }

    /// The value of a field of the comment line, if it is there.
    pub(crate) fn xyz_field(text: &str, key: &str) -> Result<Option<String>> {
        let fields = extxyz_fields(text.lines().nth(1).unwrap_or_default());
        Ok(extxyz_value(&fields, key)?.map(str::to_string))
    }

    pub(crate) fn xyz_charge(text: &str) -> Result<Option<f64>> {
        Self::xyz_number(text, "charge")
    }

    fn xyz_number(text: &str, key: &str) -> Result<Option<f64>> {
        let Some(text) = Self::xyz_field(text, key)? else {
            return Ok(None);
        };
        match text.trim().parse::<f64>() {
            Ok(x) if x.is_finite() => Ok(Some(x)),
            _ => Err(Am1Error::InvalidInput(format!(
                "extended-XYZ {key}= is not a number: `{text}`"
            ))),
        }
    }

    pub(crate) fn xyz_multiplicity(text: &str) -> Result<Option<usize>> {
        match Self::xyz_number(text, "multiplicity")? {
            Some(m) if m < 1.0 || m.fract() != 0.0 || m > 1.0e6 => Err(Am1Error::InvalidInput(
                format!("extended-XYZ multiplicity= must be a whole number from 1 on, not {m}"),
            )),
            m => Ok(m.map(|m| m as usize)),
        }
    }

    /// Whether an XYZ text goes on after its first structure, the one [`Self::from_xyz_str`] reads.
    pub fn more_xyz_frames(text: &str) -> bool {
        let mut lines = text.trim_start_matches('\u{feff}').lines();
        let atoms = lines.next().and_then(|n| n.trim().parse::<usize>().ok());
        let rest = lines.skip(atoms.map_or(usize::MAX, |n| n.saturating_add(1)));
        let next = rest.map(str::trim).find(|l| !l.is_empty());
        next.is_some_and(|l| l.parse::<usize>().is_ok())
    }

    /// Write the structure as (extended) XYZ in Ångström, the inverse of [`Self::from_xyz_str`].
    ///
    /// A cell goes into the comment line as `Lattice=` and `pbc=`, so a periodic structure reads
    /// back as the same periodic structure. A charge and a multiplicity above 1 go there as well.
    /// `comment` is free text; characters that would be
    /// read as another field or another line are dropped.
    pub fn to_xyz_string(&self, comment: &str) -> String {
        use std::fmt::Write;
        let mut out = format!("{}\n", self.atoms.len());
        let comment: String = comment
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .filter(|c| !matches!(c, '"' | '='))
            .collect();
        let to_a = crate::constants::BOHR_TO_ANGSTROM;
        if let Some(cell) = &self.cell {
            let v: Vec<String> = cell
                .cell
                .col
                .iter()
                .flat_map(|c| c.to_array())
                .map(|x| format!("{:.10}", x * to_a))
                .collect();
            let p = cell.periodic.map(|p| if p { "T" } else { "F" });
            let _ = write!(
                out,
                "Lattice=\"{}\" Properties=species:S:1:pos:R:3 pbc=\"{}\" ",
                v.join(" "),
                p.join(" ")
            );
        }
        if self.charge != 0.0 {
            let _ = write!(out, "charge={} ", self.charge);
        }
        if self.multiplicity != 1 {
            let _ = write!(out, "multiplicity={} ", self.multiplicity);
        }
        out.push_str(comment.trim());
        out.push('\n');
        for a in &self.atoms {
            let p = a.position * to_a;
            let _ = writeln!(
                out,
                "{:<2} {:16.10} {:16.10} {:16.10}",
                z_to_symbol(a.z).unwrap_or("X"),
                p.x,
                p.y,
                p.z
            );
        }
        out
    }
}

fn parse_atom(line: &str, line_no: usize, species: usize, pos: usize) -> Result<Atom> {
    let parts = line.split_whitespace().collect::<Vec<_>>();
    let needed = (species + 1).max(pos + 3);
    if parts.len() < needed {
        return Err(Am1Error::InvalidInput(format!(
            "XYZ line {line_no} has fewer than {needed} fields"
        )));
    }
    let z = symbol_to_z(parts[species]).ok_or_else(|| {
        Am1Error::InvalidInput(format!(
            "unknown element on line {line_no}: {}",
            parts[species]
        ))
    })?;
    let position = Vec3::new(
        parse_f64(parts[pos], line_no)?,
        parse_f64(parts[pos + 1], line_no)?,
        parse_f64(parts[pos + 2], line_no)?,
    ) * ANGSTROM_TO_BOHR;
    Ok(Atom { z, position })
}

/// A `key=value` field of an extended-XYZ comment line.
struct ExtxyzField {
    /// Lower-case.
    key: String,
    value: String,
    /// The value opened a quote or bracket that never closed.
    unterminated: bool,
}

/// Split an extended-XYZ comment line into its fields.
///
/// Values may be bare, in single or double quotes, or in brackets, and spaces around `=` are
/// accepted, as ASE does. Words without a `=` are free text and are skipped.
fn extxyz_fields(comment: &str) -> Vec<ExtxyzField> {
    let chars: Vec<char> = comment.chars().collect();
    let n = chars.len();
    let skip_space = |mut i: usize| {
        while i < n && chars[i].is_whitespace() {
            i += 1;
        }
        i
    };
    let mut fields = Vec::new();
    let mut i = 0;
    loop {
        i = skip_space(i);
        if i >= n {
            return fields;
        }
        let start = i;
        while i < n && !chars[i].is_whitespace() && chars[i] != '=' {
            i += 1;
        }
        let key: String = chars[start..i].iter().collect();
        let at = skip_space(i);
        if at >= n || chars[at] != '=' {
            // A word of free text; carry on from the next one.
            i = i.max(start + 1);
            continue;
        }
        i = skip_space(at + 1);
        let mut unterminated = false;
        let value: String = match chars.get(i) {
            Some(open @ ('"' | '\'' | '[' | '{')) => {
                let close = match open {
                    '[' => ']',
                    '{' => '}',
                    q => *q,
                };
                let from = i + 1;
                match (from..n).find(|&k| chars[k] == close) {
                    Some(end) => {
                        i = end + 1;
                        chars[from..end].iter().collect()
                    }
                    None => {
                        unterminated = true;
                        i = n;
                        chars[from..n].iter().collect()
                    }
                }
            }
            _ => {
                let from = i;
                while i < n && !chars[i].is_whitespace() {
                    i += 1;
                }
                chars[from..i].iter().collect()
            }
        };
        fields.push(ExtxyzField {
            key: key.to_lowercase(),
            value,
            unterminated,
        });
    }
}

/// Refuse a comment line that speaks of a cell which its fields do not have.
fn refuse_lost_cell(comment: &str, fields: &[ExtxyzField]) -> Result<()> {
    if fields.iter().any(|f| f.key == "lattice") {
        return Ok(());
    }
    let text = comment.to_ascii_lowercase();
    let named = text.match_indices("lattice").any(|(at, word)| {
        let before = text[..at].chars().next_back();
        !before.is_some_and(|c| c.is_alphanumeric() || c == '_')
            && text[at + word.len()..].trim_start().starts_with('=')
    });
    let periodic = fields.iter().find(|f| f.key == "pbc").is_some_and(|f| {
        list_entries(&f.value).any(|t| matches!(&*t.to_ascii_uppercase(), "T" | "TRUE" | "1"))
    });
    let what = if named {
        "has a Lattice= inside the quotes of another field, or after a quote that is never closed"
    } else if periodic {
        "says pbc= is true along some axis, but has no Lattice="
    } else {
        return Ok(());
    };
    Err(Am1Error::InvalidInput(format!(
        "the comment line of the XYZ file {what}"
    )))
}

fn extxyz_value<'a>(fields: &'a [ExtxyzField], key: &str) -> Result<Option<&'a str>> {
    match fields.iter().find(|f| f.key == key) {
        Some(f) if f.unterminated => Err(Am1Error::InvalidInput(format!(
            "extended-XYZ {key}= opens a quote that is never closed"
        ))),
        Some(f) => Ok(Some(&f.value)),
        None => Ok(None),
    }
}

/// Entries of a list value, separated by spaces or commas, with stray brackets removed.
fn list_entries(value: &str) -> impl Iterator<Item = &str> {
    value
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | '[' | ']' | '{' | '}'))
        .filter(|t| !t.is_empty())
}

/// The column of the element symbol and the first column of the position.
fn parse_extxyz_columns(fields: &[ExtxyzField]) -> Result<(usize, usize)> {
    let Some(text) = extxyz_value(fields, "properties")? else {
        return Ok((0, 1));
    };
    let bad = || {
        Am1Error::InvalidInput(format!(
            "extended-XYZ Properties= is not a list of name:type:columns triples: `{text}`"
        ))
    };
    let parts: Vec<&str> = text.split(':').collect();
    if parts.len() % 3 != 0 {
        return Err(bad());
    }
    let (mut species, mut pos, mut column) = (None, None, 0usize);
    for triple in parts.chunks(3) {
        let count: usize = triple[2].trim().parse().map_err(|_| bad())?;
        match triple[0].trim().to_ascii_lowercase().as_str() {
            "species" if count == 1 => species = Some(column),
            "pos" if count == 3 => pos = Some(column),
            _ => {}
        }
        column = column
            .checked_add(count)
            .filter(|&c| c < 1000)
            .ok_or_else(bad)?;
    }
    match (species, pos) {
        (Some(s), Some(p)) => Ok((s, p)),
        _ => Err(Am1Error::InvalidInput(format!(
            "extended-XYZ Properties= names no species:S:1 and pos:R:3 columns: `{text}`"
        ))),
    }
}

/// Read `Lattice=` (and optional `pbc=`) from an extended-XYZ comment line.
fn parse_extxyz_pbc(fields: &[ExtxyzField]) -> Result<Option<[bool; 3]>> {
    let Some(text) = extxyz_value(fields, "pbc")? else {
        return Ok(None);
    };
    let flags: Vec<bool> = list_entries(text)
        .map(|t| match t.to_ascii_uppercase().as_str() {
            "T" | "TRUE" | "1" => Ok(true),
            "F" | "FALSE" | "0" => Ok(false),
            _ => Err(Am1Error::InvalidInput(format!(
                "extended-XYZ pbc= takes T or F, found `{t}`"
            ))),
        })
        .collect::<Result<_>>()?;
    match flags[..] {
        [a, b, c] => Ok(Some([a, b, c])),
        _ => Err(Am1Error::InvalidInput(format!(
            "extended-XYZ pbc= needs three flags, found {}",
            flags.len()
        ))),
    }
}

fn parse_extxyz_cell(fields: &[ExtxyzField]) -> Result<Option<Lattice>> {
    let Some(lattice_text) = extxyz_value(fields, "lattice")? else {
        return Ok(None);
    };
    let v: Vec<f64> = list_entries(lattice_text)
        .map(|t| t.parse::<f64>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| {
            Am1Error::InvalidInput(format!(
                "extended-XYZ Lattice= is not nine numbers: `{lattice_text}`"
            ))
        })?;
    if v.len() != 9 {
        return Err(Am1Error::InvalidInput(format!(
            "extended-XYZ Lattice= needs nine numbers (three lattice vectors), found {}",
            v.len()
        )));
    }

    let periodic = parse_extxyz_pbc(fields)?.unwrap_or([true; 3]);

    // Extended XYZ writes the lattice vectors in Angstrom, one after another; the crate works
    // in Bohr, and `Mat3` holds the vectors as columns.
    let a = Vec3::new(v[0], v[1], v[2]) * ANGSTROM_TO_BOHR;
    let b = Vec3::new(v[3], v[4], v[5]) * ANGSTROM_TO_BOHR;
    let c = Vec3::new(v[6], v[7], v[8]) * ANGSTROM_TO_BOHR;
    Ok(Some(Lattice::from_vectors(a, b, c, periodic)?))
}

fn parse_f64(token: &str, line: usize) -> Result<f64> {
    match token.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        Ok(_) => Err(Am1Error::Parse {
            line,
            message: format!("coordinate is not finite: {token}"),
        }),
        Err(_) => Err(Am1Error::Parse {
            line,
            message: format!("invalid floating point value: {token}"),
        }),
    }
}

pub fn symbol_to_z(sym: &str) -> Option<u8> {
    if let Ok(z) = sym.parse::<u8>() {
        if (1..=86).contains(&z) {
            return Some(z);
        }
    }
    if sym.is_empty() {
        // `ELEMENTS[0]` is the empty string, a placeholder rather than an element.
        return None;
    }
    let s = normalize_symbol(sym);
    ELEMENTS
        .iter()
        .position(|&x| x == s.as_str())
        .map(|i| i as u8)
}

pub fn z_to_symbol(z: u8) -> Option<&'static str> {
    ELEMENTS.get(z as usize).copied().filter(|s| !s.is_empty())
}

fn normalize_symbol(sym: &str) -> String {
    let mut chars = sym.chars();
    match chars.next() {
        Some(first) => {
            let mut out = String::new();
            out.push(first.to_ascii_uppercase());
            for c in chars {
                out.push(c.to_ascii_lowercase());
            }
            out
        }
        None => String::new(),
    }
}

pub const ELEMENTS: [&str; 87] = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::BOHR_TO_ANGSTROM;

    #[test]
    fn plain_xyz_has_no_cell() {
        let m = Molecule::from_xyz_str("2\njust a comment\nH 0 0 0\nH 0 0 0.74\n", 0.0).unwrap();
        assert!(m.cell.is_none());
        assert!(!m.is_periodic());
    }

    #[test]
    fn extended_xyz_lattice_is_read_in_angstrom() {
        let m = Molecule::from_xyz_str(
            "1\nLattice=\"5.0 0.0 0.0 0.0 6.0 0.0 0.0 0.0 7.0\" Properties=species:S:1:pos:R:3\nH 0 0 0\n",
            0.0,
        )
        .unwrap();
        let cell = m.cell.expect("Lattice= should produce a cell");
        assert!(m.is_periodic());
        assert!((cell.cell.col[0].x * BOHR_TO_ANGSTROM - 5.0).abs() < 1.0e-9);
        assert!((cell.cell.col[1].y * BOHR_TO_ANGSTROM - 6.0).abs() < 1.0e-9);
        assert!((cell.cell.col[2].z * BOHR_TO_ANGSTROM - 7.0).abs() < 1.0e-9);
        // Defaults to fully periodic when pbc= is absent.
        assert_eq!(cell.periodic, [true, true, true]);
    }

    #[test]
    fn extended_xyz_pbc_flags_select_dimensionality() {
        let slab = Molecule::from_xyz_str(
            "1\nLattice=\"5 0 0 0 5 0 0 0 30\" pbc=\"T T F\"\nH 0 0 0\n",
            0.0,
        )
        .unwrap();
        assert_eq!(slab.cell.unwrap().periodic, [true, true, false]);
        assert_eq!(slab.cell.unwrap().n_periodic(), 2);

        let chain = Molecule::from_xyz_str(
            "1\nLattice=\"5 0 0 0 30 0 0 0 30\" pbc=\"T F F\"\nH 0 0 0\n",
            0.0,
        )
        .unwrap();
        assert_eq!(chain.cell.unwrap().n_periodic(), 1);
    }

    #[test]
    fn a_malformed_lattice_is_reported_not_ignored() {
        let err = Molecule::from_xyz_str("1\nLattice=\"5 0 0 0 5 0\"\nH 0 0 0\n", 0.0).unwrap_err();
        assert!(err.to_string().contains("nine numbers"), "{err}");

        let err =
            Molecule::from_xyz_str("1\nLattice=\"a b c d e f g h i\"\nH 0 0 0\n", 0.0).unwrap_err();
        assert!(err.to_string().contains("not nine numbers"), "{err}");

        let err = Molecule::from_xyz_str(
            "1\nLattice=\"5 0 0 0 5 0 0 0 30\" pbc=\"T T\"\nH 0 0 0\n",
            0.0,
        )
        .unwrap_err();
        assert!(err.to_string().contains("three flags"), "{err}");
    }

    #[test]
    fn field_matching_requires_a_token_boundary() {
        // `SuperLattice=` must not be mistaken for `Lattice=`.
        let m = Molecule::from_xyz_str("1\nSuperLattice=\"1 2 3\"\nH 0 0 0\n", 0.0).unwrap();
        assert!(m.cell.is_none(), "SuperLattice= should not match Lattice=");
    }
}
