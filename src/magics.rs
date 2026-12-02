//! Magic bitboards for sliding pieces.
//!
//! For each square we precompute every way the relevant squares can be occupied,
//! and the attacks that result. A magic multiplier maps each occupancy onto a
//! unique index into a shared table, so a slider lookup at search time is one
//! multiply and one shift instead of walking rays.
//!
//! The magic numbers themselves were found by a random search (`find`,
//! below, kept as a test) and are stored here. Searching at every startup
//! took over two seconds on a slow, busy machine, long enough for a chess GUI
//! to wonder whether the engine had hung; building the tables from known
//! magics takes a few milliseconds.

use crate::bitboard::{Bitboard, EMPTY};
use crate::types::{file_of, rank_of, square, Square};

pub const ROOK_DIRS: [(i8, i8); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];
pub const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

/// Deterministic xorshift64, so magic generation is reproducible.
#[cfg(test)]
struct Rng(u64);

#[cfg(test)]
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Candidates with few set bits are far likelier to be collision-free.
    fn sparse_u64(&mut self) -> u64 {
        self.next_u64() & self.next_u64() & self.next_u64()
    }
}

/// The squares where a blocker would change this slider's attacks.
///
/// Edge squares are excluded: a piece sitting on the edge blocks nothing beyond
/// itself, so leaving it out halves the table size for no loss of information.
fn relevant_mask(sq: Square, dirs: &[(i8, i8); 4]) -> Bitboard {
    let mut bb = EMPTY;
    let (f0, r0) = (file_of(sq) as i8, rank_of(sq) as i8);
    for &(df, dr) in dirs {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&(f + df)) && (0..8).contains(&(r + dr)) {
            bb.set(square(f as u8, r as u8));
            f += df;
            r += dr;
        }
    }
    bb
}

/// Walk the rays the slow way. Used only to build the tables.
fn ray_attacks(sq: Square, occ: Bitboard, dirs: &[(i8, i8); 4]) -> Bitboard {
    let mut bb = EMPTY;
    let (f0, r0) = (file_of(sq) as i8, rank_of(sq) as i8);
    for &(df, dr) in dirs {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let s = square(f as u8, r as u8);
            bb.set(s);
            if occ.contains(s) {
                break;
            }
            f += df;
            r += dr;
        }
    }
    bb
}

/// Spread the low bits of `index` across the set squares of `mask`.
fn occupancy_from_index(index: usize, mask: Bitboard) -> Bitboard {
    let mut occ = EMPTY;
    let mut bits = mask;
    let mut i = 0;
    while let Some(sq) = bits.next() {
        if index & (1 << i) != 0 {
            occ.set(sq);
        }
        i += 1;
    }
    occ
}

#[derive(Clone)]
pub struct Magic {
    mask: Bitboard,
    magic: u64,
    shift: u32,
    offset: usize,
}

impl Magic {
    #[inline]
    pub fn index(&self, occ: Bitboard) -> usize {
        let relevant = (occ & self.mask).0;
        self.offset + ((relevant.wrapping_mul(self.magic)) >> self.shift) as usize
    }
}

/// Build the per-square magics and the shared attack table they index into,
/// from magic numbers already known to work.
pub fn build(dirs: &[(i8, i8); 4], known: &[u64; 64]) -> (Vec<Magic>, Vec<Bitboard>) {
    let mut magics = Vec::with_capacity(64);
    let mut table: Vec<Bitboard> = Vec::new();

    for sq in 0..64u8 {
        let mask = relevant_mask(sq, dirs);
        let bits = mask.count();
        let shift = 64 - bits;
        let magic = known[sq as usize];
        let offset = table.len();
        table.resize(offset + (1usize << bits), EMPTY);
        for i in 0..1usize << bits {
            let occ = occupancy_from_index(i, mask);
            let idx = offset + (occ.0.wrapping_mul(magic) >> shift) as usize;
            let attacks = ray_attacks(sq, occ, dirs);
            // A wrong magic would silently give wrong moves, so check.
            assert!(
                table[idx] == EMPTY || table[idx] == attacks,
                "magic for square {sq} sends two different attack sets to one slot"
            );
            table[idx] = attacks;
        }
        magics.push(Magic { mask, magic, shift, offset });
    }
    (magics, table)
}

pub const ROOK_MAGICS: [u64; 64] = [
    0x0080048014204000, 0x1040400020001000, 0x4280200070028009, 0x1100100008200500,
    0x0480020801040080, 0xC200100200010804, 0xA1000E0054008100, 0x2200140021004082,
    0x0000800080204000, 0x0040402000401000, 0x0001001040200100, 0x2009001001022008,
    0x2400808004000800, 0x0804800200800400, 0x0001010100020004, 0x7043000041000082,
    0x1000208000400088, 0xC410024040002004, 0x0020010040210010, 0x8008008010008009,
    0x2A22808008020401, 0x8020080120044010, 0x0080040001100882, 0x0C28420000408104,
    0x11B8248080004000, 0x0482090200204082, 0x0000401100200100, 0x04A2004200100820,
    0xC282000A0020E410, 0x0410020080800400, 0x0002A20400300138, 0x000004020012A843,
    0x8002804004800220, 0x3210004002402002, 0x0220001021004100, 0x0008800801805000,
    0xC000800800800402, 0x0000800200800400, 0x8304082904008250, 0x0000088112002044,
    0x020C208440088000, 0x0000402010084001, 0x2000100020008080, 0x1000201001010008,
    0x0000040008008080, 0x2001A04004080110, 0x0102000801020004, 0x8002208041020004,
    0x6101002040800100, 0x0100410E00208200, 0x0801190043200100, 0x1401011000082300,
    0x0400800400080280, 0x0022001008040200, 0x0012000408010200, 0x0003000084C20300,
    0x0001021480002241, 0x4001001040008021, 0x03080A0010204082, 0x600950001500A039,
    0x0202002090048802, 0x0801000204000801, 0x00406801061011CC, 0x8001054300208402,
];
pub const BISHOP_MAGICS: [u64; 64] = [
    0x0320010908270242, 0x9020880DC0848002, 0x4010410051096261, 0x0204040089840086,
    0x0004042054000800, 0x20010402C0040820, 0x10004310A8201108, 0x2082020049041110,
    0x20A0886838008401, 0x0082201802718020, 0x1200621204122201, 0x04C018068D000021,
    0x5044620211098000, 0x0020810120101004, 0x0448004104104028, 0x1C28811088111800,
    0x0010882421180100, 0x0028020530440040, 0x0810000224064008, 0x8001200C04018000,
    0x0084001084A00100, 0x2000800110100138, 0x0011000221100200, 0x002028020082080A,
    0x1A08200004A41090, 0x0050100002020240, 0x0142180281080020, 0x0B10808008020202,
    0x044C044034010040, 0x0400420003010520, 0x22008C2408820808, 0x0002020008404220,
    0x0449201008087048, 0x1204110880E04223, 0x0000248800300220, 0x0100400808068200,
    0x0050020081001004, 0x00200C0C20090480, 0x0204008201040130, 0x1102040034044200,
    0x00811028C4502000, 0x0044020144001001, 0x1000208020801000, 0x0020220124010209,
    0x8000480100406400, 0x1041034711000200, 0x0820428401102041, 0x004821010200002C,
    0x5402011008048001, 0x6102090088040400, 0x1006424404344070, 0x8000C14020880900,
    0x40000020220C8000, 0x8000400408222980, 0x0008088800840000, 0x0004210262020202,
    0x0401041201040200, 0x0000084402011046, 0x0108918200840404, 0x0284400020420200,
    0x0000042070020220, 0x0200000410042848, 0x0048243850010220, 0x6140020082208104,
];

/// Search for a working magic for every square. How the stored numbers were
/// found: the test below reruns it and checks it still finds the same ones.
#[cfg(test)]
fn find(dirs: &[(i8, i8); 4], seed: u64) -> (Vec<Magic>, Vec<Bitboard>) {
    let mut rng = Rng(seed);
    let mut magics = Vec::with_capacity(64);
    let mut table: Vec<Bitboard> = Vec::new();

    for sq in 0..64u8 {
        let mask = relevant_mask(sq, dirs);
        let bits = mask.count();
        let size = 1usize << bits;
        let shift = 64 - bits;

        let mut occupancies = Vec::with_capacity(size);
        let mut attacks = Vec::with_capacity(size);
        for i in 0..size {
            let occ = occupancy_from_index(i, mask);
            attacks.push(ray_attacks(sq, occ, dirs));
            occupancies.push(occ);
        }

        let offset = table.len();
        table.resize(offset + size, EMPTY);

        let magic = loop {
            let candidate = rng.sparse_u64();

            // Cheap rejection: a good magic scatters the mask's high bits.
            if (mask.0.wrapping_mul(candidate) >> 56).count_ones() < 6 {
                continue;
            }

            let mut used = vec![false; size];
            let mut collision = false;
            for i in 0..size {
                let idx = (occupancies[i].0.wrapping_mul(candidate) >> shift) as usize;
                if !used[idx] {
                    used[idx] = true;
                    table[offset + idx] = attacks[i];
                } else if table[offset + idx] != attacks[i] {
                    // Two occupancies with different attacks landed on one slot.
                    collision = true;
                    break;
                }
            }

            if !collision {
                break candidate;
            }
            for slot in &mut table[offset..offset + size] {
                *slot = EMPTY;
            }
        };

        magics.push(Magic {
            mask,
            magic,
            shift,
            offset,
        });
    }

    (magics, table)
}


#[cfg(test)]
mod tests {
    use super::*;

    /// The stored magics are the ones the search finds from the seeds it
    /// always used, and build exactly the tables it builds.
    #[test]
    fn stored_magics_are_what_the_search_finds() {
        for (dirs, seed, known) in [
            (&ROOK_DIRS, 0x00C0_FFEE_D00D_1234, &ROOK_MAGICS),
            (&BISHOP_DIRS, 0x0BAD_C0DE_FACE_5678, &BISHOP_MAGICS),
        ] {
            let (found, found_table) = find(dirs, seed);
            let (built, built_table) = build(dirs, known);
            let found: Vec<u64> = found.iter().map(|m| m.magic).collect();
            let built_magics: Vec<u64> = built.iter().map(|m| m.magic).collect();
            assert_eq!(found, built_magics);
            assert_eq!(found_table, built_table);
        }
    }
}
