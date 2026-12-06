//! Lane masks read as numbers: mask operations on numbers, mask dwords and wide ballots.

use super::*;

impl<'a> Lower<'a> {
    /// The number a 32-bit scalar bit operation (`s_and_b32`, `s_or_b32`,
    /// ...) that structurisation took for a lane mask computes, where its
    /// operands are numbers: constants, root constants, values lowered as
    /// numbers (a join of a mask and data, `phis`), or such operations
    /// again. Computed in the current block, which their definitions
    /// dominate. Only with console lanes, where a mask joined as data is the
    /// console's number. None where an operand is a lane mask.
    pub(super) fn mask_op_on_numbers(&mut self, v: Value, depth: u32) -> Option<V> {
        if let Some(&Val::I32(x)) = self.vals.get(&v) {
            if self.phi_at.contains_key(&v) {
                self.read_phis.insert(v);
            }
            return Some(x);
        }
        if self.mask_data != MaskData::Console || depth > 16 {
            return None;
        }
        if self.params.contains_key(&v) {
            return match self.get(v) {
                Ok(Val::I32(x)) => Some(x),
                _ => None,
            };
        }
        let x = self.x;
        let inst: &Inst = x
            .p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.writes.iter().any(|w| w.1 == v && matches!(w.0, Reg::S(_))))?;
        let Fields::Sop { src, .. } = &inst.fields else {
            return None;
        };
        let op = inst.name().strip_prefix("s_")?.strip_suffix("_b32")?;
        if !matches!(
            op,
            "and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor" | "not" | "mov"
        ) {
            return None;
        }
        let mut xs = Vec::with_capacity(2);
        for o in src {
            let n = match *o {
                Operand::Scalar { code, .. } if code != NULL => {
                    let r = inst.read(Reg::S(code))?;
                    self.mask_op_on_numbers(r, depth + 1)?
                }
                Operand::Scalar { .. } => self.s.m.i32(0),
                Operand::Literal(k) => self.s.m.i32(k),
                Operand::Const(k) => self.s.m.i32(crate::resource::inline(k)?),
                _ => return None,
            };
            xs.push(n);
        }
        let c = self.cur;
        let ones = self.s.m.i32(u32::MAX);
        let not = |l: &mut Self, a: V| l.s.m.bin(c, Bin::Xor, a, ones);
        let r = match (op, &xs[..]) {
            ("mov", &[a]) => a,
            ("not", &[a]) => not(self, a),
            ("and", &[a, b]) => self.s.m.bin(c, Bin::And, a, b),
            ("or", &[a, b]) => self.s.m.bin(c, Bin::Or, a, b),
            ("xor", &[a, b]) => self.s.m.bin(c, Bin::Xor, a, b),
            ("andn2", &[a, b]) => {
                let nb = not(self, b);
                self.s.m.bin(c, Bin::And, a, nb)
            }
            ("orn2", &[a, b]) => {
                let nb = not(self, b);
                self.s.m.bin(c, Bin::Or, a, nb)
            }
            ("nand", &[a, b]) => {
                let t = self.s.m.bin(c, Bin::And, a, b);
                not(self, t)
            }
            ("nor", &[a, b]) => {
                let t = self.s.m.bin(c, Bin::Or, a, b);
                not(self, t)
            }
            ("xnor", &[a, b]) => {
                let t = self.s.m.bin(c, Bin::Xor, a, b);
                not(self, t)
            }
            _ => return None,
        };
        Some(r)
    }

    /// A dword of a lane mask as a number: the ballot of the lanes' bits,
    /// taken in the block that writes the mask (see [`MaskData`]).
    pub(super) fn mask_dword(&mut self, v: Value) -> Result<V, Why> {
        let (lo, high) = match self.x.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        // A mask that holds lanes outside EXEC where it is written (the complement of one,
        // say) is the ballot of the lanes that are there: all of them, where two exchanging
        // host waves know every lane runs that block, and in the paired form, whose host wave
        // runs every block with all its lanes.
        let made = self.def_block.get(&lo).copied();
        let whole = self.twin.is_some()
            || self.exchange.is_some() && !self.local && made.is_none_or(|b| self.all_lanes(b));
        if !self.x.st.active.contains(&lo) && !whole {
            // (in the retry of a program refused for it: from the writing instruction's operands)
            if let Some(&xy) = self.ballots.get(&lo) {
                return Ok(if high { xy.1 } else { xy.0 });
            }
            if let Some(xy) = self.mask_number(lo)? {
                self.ballots.insert(lo, xy);
                return Ok(if high { xy.1 } else { xy.0 });
            }
            if !high
                && MASK_OPS_ON_NUMBERS.get()
                && let Some(x) = self.mask_op_on_numbers(lo, 0)
            {
                return Ok(x);
            }
            if self.exchange.is_some() && !self.local {
                need(made.unwrap_or(0));
            }
            return Err(MASK_ELSEWHERE);
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let at = match self.def_block.get(&lo) {
                    // Program inputs (EXEC on entry).
                    None => self.s.entry,
                    Some(&b) if b == self.cur_ir => self.cur,
                    Some(&b) => self.tail[b].ok_or("a lane mask written after its use")?,
                };
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                // (the paired form: the upper lanes' bits too, lanes 32-63)
                let bits = if self.twin.is_some() {
                    self.both(|l| l.boolean(m, at)).map(|[a, b]| (a, Some(b)))
                } else {
                    self.boolean(m, at).map(|a| (a, None))
                };
                self.balloting.remove(&lo);
                let (bit, upper) = bits?;
                let bit = self.launched(at, bit, lo);
                let i32t = self.s.t.i32;
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let r = self
                    .s
                    .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
                self.s.flags |= flags::WAVE_OPS;
                let mut xy = (self.s.m.extract(at, r, 0), self.s.m.extract(at, r, 1));
                if let Some(upper) = upper {
                    let r = self
                        .s
                        .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[upper]);
                    xy.1 = self.s.m.extract(at, r, 0);
                } else if self.exchange.is_some() {
                    // a host wave's ballot is its half's 32 bits: the halves exchange them
                    let b = self.def_block.get(&lo).copied();
                    if self.local {
                        if !self.local_ok && !self.local_any {
                            return Err("a lane mask read as data in a half-wave");
                        }
                    } else if !self.exchange.as_ref().is_some_and(|e| e.1) && !b.is_none_or(|b| self.all_lanes(b)) {
                        // (a group of 32 or fewer has no other half to exchange with)
                        need(b.unwrap_or(0));
                        return Err(DIVERGENT_MASK_EXCHANGE);
                    }
                    xy = self.exchange_halves(at, xy.0)?;
                }
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }

    /// The mask `op` reads, if the program is wave32 and takes it as a ballot of the host's
    /// wave ([`MaskData::Host`]): lanes 32 and up, of a host wave of 64, are in a dword the
    /// console's mask does not have ([`Self::upper_lanes`]). Used with
    /// `VICTORY_WAVE32_PIXEL_LANES` only ([`super::super::wave32_pixel_lanes`]).
    pub(super) fn wide_ballot(&self, inst: &Inst, op: &Operand) -> Option<Value> {
        let &Operand::Scalar { code, .. } = op else {
            return None;
        };
        if self.mask_data != MaskData::Host || self.x.native.wave64 || !self.mask_ok {
            return None;
        }
        // As `get` decides it: a mask some path holds as a number is read as one.
        let v = inst.read(Reg::S(code))?;
        let number = matches!(self.vals.get(&v), Some(Val::I32(_) | Val::Bit(_)));
        (self.x.st.masks.contains_key(&v) && !number).then_some(v)
    }

    /// Lanes 32 and up of a ballot ([`Self::wide_ballot`]); none where the host's waves have 32.
    pub(super) fn upper_lanes(&mut self, mask: Value) -> Result<V, Why> {
        self.mask_dword(mask)?;
        // (a mask taken as the number it computes has no ballot: refused, not a panic)
        self.ballots.get(&mask).map(|xy| xy.1).ok_or(LANE_MASK)
    }
}
