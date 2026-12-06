//! Descriptor handles, raw twins, sampler choices and view-heap indices.

use super::*;

impl<'a> Lower<'a> {
    /// The used-resource entry a descriptor loaded from a table falls in.
    pub(super) fn used_kind(&self, src: &Source) -> Option<&'a UsedResource> {
        if crate::depth::too_deep() {
            return None;
        }
        if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } =
            src
        {
            return self.used_kind(args.first()?);
        }
        if let Source::LanePhi { args, .. } = src {
            return args.iter().flatten().find_map(|a| self.used_kind(a));
        }
        if let Source::Built { address, .. } = src {
            let rp = self.x.native.layout.get(address.param)?;
            return self
                .x
                .native
                .used
                .iter()
                .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
        }
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table {
            return None;
        }
        let dword = (a.offset / 4) + u32::from(*first);
        self.x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)
    }

    /// A handle for the descriptor `src` read at `site`.
    pub(super) fn handle(
        &mut self,
        site: Site,
        src: &Source,
        sampler: bool,
        props: (u32, u32),
    ) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => {
                let key = (self.cur, *load, *first, sampler, props);
                if let Some(&h) = self.handles.get(&key) {
                    return Ok(h);
                }
                let index = self.heap_index(*load, *first, sampler)?;
                let (index, bounded) = self.raw_twin(src, index, sampler, props);
                // A waterfall loop's load at the first lane's offset reads
                // each lane's own entry (see `resource::Waterfall`).
                let per_lane = self.x.res.waterfall.loads.contains(load);
                let h = self
                    .s
                    .heap_handle_at(self.cur, index, sampler, per_lane, props, bounded);
                self.handles.insert(key, h);
                Ok(h)
            }
            Source::Constant(words) if sampler => {
                let n = self.register_sampler(words, props.0 & 0x8000 != 0)?;
                Ok(self.s.sampler_handle(self.cur, n))
            }
            Source::Constant(_) => Err("a constant resource descriptor"),
            Source::Built { .. } if self.root_copy.is_some() => self.root_copy.ok_or("no copy"),
            Source::Built { address, .. } => {
                let rp = *self
                    .x
                    .native
                    .layout
                    .get(address.param)
                    .ok_or("a descriptor built around a table in the code")?;
                let kind = self
                    .x
                    .native
                    .used
                    .iter()
                    .find(|u| u.user_data == rp.user_data)
                    .map(|u| u.kind);
                match (rp.root, kind, props.0) {
                    (RootType::Descriptor, Some(ResourceType::Cbv) | None, 13) => {
                        Ok(self.s.root_cbv_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 11) => {
                        Ok(self.s.root_srv_handle(rp.slot))
                    }
                    // A root UAV: a raw buffer whether the access reads
                    // (11) or writes (11 with the UAV bit). Indexed
                    // accesses reach here as raw ones at index times the
                    // entry's stride (`buffer`).
                    (RootType::Descriptor, Some(ResourceType::Uav), 11 | 0x100b) => {
                        Ok(self.s.root_uav_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 0x100b) => {
                        Err("a write through a root SRV")
                    }
                    _ => Err("a typed root view"),
                }
            }
            Source::Phi { block, args } => {
                let _ = site;
                let phi = self.descriptor_phi(*block, args, sampler, 8)?;
                let (index, bounded) = self.raw_twin(src, phi, sampler, props);
                Ok(self.s.heap_handle_at(self.cur, index, sampler, false, props, bounded))
            }
            Source::Select { scc, args } => {
                // The heap index of each choice, picked by SCC (uniform).
                let [
                    Source::Loaded { load: a, first: fa },
                    Source::Loaded { load: b, first: fb },
                ] = args[..]
                else {
                    return Err("a descriptor chosen by a condition");
                };
                let cond = match self.get(*scc)? {
                    Val::Bit(x) => x,
                    _ => return Err("SCC without a value"),
                };
                let set = self.heap_index(a, fa, sampler)?;
                let clear = self.heap_index(b, fb, sampler)?;
                let index = self.s.m.select(self.cur, cond, set, clear);
                let (index, bounded) = self.raw_twin(src, index, sampler, props);
                Ok(self.s.heap_handle_at(self.cur, index, sampler, false, props, bounded))
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                // A descriptor each lane has its own of (a waterfall loop
                // reads it from the first active lane): each lane's heap
                // index, non-uniform.
                let index = self.lane_heap_index(src, sampler)?;
                let (index, bounded) = self.raw_twin(src, index, sampler, props);
                Ok(self.s.heap_handle_at(self.cur, index, sampler, true, props, bounded))
            }
        }
    }

    /// The heap index to read descriptor `src` at, `index` being the title's:
    /// for a buffer read as raw bytes, through a table or picked from the
    /// heap itself (or picked and read as a constant buffer), the host's raw
    /// twin of that slot ([`super::super::shader::raw_views`]), whose reads end where
    /// the view does. Everything else (textures, typed buffers, tables'
    /// constant buffers) stays in place. And whether it is a twin's (inside
    /// the host's heap).
    ///
    /// Tables too: a view that does not begin on 16 bytes cannot be raw, and
    /// a pixel program of the main pass (3711fdad456538a1, stopped at in the
    /// device losses of runs n03 and n04) reads a structured one of 8 byte
    /// elements at 8 as raw bytes per lane.
    pub(super) fn raw_twin(&mut self, src: &Source, index: V, sampler: bool, props: (u32, u32)) -> (V, bool) {
        // Raw and constant buffers (DXIL resource kinds 11 and 13).
        const RAW: u32 = 11;
        const CONSTANT: u32 = 13;
        let first = super::super::shader::raw_views();
        let picked = |leaf: &&Source| {
            let (Source::Loaded { load, .. } | Source::Fetched { load, .. }) = leaf else {
                return false;
            };
            self.scalar
                .get(load)
                .and_then(|a| self.x.native.layout.get(a.param))
                .is_some_and(|p| {
                    p.root == RootType::ResourceHeap || (p.root == RootType::Table && props.0 & 0xFF == RAW)
                })
        };
        if first == 0 || sampler || !matches!(props.0 & 0xFF, RAW | CONSTANT) || !src.leaves().iter().all(picked) {
            return (index, false);
        }
        let c = self.cur;
        let (last, first) = (self.s.m.i32(first - 1), self.s.m.i32(first));
        let i32t = self.s.t.i32;
        // (As `dx.op.binary` UMin, see `heap_handle`.)
        let index = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
        self.s.m.tag(index, Tag::Clamp);
        (self.s.m.bin(c, Bin::Or, index, first), true)
    }

    /// The heap index a descriptor phi picks. Each predecessor computes its
    /// heap index at its end and the join picks one with a phi; a
    /// predecessor whose descriptor is itself chosen by control flow (a
    /// phi of an earlier join, which dominates it) gives that join's phi,
    /// at most `depth` joins deep.
    pub(super) fn descriptor_phi(
        &mut self,
        block: usize,
        args: &[Source],
        sampler: bool,
        depth: u32,
    ) -> Result<V, Why> {
        const WHY: Why = CHOSEN;
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let index = match arg {
                Source::Loaded { load, first } => {
                    let here = std::mem::replace(&mut self.cur, at);
                    let index = self.heap_index(*load, *first, sampler);
                    self.cur = here;
                    index?
                }
                Source::Phi { block: inner, args: inner_args } if depth > 0 => {
                    self.descriptor_phi(*inner, inner_args, sampler, depth - 1)?
                }
                _ => return Err(WHY),
            };
            incoming.push((index, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// Registers an immediate sampler constant and returns its slot index: a
    /// constant used with and without comparison takes one slot for each.
    pub(super) fn register_sampler(&mut self, words: &[u32], cmp: bool) -> Result<u32, Why> {
        let words: [u32; 4] = words
            .get(..4)
            .and_then(|w| w.try_into().ok())
            .ok_or("a sampler constant")?;
        let slot = self
            .samplers
            .iter()
            .enumerate()
            .position(|(n, w)| *w == words && (self.s.cmp_samplers >> n & 1 != 0) == cmp);
        let n = match slot {
            Some(n) => n,
            None => {
                let n = self.samplers.len();
                if n >= u64::BITS as usize {
                    return Err("more than 64 immediate sampler slots");
                }
                self.samplers.push(words);
                self.s.cmp_samplers |= u64::from(cmp) << n;
                n
            }
        };
        Ok(n as u32)
    }

    /// Resolves a control-flow phi of immediate sampler constants into either a
    /// single static sampler register (`One`) or a uniform `i32` phi index over
    /// `regs` (`Many`) for branch dispatch at the sample site.
    pub(super) fn sampler_phi_choice(
        &mut self,
        block: usize,
        args: &[Source],
        cmp: bool,
        depth: u32,
    ) -> Result<(Option<V>, Vec<u32>), Why> {
        const WHY: Why = CHOSEN;
        let mut distinct: Vec<[u32; 4]> = Vec::new();
        self.collect_constant_samplers(block, args, depth, &mut distinct)?;
        if distinct.is_empty() {
            return Err(WHY);
        }
        let mut regs = Vec::with_capacity(distinct.len());
        for w in &distinct {
            regs.push(self.register_sampler(w, cmp)?);
        }
        if regs.len() == 1 {
            return Ok((None, regs));
        }
        let idx = self.sampler_index_phi(block, args, 0, &distinct, depth)?;
        Ok((Some(idx), regs))
    }

    pub(super) fn collect_constant_samplers(
        &self,
        block: usize,
        args: &[Source],
        depth: u32,
        distinct: &mut Vec<[u32; 4]>,
    ) -> Result<(), Why> {
        const WHY: Why = CHOSEN;
        let p = self.x.p;
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            match arg {
                Source::Constant(w) if w.len() >= 4 => {
                    let k: [u32; 4] = w[..4].try_into().unwrap();
                    if !distinct.contains(&k) {
                        distinct.push(k);
                    }
                }
                Source::Phi {
                    block: inner,
                    args: inner_args,
                } if depth > 0 => {
                    self.collect_constant_samplers(*inner, inner_args, depth - 1, distinct)?;
                }
                _ => return Err(WHY),
            }
        }
        Ok(())
    }

    pub(super) fn sampler_index_phi(
        &mut self,
        block: usize,
        args: &[Source],
        lower: u32,
        distinct: &[[u32; 4]],
        depth: u32,
    ) -> Result<V, Why> {
        const WHY: Why = CHOSEN;
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let idx = match arg {
                Source::Constant(w) if w.len() >= 4 => {
                    let k: [u32; 4] = w[..4].try_into().unwrap();
                    let pos = distinct.iter().position(|d| *d == k).ok_or(WHY)? as u32;
                    self.s.m.i32(lower + pos)
                }
                Source::Phi {
                    block: inner,
                    args: inner_args,
                } if depth > 0 => {
                    self.sampler_index_phi(*inner, inner_args, lower, distinct, depth - 1)?
                }
                _ => return Err(WHY),
            };
            incoming.push((idx, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// The bytes per element of the buffer view `src` names, if the program
    /// picks it from the view heap at an index it computes (root type
    /// `ResourceHeap`): read from the host's table by heap slot in the
    /// current block.
    pub(super) fn slot_stride(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let word = self.slot_word(src, false)?;
        Ok(word.map(|word| {
            let bits = self.s.m.i32(super::super::shader::VIEW_STRIDE_BITS);
            self.s.m.bin(self.cur, Bin::And, word, bits)
        }))
    }

    /// Whether the typed buffer view `src` names is one of an integer format,
    /// and whether a signed one (`ResourceHeap` or `Table`).
    pub(super) fn integer_view(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        let Some(word) = self.slot_word(src, true)? else {
            return Ok(None);
        };
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let [int, signed] = [super::super::shader::VIEW_INTEGER, super::super::shader::VIEW_SIGNED].map(|bit| {
            let bit = self.s.m.i32(bit);
            let x = self.s.m.bin(c, Bin::And, word, bit);
            self.s.m.cmp(c, pred::NE, x, zero)
        });
        Ok(Some((int, signed)))
    }

    /// The host's word for the buffer view `src` names: its stride and
    /// format kind ([`super::super::shader::SLOT_STRIDES`] for `ResourceHeap`,
    /// [`super::super::shader::SLOT_TABLE_STRIDES`] for `Table` when `allow_table`).
    pub(super) fn slot_word(&mut self, src: &Source, allow_table: bool) -> Result<Option<V>, Why> {
        let Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        let srv_slot = match self
            .scalar
            .get(load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .map(|p| p.root)
        {
            Some(RootType::ResourceHeap) => super::super::shader::SLOT_STRIDES,
            Some(RootType::Table) if allow_table => super::super::shader::SLOT_TABLE_STRIDES,
            _ => return Ok(None),
        };
        let key = (self.cur, *load, *first);
        if let Some(&v) = self.strides.get(&key) {
            return Ok(Some(v));
        }
        let c = self.cur;
        let slot = self.heap_index(*load, *first, false)?;
        // Inside the table whatever the index (lanes that do not run
        // compute one too): a root view has no bounds of its own.
        let last = self.s.m.i32(super::super::shader::SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(srv_slot);
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let f = self.s.m.extract(c, r, 0);
        let v = self.as_int(f);
        self.strides.insert(key, v);
        Ok(Some(v))
    }

    /// The heap index of a descriptor that may differ between lanes,
    /// computed in the current block (or, chosen by control flow, at the
    /// join).
    pub(super) fn lane_heap_index(&mut self, src: &Source, sampler: bool) -> Result<V, Why> {
        if crate::depth::too_deep() {
            return Err(crate::depth::TOO_DEEP);
        }
        match src {
            Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
            Source::Fetched { load, first } => self.fetched_index(*load, *first, sampler),
            Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
                let [a, b] = &args[..] else {
                    return Err("a descriptor chosen per lane");
                };
                let cond = if matches!(src, Source::Lanes { .. }) {
                    let &m = self
                        .x
                        .st
                        .masks
                        .get(mask)
                        .ok_or("a descriptor chosen per lane by an untracked mask")?;
                    self.boolean(m, self.cur)?
                } else {
                    match self.get(*mask)? {
                        Val::Bit(x) => x,
                        _ => return Err("SCC without a value"),
                    }
                };
                let set = self.lane_heap_index(a, sampler)?;
                let clear = self.lane_heap_index(b, sampler)?;
                Ok(self.s.m.select(self.cur, cond, set, clear))
            }
            // (in the paired form a thread comes the wave's way, not each lane its own)
            Source::LanePhi { .. } if self.twin.is_some() => {
                Err("a per-lane descriptor chosen by the lanes' ways, in paired lanes")
            }
            Source::LanePhi { block, args } => {
                // Each predecessor computes its heap index at its end (what
                // it reads is there: the dwords are, on that edge); the join
                // picks the one of the edge the lane came by. An edge no
                // lane reading it takes gives index 0.
                let join =
                    self.block[*block].ok_or("a per-lane descriptor chosen by control flow")?;
                let mut incoming = Vec::new();
                for (&q, arg) in self.x.p.blocks[*block].preds.iter().zip(args) {
                    if self.block[q].is_none() {
                        continue;
                    }
                    let tail =
                        self.tail[q].ok_or("a per-lane descriptor joined from a later block")?;
                    let at = self.edges.get(&(q, *block)).copied().unwrap_or(tail);
                    let index = match arg {
                        Some(arg) => {
                            let here = std::mem::replace(&mut self.cur, at);
                            let index = self.lane_heap_index(arg, sampler);
                            self.cur = here;
                            index?
                        }
                        None => self.s.m.i32(0),
                    };
                    incoming.push((index, at));
                }
                let phi = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(phi, incoming);
                Ok(phi)
            }
            _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
        }
    }

    /// The heap index of the descriptor at dword `first` of what the global
    /// load at `load` reads, in each lane: its address (base plus offsets)
    /// over the descriptor size.
    pub(super) fn fetched_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        const WHY: Why = "a per-lane descriptor load";
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = li.fields
        else {
            return Err(WHY);
        };
        let c = self.cur;
        // The low dword of the address: SGPR base plus VGPR offset, or the
        // VGPR pair's low half (heap addresses fit in 32 bits).
        let mut at = self.i32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
        if let Some(Operand::Scalar { code, .. }) = saddr
            && code != NULL
        {
            let base = self.i32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
            at = self.s.m.bin(c, Bin::Add, base, at);
        }
        let k = self
            .s
            .m
            .i32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
        at = self.s.m.bin(c, Bin::Add, at, k);
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        Ok(self.s.m.bin(c, Bin::LShr, at, shift))
    }

    /// The heap index of the descriptor at dword `first` of what the scalar
    /// load at `load` reads, computed in the current block.
    pub(super) fn heap_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Smem {
            base,
            offset,
            soffset,
            ..
        } = &li.fields
        else {
            return Err("a descriptor load");
        };
        let Operand::Scalar { code, .. } = *base else {
            return Err("a descriptor load");
        };
        let c = self.cur;
        let base = li.read(Reg::S(code)).ok_or("a descriptor load")?;
        let mut addr = self.i32_of(base)?;
        let k = self
            .s
            .m
            .i32((*offset as u32).wrapping_add(4 * u32::from(first)));
        addr = self.s.m.bin(c, Bin::Add, addr, k);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(li, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        Ok(self.s.m.bin(c, Bin::LShr, addr, shift))
    }
}
