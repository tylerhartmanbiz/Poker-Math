//! Evaluation of several terminal nodes of one river runout at once (added for Poker-Math).
//!
//! Every showdown below a river card uses the same hand ranking, so the two sweeps over the sorted hands are done for
//! up to 8 nodes together, one node per SIMD lane. Same formulas as `evaluate_internal`, in f32.
use super::*;
use crate::card::StrengthItem;
use std::cell::RefCell;

type Lanes<const K: usize> = [f32; K];

thread_local! {
    static SCRATCH: RefCell<(Vec<f32>, Vec<f32>, Vec<StrengthItem>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

#[inline(always)]
fn add<const K: usize>(a: &mut Lanes<K>, b: &Lanes<K>) {
    for k in 0..K {
        a[k] += b[k];
    }
}

#[inline(always)]
fn free<const K: usize>(sum: &Lanes<K>, a: &Lanes<K>, b: &Lanes<K>) -> Lanes<K> {
    let mut r = [0.0; K];
    for k in 0..K {
        r[k] = sum[k] - a[k] - b[k];
    }
    r
}

/// `reach[k]` starts the opponent's reach vector of node k; unused lanes repeat the last node.
#[inline(always)]
unsafe fn gather<'a, const K: usize>(opp: &[StrengthItem], reach: &[*const f32; K], buf: &mut [Lanes<K>], live: &'a mut Vec<StrengthItem>) -> &'a [StrengthItem] {
    live.clear();
    live.reserve(opp.len());
    let (dst, mut n) = (live.as_mut_ptr(), 0);
    for it in opp {
        let mut x = [0.0f32; K];
        for k in 0..K {
            x[k] = *reach[k].add(it.index as usize);
        }
        *buf.get_unchecked_mut(n) = x;
        *dst.add(n) = *it;
        // reach values are never negative: hands without weight in any node are overwritten by the next one
        let mut any = 0u32;
        for k in 0..K {
            any |= x[k].to_bits();
        }
        n += (any << 1 != 0) as usize;
    }
    live.set_len(n);
    live
}

unsafe fn as_lanes<const K: usize>(v: &mut Vec<f32>, n: usize) -> &mut [Lanes<K>] {
    v.resize((n * K).max(v.len()), 0.0);
    std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut Lanes<K>, n)
}

impl PostFlopGame {
    unsafe fn showdown_lanes<const K: usize>(
        &self,
        own: &[StrengthItem],
        opp: &[StrengthItem],
        reach: &[*const f32; K],
        win: &Lanes<K>,
        out: &[*mut f32; K],
    ) {
        SCRATCH.with(|s| {
            let s = &mut *s.borrow_mut();
            let r = as_lanes::<K>(&mut s.0, opp.len());
            let t = as_lanes::<K>(&mut s.1, own.len());
            let live = &mut s.2;
            let opp = gather(opp, reach, r, &mut *live);
            let mut sum = [0.0; K];
            let mut minus = [[0.0; K]; 64];
            let mut i = 0;
            for (it, t) in own.iter().zip(t.iter_mut()) {
                while i < opp.len() && opp.get_unchecked(i).strength < it.strength {
                    let (o, x) = (opp.get_unchecked(i), r.get_unchecked(i));
                    add(&mut sum, x);
                    add(&mut minus[(o.c1 & 63) as usize], x);
                    add(&mut minus[(o.c2 & 63) as usize], x);
                    i += 1;
                }
                *t = free(&sum, &minus[(it.c1 & 63) as usize], &minus[(it.c2 & 63) as usize]);
            }
            sum = [0.0; K];
            minus = [[0.0; K]; 64];
            let mut i = opp.len();
            for (it, t) in own.iter().zip(t.iter_mut()).rev() {
                while i > 0 && opp.get_unchecked(i - 1).strength > it.strength {
                    i -= 1;
                    let (o, x) = (opp.get_unchecked(i), r.get_unchecked(i));
                    add(&mut sum, x);
                    add(&mut minus[(o.c1 & 63) as usize], x);
                    add(&mut minus[(o.c2 & 63) as usize], x);
                }
                let l = free(&sum, &minus[(it.c1 & 63) as usize], &minus[(it.c2 & 63) as usize]);
                for k in 0..K {
                    *out[k].add(it.index as usize) = win[k] * (t[k] - l[k]);
                }
            }
        })
    }

    unsafe fn fold_lanes<const K: usize>(
        &self,
        own: &[StrengthItem],
        opp: &[StrengthItem],
        same: &[u16],
        reach: &[*const f32; K],
        pay: &Lanes<K>,
        out: &[*mut f32; K],
    ) {
        let mut sum = [0.0; K];
        let mut minus = [[0.0; K]; 64];
        for o in opp {
            let mut x = [0.0; K];
            for k in 0..K {
                x[k] = *reach[k].add(o.index as usize);
            }
            add(&mut sum, &x);
            add(&mut minus[(o.c1 & 63) as usize], &x);
            add(&mut minus[(o.c2 & 63) as usize], &x);
        }
        for it in own {
            let f = free(&sum, &minus[(it.c1 & 63) as usize], &minus[(it.c2 & 63) as usize]);
            let j = *same.get_unchecked(it.index as usize);
            for k in 0..K {
                let x = if j == u16::MAX { 0.0 } else { *reach[k].add(j as usize) };
                *out[k].add(it.index as usize) = pay[k] * (f[k] + x);
            }
        }
    }

    /// `nodes`: terminal nodes of the same turn and river card; `reach`: their opponent reach vectors, one after the other;
    /// `out`: receives their counterfactual values, one after the other.
    pub(super) fn evaluate_batch_internal(&self, nodes: &[*const PostFlopNode], player: usize, reach: &[f32], out: &mut [f32]) {
        let (n_own, n_opp) = (self.private_cards[player].len(), self.private_cards[player ^ 1].len());
        assert!(reach.len() == nodes.len() * n_opp && out.len() == nodes.len() * n_own);
        let first = unsafe { &*nodes[0] };
        let ranks = &self.hand_strength[card_pair_to_index(first.turn, first.river)];
        let (own, opp) = (&ranks[player][1..ranks[player].len() - 1], &ranks[player ^ 1][1..ranks[player ^ 1].len() - 1]);
        out.fill(0.0);
        let out_ptr = out.as_mut_ptr();
        for fold in [false, true] {
            let mut todo: [(usize, f32); 64] = [(0, 0.0); 64];
            let mut n = 0;
            let mut flush = |todo: &[(usize, f32)]| unsafe {
                macro_rules! go {
                    ($k:expr) => {{
                        let at = |k: usize| todo[k.min(todo.len() - 1)];
                        let r: [*const f32; $k] = std::array::from_fn(|k| reach.as_ptr().add(at(k).0 * n_opp));
                        let o: [*mut f32; $k] = std::array::from_fn(|k| out_ptr.add(at(k).0 * n_own));
                        let p: [f32; $k] = std::array::from_fn(|k| at(k).1);
                        if fold {
                            self.fold_lanes::<$k>(own, opp, &self.same_hand_index[player], &r, &p, &o)
                        } else {
                            self.showdown_lanes::<$k>(own, opp, &r, &p, &o)
                        }
                    }};
                }
                match todo.len() {
                    0 => {}
                    1..=4 => go!(4),
                    _ => go!(8),
                }
            };
            for (i, &node) in nodes.iter().enumerate() {
                let node = unsafe { &*node };
                debug_assert!(node.turn == first.turn && node.river == first.river);
                let is_fold = node.player & PLAYER_FOLD_FLAG == PLAYER_FOLD_FLAG;
                if is_fold != fold {
                    continue;
                }
                let half_pot = 0.5 * (self.tree_config.starting_pot + 2 * node.amount) as f64 / self.num_combinations;
                let lost = is_fold && (node.player & PLAYER_MASK) as usize == player;
                todo[n] = (i, if lost { -half_pot } else { half_pot } as f32);
                n += 1;
                if n == 8 {
                    flush(&todo[..8]);
                    n = 0;
                }
            }
            flush(&todo[..n]);
        }
    }

    /// The batch evaluation covers the plain case: no rake and no bunching effect.
    pub(super) fn can_batch(&self) -> bool {
        self.bunching_num_dead_cards == 0 && (self.tree_config.rake_rate == 0.0 || self.tree_config.rake_cap == 0.0)
    }
}
