//! All-in before the river: the rest of the board is dealt without any decision, so the value is a fixed matrix product
//! (added for Poker-Math). The matrix counts, for every pair of hands, the rivers won minus the rivers lost.
use super::*;
use crate::interface::GameNode;
use std::mem::MaybeUninit;
#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// For each player: one row per opponent hand, one column per own hand.
#[derive(Default)]
pub struct Runouts {
    turn: Vec<[Vec<i8>; 2]>, // by turn card: wins - losses over all rivers
    flop: [Vec<f32>; 2],     // wins - losses over all turns and rivers, each turn and river card weighted 1/45 and 1/44
}

impl PostFlopGame {
    /// Strength of every hand on a runout: 0 where the hand is blocked by the board.
    fn dense_strength(&self, player: usize, turn: usize, river: usize) -> Vec<u16> {
        let mut s = vec![0; self.private_cards[player].len()];
        let items = &self.hand_strength[card_pair_to_index(turn as Card, river as Card)][player];
        if items.len() > 2 {
            for it in &items[1..items.len() - 1] {
                s[it.index as usize] = it.strength;
            }
        }
        s
    }

    fn turn_matrix(&self, player: usize, turn: usize) -> Vec<i8> {
        let (own_cards, opp_cards) = (&self.private_cards[player], &self.private_cards[player ^ 1]);
        let n = own_cards.len();
        let flop = self.card_config.flop;
        let rivers: Vec<(Vec<u16>, Vec<u16>, Vec<u16>)> = (0..52)
            .filter(|&r| r != turn && !flop.contains(&(r as Card)))
            .map(|r| {
                let own = self.dense_strength(player, turn, r);
                // a blocked hand must neither win nor lose
                let own_hi = own.iter().map(|&x| if x == 0 { u16::MAX } else { x }).collect();
                (own, own_hi, self.dense_strength(player ^ 1, turn, r))
            })
            .collect();
        let mut m = vec![0i8; n * opp_cards.len()];
        let mut acc = vec![0i16; n];
        for (j, row) in m.chunks_exact_mut(n).enumerate() {
            acc.fill(0);
            for (lo, hi, opp) in &rivers {
                let s = opp[j];
                if s != 0 {
                    for ((a, &l), &h) in acc.iter_mut().zip(lo).zip(hi) {
                        *a += (l > s) as i16 - (h < s) as i16;
                    }
                }
            }
            let (o1, o2) = opp_cards[j];
            for ((x, &a), &(c1, c2)) in row.iter_mut().zip(&acc).zip(own_cards) {
                *x = if c1 == o1 || c1 == o2 || c2 == o1 || c2 == o2 { 0 } else { a as i8 };
            }
        }
        m
    }

    pub(super) fn build_runouts(&mut self) {
        self.runouts = Runouts::default();
        if !PostFlopGame::can_batch(self) {
            return;
        }
        let flop = self.card_config.flop;
        let fixed = self.card_config.turn;
        let wanted = |t: usize| !flop.contains(&(t as Card)) && (fixed == NOT_DEALT || fixed as usize == t);
        let one = |t: usize| if wanted(t) { [self.turn_matrix(0, t), self.turn_matrix(1, t)] } else { Default::default() };
        #[cfg(feature = "rayon")]
        let turn: Vec<[Vec<i8>; 2]> = (0..52usize).into_par_iter().map(one).collect();
        #[cfg(not(feature = "rayon"))]
        let turn: Vec<[Vec<i8>; 2]> = (0..52usize).map(one).collect();
        let mut total: [Vec<f32>; 2] = Default::default();
        if fixed == NOT_DEALT {
            for p in 0..2 {
                let mut sum = vec![0i16; self.private_cards[0].len() * self.private_cards[1].len()];
                for m in turn.iter().filter(|m| !m[p].is_empty()) {
                    sum.iter_mut().zip(&m[p]).for_each(|(s, &x)| *s += x as i16);
                }
                total[p] = sum.iter().map(|&x| x as f32 / (45.0 * 44.0)).collect();
            }
        }
        self.runouts = Runouts { turn, flop: total };
    }

    /// Value of a chance node after which nobody can act any more. False when that is not the case.
    pub(super) fn evaluate_runout_internal(&self, result: &mut [MaybeUninit<f32>], node: &PostFlopNode, player: usize, cfreach: &[f32]) -> bool {
        if self.runouts.turn.is_empty() {
            return false;
        }
        let child = node.play(0);
        let last = node.turn != NOT_DEALT;
        // (an all-in pot runs through chance nodes only: the next node is the river card or the showdown itself)
        if !(if last { child.is_terminal() } else { child.is_chance() }) {
            return false;
        }
        let mut leaf_amount = child.amount;
        if !last {
            leaf_amount = child.play(0).amount;
        }
        let half_pot = 0.5 * (self.tree_config.starting_pot + 2 * leaf_amount) as f64 / self.num_combinations;
        let n = result.len();
        result.iter_mut().for_each(|r| {
            r.write(0.0);
        });
        let result = unsafe { &mut *(result as *mut _ as *mut [f32]) };
        if last {
            let m = &self.runouts.turn[node.turn as usize][player];
            let scale = (half_pot / 44.0) as f32;
            for (row, &x) in m.chunks_exact(n).zip(cfreach) {
                if x != 0.0 {
                    let x = x * scale;
                    result.iter_mut().zip(row).for_each(|(r, &v)| *r += x * v as f32);
                }
            }
        } else {
            let scale = half_pot as f32;
            for (row, &x) in self.runouts.flop[player].chunks_exact(n).zip(cfreach) {
                if x != 0.0 {
                    let x = x * scale;
                    result.iter_mut().zip(row).for_each(|(r, &v)| *r += x * v);
                }
            }
        }
        true
    }
}
