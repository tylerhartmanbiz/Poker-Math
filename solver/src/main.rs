//! gto-grade: batch-solve heads-up postflop spots and grade the actual line.
//!
//! Reads one JSON job per line on stdin, writes one JSON result per line on stdout.
//! Each job describes a heads-up flop (ranges, pot, stacks, bet tree) plus the
//! action line that was actually played and both players' hole cards. The solver
//! computes an approximate Nash equilibrium (discounted CFR) for the flop subgame,
//! then walks the real line and, at each decision, reports the solver's mixed
//! strategy and per-action EV for the actual hand.

use postflop_solver::*;
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};
use std::time::Instant;

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Deserialize)]
struct Sizes {
    bet: String,
    raise: String,
}

#[derive(Deserialize)]
struct StreetSizes {
    oop: Sizes,
    ip: Sizes,
}

#[derive(Deserialize)]
struct Step {
    t: String,              // "act" | "card"
    a: Option<String>,      // x c f b r
    to: Option<i32>,        // street total for b/r
    c: Option<String>,      // card for chance
}

#[derive(Deserialize)]
struct Job {
    id: String,
    oop_range: String,
    ip_range: String,
    flop: String,
    pot: i32,
    stack: i32,
    flop_sizes: StreetSizes,
    turn_sizes: StreetSizes,
    river_sizes: StreetSizes,
    line: Vec<Step>,
    hands: [String; 2],
    #[serde(default = "default_target")]
    target: f32,
    #[serde(default = "default_iter")]
    max_iter: u32,
    #[serde(default = "default_mem")]
    max_mem_gb: f64,
    #[serde(default = "default_secs")]
    max_secs: f64,
    #[serde(default = "default_true")]
    compress: bool,
}
fn default_true() -> bool { true }
fn default_secs() -> f64 { 60.0 }
fn default_target() -> f32 { 0.015 }
fn default_iter() -> u32 { 300 }
fn default_mem() -> f64 { 1.2 }

#[derive(Serialize)]
struct Decision {
    street: u8,
    player: usize,
    actions: Vec<String>,
    amounts: Vec<i32>,
    chosen: usize,
    actual: String,
    actual_to: i32,
    size_err: f32,      // |tree amount - actual| / pot at node
    strategy: Vec<f32>, // solver mix for actual hand
    ev: Vec<f32>,       // EV (chips) per action for actual hand
    range_freq: Vec<f32>,
    pot: i32,
    hand_weight: f32,
}

#[derive(Serialize, Default)]
struct Out {
    id: String,
    ok: bool,
    error: Option<String>,
    exploitability: f32,
    exploitability_pct_pot: f32,
    iters: u32,
    solve_ms: u128,
    mem_gb: f64,
    decisions: Vec<serde_json::Value>,
}

fn sizes(s: &StreetSizes) -> Result<[BetSizeOptions; 2], String> {
    let o = BetSizeOptions::try_from((s.oop.bet.as_str(), s.oop.raise.as_str()))?;
    let i = BetSizeOptions::try_from((s.ip.bet.as_str(), s.ip.raise.as_str()))?;
    Ok([o, i])
}

fn norm_hand(s: &str) -> String {
    let mut a = vec![s[0..2].to_string(), s[2..4].to_string()];
    a.sort();
    a.join("")
}

fn act_str(a: &Action) -> (String, i32) {
    match a {
        Action::Fold => ("f".into(), 0),
        Action::Check => ("x".into(), 0),
        Action::Call => ("c".into(), 0),
        Action::Bet(v) => ("b".into(), *v),
        Action::Raise(v) => ("r".into(), *v),
        Action::AllIn(v) => ("a".into(), *v),
        _ => ("?".into(), 0),
    }
}

fn run(job: &Job) -> Result<Out, String> {
    let card_config = CardConfig {
        range: [
            job.oop_range.parse().map_err(|e: String| format!("oop range: {e}"))?,
            job.ip_range.parse().map_err(|e: String| format!("ip range: {e}"))?,
        ],
        flop: flop_from_str(&job.flop)?,
        turn: NOT_DEALT,
        river: NOT_DEALT,
    };
    let tree_config = TreeConfig {
        initial_state: BoardState::Flop,
        starting_pot: job.pot,
        effective_stack: job.stack,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: sizes(&job.flop_sizes)?,
        turn_bet_sizes: sizes(&job.turn_sizes)?,
        river_bet_sizes: sizes(&job.river_sizes)?,
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.0,
    };
    let tree = ActionTree::new(tree_config)?;
    let mut game = PostFlopGame::with_config(card_config, tree)?;
    let (_m, mc) = game.memory_usage();
    let mem_gb = mc as f64 / 1073741824.0;
    if mem_gb > job.max_mem_gb {
        return Err(format!("tree too large: {mem_gb:.2} GB compressed"));
    }
    game.allocate_memory(job.compress);

    let t0 = Instant::now();
    // "12@24,6@60,2": 12 groups up to iteration 24, 6 up to 60, then 2
    let plan: Vec<(usize, u32)> = std::env::var("GROUPS").unwrap_or("12@24,4@60,2".into()).split(',').map(|x| {
        let (g, t) = x.split_once('@').unwrap_or((x, "4000000000"));
        (g.parse().unwrap(), t.parse().unwrap())
    }).collect();
    let check: u32 = std::env::var("CHECK").ok().and_then(|x| x.parse().ok()).unwrap_or(6);
    let target = job.pot as f32 * job.target;
    let mut expl = f32::MAX;
    let mut iters = 0;
    let mut next_check: u32 = std::env::var("FIRST").ok().and_then(|x| x.parse().ok()).unwrap_or(48);
    let mut checked = 0;
    for i in 0..job.max_iter {
        let groups = plan.iter().find(|p| i < p.1).unwrap_or(plan.last().unwrap()).0;
        postflop_solver::RIVER_GROUPS.store(groups, std::sync::atomic::Ordering::Relaxed);
        solve_step(&game, i);
        iters = i + 1;
        if iters >= next_check {
            expl = compute_exploitability(&game);
            checked = iters;
            // far from the target: look again later (a check costs as much as a full pass)
            next_check = iters + if expl > 4.0 * target { 3 * check } else if expl > 1.6 * target { 2 * check } else { check };
            if std::env::var("TRACE").is_ok() { eprint!("{:.1}s:{:.2} ", t0.elapsed().as_secs_f64(), 100.0 * expl / job.pot as f32); }
            if expl <= target || t0.elapsed().as_secs_f64() > job.max_secs {
                break;
            }
        }
    }
    if checked != iters {
        expl = compute_exploitability(&game);
    }
    finalize(&mut game);
    let solve_ms = t0.elapsed().as_millis();

    let hands: Vec<String> = job.hands.iter().map(|h| norm_hand(h)).collect();
    let mut decisions = Vec::new();
    let mut street: u8 = 1;
    let mut pot_street_base = job.pot;
    for step in &job.line {
        if game.is_terminal_node() {
            break;
        }
        if step.t == "card" {
            let c = card_from_str(step.c.as_deref().unwrap_or(""))?;
            if !game.is_chance_node() {
                return Err("expected chance node".into());
            }
            let tb = game.total_bet_amount();
            pot_street_base = job.pot + tb[0] + tb[1];
            game.play(c as usize);
            street += 1;
            continue;
        }
        if game.is_chance_node() {
            return Err("unexpected chance node".into());
        }
        game.cache_normalized_weights();
        let player = game.current_player();
        let actions = game.available_actions();
        let names: Vec<(String, i32)> = actions.iter().map(act_str).collect();
        let want = step.a.clone().unwrap_or_default();
        let want_to = step.to.unwrap_or(0);
        let tb = game.total_bet_amount();
        let node_pot = job.pot + tb[0] + tb[1];
        // map the real action onto the tree
        let mut chosen = usize::MAX;
        let mut best_err = f32::MAX;
        for (k, (n, amt)) in names.iter().enumerate() {
            let ok = match want.as_str() {
                "f" => n == "f",
                "x" => n == "x",
                "c" => n == "c",
                "b" | "r" => n == "b" || n == "r" || n == "a",
                _ => false,
            };
            if !ok {
                continue;
            }
            let err = if want == "b" || want == "r" {
                (*amt - want_to).abs() as f32 / node_pot as f32
            } else {
                0.0
            };
            if err < best_err {
                best_err = err;
                chosen = k;
            }
        }
        if chosen == usize::MAX {
            // e.g. a "call" that was actually an all-in call mapping
            if want == "c" {
                if let Some(k) = names.iter().position(|(n, _)| n == "c") {
                    chosen = k;
                    best_err = 0.0;
                }
            }
        }
        if chosen == usize::MAX {
            return Err(format!("cannot map action {want} {want_to} at {:?}", names));
        }
        let cards = game.private_cards(player);
        let strs = holes_to_strings(cards)?;
        let idx = strs.iter().position(|s| norm_hand(s) == hands[player]);
        let nh = cards.len();
        let strategy = game.strategy();
        let ev = game.expected_values_detail(player);
        let weights = game.normalized_weights(player).to_vec();
        let wsum: f32 = weights.iter().sum();
        let na = actions.len();
        let mut range_freq = vec![0f32; na];
        for a in 0..na {
            let mut s = 0f32;
            for h in 0..nh {
                s += strategy[a * nh + h] * weights[h];
            }
            range_freq[a] = if wsum > 0.0 { s / wsum } else { 0.0 };
        }
        let (strat_h, ev_h, hw) = match idx {
            Some(h) => (
                (0..na).map(|a| strategy[a * nh + h]).collect::<Vec<_>>(),
                (0..na).map(|a| ev[a * nh + h]).collect::<Vec<_>>(),
                weights[h],
            ),
            None => (vec![], vec![], 0.0),
        };
        let d = Decision {
            street,
            player,
            actions: names.iter().map(|(n, a)| if *a > 0 { format!("{n}{a}") } else { n.clone() }).collect(),
            amounts: names.iter().map(|(_, a)| *a).collect(),
            chosen,
            actual: want.clone(),
            actual_to: want_to,
            size_err: best_err,
            strategy: strat_h,
            ev: ev_h,
            range_freq,
            pot: node_pot,
            hand_weight: hw,
        };
        let _ = pot_street_base;
        decisions.push(serde_json::to_value(d).unwrap());
        game.play(chosen);
    }
    Ok(Out {
        id: job.id.clone(),
        ok: true,
        error: None,
        exploitability: expl,
        exploitability_pct_pot: 100.0 * expl / job.pot as f32,
        iters,
        solve_ms,
        mem_gb,
        decisions,
    })
}

fn main() {
    let stdin = io::stdin();
    let mut out = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = match line { Ok(l) => l, Err(_) => break };
        if line.trim().is_empty() {
            continue;
        }
        let res = match serde_json::from_str::<Job>(&line) {
            Ok(job) => match std::panic::catch_unwind(|| run(&job)) {
                Ok(Ok(o)) => o,
                Ok(Err(e)) => Out { id: job.id.clone(), error: Some(e), ..Default::default() },
                Err(_) => Out { id: job.id.clone(), error: Some("panic".into()), ..Default::default() },
            },
            Err(e) => Out { id: "?".into(), error: Some(format!("bad job: {e}")), ..Default::default() },
        };
        writeln!(out, "{}", serde_json::to_string(&res).unwrap()).unwrap();
        out.flush().unwrap();
    }
}
