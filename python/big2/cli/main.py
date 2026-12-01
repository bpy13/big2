"""The ``big2`` command-line tool.

Examples::

    big2 play                                    # you vs three ISMCTS bots
    big2 play --hints --bots greedy              # easier bots, solver hints every turn
    big2 analyze --seat 0 --hand "3d 4d 4h 5h 6d 7d 7s 8d 8s Jd Jh Kc 2s"
    big2 analyze --seat 1 --hand "..." --history "0:3d; 1:pass; 2:5c"
    big2 tournament ismcts:iterations=1000 greedy greedy greedy --deals 200 --workers 6

Run ``big2 <command> --help`` for all options.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from big2._core import analyze as core_analyze
from big2.agents import make_agent
from big2.eval import run_tournament
from big2.eval.tournament import SCORE_AS
from big2.games.big2 import Big2State, Rules, cards, pretty, state_from_observation

if TYPE_CHECKING:
    from big2._core import AnalysisResult

app = typer.Typer(help="Card-game solver and RL lab.", no_args_is_help=True)
console = Console()

# Shared rule options -------------------------------------------------------

Straights = Annotated[str, typer.Option(help="with_low_twos | no_twos | with_low_twos_old")]
FlushOrder = Annotated[str, typer.Option(help="rank_first | suit_first")]
PassRule = Annotated[str, typer.Option(help="may_reenter | locked_out")]
Scoring = Annotated[str, typer.Option(help="tiered | original | win_loss")]
#: The project's default rules (docs/rules/big2.md), for option defaults.
DEFAULT_RULES = Rules()

LastCardDuty = Annotated[
    bool, typer.Option(help="Force highest single when the next player has 1 card.")
]


def _rules(
    straights: str, flush_order: str, pass_rule: str, scoring: str, last_card_duty: bool
) -> Rules:
    return Rules(straights, flush_order, pass_rule, scoring, last_card_duty)


def _moves_table(result: AnalysisResult, top: int, title: str) -> Table:
    t = Table(title=title)
    t.add_column("#", justify="right")
    t.add_column("Move")
    t.add_column("Win rate", justify="right")
    t.add_column("Exp. score", justify="right")
    t.add_column("Simulations", justify="right")
    for i, m in enumerate(result["moves"][:top], 1):
        t.add_row(
            str(i),
            pretty(m["cards"]),
            f"{m['win_rate']:.1%} ± {m['win_ci95']:.1%}",
            f"{m['mean_score']:+.1f} ± {m['score_ci95']:.1f}",
            f"{m['visits']:,}",
        )
    return t


def _parse_history(text: str) -> list[tuple[int, int]]:
    """Parses ``"0:3d 4d; 1:pass; 2:5c 5h"``."""
    out = []
    for item in filter(None, (x.strip() for x in text.replace("|", ";").split(";"))):
        player, sep, action = item.partition(":")
        if not sep or not player.strip().isdigit():
            raise typer.BadParameter(
                f"history item {item!r} should look like '2:5c 5h' or '1:pass'"
            )
        out.append((int(player), cards(action)))
    return out


# analyze ---------------------------------------------------------------------


@app.command()
def analyze(
    seat: Annotated[int, typer.Option(help="Your seat (0-3).")],
    hand: Annotated[str, typer.Option(help='Your current hand, e.g. "3d 4c 5h".')],
    history: Annotated[str, typer.Option(help='Actions so far: "0:3d; 1:pass; 2:5c 5h".')] = "",
    iterations: Annotated[int, typer.Option(help="Simulations.")] = 20_000,
    algorithm: Annotated[str, typer.Option(help="ismcts | pimc")] = "ismcts",
    objective: Annotated[str, typer.Option(help="score | win")] = "score",
    threads: Annotated[int, typer.Option(help="Parallel search trees.")] = 4,
    top: Annotated[int, typer.Option(help="Moves to show.")] = 3,
    seed: int = 0,
    straights: Straights = "with_low_twos",
    flush_order: FlushOrder = "rank_first",
    pass_rule: PassRule = "may_reenter",
    scoring: Scoring = "tiered",
    last_card_duty: LastCardDuty = DEFAULT_RULES.last_card_duty,
) -> None:
    """Recommend moves for a position, seen from one seat."""
    rules = _rules(straights, flush_order, pass_rule, scoring, last_card_duty)
    try:
        state = state_from_observation(seat, cards(hand), _parse_history(history), rules, seed=seed)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    if state.current_player != seat:
        raise typer.BadParameter(f"it is player {state.current_player}'s turn, not seat {seat}'s")
    result = core_analyze(
        state,
        algorithm=algorithm,
        iterations=iterations,
        threads=threads,
        seed=seed,
        objective=objective,
    )
    console.print(f"Seat {seat} to act. Cards left: {state.hand_sizes}")
    if state.current_play:
        p, c, kind = state.current_play
        console.print(f"To beat: {pretty(c)} ({kind}) by seat {p}")
    else:
        console.print("You lead.")
    title = (
        f"{algorithm.upper()} · {result['simulations']:,} simulations · {result['seconds']:.2f}s"
    )
    console.print(_moves_table(result, top, title))


@app.command()
def search(
    net: Annotated[str, typer.Option(help="Policy-value network (.pknn, big2 rl export).")],
    seat: Annotated[int, typer.Option(help="Your seat (0-3).")],
    hand: Annotated[str, typer.Option(help='Your current hand, e.g. "3d 4c 5h".')],
    history: Annotated[str, typer.Option(help='Actions so far: "0:3d; 1:pass; 2:5c 5h".')] = "",
    k: Annotated[int, typer.Option(help="Candidates: the network's top k moves.")] = 3,
    n: Annotated[int, typer.Option(help="Paired deals of the hidden cards.")] = 64,
    depth: Annotated[
        str, typer.Option(help="Plies of network play after each candidate, or 'full'.")
    ] = "full",
    value_mix: Annotated[
        float, typer.Option(help="Weight of the value head at the cutoff (rest: play on).")
    ] = 1.0,
    threads: Annotated[int, typer.Option(help="Parallel workers.")] = 4,
    seed: int = 0,
    straights: Straights = "with_low_twos",
    flush_order: FlushOrder = "rank_first",
    pass_rule: PassRule = "may_reenter",
    scoring: Scoring = "tiered",
    last_card_duty: LastCardDuty = DEFAULT_RULES.last_card_duty,
) -> None:
    """Network play-out search for one position: each of the network's top k moves
    played out on the same n deals; mean, standard error and paired loss to the best."""
    from big2._core import net_search
    from big2.agents import parse_depth

    rules = _rules(straights, flush_order, pass_rule, scoring, last_card_duty)
    try:
        state = state_from_observation(seat, cards(hand), _parse_history(history), rules, seed=seed)
        plies = parse_depth(depth)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    if state.current_player != seat:
        raise typer.BadParameter(f"it is player {state.current_player}'s turn, not seat {seat}'s")
    result = net_search(
        state,
        net=net,
        k=k,
        n=n,
        depth=plies,
        value_mix=value_mix,
        threads=threads,
        seed=seed,
    )
    t = Table(
        title=f"Network search · k {k}, {result['deals']:,} deals, depth {depth} · "
        f"{result['seconds']:.2f}s"
    )
    for col in ("#", "Move", "Prior", "Exp. score", "Loss vs best", "Win rate"):
        t.add_column(col, justify="left" if col == "Move" else "right")
    for i, c in enumerate(result["candidates"], 1):
        t.add_row(
            str(i),
            pretty(c["cards"]),
            f"{c['prior']:.1%}",
            f"{c['mean']:+.2f} ± {c['se']:.2f}",
            f"{c['loss']:.2f} ± {c['loss_se']:.2f}",
            f"{c['win_rate']:.1%}",
        )
    console.print(t)


# play ------------------------------------------------------------------------


def _show_table(state: Big2State, you: int, names: list[str]) -> None:
    sizes = state.hand_sizes
    row = "   ".join(
        f"[bold]{'You' if p == you else f'P{p}'}[/]"
        + ("" if p == you else f" ({names[p]})")
        + f": {sizes[p]} cards"
        for p in range(4)
    )
    console.print(row)
    if state.current_play:
        p, c, kind = state.current_play
        who = "you" if p == you else f"P{p}"
        console.print(f"On the table: [bold]{pretty(c)}[/] ({kind.replace('_', ' ')}) by {who}")
    else:
        console.print("[italic]New trick — you lead.[/]" if state.current_player == you else "")


@app.command()
def play(
    seat: Annotated[int, typer.Option(help="Your seat (0-3).")] = 0,
    bots: Annotated[
        str, typer.Option(help="Agent spec for the three bots.")
    ] = "ismcts:iterations=2000",
    hints: Annotated[bool, typer.Option(help="Show the solver's top 3 every turn.")] = False,
    hint_iterations: int = 10_000,
    seed: Annotated[int | None, typer.Option(help="Deal seed (random if omitted).")] = None,
    straights: Straights = "with_low_twos",
    flush_order: FlushOrder = "rank_first",
    pass_rule: PassRule = "may_reenter",
    scoring: Scoring = "tiered",
    last_card_duty: LastCardDuty = DEFAULT_RULES.last_card_duty,
) -> None:
    """Play a deal against three bots in the terminal.

    On your turn type cards (e.g. "3d 3c"), "pass", "?" for a hint, or "quit".
    """
    rules = _rules(straights, flush_order, pass_rule, scoring, last_card_duty)
    state = rules.new_deal(seed)
    agents = {p: make_agent(bots, seed=(seed or 0) + p) for p in range(4) if p != seat}
    names = [bots if p != seat else "you" for p in range(4)]
    console.rule("Big Two")
    while not state.is_terminal:
        p = state.current_player
        assert p is not None
        if p != seat:
            action = agents[p].act(state)
            console.print(f"P{p}: {pretty(action)}")
            state.apply(action)
            continue
        console.print()
        _show_table(state, seat, names)
        console.print(f"Your hand: [bold cyan]{pretty(state.hand(seat))}[/]")
        if hints:
            r = core_analyze(state, iterations=hint_iterations, threads=4)
            console.print(_moves_table(r, 3, "Solver hint"))
        while True:
            text = console.input("[bold]Your move[/] (cards / pass / ? / quit): ").strip()
            if text.lower() in ("quit", "q", "exit"):
                raise typer.Exit()
            if text == "?":
                r = core_analyze(state, iterations=hint_iterations, threads=4)
                console.print(_moves_table(r, 3, "Solver hint"))
                continue
            try:
                state.apply(cards(text))
                break
            except ValueError as e:
                console.print(f"[red]{e}[/]")
    console.rule("Result")
    winner = state.winner
    console.print(f"{'You' if winner == seat else f'P{winner}'} went out first.")
    scores = state.scores or [0.0] * 4
    for p in range(4):
        label = "You" if p == seat else f"P{p}"
        console.print(f"  {label}: {state.hand_sizes[p]} cards left, score {scores[p]:+.0f}")


# tournament -----------------------------------------------------------------


@app.command()
def tournament(
    lineup: Annotated[
        list[str],
        typer.Argument(help="Four agent specs, e.g. ismcts:iterations=1000 greedy greedy greedy"),
    ],
    deals: Annotated[int, typer.Option(help="Deals (each played 4× with seats rotated).")] = 100,
    workers: Annotated[int, typer.Option(help="Parallel processes.")] = 1,
    seed: int = 0,
    out: Annotated[str | None, typer.Option(help="Save full results as JSON.")] = None,
    straights: Straights = "with_low_twos",
    flush_order: FlushOrder = "rank_first",
    pass_rule: PassRule = "may_reenter",
    scoring: Scoring = "tiered",
    last_card_duty: LastCardDuty = DEFAULT_RULES.last_card_duty,
    score_as: Annotated[
        str,
        typer.Option(
            help="rules (the --scoring rule) | sum_of_others (winner takes the others' "
            "cards left; Charlesworth and Patwa)"
        ),
    ] = "rules",
    seat_random: Annotated[
        bool,
        typer.Option(help="Play each deal once with random seats (Patwa's protocol)."),
    ] = False,
) -> None:
    """Duplicate tournament between four agents."""
    if len(lineup) != 4:
        raise typer.BadParameter("give exactly four agent specs")
    if score_as not in SCORE_AS:
        raise typer.BadParameter(f"--score-as must be one of {', '.join(SCORE_AS)}")
    rules = _rules(straights, flush_order, pass_rule, scoring, last_card_duty)
    games = "once, random seats" if seat_random else "× 4 rotations"
    with console.status(f"Playing {deals} deals {games}..."):
        result = run_tournament(
            lineup,
            deals,
            seed=seed,
            workers=workers,
            rules=rules,
            score_as=score_as,
            seat_random=seat_random,
        )
    t = Table(title=f"{deals} deals · {result.seconds:.0f}s")
    t.add_column("Agent", overflow="fold")
    t.add_column("Games", justify="right")
    t.add_column("Mean score (95% CI)", justify="right")
    t.add_column("Win rate (95% CI)", justify="right")
    t.add_column("s / move", justify="right")
    for s in sorted(result.summaries, key=lambda s: -s.mean_score):
        t.add_row(
            s.agent,
            str(s.games),
            f"{s.mean_score:+.2f} ± {s.score_ci95:.2f}",
            f"{s.win_rate:.1%} ± {s.win_ci95:.1%}",
            f"{s.seconds_per_move:.4f}",
        )
    console.print(t)
    if out:
        result.save(out)
        console.print(f"Saved to {out}")


# match ------------------------------------------------------------------------


@app.command("match")
def match_cmd(
    candidate: Annotated[str, typer.Argument(help="Agent spec of the candidate.")],
    opponent: Annotated[str, typer.Argument(help="Agent spec of the opponent.")],
    deals: Annotated[int, typer.Option(help="Duplicate deals per lineup (each 4×).")] = 100,
    lineups: Annotated[
        str, typer.Option(help="both | 1+3 | ABAB (1+3: candidate vs three opponents)")
    ] = "both",
    workers: Annotated[int, typer.Option(help="Parallel processes.")] = 1,
    seed: int = 0,
    out: Annotated[str | None, typer.Option(help="Save the reports as JSON.")] = None,
    straights: Straights = "with_low_twos",
    flush_order: FlushOrder = "rank_first",
    pass_rule: PassRule = "may_reenter",
    scoring: Scoring = "tiered",
    last_card_duty: LastCardDuty = DEFAULT_RULES.last_card_duty,
) -> None:
    """Head-to-head match on duplicate deals, with bootstrap 95 % intervals over deals."""
    import json
    from pathlib import Path

    from big2.eval.harness import match, parse_lineups

    try:
        names = parse_lineups(lineups)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    if candidate == opponent:
        raise typer.BadParameter("candidate and opponent must be different specs")
    rules = _rules(straights, flush_order, pass_rule, scoring, last_card_duty)
    with console.status(f"Playing {deals} deals × 4 rotations in {', '.join(names)}..."):
        reports = match(candidate, opponent, deals, names, seed=seed, workers=workers, rules=rules)
    t = Table(title=f"{candidate} vs {opponent} · {deals} deals")
    t.add_column("Lineup")
    t.add_column("Mean score (95% CI)", justify="right")
    t.add_column("Paired diff (95% CI)", justify="right")
    t.add_column("Win rate (95% CI)", justify="right")
    t.add_column("s / move", justify="right")
    for r in reports:
        t.add_row(
            r.lineup,
            f"{r.mean:+.2f} [{r.ci95[0]:+.2f}, {r.ci95[1]:+.2f}]",
            f"{r.paired_diff:+.2f} [{r.paired_ci95[0]:+.2f}, {r.paired_ci95[1]:+.2f}]",
            f"{r.win_rate:.1%} [{r.win_ci95[0]:.1%}, {r.win_ci95[1]:.1%}]",
            f"{r.seconds_per_move:.4f}",
        )
    console.print(t)
    if out:
        Path(out).write_text(json.dumps([r.to_dict() for r in reports], indent=2))
        console.print(f"Saved to {out}")


# rl ---------------------------------------------------------------------------

rl = typer.Typer(help="Reinforcement learning (see docs/rl.md).", no_args_is_help=True)
app.add_typer(rl, name="rl")

Device = Annotated[
    str, typer.Option(help="auto (NVIDIA GPU if available, else CPU) | cpu | cuda | mps")
]
Envs = Annotated[int, typer.Option(help="Games played in lockstep (one network call per step).")]


Threads = Annotated[int, typer.Option(help="CPU threads for PyTorch (0 = all cores).")]


def _set_threads(threads: int) -> None:
    if threads > 0:
        import torch

        torch.set_num_threads(threads)


def _show_device(device: str) -> None:
    from big2.rl.device import actor_device, resolve_device

    try:
        d = resolve_device(device)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--device") from e
    console.print(f"Learning on [bold]{d}[/], choosing moves on [bold]{actor_device(d)}[/]")


@rl.command("train")
def rl_train(
    run_dir: Annotated[
        str, typer.Option(help="Output directory (logs, checkpoints).")
    ] = "runs/dmc/default",
    minutes: Annotated[float, typer.Option(help="Wall-clock budget.")] = 60.0,
    iters: Annotated[int, typer.Option(help="Maximum iterations.")] = 1_000_000,
    games_per_iter: int = 1024,
    envs: Envs = 256,
    epsilon: float = 0.05,
    lr: float = 3e-4,
    eval_every: int = 10,
    seed: int = 0,
    device: Device = "auto",
    threads: Threads = 0,
    resume: Annotated[str | None, typer.Option(help="Checkpoint to continue from.")] = None,
    init: Annotated[
        str | None, typer.Option(help="Start from these weights (e.g. a distilled network).")
    ] = None,
    last_card_duty: LastCardDuty = DEFAULT_RULES.last_card_duty,
    opponents: Annotated[
        str, typer.Option(help="Agent spec of three frozen seats: a probe, not self-play.")
    ] = "",
    opponent_workers: Annotated[
        int, typer.Option(help="Threads for a frozen search opponent.")
    ] = 8,
) -> None:
    """Train a Q-network by Deep Monte Carlo self-play, or against three frozen seats."""
    from big2.rl.dmc import TrainConfig, train

    cfg = TrainConfig(
        run_dir=run_dir,
        max_minutes=minutes,
        max_iters=iters,
        games_per_iter=games_per_iter,
        envs=envs,
        epsilon=epsilon,
        lr=lr,
        eval_every=eval_every,
        seed=seed,
        device=device,
        rules=Rules(last_card_duty=last_card_duty).kwargs(),
        opponents=opponents,
        opponent_workers=opponent_workers,
    )

    def log(r: dict[str, Any]) -> None:
        line = (
            f"iter {r['iter']:>5}  {r['minutes']:6.1f} min  games {r['games']:>9,}"
            f"  loss {r['loss_score']:.4f}"
        )
        if "eval_score" in r:
            line += (
                f"  vs greedy {r['eval_score']:+.2f} ± {r['eval_score_ci95']:.2f}"
                f"  win {r['eval_win_rate']:.1%}"
            )
        console.print(line)

    _set_threads(threads)
    _show_device(device)
    train(cfg, resume=resume, log=log, init=init)


@rl.command("ppo")
def rl_ppo(
    run_dir: str = "runs/ppo/v1",
    minutes: float = 60.0,
    lr: float = 3e-4,
    games_per_iter: int = 512,
    envs: Envs = 256,
    seed: int = 0,
    device: Device = "auto",
    threads: Threads = 0,
    resume: Annotated[str | None, typer.Option(help="Checkpoint to continue from.")] = None,
    last_card_duty: LastCardDuty = DEFAULT_RULES.last_card_duty,
) -> None:
    """Train a policy by PPO self-play."""
    from big2.rl.ppo import PPOConfig, train

    def log(r: dict[str, Any]) -> None:
        line = (
            f"iter {r['iter']:>5}  {r['minutes']:6.1f} min  games {r['games']:>9,}"
            f"  entropy {r['entropy']:.3f}"
        )
        if "eval_score" in r:
            line += f"  vs greedy {r['eval_score']:+.2f} ± {r['eval_score_ci95']:.2f}"
        console.print(line)

    cfg = PPOConfig(
        run_dir=run_dir,
        max_minutes=minutes,
        lr=lr,
        games_per_iter=games_per_iter,
        envs=envs,
        seed=seed,
        device=device,
        rules=Rules(last_card_duty=last_card_duty).kwargs(),
    )
    _set_threads(threads)
    _show_device(device)
    train(cfg, log=log, resume=resume)


@rl.command("distill-gen")
def rl_distill_gen(
    out_dir: Annotated[str, typer.Option(help="Where to write data shards.")] = "runs/distill/data",
    workers: int = 4,
    minutes: float = 60.0,
    iterations: Annotated[int, typer.Option(help="Solver simulations per decision.")] = 1000,
    rollout: Annotated[
        str, typer.Option(help="Rollout policy inside the search: greedy or structured.")
    ] = "greedy",
    target_decisions: Annotated[
        int | None,
        typer.Option(help="Stop once the folder holds this many decisions (earlier runs count)."),
    ] = None,
    last_card_duty: LastCardDuty = DEFAULT_RULES.last_card_duty,
    objective: Annotated[
        str, typer.Option(help="Search goal: score (expected points) or win (go out first).")
    ] = "score",
) -> None:
    """Generate solver-labelled training data for search distillation.

    Writes progress.json and results.json beside the data folder; rerunning resumes."""
    from big2.rl.distill import generate

    rules = Rules(last_card_duty=last_card_duty)
    n = generate(
        out_dir,
        workers=workers,
        minutes=minutes,
        iterations=iterations,
        rules=rules,
        rollout=rollout,
        target_decisions=target_decisions,
        objective=objective,
    )
    console.print(f"{n:,} decisions written to {out_dir}")


@rl.command("belief-gen")
def rl_belief_gen(
    checkpoint: Annotated[str, typer.Option(help="Network v2 checkpoint that plays.")],
    out_dir: Annotated[str, typer.Option(help="Where to write shards.")] = "runs/belief/data",
    positions: int = 1_000_000,
    seed: int = 0,
) -> None:
    """Self-play positions with the true holder of every unseen card (Task 19)."""
    from big2.rl.belief import generate

    n = generate(checkpoint, out_dir, positions=positions, seed=seed, log=console.print)
    console.print(f"{n:,} positions in {out_dir}")


@rl.command("belief-train")
def rl_belief_train(
    data_dir: str = "runs/belief/data",
    run_dir: str = "runs/belief/v1",
    epochs: int = 6,
    batch_size: int = 2048,
    device: Device = "auto",
    export: Annotated[str | None, typer.Option(help="Also write this .pknn file.")] = None,
) -> None:
    """Train the learned belief net (which opponent holds each unseen card)."""
    from big2.rl.belief import BeliefConfig, export_belief_pknn, train

    best = train(
        data_dir,
        run_dir,
        BeliefConfig(epochs=epochs, batch_size=batch_size),
        device=device,
        log=console.print,
    )
    if export:
        export_belief_pknn(best, export)
        console.print(f"exported {export}")


@rl.command("distill-train")
def rl_distill_train(
    data_dir: str = "runs/distill/data",
    run_dir: str = "runs/distill/v1",
    minutes: float = 60.0,
    batch_size: Annotated[int, typer.Option(help="Decisions per minibatch.")] = 1024,
    init: Annotated[str | None, typer.Option(help="Start from these weights.")] = None,
    resume: Annotated[str | None, typer.Option(help="Checkpoint to continue from.")] = None,
    max_decisions: Annotated[
        int, typer.Option(help="Most recent decisions kept in memory (~1.4 GB per million).")
    ] = 600_000,
    device: Device = "auto",
    threads: Threads = 0,
    last_card_duty: Annotated[
        bool, typer.Option(help="Rules of the data, for the evaluation games.")
    ] = DEFAULT_RULES.last_card_duty,
    model: Annotated[
        str,
        typer.Option(
            help="v1: score and win heads (picks up new shards as they appear). "
            "v2: cards-left distributions for all seats and a prior (format-2 shards, "
            "loaded once; docs/rl.md §3.3)."
        ),
    ] = "v1",
    patience: Annotated[
        int, typer.Option(help="v2: stop after this many evaluations without improvement.")
    ] = 6,
    lr: Annotated[float | None, typer.Option(help="v2: peak learning rate.")] = None,
    dropout: Annotated[float | None, typer.Option(help="v2: dropout while training.")] = None,
    value_target: Annotated[
        str,
        typer.Option(help="v2: the value fits the tiered score (score) or going out first (win)."),
    ] = "score",
) -> None:
    """Train a Q-network on solver-labelled data."""
    from big2.rl.distill import DistillConfig, DistillV2Config, train, train_v2

    if model == "v2":
        if init is not None:
            raise typer.BadParameter("--init is not supported with --model v2")
        cfg2 = DistillV2Config(
            data_dir=data_dir,
            run_dir=run_dir,
            max_minutes=minutes,
            batch_size=batch_size,
            resume=resume,
            patience=patience,
            device=device,
            rules=Rules(last_card_duty=last_card_duty).kwargs(),
            value_target=value_target,
        )
        if lr is not None:
            cfg2.lr = lr
        if dropout is not None:
            cfg2.net.dropout = dropout
        _set_threads(threads)
        _show_device(device)
        train_v2(cfg2, log=lambda r: console.print(r))
        return
    if model != "v1":
        raise typer.BadParameter(f"--model must be v1 or v2, not {model!r}")

    def log(r: dict[str, Any]) -> None:
        console.print(
            f"{r['minutes']:6.1f} min  {r['decisions']:>9,} decisions  loss {r['loss_score']:.4f}"
            f"  vs greedy {r['eval_score']:+.2f} ± {r['eval_score_ci95']:.2f}"
            f"  win {r['eval_win_rate']:.1%}"
        )

    cfg = DistillConfig(
        data_dir=data_dir,
        run_dir=run_dir,
        max_minutes=minutes,
        batch_size=batch_size,
        init=init,
        resume=resume,
        max_decisions=max_decisions,
        device=device,
        rules=Rules(last_card_duty=last_card_duty).kwargs(),
    )
    _set_threads(threads)
    _show_device(device)
    train(cfg, log=log)


@rl.command("value-train")
def rl_value_train(
    policy: Annotated[
        str, typer.Option(help="Network that plays the self-play games.")
    ] = "models/big2-distilled.pt",
    out: Annotated[str, typer.Option(help="Where to write the .pknn network.")] = (
        "models/big2-value.pknn"
    ),
    run_dir: str = "runs/value/v1",
    minutes: float = 30.0,
    device: Device = "auto",
    threads: Threads = 0,
) -> None:
    """Train a value network for search leaves (see big2/rl/value.py)."""
    from big2.rl.value import ValueConfig, train

    def log(r: dict[str, Any]) -> None:
        console.print(
            f"round {r['round']:>4}  {r['minutes']:6.1f} min  games {r['games']:>8,}"
            f"  held-out R² {r['val_r2']:.3f}  winner CE {r['val_ce']:.3f}"
        )

    _set_threads(threads)
    _show_device(device)
    cfg = ValueConfig(policy=policy, out=out, run_dir=run_dir, max_minutes=minutes, device=device)
    train(cfg, log=log)
    console.print(f"Best network written to {out}")


@rl.command("export")
def rl_export(
    checkpoint: Annotated[
        str, typer.Option(help="Q-network checkpoint (DMC or distilled) to export.")
    ],
    out: Annotated[str, typer.Option(help="Where to write the .pknn (version 2) file.")],
    f32: Annotated[
        bool,
        typer.Option("--f32", help="Store exact f32 weights instead of int8/f16 (3x larger)."),
    ] = False,
) -> None:
    """Export a Q-network (big2_big2::qnet) or a network v2 (big2_big2::pvnet) for the
    Rust engine; see docs/rl.md §4."""
    from big2.rl.export import export_pknn

    path = export_pknn(checkpoint, out, precision="f32" if f32 else "mixed")
    console.print(f"Wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


# teach ------------------------------------------------------------------------

teach = typer.Typer(
    help="Teaching layer: drills, mistake clusters, convention gaps.", no_args_is_help=True
)
app.add_typer(teach, name="teach")


@teach.command("convention-gap")
def teach_convention_gap(
    log: Annotated[str, typer.Argument(help="Review log: JSON list of reviewed decisions.")],
    band_width: int = 200,
    min_items: int = 30,
) -> None:
    """Group disagreements with the solver by reason-key set and rating band; key sets whose
    disagreement rate does not fall with rating are tagged "convention"."""
    from big2.teach.convention_gap import GapConfig, analyse, format_report, load_log

    reports = analyse(load_log(log), GapConfig(band_width=band_width, min_items=min_items))
    typer.echo(format_report(reports))


@teach.command("mine-drills")
def teach_mine_drills(
    run_dir: str = "runs/p4_mine",
    games: int = 400,
    threads: int = 8,
    out: str = "drills/big2.json",
    audit: str = "runs/p4_audit/drills-50.json",
    deals: Annotated[int, typer.Option(help="Paired deals per move table.")] = 600,
) -> None:
    """Mine drills from self-play by the ladder levels (native `big2-teach mine`, resumable),
    then write the drill file and a 50-drill audit sample."""
    import json

    from big2.teach.drills import run_miner, write_drills

    raw = run_miner(run_dir, games, threads, ["--deals", str(deals)])
    typer.echo(json.dumps(write_drills(raw, out, audit), indent=1))


@teach.command("cluster")
def teach_cluster(
    raw: Annotated[str, typer.Argument(help="raw.jsonl written by `big2-teach mine`.")],
    min_size: int = 5,
    app_drills: Annotated[
        str, typer.Option(help="The app's drill file, for its skill list ('' = built-in list).")
    ] = "",
) -> None:
    """Group graded mistakes by the best move's reason keys; print skill candidates."""
    import json
    from pathlib import Path

    from big2.teach.cluster import clusters, format_clusters
    from big2.teach.drills import read_raw

    skills = None
    if app_drills:
        skills = sorted({d["skill"] for d in json.loads(Path(app_drills).read_text("utf-8"))})
    typer.echo(format_clusters(clusters(read_raw(raw), min_size), skills))


# serve ------------------------------------------------------------------------


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: Annotated[bool, typer.Option(help="Restart on code changes (development).")] = False,
) -> None:
    """Start the web UI and API (build the UI first with `make web`)."""
    import uvicorn

    from big2.server.app import WEB_DIST

    if not WEB_DIST.is_dir():
        console.print(
            f"[yellow]No built UI at {WEB_DIST}; serving the API only. Run `make web` first.[/]"
        )
    console.print(f"Open http://{host}:{port}")
    uvicorn.run("big2.server.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
