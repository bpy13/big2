"""Type stubs for the Rust extension module ``big2._core`` (crates/pybind).

Card sets are ``int`` bit masks (index = rank*4 + suit, ranks 3..2, suits ♦♣♥♠);
an action is the mask of cards played, ``0`` = pass.
"""

from typing import Any, TypedDict

__version__: str

class MoveStats(TypedDict):
    cards: int
    visits: int
    mean_score: float
    score_ci95: float
    win_rate: float
    win_ci95: float

class AnalysisResult(TypedDict):
    player: int
    simulations: int
    seconds: float
    belief_ess: float | None
    belief_rejection_share: float | None  # belief="rules": share of draws excluded
    belief_fallbacks: int | None  # belief="rules": samples that gave up
    exact: bool | None  # infoset_endgame: None = did not apply; False = budget ran out
    forced: tuple[int, int] | None  # infoset_endgame: (winner, plays) in every deal
    first_answer: int | None  # puct with anytime_first_ms: the move as of that time
    moves: list[MoveStats]

def parse_cards(text: str) -> int: ...
def format_cards(cards: int) -> str: ...
def classify_cards(
    cards: int, *, straights: str | None = None, flush_order: str | None = None
) -> tuple[str, int] | None: ...
def min_plays(
    hand: int, *, straights: str | None = None, flush_order: str | None = None
) -> int: ...
def decompositions(
    hand: int,
    max: int = 8,
    *,
    straights: str | None = None,
    flush_order: str | None = None,
) -> list[list[int]]:
    """Ways to shed ``hand`` in the fewest plays, best first; each a list of card masks."""

def candidates(state: Big2State, max_decompositions: int = 8) -> list[tuple[int, int, int]]:
    """Every legal action as ``(cards, keeps, breaks)``, planner order: ``keeps`` is
    the best decomposition index that keeps the play whole (-1: none), ``breaks``
    the mask of the group it breaks (0: none)."""

class Big2State:
    @staticmethod
    def new_deal(
        seed: int | None = None,
        *,
        straights: str | None = None,
        flush_order: str | None = None,
        pass_rule: str | None = None,
        scoring: str | None = None,
        last_card_duty: bool | None = None,
    ) -> Big2State: ...
    @staticmethod
    def from_hands(
        hands: list[int] | tuple[int, int, int, int],
        *,
        straights: str | None = None,
        flush_order: str | None = None,
        pass_rule: str | None = None,
        scoring: str | None = None,
        last_card_duty: bool | None = None,
    ) -> Big2State: ...
    @staticmethod
    def from_position(
        hands: list[int] | tuple[int, int, int, int],
        current: int,
        current_play: tuple[int, int] | None = None,
        *,
        straights: str | None = None,
        flush_order: str | None = None,
        pass_rule: str | None = None,
        scoring: str | None = None,
        last_card_duty: bool | None = None,
    ) -> Big2State: ...
    def rules(self) -> dict[str, Any]: ...
    @property
    def current_player(self) -> int | None: ...
    @property
    def hands(self) -> list[int]: ...
    def hand(self, player: int) -> int: ...
    @property
    def hand_sizes(self) -> list[int]: ...
    @property
    def played(self) -> int: ...
    @property
    def current_play(self) -> tuple[int, int, str] | None: ...
    @property
    def is_opening(self) -> bool: ...
    @property
    def locked_out(self) -> list[bool]: ...
    @property
    def history(self) -> list[tuple[int, int]]: ...
    @property
    def winner(self) -> int | None: ...
    @property
    def is_terminal(self) -> bool: ...
    @property
    def scores(self) -> list[float] | None: ...
    @property
    def penalties(self) -> list[int]: ...
    def legal_actions(self) -> list[int]: ...
    def apply(self, cards: int) -> None: ...
    def child(self, cards: int) -> Big2State: ...
    def liability_risk(self, cards: int) -> bool: ...
    def determinize(self, observer: int, seed: int | None = None) -> Big2State: ...
    def greedy_action(
        self,
        epsilon: float = 0.0,
        seed: int | None = None,
        structured: bool = False,
        plan_depth: int = 8,
    ) -> int: ...
    def random_action(self, seed: int | None = None) -> int: ...
    def copy(self) -> Big2State: ...

def analyze(
    state: Big2State,
    *,
    algorithm: str = "ismcts",
    iterations: int = 10_000,
    time_limit: float | None = None,
    exploration: float | None = None,
    threads: int = 1,
    seed: int = 0,
    objective: str = "score",
    endgame_threshold: int = 0,
    endgame_max_nodes: int = 20_000,
    rollout_epsilon: float = 0.1,
    rollout: str = "greedy",  # "greedy" | "structured" (StructuredGreedy, Task 5)
    rollout_plan_depth: int = 8,
    # None | "rules" (ismcts, puct) | "net" (ismcts, puct; needs belief_net) | "greedy" | "oracle"
    # (cheats; diagnostics only)
    belief: str | None = None,
    belief_net: str | None = None,  # belief="net": a belief .pknn (big2 rl belief-train)
    belief_candidates: int = 256,
    belief_epsilon: float = 0.2,
    belief_min_ess: float = 0.25,
    value: str | None = None,
    value_rollout_weight: float = 0.0,
    net: str | None = None,  # puct only: a .pknn policy-value network (required)
    c_puct: float | None = None,  # puct only, default 1.5
    anytime_first_ms: int | None = None,  # puct only
    # puct only: leaf = λ·network + (1−λ)·rollout (default 1: no rollout)
    leaf_network_weight: float | None = None,
    rollout_moves: int | None = None,  # puct only: rollout length, 0 = to the end
    # ismcts and puct: solve every deal exactly once at most this many cards are hidden
    infoset_endgame: int | None = None,
    infoset_max_cards: int = 10,  # ... and at most this many cards in all hands
    infoset_max_nodes: int = 1_000_000,
    root_move: int | None = None,  # puct only: fix the first move (a legal card mask)
    history_max_deals: int = 200_000,  # belief="history": list every deal up to this many
    # belief="history": the seat's weights carried from move to move (Task 60)
    history: HistoryWeights | None = None,
) -> AnalysisResult: ...

class HistoryWeights:
    """The history rule's weights for one seat, kept across the moves of one deal (Task 60)."""

    def __init__(
        self,
        net: str,
        seat: int,
        *,
        min_ess: float | None = None,
        resample: bool = False,
        resample_target_ess: float = 100.0,
        resample_drop: float = 5.0,
        resample_swaps: int = 1,
        resample_refresh: float = 0.25,
        resample_min_gain: float = 0.01,
        resample_rounds: int = 20,
        resample_max_evals: int = 100_000,
    ) -> None: ...
    def prepare(
        self, state: Big2State, max_deals: int = 200_000, candidates: int = 256, seed: int = 0
    ) -> int: ...
    def copy(self) -> HistoryWeights: ...
    def stats(self) -> dict[str, Any]: ...

class NetCandidate(TypedDict):
    cards: int
    prior: float  # the network's prior at the root
    mean: float  # mean score over the paired deals
    se: float
    win_rate: float
    loss: float  # paired mean(best - this), 0 for the best
    loss_se: float

class NetSearchResult(TypedDict):
    player: int
    deals: int
    net_calls: int
    seconds: float
    candidates: list[NetCandidate]  # best first
    moves: list[MoveStats]  # the same, in analyze()'s shape

def net_search(
    state: Big2State,
    *,
    net: str,  # a .pknn policy-value network (big2 rl export)
    k: int = 3,  # the network's top k moves by prior
    n: int = 64,  # paired deals of the hidden cards
    depth: int | None = None,  # plies of network play after the candidate; None = to the end
    value_mix: float = 1.0,  # at the cutoff: value_mix*value head + (1-value_mix)*real score
    threads: int = 1,
    seed: int = 0,
    time_limit: float | None = None,
    belief: str | None = "rules",  # "rules" (last-card duty mask) | None (uniform)
    extra: list[int] = ...,  # moves (card masks) searched besides the top k
) -> NetSearchResult: ...
def sample_deals(
    state: Big2State,
    n: int,
    *,
    belief: str | None = None,  # None | "rules" | "greedy"
    candidates: int = 256,
    epsilon: float = 0.2,
    min_ess: float = 0.25,
    seed: int = 0,
) -> list[list[int]]: ...
def value_estimate(state: Big2State, path: str) -> tuple[list[float], list[float]]: ...
def belief_log_probs(state: Big2State, path: str) -> list[list[float]]: ...

# --- Phase 3: RL environment (crates/pybind/src/vecenv.rs) -----------------

class Big2VecEnv:
    """Many games in lockstep. Features are 0/1 bytes (crates/big2/src/features.rs)."""

    def __init__(
        self,
        n: int,
        seed: int = 0,
        mode: str = "selfplay",
        auto_reset: bool = True,
        bot_epsilon: float = 0.0,
        *,
        straights: str | None = None,
        flush_order: str | None = None,
        pass_rule: str | None = None,
        scoring: str | None = None,
        last_card_duty: bool | None = None,
    ) -> None: ...
    @staticmethod
    def from_states(states: list[Big2State]) -> Big2VecEnv: ...
    def scores(self, i: int) -> list[float] | None: ...
    def winner(self, i: int) -> int | None: ...
    @property
    def n(self) -> int: ...
    @property
    def num_done(self) -> int: ...
    @staticmethod
    def feature_sizes() -> tuple[int, int]: ...
    def reset(self) -> None: ...
    def observe(self) -> tuple[bytes, bytes, list[int], list[int], list[int]]: ...
    def full_features(self) -> bytes: ...
    def legal_cards(self, i: int) -> list[int]: ...
    def step(self, choices: list[int]) -> list[tuple[int, list[float], int, int | None]]: ...
    def state(self, i: int) -> Big2State: ...

def encode(state: Big2State) -> tuple[bytes, bytes, list[int]]: ...
def encode_full(state: Big2State) -> bytes: ...
