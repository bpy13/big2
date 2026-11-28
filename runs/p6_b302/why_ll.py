"""Per-decision net-t1 probability of seats 1-3's plays, true deal 686 vs deal 706 (A♠ with seat 1)."""
import csv, json, sys
sys.path.insert(0, "experiments")
import mine_mistakes as M
from big2._core import Big2State, net_search, parse_cards, format_cards
from big2.games.big2 import Rules
w = {r["deal"]: r for r in csv.DictReader(open("runs/p6_b302/weights.csv"))}
rec = next(r for r in json.load(open("runs/p6_mistakes/review36-regraded.json")) if r["id"] == "B3-02")
hist = rec["history"]
start = Rules().new_deal(5574300040)
orig = list(start.hands)
seats = []
s = Rules().new_deal(5574300040)
for a in hist:
    seats.append(s.current_player); s.apply(M._mask(a))
played = [0, 0, 0, 0]
for p, a in zip(seats, hist):
    played[p] |= M._mask(a) if a != "pass" else 0
def probs(deal):
    r = w[deal]
    hands = [orig[0]] + [parse_cards(r[f"h{i}"]) | played[i] for i in (1, 2, 3)]
    st = Big2State.from_hands(hands)
    out = []
    for p, a in zip(seats, hist):
        legal = st.legal_actions()
        if p != 0 and len(legal) > 1:
            res = net_search(st, net=M.NET, k=M.ALL_LEGAL, n=1, depth=0, seed=0)
            pr = {int(c["cards"]): c["prior"] for c in res["candidates"]}
            out.append((p, a, pr[M._mask(a)]))
        else:
            out.append((p, a, None))
        st.apply(M._mask(a))
    return out
A, B = probs("686"), probs("706")
for i, (x, y) in enumerate(zip(A, B)):
    if x[2] is not None and abs(x[2] - y[2]) > 0.02:
        print(f"turn {i}: seat {x[0]} {x[1]}: true deal {x[2]:.3f}, As with seat 1 {y[2]:.3f}")
