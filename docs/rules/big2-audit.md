# Big 2 rules audit against Hong Kong apps and sources (Task 65a)

Date: 2026-12-01 (slot 2). Read-only: no engine change here. Task 65 owns the 包 option.

Each point of `docs/rules/big2.md` compared with Hong Kong 鋤大D apps and written sources. Apps
count for more than home-rule pages, because the players we want to match know the game from
them. Sources (read 2026-12-01; letters used in the table):

| | Source | Kind |
|---|---|---|
| G | 神來也鋤大D (Gamesofa), [how to play](https://www.gamesofa.com/bigtwod/?op=rule_guide&topic=list2_2), [scoring](https://www.gamesofa.com/bigtwod/?op=rule_guide&topic=list2_3) | HK/TW online app |
| F | 戲谷 Funtown HK, [鋤大D rules](http://ft.funtown.com.hk/ftgame/pk_rules.html) (Big5 page, decoded locally) | HK online app |
| C | CUHK CS Cup 2012, [鋤大DEE rules](https://appsrv.cse.cuhk.edu.hk/~cscs/event/oldEventSites/cscup2012/games/6.html) | HK university tournament |
| W | [zh-yue Wikipedia 鋤大弟](https://zh-yue.wikipedia.org/wiki/%E9%8B%A4%E5%A4%A7%E5%BC%9F) | Cantonese encyclopedia (stub) |
| P | [pagat.com Big Two](https://www.pagat.com/climbing/bigtwo.html) ("Hong Kong Big Two" section, Ivan Ip; notes by K. Boehnker) | rules reference |
| E | [en Wikipedia Big two](https://en.wikipedia.org/wiki/Big_two) | general, no HK split |
| N | [Newton 鋤大D](https://www.newton.com.tw/wiki/%E9%8B%A4%E5%A4%A7D) | Chinese encyclopedia (mixed HK/TW) |
| D | [Dronk 大老二 vs 鋤大D](https://dronkapp.com/zh-hant/big-two/) | TW app site, HK comparison table |
| B | [big2.win 鋤大D規則](https://big2.win/hk/rules/) | online game site |

Not readable: funmily (connection dropped), discuss.com.hk thread (403), wgtips (DNS), the
全港鋤大Dee大賽 Threads post (rules only in images), whitey.net (expired certificate). No source
covers every point; where most are silent the row says so.

## Table

| # | Point | Our engine (default) | HK apps / sources | Verdict |
|---|---|---|---|---|
| 1 | Suit order | ♦ < ♣ < ♥ < ♠ | Same: W "葵扇 > 紅心 > 梅花 > 階磚", C, D, N, P, E. P: "a few in Hong Kong" swap ♣/♦ | same |
| 2 | Rank order | 3 … A 2 | Same everywhere | same |
| 3 | Opening, first deal | 3♦ holder leads; first play must contain 3♦ | Same: G "必需將方塊3搭配成任何一種牌型出牌", C, W, B, N | same |
| 4 | Opening, later deals | Every deal opens as the first (3♦ holder, must play 3♦) | Previous deal's winner leads, any play: W "由上局贏家行頭", C "其後則上一局勝出者開局", G "無須限制方塊3", P HK section. F: a table option 「強制階磚3優先出牌」; without it the previous winner leads | **differs** |
| 5 | Which straights | 3-4-5-6-7 … T-J-Q-K-A, plus A-2-3-4-5 and 2-3-4-5-6; no J-Q-K-A-2 | Same set: G, F, C ("不能出現J-Q-K-A-2、Q-K-A-2-3"), P (Ip: "JQKA2 is not a valid straight"). Minority: B and P (Boehnker) allow J-Q-K-A-2 and drop A2345/23456; N (TW) has A2345 lowest | same |
| 6 | Straight order | 2-3-4-5-6 highest, then A-2-3-4-5, then T-J-Q-K-A … 3-4-5-6-7 | **A-2-3-4-5 highest, then 2-3-4-5-6**, then T-J-Q-K-A: G "A2345> 23456>10JQKA>…>34567", F "A、2、3、4、5 > 2、3、4、5、6 > 10、J、Q、K、A", C "以A-2-3-4-5為最大", P (Ip) "The highest … is A2345, then 23456, TJQKA" | **differs** |
| 7 | Straight tie-break | Sequence, then suit of the top card (the 2 in A2345 and 23456) | Same: G, F, C "比較…最大那張的花色" | same |
| 8 | Flush order | Rank first (high to low), suit last (`rank_first`) | Same: G "比較最大張數字…比較花色", F "比較數字最大的一張牌，如果數字一樣，則比較第二大的", C, P ("the usual version played in Hong Kong"), D, N. W lists both ways. E (general) suit first | same |
| 9 | Five-card order | straight < flush < full house < four of a kind < straight flush | Same: G, F, C, W, B, N | same |
| 10 | Full house | by the triple | Same: F "用三條的數字", B | same |
| 11 | Four of a kind | five cards: four plus any kicker; kicker ignored | Same: G "4張同樣數字的牌加任1單張", F "四張相同數字的牌加一隻單支", C, B, N, D | same |
| 12 | Bombs | none: only same card count beats | Same: G "僅能以相同張數牌型互壓", F, D ("只能壓五張牌型") | same |
| 13 | Pair / triple order | pair: rank, then the higher suit in it; triple: rank | Same: F "包含葵扇的較為大", B | same |
| 14 | Pass and re-enter | may re-enter the same trick (`may_reenter`) | Same where stated: D "下一圈輪到你時還可以出牌", P. G, C, W silent | same |
| 15 | Last-card duty: compulsory? | Compulsory: a single played before a one-card next seat must be your highest. Applies to a single lead too | **Apps: not compulsory, enforced by 包 instead**: F "頂大並不是強制的，玩家可以自行選擇", G (penalty only). Compulsory: C "上家必須打出手上最大的牌", W "要頂大", N | **differs** (apps) |
| 16 | Last-card duty: what satisfies it | highest single, or any non-single play | Same: F "單支中最大的一隻牌或非單支的牌型", N "單張最大的牌或者一張以上的牌組" | same |
| 17 | Last-card duty: passing | Passing is free | Passing is not 頂大: F, G, P (pay if the one-card player then wins). G: only the immediate 上家 with the right to play owes it; it does not move back to earlier seats | **differs** (Task 65) |
| 18 | 包 | none | Present in every source that covers money play: F "除了付自己的金幣外，還要替其他輸家付金幣", G "需負擔其餘2位輸家的損失", C "兼負其餘兩家所輸的分數", P "pay the losses of all three players". Trigger: the one-card next player goes out after the 上家 did not 頂大 (F "因為沒有頂大而被下家結牌", P "as a result … wins") | **differs** (Task 65 adds it) |
| 19 | 包 under pairwise settlement | n/a | G's worked example (收Place, 0/3/10/13 cards, 4th not 頂大): the offender takes over the other losers' whole losses, to the winner and to each other: +88 / +70 / +22 / −180 (normal +88 / +64 / −32 / −120; G prints +46 for 2nd, an arithmetic slip, the row sums to −18). The winner's total is unchanged | for Task 65's spec |
| 20 | End of deal | first player out wins; deal ends | Same. Extra in some: 一條龍 (13 distinct ranks) wins at once (G "可即時勝出", P "some play"); P (Ip) "cannot be won by playing a single ♠2 as your last card" (no other source) | **differs** (一條龍, minor) |
| 21 | Penalty multipliers | `tiered`: 1-7 ×1, 8-9 ×2, 10-12 ×3, 13 ×4 | Most common 2/3/4 at 8/10/13: N, D, the funmily search summary. F: table-set (example 8/11/13). G: ×2 already from 1 card, ×3 at 10, ×4 at 13. Older/simpler: W and C 10+ ×2, 13 ×3 (= our `original`); B 10+ ×2 only | same (tiered is the common one) |
| 22 | Holding 2s | no extra | No HK app doubles for 2s (G, F, C, W silent). N, E, P list it as a variant (TW-leaning) | same |
| 23 | Settlement | pairwise between all four (`score_i = Σp − 4·p_i`) | Pairwise is the app default name 「Place」/「收Place」: G "所有玩家要付錢給所有手牌比自己少的玩家", F (Place), N, P. F also offers 獨贏 (losers pay the winner only); B, D winner-only | same (獨贏 is a table option we lack) |

## Differences and what changing each costs

| # | Difference | Change cost | Brian's choice |
|---|---|---|---|
| 4 | Later deals: previous winner leads freely | Engine: a `RuleSet`/state option "leader = seat X, no 3♦ rule" (small, `crates/big2` state + `from_position`). Networks have only seen 3♦ openings; a free lead is a new situation for the first move only, so a fine-tune under it (or mixed openings in the 包 retrain) is enough; puzzles and grades from mid-deal positions are unchanged. Matters only if the app plays deals in a series | (a) keep every deal opening on 3♦ (each deal stands alone); (b) previous winner leads freely from deal 2 |
| 6 | A-2-3-4-5 above 2-3-4-5-6 | Engine: swap the two top sequence numbers (a `straights` variant). Only decides when both straights meet in one trick (both contain a 2: very rare); no retrain needed, the next training run picks it up; no regrade expected (could check the puzzle sets for a position with both) | (a) A2345 highest, as G, F, C, P; (b) keep 23456 highest |
| 15, 17 | 頂大 optional with 包, not compulsory | Engine: a lower single becomes legal before a one-card seat; 包 (Task 65) then prices it. This widens the moves the network must learn at those spots, so it belongs in the 包 retrain now being set up (Task 65), not after it. Puzzles touching the duty need regrading anyway under 包 | (a) apps' way: optional, 包 on any non-頂大 (pass or lower single); (b) keep the highest single compulsory and add 包 only for passing |
| 18, 19 | 包 itself and how it settles | Task 65 (spec, engine, retrain). G's example gives one concrete pairwise rule: the offender pays every other loser's losses | Task 65's spec card |
| 20 | 一條龍 instant win | Engine: check at the deal (13 distinct ranks), score as if every other seat lost with 13 cards. About 6 × 10⁻⁵ per hand (4¹³ / C(52,13)), 2.5 × 10⁻⁴ per deal: no retrain, no regrade | (a) leave out; (b) add as an app option |

Also not in the engine but a table option in apps: 獨贏 settlement (losers pay the winner only,
F). Changing it would change scores (and the network's values), so it would need its own
training; nothing suggests the app needs it.
