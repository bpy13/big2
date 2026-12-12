# Names

Plain names for questions, cards and notes. One entry per thing: the plain name, one line on what it
does, then `_Avoid_:` the code names not to use when talking to the owner. A plain name you coin goes
here in the same commit.

**The hint score**: the score the hint shows beside each move it lists.
_Avoid_: EV, EV head, shown EV

**Share**: how much of the true gaps between moves the hint scores carry (1 is perfect; the mark is 0.70).
_Avoid_: R², explained variance

**The position judge**: the bot's network that scores a position.
_Avoid_: value head, value network

**The hidden-card guesser**: the part that guesses which cards the other players hold.
_Avoid_: belief, `belief="history"`, resampling

**The checker**: the slow, careful scoring that gives the true gaps the hint score is judged against.
_Avoid_: labels, oracle, exact

**The expert bot**: the app's strongest level, the self-play network played as it is.
_Avoid_: `expert`, raw hour-88 network, `hour_88.pt`

**The bot levels**: random, easy, medium, hard and expert, the app's five opponents.
_Avoid_: tau numbers, ISMCTS-500

**The grading search**: the slower search that grades moves offline (the network plus 2,000 search steps).
_Avoid_: PUCT-2000, PUCT-2,000

**The 包 rule**: the player who let the one-card player go out pays for everyone.
_Avoid_: `duty`, `duty_and_lead`, bao
