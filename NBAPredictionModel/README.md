# NBA winner model

PickLedger publishes one NBA New moneyline forecast per game. The live slate generator supplies the matchup and the original projection. During publication, `scripts/nba_linked_margin.py` uses the trained score differential in `score_margin.py` when available. Each row retains the original projection in `nba_new_original` and the fitted inputs and training cutoff in `nba_margin_fit`. A missing fit or unknown team falls back to the original projection.

## Training

The target is home points minus away points from completed ESPN scoreboard games in `data/nba/predictions.csv`. The fit estimates a rating for each team, a home advantage and separate home and away back-to-back effects. A matchup uses the home rating minus the away rating. Ridge regularization shrinks uncertain team ratings toward zero. The fit limits the contribution of blowouts to 30 points in either direction. Evaluation uses actual margins.

The December 20 launch uses 408 final scores through December 18, 2026. Starting in January the model refits in memory at each calendar month boundary using scores through two days before the first of the month. Fit IDs distinguish the coefficients used for each publication. This season's ratings expire after June 30, 2027.

## Publication

A pregame Simulator margin, when available, shares equal weight. The existing split-winner rule, probability conversion and two-sided price check remain in place. The model forecasts without a price. Unapproved stakes remain at zero. A new quote cannot rewrite a started game.

## Reproduction

Run from the repository root with the full pregame ledger and Python dependencies installed.

- `python3 scripts/retrain_nba.py` compares the original and fitted pipelines on November and December 1–18. Each month uses only earlier training scores. Both forecasts use the same pregame information, including any Simulator projection available at publication.
- `python3 scripts/retrain_nba.py --write` reproduces the launch weights and the historical comparison in `data/backtests/nba_margin.json`.
- `python3 scripts/retrain_nba.py --forward` checks actual first verified prices for the fitted model starting December 20. It uses recorded predictions and grades, without replaying games through newer coefficients.

The historical comparison includes every matched forecast and separately evaluates probability error on complete two-sided prices. Hypothetical returns risk one unit only on BET and LEAN calls. Six qualifying historical calls cannot establish a durable pricing advantage.
