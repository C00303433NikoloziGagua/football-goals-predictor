# Project diary

**Nikolozi Gagua** · C00303433
Football Goals Predictor: Data Science & Machine Learning portfolio

---

## Week 1 · Wed 14 October 2026: picking the data and building the pipeline

- Went through StatsBomb's `competitions.json`. Most league seasons only have one club's matches
  (for example Barcelona in La Liga), and training on one team would bias the model.
- 2015/16 is the only season with complete leagues. The 2015/16 Bundesliga file only has 34 matches, so I
  dropped it and kept the Premier League, La Liga, Serie A and Ligue 1 (Ligue 1 is missing 3 matches).
- Realised StatsBomb has nothing for the current season, so the live xG predictions in my spec won't work
  as written. The xG part will be done on 2015/16 and I need to sort out what the live part uses.
- Set up a virtual environment and a `football_xg` package so the notebook stays short and the code can be reused.
- Wrote `data.py`. It pulls the match lists, then each match's event file, in parallel threads.
  The event files are ~3MB each (around 5GB in total), so I only cache the shot events and throw the rest away.
- Flattened the nested JSON into one row per shot and saved it as Parquet: 37,888 shots from 1,517 matches.
- Problem: the first run sat there with no output for over a minute and I thought it had hung.
  It turned out pandas takes ~85 seconds to import the first time on Windows. It was fine after that.
  The full download took about 12 minutes.

**Next week:** clean the data, build the features and explore it.

---

## Week 2 · Wed 21 October 2026: cleaning, features and exploring

- No duplicate shots, no shoot-outs and no missing values in the columns I need.
- 354 shots have no freeze frame, and every one of them is a penalty.
- Took penalties (400) out of the model and gave them one fixed xG instead. Same spot, same setup every time,
  so the location features don't mean anything for them.
- Features:
  - distance, and the angle between the posts (`arctan2` so shots from tight positions near the goal line still come out right)
  - from the freeze frame: opponents between the ball and the posts, opponents within 3 yards, and how far the keeper is from goal
  - body part (left/right foot merged into one), technique, shot type, play pattern and the StatsBomb flags
- Only used things known when the ball is struck. End location and deflections happen after the shot, so they'd leak the answer.
- Bug: one shot gave a slightly negative angle because it's logged just past the goal line. Clipped angles to 0–π.
- Exploring:
  - only 9.5% of non-penalty shots go in
  - the goal rate falls from 42% at 3–6 yards to about 11% at 15–18 yards
  - counter attacks convert at 15.5% against 9.8% for regular play
  - headers go in *more* often than foot shots (10.7% vs 9.2%), which looked wrong, so I noted it to check in the model

**Next week:** train/test split, train the models and validate them.

---

## Week 3 · Wed 28 October 2026: models, validation and write-up

- Only one season, so I split by date instead of by season: before 1 March 2016 is training
  (26,570 shots), after is the test set (10,918 shots).
- Tuned everything with `TimeSeriesSplit` on the training set only, so no model is ever validated on earlier shots than it trained on.
- Models:
  - distance-only logistic regression as the baseline
  - logistic regression on all features (best `C` = 0.1)
  - LightGBM with a small grid search (best: 400 trees, learning rate 0.02, 7 leaves)
- Test log loss: baseline 0.291, logistic regression 0.265, LightGBM 0.262, StatsBomb's own xG 0.258.
  LightGBM is about 10% better than the baseline and close to the professional model.
- Bootstrapped the test set by resampling whole matches. LightGBM beat logistic regression in every resample,
  so the gap is real even though it's small.
- Calibration looks good. All models (StatsBomb's too) came in slightly under the real goal count,
  but the test period just had more goals than the training period (10.0% vs 9.3%).
- What it tells me:
  - Angle and distance matter most, then keeper position, defenders in the way and body part.
  - The header result from last week flips: from the same spot, a header is clearly *less* likely to go in.
    The raw numbers on their own would have given me the wrong answer.
  - Play pattern barely matters once location and the freeze frame are in. Counters work because they
    create better positions, not because of the counter itself.
- Saved the test-period xG to Parquet and used DuckDB to add it up per team per match. It correlates 0.61 with goals.
  Real Madrid scored 14 more than their xG from March to May 2016 and AC Milan 8 fewer.
- Wrote up the notebook with the conclusion and references.
- **Last idea: stronger foot vs weaker foot.** I'd merged left and right foot into one "Foot" value, because left
  or right means nothing without knowing which foot the player prefers. StatsBomb doesn't record that, but it does
  record the foot for every pass. So if at least 65% of a player's passes (and at least 50 passes) are with one foot,
  that's their stronger foot. That gave 1,405 right-footed, 463 left-footed and 38 two-footed players.
  - Problem: I'd only kept the shots when downloading, so I had to download all 1,517 match files again
    (about 12 minutes) to count the passes. The pass counts get saved now too.
  - Same trap as the headers: weak-foot shots go in just as often overall (9.3% vs 9.2%), but from every distance
    they're worse (23% vs 28% from 6–12 yards). Players just don't try long shots with their weaker foot.
  - Tested LightGBM with and without the clue: log loss went from 0.2616 to 0.2610, and it was better with the clue
    in 1,994 of 2,000 re-runs. Small but real, so I kept it in.

**Next:**
- Get the 2015/16 results and odds from Football-Data.co.uk and match up the team names with StatsBomb.
- Team attack/defence ratings from xG, then the Dixon-Coles match model.
- Decide what the live predictions should use, since StatsBomb has no current data.
