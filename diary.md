# Project diary

**Nikolozi Gagua** · C00303433
Football Goals Predictor: Data Science & Machine Learning portfolio

> **Timeline note.** This diary follows a constructed timeline. The entries are in the order the work was done,
> but the dates are illustrative and are not the days the work was actually carried out.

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

---

## Week 4 · Wed 4 November 2026: results, odds and a bug in my Part 1 data

- Started by checking the repo and found my local copy of notebook 01 was an older draft that had been saved
  over the finished one. Restored the finished version from GitHub.
- Downloaded the 2015/16 results and odds from Football-Data.co.uk, one CSV per league. Using the average odds
  across all the bookmakers.
  - The two sources spell 34 of the 80 teams differently ("Man United" vs "Manchester United", "Ath Madrid" vs
    "Atlético Madrid"), so I wrote a translation table.
  - Checked the join: all 1,517 StatsBomb matches found, same score and same date in both. The 3 left over are
    the Ligue 1 matches StatsBomb doesn't have.
  - Problem: pandas warned it couldn't work out the date format. The Premier League file writes the year in
    full (08/08/2015) and the other three don't (21/08/15). Set the format per file.
- Odds to probabilities: 1 / odds for home, draw and away adds up to 105.4% on average because of the
  bookmakers' margin, so I divide each one by the total.
- **Bug in my Part 1 data.** While checking the join I found 223 shots whose team wasn't either side of the
  match. StatsBomb's event files call Marseille and Caen by short names in 20 Ligue 1 matches, but the match
  list uses "Olympique de Marseille" and "Stade Malherbe Caen", so those two teams were split under two names.
  Now I match teams by id and take the name from the match list. Rebuilt from the cache (no new download) and
  only those 223 names changed. Re-ran notebook 01 and every number came out the same, because the xG model
  never used the team name.

**Next week:** xG for every shot of the season, then one table with a row per match.

---

## Week 5 · Wed 11 November 2026: xG for the whole season

- The Part 1 model can't fairly score its own training shots, so the shots before March are split into 5 groups
  of matches and each group is scored by a model trained on the other 4. Log loss 0.247 on those against 0.244
  for StatsBomb's xG. From March on it's the same model as Part 1, and I checked the numbers match Part 1 exactly.
- Moved the split date and the LightGBM settings from the Part 1 grid search into `models.py`, so this part
  doesn't have to tune the model again.
- Joined shots, matches and odds into one row per match with DuckDB: 3,997 goals against 3,819 xG.
  128 goals didn't come from a shot (own goals), which is most of the gap.
- Quick check before modelling: a team's first-half xG difference correlates 0.74 with its second-half goal
  difference, against 0.70 for first-half goal difference. xG ahead, but not by much.

**Next week:** team ratings and the match model.

---

## Week 6 · Wed 18 November 2026: the match model

- `match_model.py`: an attack and a defence rating per team plus home advantage, fitted by maximum likelihood
  with SciPy, one league at a time.
  - Three settings: how much of the ratings is xG and how much is goals, shrinkage towards the league average,
    and a half-life so recent matches count more.
  - xG adds up to less than goals because of own goals, so it's scaled to the same total before mixing.
  - The optimiser gets the exact gradient, so a fit takes a few milliseconds and the ratings can be refitted
    before every match day.
- Expected goals go into a Poisson score grid with the Dixon-Coles low-score fix (rho). Adding up the grid gives
  home win, draw, away win and over 2.5 goals.
- Validation: predict one match day at a time from the matches already played. August to October only builds
  the first ratings, November to February (653 matches) is for choosing the settings and March to May
  (443 matches) is the test, same split date as Part 1.
- Tried 90 combinations of settings. Goals-only ratings were the worst (log loss 1.027), 75% xG and 25% goals
  was the best (1.010) and pure xG was 1.011. Bookmakers 0.998 on the same matches.
- Goals-only ratings wanted much more shrinkage (8 against 1), and the half-life hardly mattered.
- rho came out between -0.07 and -0.08, fitted on the November to February predictions.

**Next week:** run the test, compare with the bookmakers and write it up.

---

## Week 7 · Wed 25 November 2026: test results and write-up

- Test results (log loss): base rates 1.058, goals ratings 0.985, xG ratings 0.977, mixed ratings 0.976,
  bookmakers 0.951.
  - xG vs goals: xG better in 84% of bootstrap re-runs on the test matches, so not certain on its own.
    Over all 1,096 predicted matches it's 98%.
  - Calibration is about as good as the bookmakers', but they're clearly more accurate. Makes sense, they know
    about injuries and line-ups and my model only knows shots.
  - Goals per team: off by 0.92 on average, against 0.985 for guessing the league average.
  - Over/under 2.5 goals: 0.685 against 0.671 for the bookmakers. Even they barely beat a coin flip (0.693).
- The Dixon-Coles fix made no difference on the test matches (0.9755 without, 0.9756 with). November to
  February had a lot of draws (28.3%) so rho learned to add draws, then the test period had fewer (24.4%).
  Kept it in, but wrote in the notebook that it didn't earn its place.
- Premier League ratings at the end of February: Tottenham and Arsenal on top, and Leicester only fourth even
  though they were top of the league.
- For the example match I first tried Barcelona v Real Madrid, but the model expected Barcelona to score 3.1
  goals, which ran off the edge of the score grid. It also gave Barcelona 71% when the bookmakers had 60%.
  Swapped to Tottenham v Arsenal (model 45/27/28, bookmakers 41/28/31, finished 2-2).
- Wrote up notebook 02 and updated the README and requirements.

**Next:**
- Decide what the live predictions should use, since StatsBomb has no current data.
- Predict upcoming fixtures, then the API and the dashboard.

---

## Week 7 · Sun 29 November 2026: live predictions, the API and the dashboard

- Decided what the live part runs on. StatsBomb has nothing for the current season, so the live ratings use
  what Football-Data.co.uk updates twice a week: results, shots and shots on target. It also has a fixtures
  file with the odds for the coming matches.
- `results.py` now takes a season. Two problems with the newer files:
  - the average odds columns were renamed ("BbAvH" in 2015/16, "AvgH" now), so the reader looks for both
  - some files start with a hidden byte-order mark, which turned the first column into "ï»¿Div"
  - Rebuilt the Part 2 tables afterwards and they came out identical.
- **A stand-in for xG from shot counts.** For 2015/16 I have my xG and their shot counts for the same matches.
  Least squares on the matches before March: a shot on target is worth 0.19 xG, any other shot 0.056.
  From March on it correlates 0.77 with my real xG.
  - Ran Part 2's test again with only the xG column swapped: 0.986, against 0.985 for goals and 0.976 for
    real xG. Disappointing, but the bootstrap says 443 matches can't tell either way (-0.014 to +0.015).
- So I downloaded five more seasons, 2021/22 to 2025/26 (7,378 matches). 2021/22 is only history, the settings
  are chosen on 2022/23 and 2023/24, and 2024/25 and 2025/26 are the test. Each season starts from the
  ratings of the season before.
  - 125 combinations of settings. Best: half goals and half shot-count xG, shrinkage 0.5, half-life 90 days.
  - Problem: on my first grid the best shrinkage and half-life were both on the edge of what I'd tried.
    Widened it. Shrinkage is still on the edge, but 0.5 and 1 are only 0.0002 apart so I left it.
- Test (2,892 matches, log loss): base rates 1.074, goals 0.994, shot counts alone 0.996, mixed 0.989,
  bookmakers 0.971.
  - Mixed beat goals in 99% of bootstrap re-runs, in both seasons and all four leagues. In Part 2 real xG
    only got to 84% on 443 matches, so the bigger test finally gives a clear answer.
  - Shot counts on their own are no better than goals. It's the mix that works.
  - The bookmakers' lead is biggest in August and September (0.037, against 0.010 by February and March) and
    in matches with a promoted team. The model starts every season knowing nothing about transfers.
- `live.py`: fits the ratings on last season and this one, predicts the listed fixtures and keeps a log.
  - `predictions/log.csv` only takes fixtures dated after the day of the run and never changes a row that's
    already there. A DuckDB join scores it against the bookmakers once the results are in.
  - First 3 predictions logged, for Monday's matches. This season replayed so far: 458 matches, 0.970
    against 0.948 for the bookmakers.
- **Change from my specification: a CSV file instead of Supabase.** My spec said the live predictions would
  be stored in a Supabase (Postgres) database. I used a CSV file in the repository instead,
  `predictions/log.csv`, which the GitHub Actions job commits whenever it changes.
  - Why: there's no database, account or password to look after, and the project still runs from a fresh
    clone with nothing to set up. The commit history also shows when each prediction was made, which a
    database row that can be edited later doesn't.
  - What I gave up: a hosted database would cope better if the log got big or if several programs wrote to
    it at once. At about 40 rows a round, written by one job a day, neither is a problem here.
  - SQL is still part of it: DuckDB runs the join that scores the log, straight on the CSV file.
- `api.py` (FastAPI): teams, ratings, fixtures, predict and track record.
  - Bug found while writing the predict endpoint: an unknown team name didn't fail. pandas gives -1 for a
    name it can't find and NumPy reads -1 as "the last one", so a typo would quietly get the last team's
    rating. It raises an error now and the API answers 404.
- `dashboard.py` (Streamlit): coming fixtures next to the bookmakers, a match predictor with the score grid,
  team ratings and the track record. Problem: the ratings chart only labelled every second team until I gave
  every bar a fixed height.
- 40 pytest tests on a made-up league of five teams. One rewrites the results of the last match days and
  checks that no earlier prediction moves.
- Wrote the GitHub Actions job: it runs the tests and the refresh every morning and commits the log if it
  changed. It hasn't run on GitHub yet, it starts once this is pushed.
- Wrote up notebook 03 and updated the README and requirements.
- **More entries for the log.** I started the log in the middle of a round, so only Monday's 3 matches could
  go in the normal way. The 36 matches from Friday to Sunday had kicked off, but Football-Data.co.uk hadn't
  published their results yet (the last result in my data is from 23 November), so the model knew nothing
  about them.
  - Added `python -m football_xg.live --late` for that. A late entry is only allowed if the match has no
    result in my data and is dated after the last result in it.
  - I didn't want this to weaken the log, so a late entry can't hide. Its `logged_on` is the real date, which
    is the day of the match or after it, and the dashboard, the API and the notebook score late entries apart
    from the ones logged in advance. The scheduled job doesn't use `--late`.
  - The log now has 39 predictions: 3 in advance and 36 late, none with a result yet. The first 3 rows are
    untouched, and running it again adds nothing.
- Looked at what's in the log before any results come in. Same favourite as the bookmakers in 38 of the 39,
  and in 18 nothing differs by more than 5 points. Six differ by more than 10: Crystal Palace v Hull (36%
  against 50% for Palace), and big favourites where I'm less sure than the bookmakers, like Real Madrid v
  Alaves (72% against 84%). My first guess was the shrinkage pulling everyone towards the average.
- How many logged matches before the score means anything? Drew logs of different sizes from this season's
  replay. With 39 matches the model would finish ahead of the bookmakers about one time in five by luck alone.
  It takes about 400, which is about ten rounds, before the range of likely gaps stops crossing zero. So the
  first scores won't prove anything either way, and the 2,892-match test stays the number to trust.
- 3 more tests for the late entries (43 now). Updated the dashboard, the API, notebook 03 and the README.
- The weekend's matches are over, but Football-Data.co.uk still hasn't published them (its last result is
  still 23 November), so the log can't be scored yet. Tried to get the scores from other sites to score it
  early, but couldn't fetch them automatically. I'd rather score the log from the same source as everything
  else anyway.
- **The bookmakers' expected goals.** I wanted to compare expected goals with the bookmakers and not only
  result probabilities, but they don't publish any. Their odds contain them though. Wrote
  `implied_expected_goals` in `match_model.py`: for every match it finds the two expected goals whose score
  probabilities come closest to the bookmakers' home, draw, away and over 2.5 (least squares, a Gauss-Newton
  step for all matches at once).
  - Checks: on made-up numbers it gets the expected goals back exactly, it agrees with SciPy's
    `least_squares` on a sample of 40 matches, and it gives the bookmakers' probabilities back to within
    about half a point (a point for the draw). 2,892 matches take a second.
  - On the two test seasons the bookmakers' expected goals miss the real score by 0.872 goals per team per
    match and mine by 0.891. The league average misses by 0.953. Mine and theirs correlate 0.91.
  - Problem: I first read the difference as my numbers being squeezed towards the average, which fitted my
    shrinkage guess from above (when the bookmakers expect one goal more from a team, I expect 0.85 more).
    Grouping the matches showed that's the wrong reading. Where the bookmakers expect 2.3 goals or more from
    a team they say 2.61, I say 2.42 and the teams scored 2.51. But where I'm the one expecting 2.3 or more,
    I say 2.59 and the teams scored 2.35. Each of us overdoes the teams we pick out, and I do it more: teams
    score 0.95 more for every extra goal the bookmakers expect and 0.88 more for every extra goal I expect.
    So my expected goals aren't too cautious, they're noisier.
  - In the 39 logged matches the biggest gaps are big favourites: Real Madrid (2.4 from me, 3.1 from the
    bookmakers), Paris SG (2.0 and 2.7) and Barcelona (2.4 and 3.0). Going by the test, I'd expect the truth
    to land between the two.
- The dashboard and the API now show the bookmakers' expected goals next to mine, and the track record has
  a goals miss for both. This season so far: 0.93 for me and 0.91 for the bookmakers.
- 3 more tests (46 now), and a new part in notebook 03.
- **A first, provisional score for the 36 late predictions.** Football-Data.co.uk still hasn't published the
  weekend, so I looked the 36 full-time scores up by hand (listed on Football Web Pages) and scored the
  predictions outside the project. Nothing was written to the log or the data. The real score still has to
  come from the refresh, and these numbers need checking against it.
  - Log loss: 0.995 for me and 1.008 for the bookmakers (always saying a third each scores 1.099). My
    favourite won 20 of 36, theirs 19.
  - Goals miss per team: 1.04 for me and 1.03 for the bookmakers.
  - It was a round of upsets: 18 away wins, the bookmakers' favourite failed to win 17 times, and 3.4 goals
    a match where we both expected about 3.
  - I'm ahead on log loss, but it doesn't mean anything yet. The gap could be anywhere from 0.08 in my favour
    to 0.05 against, and it comes from one match: Real Madrid 1-2 Alaves, where I gave Alaves 11% and the
    bookmakers 6%. Without that match the bookmakers are ahead by 0.007. Crystal Palace 2-3 Hull went my way
    too (37% against 24%). Brighton 0-1 Newcastle and Elche 2-3 Ath Madrid went theirs.
  - This is the case I worked out before the results: with this many matches the model finishes ahead about
    one time in five by luck. The bookmakers were still closer in 20 of the 36 matches.
  - The six teams the bookmakers expected 2.3 goals or more from scored 3.2 on average, more than they said
    (2.7) and more than I said (2.5). I'd guessed somewhere in between. Six teams is far too few to say more.

**Next:**
- Run the refresh again once the weekend's results are published and check the provisional numbers above
  against the official ones, on the result probabilities and on goals.
- Let the log fill up and compare it with the bookmakers after about ten rounds.
- Get the presentation ready.
