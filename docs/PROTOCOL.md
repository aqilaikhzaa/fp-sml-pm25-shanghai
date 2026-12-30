# Evaluation protocol (version 2)

Written on 30 December 2026, before the second round of tuning was run.

**Predictive question.** Given PM2.5 and weather observed up to hour t, how accurately can hourly PM2.5 in Shanghai be predicted 1 to 168 hours ahead, and for how long is that better than a seasonal average?

**Primary metric.** MAE averaged over eight horizons (1, 2, 6, 12, 24, 48, 72, 168 h). Secondary: RMSE, MASE, RMSSE, skill, interval score, coverage.

**Split.** Train 2013-2014. Validation: four monthly folds, September to December 2014, 112 origins, training strictly before each fold. Test: 2015, 344 origins, 25 h apart. Origins are listed in `configs/split_origins.csv`.

**Tuning budget.** 12 settings for every family that is trained on local data (MSTL + ETS, SARIMAX, LightGBM, N-HiTS), all scored on the same four folds. The setting with the lowest validation MAE is used. LightGBM with weather inherits the setting chosen without weather. The search spaces are in `configs/search_space.json`. The Chronos models are not tuned.

**Seeds.** 42 everywhere. N-HiTS is refitted on the test set-up with five seeds (42 to 46); the mean over seeds is reported, never the best seed.

**Tests.** Diebold-Mariano test on absolute errors, Newey-West variance, Harvey-Leybourne-Newbold correction, Holm correction within each pair of models, 5% level.

## Deviations, recorded openly

1. The 2015 test set had already been opened in version 1 of this study. Version 2 changes the tuning budget because the course guide asks for the same budget for every model. The search spaces were taken from the options in the version 1 code and from common ranges, not from test results.
2. The seasonal climatology benchmark was added after the version 1 test results were known, to answer the lecturer's question "for how many days are the forecasts still accurate?". It has no tuned parameters.
3. The accuracy limit was given a formal definition after the results were known: the end of the last 6-hour block in which a model is significantly better than climatology (DM test with HLN and Holm corrections), provided all earlier blocks are too. A looser count (positive skill without a test) is kept only as a descriptive column.
4. Sensitivity checks (variance bandwidth, Holm over all tests, complete sites, autumn only) were added in an audit after the results were known. They do not select a model.
5. The seasonal ablation of LightGBM uses the test year. It explains results and does not select a model. Its version 1 outcome (weekly terms do not help) was known before version 2, and was deliberately not used to change the search space.
