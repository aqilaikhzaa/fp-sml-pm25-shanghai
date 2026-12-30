# REFORMS checklist

The 32 items of the REFORMS checklist (Kapoor et al., 2024, https://doi.org/10.1126/sciadv.adk3452) in shortened wording. Section, table and figure numbers refer to the project report. 21 items are reported, 9 are partly met and 2 are not met.

| Module | Item | Status | Where reported, or what is missing |
|---|---|---|---|
| Study goals | 1a. Population of the claim | Reported | Abstract; Sections 1.2, 4.9: hourly PM2.5 in Shanghai, tested on 2015 |
| Study goals | 1b. Reason for this population | Partly | Section 1 gives the health motive, but not why Shanghai was chosen over other cities |
| Study goals | 1c. Reason for using ML | Reported | Section 1 |
| Computational reproducibility | 2a. Dataset with link or DOI | Reported | Section 2.1 |
| Computational reproducibility | 2b. Code with link and version | Partly | Link on page 1; no release tag or DOI for the final version |
| Computational reproducibility | 2c. Computing infrastructure | Partly | Section 3.5; three package versions in Colab were not recorded |
| Computational reproducibility | 2d. README with instructions | Reported | Repository |
| Computational reproducibility | 2e. Reproduction script | Partly | run.py rebuilds all tables and figures from stored forecasts; the full retraining chain was not run in one pass |
| Data quality | 3a. Data sources and documentation | Partly | Section 2.1; measuring instruments are not described |
| Data quality | 3b. Sampling frame | Reported | Section 2.1: all hours of 2013–2015 at three sites |
| Data quality | 3c. Why the data suit the task | Partly | Section 2.1; the age of the data is a limitation |
| Data quality | 3d. Outcome variable and statistics | Reported | Section 2.1; Table 2 |
| Data quality | 3e. Sample size | Reported | Sections 2.1, 2.2, 3.1 |
| Data quality | 3f. Missing data | Reported | Section 2.2; Table 2 |
| Data quality | 3g. Representativeness | Not met | It was not shown that three sites represent the whole city, or that 2015 represents today |
| Data preprocessing | 4a. Excluded samples | Reported | Sections 2.1, 2.2, 3.1: years before 2013 and hours without an observation |
| Data preprocessing | 4b. Impossible or corrupt values | Reported | Section 2.2: no impossible values found; large jumps kept |
| Data preprocessing | 4c. Transformations | Reported | Sections 2.2, 3.2, 3.3; Fig. 2; Table 5 |
| Modelling | 5a. Models in detail | Partly | Sections 3.2, 3.3; complete settings only in the repository |
| Modelling | 5b. Choice of model types | Reported | Section 3.2; Table 4 |
| Modelling | 5c. Evaluation method | Reported | Section 3.1; Fig. 2 |
| Modelling | 5d. Model selection | Reported | Section 3.3 |
| Modelling | 5e. Hyperparameter tuning | Reported | Section 3.3; Table 5; ranges with an optimum at the edge were not widened |
| Modelling | 5f. Appropriate baselines | Reported | Section 3.2; Table 6 |
| Data leakage | 6a. Steps use training data only | Partly | Section 3.4; gaps in 2013–2014 were filled from both sides, and the test year had been opened in the first version |
| Data leakage | 6b. Dependence and duplicates | Partly | No duplicate hours; no gap was left between training and test, and overlap with the pretraining data of Chronos-3 is unresolved |
| Data leakage | 6c. Legitimate inputs | Reported | Sections 3.2, 3.4 |
| Metrics and uncertainty | 7a. Metrics and their choice | Reported | Section 3.5 |
| Metrics and uncertainty | 7b. Uncertainty estimates | Reported | Section 3.5; Tables 6 and 8; Fig. 5 |
| Metrics and uncertainty | 7c. Tests and their assumptions | Reported | Sections 3.5, 4.3, 4.9: variance window and stationarity checked, the latter with mixed results |
| Generalisability and limitations | 8a. External validity | Not met | No other city, year or dataset was tested |
| Generalisability and limitations | 8b. Where findings may not hold | Reported | Sections 4.7, 4.9 |
