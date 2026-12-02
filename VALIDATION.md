# Validation status
## Passed
- All active Python files parse successfully.
- The exact split resolves to 1160 training and 290 validation images; IDs are disjoint.
- 2248 image/mask pairs have recorded decoded-content hashes. Local verification passes. No exact development/test RGB overlap. All 60 CVC-300 records overlap ColonDB (58 distinct RGB contents).
- Recomputed 5-model x 5-dataset x 4-metric means and sample SD agree with the original 60-epoch aggregates within 1e-12.
- ETIS diagnostics reproduce 209 near-zero-Dice observations, 202 also having recall <=0.1, and 19 image IDs empty in all three C2 seeds.
- Author-hosted Res2Net download matches the experiment backbone SHA256 exactly.
- All 15 teacher checkpoint files are copied and hash-verified.
- Budget/target-size plots are regenerated from saved evidence, with no inference.

## Not completed
Fresh GPU inference and a training smoke run could not start because Windows application control blocked PyTorch loading shm.dll (WinError 4551). We did not bypass that policy. Syntax and saved-result checks are NOT a substitute for fresh inference. run_all_evaluations.py and check_predictions.py provide explicit rerun comparisons on an environment where PyTorch loads. Training was not rerun.

## Provenance correction during packaging
An intermediate package assembly mixed an earlier ClinicDB-only correction into 60-epoch evidence. This was fixed by taking A/B/C records exclusively from test_evaluation_60, whose protocol already uses reference masks. Original experiment results and report numbers were not changed. Final results were recomputed and matched as above.
