# Clean reproduction, Tasks 11–14
Use Python 3.13 and requirements-reproduction.txt. Original requirements.txt is unchanged. From this folder:
```
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduction.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m unittest discover -v
python point_dose_all_beams.py
python dose_analysis.py --out initial
python adjust_plan.py --out final
python validate_fine.py
```
61 tests passed in 0.604 s. Initial and final metrics reproduced. Original final run timed out during exports after saving plan, history and point CSVs; remaining plots and head array were regenerated separately using the saved plan. Fine validation also timed out after writing metrics and DVH; slice generation was completed separately. Final DVH inherited initial title; see validation/dvh.png for fine DVH (may retain inherited title). Fine sampling 0.25 mm is critical regions only; head array 2 mm, fine slices 1 mm. No clinical or continuous-space guarantee. No shared source modifications. See review/README.txt. All logs are from this environment, not the user's Mac.
