# CISC/CMPE 330 Assignment 4

Tasks 1–14 cover frame registration, single-beam dose factors, beam geometry, beam safety, dose computation and treatment planning for the Gamma Knife coursework model. Distances are in mm.

## Run the verification

Tested with Python 3.9. From the repository root run

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python verify.py
~~~

The suite contains 61 tests. The last command prints both full tables, saves CSV files in `data/` and regenerates the plots in `figures/`.

Task 5 reads [beam_angles.csv](data/beam_angles.csv), exported from the instructor’s workbook `Gamma_Knife_201_Beam_Directions_Longitude_Latitude.xlsx`. It joins Beam angles (ID, ring, slot, beam longitude and latitude) to Source XYZ (inward Cartesian components) by Beam ID. The supplied HTML is illustrative.

## Run one task

Each module prints its own results. Run its matching tests with the command in the second column.

| Task | Tests |
|---|---|
| 1. `python gamma_knife_to_mri_transform.py` | `python -m unittest -v test_gamma_knife_to_mri_transform` |
| 2. `python effective_dose_rate.py` | `python -m unittest -v test_effective_dose_rate` |
| 3. `python dose_absorption_function.py` | `python -m unittest -v test_dose_absorption_function` |
| 4. `python radial_dose_function.py` | `python -m unittest -v test_radial_dose_function` |
| 5. `python beam_directions.py` | `python -m unittest -v test_beam_directions` |
| 6. `python skin_entry_points.py` | `python -m unittest -v test_skin_entry_points` |
| 7. `python beam_safety.py` | `python -m unittest -v test_beam_safety` |
| 8. `python radial_distance.py` | `python -m unittest -v test_radial_distance` |
| 9. `python beam_depth.py` | `python -m unittest -v test_beam_depth` |
| 10. `python point_dose_one_beam.py` | `python -m unittest -v test_point_dose_one_beam` |
| 11. `python point_dose_all_beams.py` | `python -m unittest -v test_point_dose_all_beams` |
| 12–13. `python dose_analysis.py --out initial` | `python -m unittest -v test_dose_computation test_dose_analysis` |
| 14. `python adjust_plan.py --out final` | `python -m unittest -v test_adjust_plan` |

Tasks 3 and 4 share lookup_table.py. Task 6 obtains its input directly from Task 5. Running verify.py also produces the combined report figures. Tasks 7 and 8 use the beams from Task 5, Task 9 uses the entry points from Task 6, and Task 10 combines Tasks 2, 3, 4, 6, 8 and 9. Running beam_safety.py saves the Task 7 ranking in `data/` and its sketch in `figures/`. Task 11 sums Task 10 over the active beams, Tasks 12 and 13 use Task 11, and Task 14 uses Tasks 7, 11, 12 and 13.

### Tasks 11–14 setup

Tasks 11–14 were run with Python 3.13 and [requirements-reproduction.txt](requirements-reproduction.txt) (numpy 2.3.5, matplotlib 3.10.8); with these, all 61 tests pass. Run the planning steps in this order, because `validate_fine.py` reads the plan saved by `adjust_plan.py`:

~~~sh
python -m pip install -r requirements-reproduction.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python point_dose_all_beams.py
python dose_analysis.py --out initial
python adjust_plan.py --out final
python validate_fine.py
~~~

The scripts write to `initial/`, `final/` and `validation/`. The committed results are copies of those outputs: `data/task13_*` and `figures/task13_*` from `initial/`, `data/task14_*` and `figures/task14_*` from `final/`, and `data/task14_fine_validation.csv` from `validation/`. The run logs are in [evidence/tasks11_14](evidence/tasks11_14).

## Basic calculations and outputs

### 1. Gamma Knife to MRI transform

Marker A2 lies `80.28 / 120 = 0.669` of the way along its diagonal rod. Its frame height is `60 − 120 × 0.669 = −20.28 mm`. Fitting the three diagonal crossings gives the following frame-to-MRI transform, rounded to six decimals.

~~~text
 1.000000  -0.000002   0.000000   0.000086
 0.000002   0.984804  -0.173668  -0.001477
 0.000000   0.173668   0.984804   0.000000
 0.000000   0.000000   0.000000   1.000000
~~~

The rotation about X is **+10.0012°**. The [nine marker crossings](figures/registration.png) have an RMS error of **0.00350 mm**.

### 2. Effective dose rate

After 2.1 years, a single source with a 5.27-year half-life gives

$$0.01 \times 2^{-2.1/5.27} = 0.00758656\ \text{Gy/min}.$$

### 3. Dose absorption function (DAF)

The normalized factor rises from 0.5 to 1 over the first 20 mm, then decreases by 0.005 per mm. At 70 mm, `DAF = 1 − 0.005 × (70 − 20) = 0.75`. The [depth table](data/daf.csv) assumes the same slope beyond the plotted range through 200 mm.

### 4. Radial dose function (RDF)

The factor is 1 through 7.5 mm and falls linearly to zero at 22.5 mm. At 15 mm, `RDF = (22.5 − 15) / 15 = 0.5`. The [radial table](data/rdf.csv) includes both half-millimetre breakpoints.

| Depth (mm) | DAF | Radius (mm) | RDF |
|---:|---:|---:|---:|
| 0 | 0.50 | 0 | 1.00 |
| 20 | 1.00 | 7.5 | 1.00 |
| 70 | 0.75 | 15 | 0.50 |
| 120 | 0.50 | 22.5 | 0.00 |

[Compare both profiles with the assignment curves](figures/profiles.png)

### 5. Beam directions

The planning scan uses aligned frames. Convert the workbook’s inward longitude λ and latitude β to `u = (cos β cos λ, cos β sin λ, sin β)`. Use `S = I − 200u` as an exterior point on the line through I = (−30, 60, 0) mm. The 200 mm distance is a computational choice.

The five rings contain **44 + 44 + 39 + 39 + 35 = 201 beams**. Beam 1 has direction (−0.065045, 0.992393, −0.104528). The maximum distance from the computed endpoints to the focus was **5.90 × 10⁻¹⁴ mm**.

### 6. Skin entry points

Substitute `S + tu` into `(x/80)² + (y/100)² + (z/80)² = 1` and take the first forward intersection. For example, at y = 60 and z = 0, a ray approaching from positive X enters at `x = 80√(1 − 0.6²) = 64 mm`.

All **201 beams** entered before reaching the focus. The largest absolute residual in the ellipsoid equation was **3.33 × 10⁻¹⁵**.

[Beam directions and entry coordinates](data/beams.csv) · [3D geometry](figures/geometry.png)

### 7. Beam safety

Each beam is a cylinder of radius r = 15 mm, half the 30 mm PTV diameter, and the OAR is a sphere of radius R = 15 mm at (0, 50, 20) mm. The overlap volume depends only on the distance d from the OAR centre to the beam centerline. Looking along the beam,

$$V(d) = \int_0^R 2\sqrt{R^2 - s^2}\, L(s)\, ds,$$

where L(s) is the arc of the circle of radius s around the OAR centre that lies inside the beam. For a centred beam with r = 9 mm, `V = 4/3 π (15³ − (15² − 9²)^1.5) = 6898.94 mm³`.

**122 beams are safe and 79 are unsafe.** Beams are ranked by overlap volume, safest first. The least unsafe are A27 (2.9 mm³), A36 and B34; the most unsafe, E06, covers 94.7% of the OAR.

[Safety ranking](data/beam_safety.csv) · [Sketch](figures/beam_safety.png)

### 8. Radial distance from beam

For a point P and a beam through S with unit direction u, let `w = P − S`. The radial distance is `‖w − (w·u)u‖`. For example, (3, 4, 10) is `√(3² + 4²) = 5 mm` from a beam along the z axis. Every beam is 0 mm from the isocenter.

### 9. Beam depth from skin

For a beam entering the skin at E, the depth of a point P is `(P − E)·u`. It is positive inside the head, 0 at the skin and negative before the skin. For a beam entering at (0, 0, 80) and travelling down the z axis, (10, 0, 50) is 30 mm deep.

The isocenter lies **27.0–163.2 mm** below the skin across the 201 beams, within the 200 mm DAF table.

### 10. Point dose from one beam

`dose = effective dose rate × time × DAF(depth) × RDF(radial distance)`, or 0 if the beam is blocked or the point is outside the head. For beam 1 at the isocenter for 1 minute, the depth is 155.89 mm, so

$$0.00758656 \times \left(1 - 0.005 \times (155.89 - 20)\right) = 0.002432\ \text{Gy}.$$

### 11. Point dose from all beams

The total dose at a point is the sum of the Task 10 doses from every active beam; blocked beams contribute nothing. With the 122 beams that Task 7 found safe active and the other 79 blocked, one minute of irradiation gives **0.73821490 Gy** at the isocenter.

Hand checks use two beams through the head centre at 0.01 Gy/min for 10 minutes. A beam down the z axis enters at z = 80 mm, so the centre is 80 mm deep, `DAF = 1 − 0.005 × 60 = 0.7`, and the dose is `0.1 × 0.7 = 0.07 Gy`. A beam along the y axis enters at y = 100 mm, so `DAF = 1 − 0.005 × 80 = 0.6` and the dose is 0.06 Gy. With both active the dose is 0.13 Gy, with both blocked 0 Gy, and doubling the time doubles it. For the full set of 122 active beams, the total equals the sum of the 122 single-beam doses.

### 12. Dose computation design

Dose is sampled where the plan is judged: the PTV (a 15 mm sphere at the isocenter) and the OAR (a 15 mm sphere at (0, 50, 20) mm), each as a volume grid plus points on its surface, and the falloff sphere 20 mm beyond the PTV surface (radius 35 mm). Points outside the head get no dose. Each region is sampled at 4, 2, 1 and 0.5 mm, and the result counts as converged when halving the spacing changes every metric by less than 0.1 Gy. The whole head is also sampled at 2 mm (334,861 points) for the 3D dose field and the slices, which covers the surrounding tissue.

To keep this fast, the DAF and RDF tables are built once, and the dose for one minute is computed once per sample point and reused, because changing the irradiation time only scales it. The cost grows from 0.10 s at 4 mm to 4.5 s at 0.5 mm, where the PTV volume alone has 113,081 points, so 4 mm is used for quick checks and 0.5 mm for the final plan.

### 13. Initial plan dose analysis

The initial plan uses the 122 safe beams. The irradiation time is set so the lowest PTV dose at 4 mm spacing is exactly 40 Gy: **102.78 min**.

| Spacing (mm) | PTV min (Gy) | PTV max (Gy) | OAR max (Gy) | Falloff max (Gy) | All limits met |
|---:|---:|---:|---:|---:|:---:|
| 4 | 40.00 | 77.24 | 7.80 | 19.50 | yes |
| 2 | 39.97 | 77.49 | 8.30 | 19.63 | no |
| 1 | 39.94 | 77.49 | 8.38 | 19.63 | no |
| 0.5 | 39.93 | 77.49 | 8.38 | 19.64 | no |

From 1 mm to 0.5 mm every metric changes by less than 0.02 Gy, so the sampling has converged. The OAR (limit 16 Gy) and falloff (limit 20 Gy) are safe, and the whole PTV volume grid receives at least 40 Gy, but finer sampling finds PTV surface points just below 40 Gy, so the initial plan narrowly misses the target goal.

The hottest point is 77.5 Gy at the PTV centre, about 1.9 times the prescription. This follows from the beam profile: at the centre every active beam contributes fully, while at the PTV edge, 15 mm from each beam's axis, the RDF is only 0.5. Lowering it would take smaller beams or several shots, not a different time. The limits are checked only at the sampled points, so the dose between them is not guaranteed; this is why convergence is checked down to 0.5 mm, and the final plan again at 0.25 mm.

[Settings](data/task13_settings.json) · [Convergence](data/task13_convergence.csv) · [Beam mask](data/task13_beam_mask.csv) · [DVH](figures/task13_dvh.png) · [Dose slices](figures/task13_dose_slices.png)

### 14. Adjust plan

The planner first tries changing only the irradiation time, aiming 0.1 Gy above the 40 Gy goal, and unblocks unsafe beams in Task 7's order only if time alone cannot meet all three limits. Time alone was enough: the final plan keeps the same **122 active beams** with **103.22 min** of irradiation, using a 30 mm beam diameter.

| Spacing (mm) | PTV min (Gy) | PTV max (Gy) | OAR max (Gy) | Falloff max (Gy) | All limits met |
|---:|---:|---:|---:|---:|:---:|
| 4 | 40.17 | 77.57 | 7.83 | 19.58 | yes |
| 2 | 40.14 | 77.83 | 8.33 | 19.72 | yes |
| 1 | 40.12 | 77.83 | 8.42 | 19.71 | yes |
| 0.5 | 40.10 | 77.83 | 8.42 | 19.73 | yes |

The PTV receives at least 40 Gy everywhere sampled, the OAR at most 8.42 Gy (limit 16 Gy) and the falloff sphere at most 19.73 Gy (limit 20 Gy). An independent check of the fixed plan at 0.25 mm gives a PTV minimum of 40.10 Gy, an OAR maximum of 8.43 Gy and a falloff maximum of 19.73 Gy, so all limits still hold. The final dose was recomputed directly for the final beam set, not built up from earlier partial sums.

Extra irradiation segments, more isocenters or a different beam diameter were not needed: a single shot meets all three limits, with the OAR maximum about half its 16 Gy limit, so these more costly measures would add complexity without a dosimetric benefit.

**Final plan:** one shot at the isocenter (−30, 60, 0) mm, with a 30 mm beam diameter, 122 active beams and 79 blocked (listed in the beam mask), for 103.22 min at 0.00758656 Gy/min. It covers the whole PTV with at least 40 Gy while keeping the OAR and the 20 mm fall-off well within their limits.

[Plan](data/task14_plan.json) · [Planning history](data/task14_planning_history.csv) · [Beam mask](data/task14_beam_mask.csv) · [Fine validation](data/task14_fine_validation.csv) · [DVH](figures/task14_dvh.png) · [Dose slices](figures/task14_dose_slices.png)
