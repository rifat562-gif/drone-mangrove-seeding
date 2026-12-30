# In-flight seed release: vehicle routing with velocity-dependent service points

Code, results, planting layouts from satellite images and test instances for

> R. Ahmed and K. N. Rahman, *Vehicle routing with velocity-dependent service points: lower bounds and a route search with corner costs*.

A drone drops seeds without stopping. The place where it must let go of a seed depends on its own speed and direction and on the
wind, so the points to visit move with the way it flies. The code plans the flights, the order of the targets, the velocity at every
release and the path in between, and computes lower bounds that hold for every speed, direction and steering in the flight model.

The method of the paper has three steps (`routing/cr.py`):

1. shortest routes from HGS-CVRP,
2. a route search that charges for corners as well as for length (`corner.c`). The idea is known from vehicles with a turning radius
   (Medeiros and Urrutia 2010). The cost of a leg is a formula (`price.py`). It needs only the top speed, the acceleration limit,
   the run-in and the slope of the offset, and no instance-specific training,
3. all velocities are optimised freely with the true release points.

All results are computational. No real drone was flown.

| Folder | What is in it |
| --- | --- |
| `routing/` | Planners, lower bounds, experiments (C and Python) |
| `results/` | Raw results of all experiments |
| `real_layouts/` | Ten layouts on a 3 m grid from Sentinel-2 images (metres from the base, east and north). Nobody has planted them |
| `testset/` | 58 test instances, best known plans, and `check.py`, which flies any plan again from its accelerations (needs only numpy) |
| top folder | Seed-fall model, hit model and PX4 simulator scripts used by `routing/` |
| `README_first_version.md` | Notes of an earlier planner. Its numbers are older and are not those of the paper |

## Quick check without building anything

```
cd testset
python check.py
```

## Build and run

Linux, gcc with OpenMP, Python 3. `pip install numpy scipy matplotlib elkai casadi cvxpy clarabel hygese`

```
cd routing
sh build.sh
cp ../results/*.json* .                                  # raw results, also read by the scripts
unzip -o '../results/plans_*.zip'
export PYTHONPATH=..
python cr.py my.jsonl 60 C,100,0                         # one random field: C or N (site), tank, field number. About one minute on 2 cores
python real5.py myreal.jsonl 100 nijhum_dwip_2_precision # one satellite layout
python numbers_text.py                                   # all numbers of the paper from the raw results
```

## Where each result of the paper comes from

| Result | Script | Raw data (`results/`) |
| --- | --- | --- |
| Random fields | `cr.py` (method), `rti.py` (shortest routes), `stop_hgs.py` (stopping drone), `run80.py` (listed velocities only), `samelist2.py` (routes of the method with listed velocities) | `main3.jsonl`, `main.jsonl`, `stop_hgs.jsonl`, `run80.jsonl`, `samelist3.jsonl`, `plans_random.zip` |
| Ways to find the order | `cr.py`, `rti.py`, `full.py` (listed search and joint improvement), `listcmp.py`, `list72.py` | `main3.jsonl`, `main.jsonl`, `rti_test.jsonl`, `full.jsonl`, `final80.jsonl`, `listcmp.jsonl`, `list72.jsonl` |
| Other leg costs: learned table | `LEARNED=1 cr.py ...` (tables: `routing/tab_*.pkl`, made by `cornerdata.py seed12.5 6000`, `cornerdata.py seed6.4 6000` and `cornertab.py`) | `main2.jsonl`, `real4.jsonl` |
| Other leg costs: plain turn penalty (fitted prices: `routing/turnfit_all.json`), turning radius as weight | `TAG=F PRICE=0.36 turntab.py main` and `real`; `TAG=M PRICE=1.5708 turntab.py main` and, with `CAPS=100`, `real` | `turn_mainF.jsonl`, `turn_realF.jsonl`, `turn_mainM.jsonl`, `turn_realM.jsonl` |
| Fit and test of the leg costs, 15 linear offsets | flights: `cornerdata.py lin<kappa> 6000`, `cornerdata.py k<kappa>d<run-in> 3000` for the pairs in `pricefit.py`; then `pricefit.py`, `priceerr.py` | `pricefit.json`, `priceerr.json` |
| Corners between long legs | `lawcheck.py 100 60` | `lawcheck.json` |
| First form of the leg costs, dropped (see the supplement) | | `real5_first.jsonl` |
| Safeguard: the shortest routes of step 1 also get free velocities | part of `cr.py`; `guard.py main`, `guard.py real` and `guard.py rule` apply it to `main3.jsonl`, `real5.jsonl`, `rule5.jsonl` and `fixsum.jsonl`, which were run before it was added | `guard.jsonl` |
| Second solution of every flight | `twice.py` | `twice.json` |
| Both directions of every flight | `dirtest.py out.jsonl 0,1,.. 30,100 cr` | `dirtest3.jsonl` |
| When the shortest order is enough | method: `rule5.py` (reads the shortest routes of `rule2.py` and `rule4.py`); shortest routes with the same computing time: `rule6.py` (ten more runs per case, the best of all twelve counts); plain turn penalty: `rule3.py`, `rule4.py`; run-in against slope: `rule5.py fixsum.jsonl 0,1,2 9 1.6:0,1:.6,.4:1.2,0:1.6` and `rule6.py fix6.jsonl` with the same arguments | `rule5.jsonl`, `rule6.jsonl`, `rule2.jsonl`, `rule4.jsonl`, `rule3.jsonl`, `fixsum.jsonl`, `fix6.jsonl` |
| Planting grids with shifted targets | `shiftgrid.py shift6.jsonl 0,1,2 3,5.2,9 0.1,0.2,0.3,0.5` | `shift6.jsonl` |
| Ten new random fields and six new wide grids that played no part in the choice of the leg costs | `holdout.py`, `widegrid.py widegrid.jsonl` | `holdout.jsonl`, `widegrid.jsonl` |
| Planting grids for the sensors and for a 150 g object from 10, 20 and 40 m: method, shortest routes and a first turn penalty with a coarsely tuned price (field `P`) | `objgrid.py tune h20`, `objgrid.py run h20` (also `h10`, `h40`, `lin`; `VV=10 AA=3 objgrid.py run s25` and `s100` for the sensors) | `objtune.jsonl`, `objgrid.jsonl` |
| The turn penalty of Table 6: prices in steps of 0.05, three runs per price | `objtune2.py tune h20`, `objtune2.py run h20` (other objects as above) | `objtune2.jsonl` (tuning grids), `objstart2.jsonl` (shortest routes there), `objpen2.jsonl` (test grids) |
| Turn penalty with a price for every spacing | `VV=10 AA=3 objspace.py s100`, `objspace.py h10` | `objspace.jsonl` |
| 95% confidence intervals over the 20 random fields | `confint.py` | `confint.json` |
| Number of pieces of constant acceleration per leg | `pieces.py` | `pieces.jsonl` |
| Turn penalty with a tuned price on the dense random fields | `densetune.py tune`, `densetune.py run` | `densetune.jsonl`, `densegrid.jsonl` |
| Independent test of the rule for the order: 20 random cases, two tanks | `ruletest.py ruletest.jsonl` | `ruletest.jsonl` |
| Another run-in than 0.6 s | `runin.py random runin.jsonl 1,0.3,0.6,1.5 100,30` and `runin.py layout runin.jsonl 1 100`; in the PX4 simulator: `fly_run.py`, `an_run.py` | `runin.jsonl`, `sitl_run.jsonl`, `px4_run.json`, `plans_runin.zip` |
| Two circles, two checks of the proof of the guarantee | `ringtest.py`, `proofcheck.py`, `proofcheck2.py` | `ringtest.jsonl` |
| Satellite layouts | `real5.py` (method), `real3.py` (stopping drone, rows, shortest routes, listed search), `rowskip.py` (rows that skip one or two rows) | `real5.jsonl`, `real3.jsonl`, `rowskip.jsonl`, `plans_real_30.zip`, `plans_real_100.zip` |
| Start of the velocity step | `starttest2.py`, `starttest3.py` (whole flights), `starttest.py` (short windows) | `starttest2.jsonl`, `starttest3.jsonl`, `starttest.json` |
| Lower bounds, random fields and one satellite layout | `free3.py table` (about 70 minutes, makes an 865 MB table); prices: `bounds6.py main Chakaria 0,1,..`, `bounds6.py main "Nijhum Dwip" 0,1,..` and `bounds6.py real nijhum_dwip_2_precision` (4.2 GB of memory); final values: `bounds_final.py out.jsonl`, which only evaluates the bound at the saved prices (one minute per field); `supp2.c`, `free2.c`, `free4.c` | `prices.npz`, `bounds9.jsonl` (`flights`: the bound for the least number of flights and for up to three more; `sec`: computing times of `bounds6.py`) |
| Lower bounds, small fields | `small6.py` | `smallb9.jsonl` |
| Would one more flight help? | random fields: `flights` in `bounds9.jsonl` against the plans (`numbers_text.py`); satellite layouts: `moreflights.py moreflights.jsonl` | `moreflights.jsonl` |
| Second computation of the certified leg times from dual values | `dualtab.py table` (about 40 minutes), `dualtab.py base`; `dualtab.c` | `dualtab.jsonl`, `dualbase.jsonl` |
| What makes the bound loose (20 targets) | `fine_cells.py tables` (45 minutes), `fine_cells.py run`, `exactcells.py main`, `exactcells.py small`, `slack20.py`, `exact20b.py`; `supp3.cpp`, `exactcells.cpp`, `sub20.cpp` | `finecells.jsonl`, `exactcells_main.jsonl`, `exactcells_small.jsonl`, `slack20.jsonl`, `exact20.jsonl`, `exact20b.jsonl` |
| Other checks of the bound | `bound_checks.py` (offset error, far targets, cheapest flights), `fwd3.py`, `free3chk.py`, `fwdfine.py`, `exactcells_test.py ./libexactcells_small.so` | |
| Public clustered instances | `golden.py` (needs [HGS-GVRP](https://github.com/biorobotics/HGS-GVRP)) | `gold.jsonl`, `li.jsonl` |
| Fixed points with dynamics (Tsiligirides set 2) | `op_guided3.py`, `op.c`, `dvop/rest10.py` (needs the public instance file) | `op_results.txt` |
| Look-ahead, movement ignored | `la_cont.py seeds`, `la_cont.py sweep`, `VV=10 la_cont.py sensor`, `ignore2.py`, `slope.py` (linear fit of the offset) | `la_cont.jsonl`, `sweep_cont.jsonl`, `sensor_cont.jsonl`, `ignore2.jsonl` |
| Sensors and small fields with the method | `VV=10 AA=3 LAMS=0,0 cr_inst.py out.jsonl 40 sensor_n200_c25_0`, `cr_inst.py out.jsonl 60 chakaria_n20_c10_0` | `crinst2.jsonl` |
| Sensors: shortest routes and listed search with the same computing time | `VV=10 AA=3 sensor_eq.py sensor_eq.jsonl` | `sensor_eq.jsonl` |
| Weight of a hit | `LAMS=11.5,4.8 rti.py` | `lam2.jsonl` |
| Other speeds and accelerations | `sens2.py` | `sens2.jsonl` |
| Size | `cr_size.py` (method), `size2.py` (stopping drone) | `size4.jsonl`, `size2.jsonl` |
| Wrong wind forecast | `mkpol3.py`, `windtest5.py`, `windwhy.py` | `windtest5.json` |
| PX4 simulator | random fields: `mkpol3.py`, `fly_cr.py`, `an_rti.py`; one satellite layout: `mkreal_fly.py chakaria_2_precision`, `fly_real.py`, `an_real.py` | `sitl_speed.jsonl` (key `CR`: the method, `RTI`: shortest routes, `NEW`: listed search with joint improvement), `px4_summary.json`, `sitl_real.jsonl`, `px4_real.json` |
| Best known plans of the test set | `put_cr.py`, `put_real.py`, `bench3.py`, `flipbench.py`, `exact20b.py`, `mkresults.py` | `../testset/solutions` |
| Figures 1, 3, 4, S1, S2, S3, S4 (in this order) | `paperfigs.py 1 4 5 2 S4 S1 6` | |
| Numbers in the text | `numbers_text.py` | |

The plans in the zip files are Python pickles (order, release velocities, leg times, accelerations): `cr_main3_*` the method on the 80
random instances, `rti_main_*` shortest routes, `real_<layout>_<tank>_<planner>` the satellite layouts (`corner` the method, `method`
shortest routes, `lawn` rows, `listed` the listed search), `runin_<field>_<tank>_<run-in>_method` the method with another run-in.

Search results depend on the computer, because the searches are limited by time.

License: MIT.
