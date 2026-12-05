# In-flight release route planning for precision drone seeding of mangroves

Code and data for the paper by Rifat Ahmed and Kazi Naimur Rahman (submitted to Computers and Electronics in Agriculture).

Python 3. Install: `pip install numpy scipy matplotlib pandas elkai cvxpy clarabel pymavlink requests`
(fetch_sites.py also needs `pystac-client rasterio`; GLNS needs Julia.)

## Data note

TPXO10-atlas v2 tide data are not included: Oregon State University shares the model on request
(free for academic use). Request access, then run fetch_tpxo.py to make site_images/tpxo_sites.npz.
EOT20 (open access) is included. The raw PX4 flight logs (sitl_logs/, about 2 GB) are not included;
the per-drop results are in sitl_offboard_cache*.jsonl.
The four large Sentinel-2 images (site_images/*_low_tide.npz and *_high_tide.npz, 10 to 17 MB each)
may be missing from GitHub because of its upload limits; they are in the Zenodo archive of this
repository, and fetch_sites.py downloads them again from the free Sentinel-2 archive.

## Big change on 4 Dec 2026: physically consistent flight times

The PX4 simulator showed that the old time model was too optimistic. It treated each turn as a
time cost but ignored the space the drone needs to turn. For the same route, the true flight time
was about 57% longer than the old model said (results_old_model/ keeps the old numbers).

Now every leg uses the true minimum time of a point mass with |acceleration| <= 3 m/s^2 and
|speed| <= 5 m/s (the PX4 defaults), from one release pose (position, 5 m/s along the release
heading) to the next. The planner optimises routes with these times. All results below use it.

| File | What it does |
| --- | --- |
| pmm.py | Minimum-time legs: convex (SOCP) feasibility check plus a search over the duration, solved once in normalised units and stored as pmm_table.npz (12 heading changes x 71 distances x 45 bearings, about 35 min to build). `python pmm.py --check` tests the table against direct solves. |
| check_route_legs.py | Re-solves every leg of optimised routes exactly and compares with the table (route_leg_check.csv). The optimiser cannot exploit table errors: largest underestimate 0.04 s per leg, totals within +0.1% to +0.9% (slightly conservative). |
| planner_v2.py, planner_v3.py, planner_best.py | Now use pmm leg times by default (`cfg["model"] = "old"` gives the old model). Stop-and-drop (STOP-IDEAL) also uses exact rest-to-rest legs plus a 1.8 s hover hold. |

Two things in pmm.py worth knowing for the paper:
- Feasibility is not monotone in the leg duration (a short leg can be flown fast, or only much later
  with a loop). Plain bisection then finds the slow answer, so the search scans up from the lower
  bound first.
- The minimum time really does jump in places, so table cells that straddle a jump use the
  largest corner value instead of interpolating.

## PX4 simulator check (sitl_fly.py, sitl_validate.py)

PX4 v1.18.0 SITL with its built-in SIH quadcopter (no Gazebo), default PX4 controller and limits,
constant wind at 5 m height (Chakaria 4.7 m/s, Nijhum Dwip 6.7 m/s), drag 0.3 N per m/s.
Run at 5x real time; one sortie flown at 1x gave the same release error (sitl_speedcheck.json).

| Output | What it shows |
| --- | --- |
| sitl_summary.csv, fig_sitl.png, sitl_offboard_cache.jsonl | Field 0, tank 30, both sites, all sorties of BEST, ALNS (old), FLY-NN and STOP-IDEAL: 80 sorties, 2,400 drops |
| results_old_model/sitl_mission_mode_pilot.txt | Standard PX4 waypoint missions cannot do in-flight release: the drone slows near each waypoint and misses by 1.5 to 4 m |

How it works: the planned route becomes a minimum-time trajectory (TrajBuilder), PX4 follows it in
OFFBOARD mode (position, velocity and acceleration sent at 50 Hz). The seed is released when the
landing point predicted from the drone's actual position and velocity is closest to the target.
GNSS error, gusts, wind estimate error and timing jitter are then added as in the model.

Results (field 0, tank 30):
- Flight time: model within 1% of the flown trajectories.
- Drone 0.5 m (median) from the planned path at release; release error 0.13 m median.
- Hit rate: about 0.70 in flight (model 0.76), 0.78 for stop-and-drop (model 0.79).
- Seeds on target per hour, Chakaria / Nijhum Dwip: BEST 252 / 242, ideal stop-and-drop
  229 / 216, FLY-NN 190 / 179.
- Releasing on a fixed timer instead of from the actual state drops the in-flight hit rate to about 0.52.

Drag check (sitl_drag_sensitivity.csv; `python sitl_validate.py --drag K` flies BEST and STOP-IDEAL
on field 0 at both sites; caches sitl_offboard_cache_drag*.jsonl). Seeds on target per hour,
BEST relative to ideal stop-and-drop, Chakaria / Nijhum Dwip:
- drag 0.15: 1.06 / 1.07
- drag 0.3 (main runs): 1.10 / 1.12
- drag 0.5: 1.01 / 1.05
BEST stays ahead at every drag value, but with high drag the default PX4 controller follows the
path less closely (0.8 m instead of 0.5 m at the drop), so the in-flight hit rate falls and the lead
shrinks. A drag or wind feed-forward in the controller would recover it (future work).

Tried fixes for the high-drag case (4 extra runs on field 0, 5 Dec 2026; caches
sitl_offboard_cache_drag*_ff*.jsonl and *_appr5.jsonl):
- A. Drag and wind feed-forward (extra acceleration k/m x (v - estimated wind), wind error 0.5 m/s):
  the drone stays closer to the planned position (0.57 -> 0.37 m) but its SPEED at the drop gets
  worse (0.35 -> 0.54 m/s off), and where a seed lands depends mostly on speed. Net: in-flight hit
  rate falls (0.70 -> 0.62 at drag 0.3); BEST vs stop-and-drop 0.98 to 1.03. Not used.
- B. Longer straight run before each drop (5 m instead of 3 m): slightly better hit rate at drag 0.5
  (0.585 -> 0.602) but more flight time, so no net gain. Not used.
- Conclusion for the paper: the remaining loss comes from how well a standard controller matches
  speed right after fast turns. The principled fix is smooth (jerk-limited) trajectories; left as
  future work. Main results keep the original setup (no feed-forward, 3 m approach).

To run it yourself you need Linux or WSL2 (Ubuntu): build PX4 (`make px4_sitl_default`), start it with
`PX4_SIM_MODEL=sihsim_quadx PX4_SIM_SPEED_FACTOR=5 ./bin/px4 -d`, then
`python sitl_validate.py --offboard 0` and `python sitl_validate.py --analyse`.

## Statistics for the paper (experiments.py)

| Command | Output | What it shows |
| --- | --- | --- |
| `python experiments.py --best` | fig_fields_best.png, exp_fields_best.csv, exp_summary_best.csv | 20 random fields x 2 sites x 2 tanks (80 runs): seeds on target per hour vs ideal stop-and-drop, 95% CI, Wilcoxon tests. Each finished run is saved at once in exp_A_cache_best.jsonl, so a stopped run continues where it stopped. |
| `python experiments.py --bc` | fig_gaps.png, exp_gaps.csv, fig_sensitivity.png, exp_sensitivity.csv | Gap to the exact optimum (Held-Karp, 8 to 16 sites) and sensitivity (acceleration, speed, release jitter, hover settle, battery swap, wind) |
| `python experiments.py --figures-only` | | Redraws figures |

Use `--workers 1` or `--workers 2` on a PC with little memory.

Main result (exp_summary_best.csv; mean of 20 fields of 300 seeds; seeds on target per hour, model):

| Site, tank | Lee stop (12 s) | Ideal stop-and-drop | FLY-NN | ALNS (old) | BEST |
| --- | --- | --- | --- | --- | --- |
| Chakaria, 30 | 104 | 234 | 211 | 265 | 278 |
| Chakaria, 100 | 139 | 409 | 349 | 524 | 572 |
| Nijhum Dwip, 30 | 49 | 222 | 199 | 250 | 262 |
| Nijhum Dwip, 100 | 66 | 389 | 329 | 493 | 538 |

- BEST beats ideal stop-and-drop on 80 of 80 runs (1.18x to 1.40x; Wilcoxon p = 1.9e-6 in each case)
  and the old ALNS planner on 80 of 80 (10.9% to 12.8% less flight).
- FLY-NN (in-flight release without planning) is below ideal stop-and-drop on all 80 runs (0.85x to 0.91x).
  In-flight release only pays off with planning.
- Flight time per field: BEST 19.8 min (tank 30) and 15.2 min (tank 100); ideal stop-and-drop 31.2 and 26.0.
- Planning time per field: about 43 s (tank 30) and 155 s (tank 100). Full run 75 min on 2 cores.

Gap to the exact optimum (mean over 10 instances): BEST 0.00% (8 and 11 sites), 0.07% (14), 0.13% (16);
FLY-NN 23% to 45%.

Sensitivity (tank 30, seeds on target per hour relative to ideal stop-and-drop; default 1.18):
BEST stays above stop-and-drop for every setting except release timing jitter of 0.1 s (0.77).
Jitter of 0.05 s still gives 1.04. FLY-NN is below stop-and-drop almost everywhere.

Lee et al. mission replica (27 seeds on a 3 m grid, lee_replica_results.csv), seconds per seed:
Lee as flown 14.4 (measured), Lee's in-flight target 2.0 (stated), ideal stop-and-drop 4.23,
FLY-NN serpentine 2.11, BEST 1.44.

## Published baseline: GLNS (exp_glns.py, glns_bridge.py)

GLNS (Smith and Imeson, Computers & Operations Research 2017) is a leading published solver for
the generalised TSP. glns_bridge.py writes our pose problem as an asymmetric GTSP file and runs the
original Julia code unchanged (Julia from conda-forge, GLNS.jl from GitHub; set JULIA and GLNS_SRC).

| Output | What it shows |
| --- | --- |
| exp_glns_fields.csv | 20 fields x 2 sites at tank 30 and 10 fields x 2 sites at tank 100: every sortie of BEST's partition re-solved by GLNS, so only the routing solver differs |
| exp_glns_gaps.csv | GLNS on the 40 Held-Karp instances |

Results:
- Tank 30 (30-seed sorties): GLNS default mode equals BEST's routing (difference 0.00% and 0.04%,
  not significant). GLNS slow mode is 0.16% shorter (significant but tiny) for about the same time.
- Tank 100 (100-seed sorties): GLNS default is 2.7% longer than BEST on all 20 fields (p = 0.002).
  Slow mode was not run here (about 2 minutes per sortie).
- Small instances: GLNS reaches the exact optimum (slow mode on all 40; default within 0.2%).

So the contribution is not a better general GTSP solver. It is the new problem (in-flight release
as a pose GTSP with physically consistent leg times and seed-fall release offsets), the way the field
is split into sorties, and the PX4 validation. Any strong GTSP solver can sit inside the planner.

## Real planting areas (fetch_sites.py, process_sites.py)

fetch_sites.py (run on a normal PC) downloads free Sentinel-2 images (Element84 Earth Search):
113 clear images at Chakaria and 53 at Nijhum Dwip (dry seasons 2023 to 2026) plus a low- and
high-tide image per site (folder site_images/).

process_sites.py maps:
- flooding frequency: share of clear images in which a 10 m pixel is water. Sentinel-2 passes at a
  fixed clock time, which samples the tide at random phases, so this estimates how much of the time
  a spot is under water (a height proxy);
- intertidal mudflat: flooded in 5% to 95% of images, not vegetated (NDVI <= 0.3);
- suitable: intertidal and flooded 10% to 50% of the time (upper half of the tidal frame, above
  mean sea level, where mangroves grow).

Chakaria's coast is mostly shrimp ponds and salt pans, which fill and drain by hand and look like
mudflat. There the search is limited to a hand-traced outline of the active channel belt at the
Moheshkhali channel mouth (CHAKARIA_BELT in the code). Nijhum Dwip's flats face the open estuary.

Blocks: the 100 m x 100 m windows with the most suitable mudflat (2 at Chakaria, on the char at the
channel fork; 3 at Nijhum Dwip, on tidal flats with creeks). Take-off point: the nearest dry ground.
Two seed layouts per block: "grid" (every 3 m point on suitable mudflat, as Lee et al.) and
"precision" (only points in the best height band, flooded 20% to 40%, giving irregular patches).
Wind from the south-west monsoon. Tank 30.

| Output | What it shows |
| --- | --- |
| fig_real_blocks.png | Site maps with suitable mudflat and blocks, and the seed spots in each block |
| fig_real_results.png, real_results.csv | Seeds on target per hour for each block, layout and method |
| real_blocks.csv | Block size, take-off point (longitude, latitude), distance, flooding |
| real_block_*.npy | Seed coordinates (metres from the take-off point) |

Results (10 real layouts, seeds on target per hour relative to ideal stop-and-drop):
- BEST 1.19x to 1.32x on every layout; Lee-style stopping (12 s per seed) is 3x to 6x slower than BEST.
- Against a hand-programmed lawnmower (serpentine rows with the best headings), BEST is 1.01x to 1.32x
  on 8 layouts and 1% slower on the 2 layouts of Chakaria block 1, a nearly full regular grid,
  where rows are already close to optimal.
- Against FLY-NN, BEST is 1.01x to 1.17x.

## Real tides: TPXO10-atlas v2, checked with EOT20 (tides_tpxo.py, fetch_tpxo.py, fetch_eot20.py)

TPXO10-atlas v2 (Egbert and Erofeeva, Oregon State; access granted 5 Dec 2026) and EOT20 (DGFI-TUM,
open access) were cut to the two sites on the user's PC (site_images/tpxo_sites.npz,
eot20_sites.npz). Tides are predicted with pyTMD (OTIS nodal corrections). Summary: tide_tpxo_summary.csv.

| | Chakaria | Nijhum Dwip |
| --- | --- | --- |
| TPXO mean daily range | 2.58 m | 2.14 m |
| TPXO spring / neap range | 3.87 / 1.33 m | 3.18 / 1.11 m |
| EOT20 mean daily range | 2.35 m | 2.25 m |
| TPXO vs EOT20 tide series, 2024 to 2025 | r = 0.985, RMS difference 0.16 m | r = 0.987, RMS difference 0.13 m |
| Nearest TPXO ocean cell to the blocks | 11.5 km (channel not resolved) | 2.0 km |

- The two models agree closely, so the tide numbers are solid.
- Sentinel-2 samples the tide fairly at Nijhum Dwip (images are spread evenly over tide levels,
  KS test p = 0.40), which supports using flooding frequency as "share of time under water".
  At Chakaria the images lean slightly toward higher tides (mean tide percentile 0.56, p = 0.002),
  so flooding there is slightly overestimated; the nearest model cell is also 11.5 km out at sea.
- Tide experiment rerun with the TPXO ranges (planner_v3.py; tide_results.csv, tide_results.png;
  old placeholder results in results_old_model/): on a 2,000-site field with one drone, our planner
  seeds every seedable site at mean, spring and neap tide. Lee-style stopping misses 25% to 48% with
  the 30-seed tank, FLY-NN misses up to 16% at spring tide, ideal stop-and-drop up to 3%.

## Checks against published measurements (validation_published.csv)

- Agrees, independent of calibration: in-flight time per seed on Lee et al.'s 27-seed grid, 2.11 s
  (no planning) and 1.44 s (BEST), against the authors' own estimate of about 2 s.
- Used only for calibration: Lee's 14.4 s per seed stop-and-drop and 0.66 m 95% drop radius at 5 m.
- Does not fully agree: Lee's hover drops show a constant offset of 0.40 to 0.61 m at 4 to 5 m and
  1.22 m at 10 m; our physics gives only 0.03 to 0.30 m from wind. So real systems have extra
  systematic errors (positioning bias, downwash) that the model leaves out. Adding a constant
  0.2 to 0.6 m bias to every method lowers all hit rates but leaves the ratio in-flight/stop at
  0.96 to 1.00, so the comparison and the planner's relative gain do not change.
- Propagule mass: measured 3.07 +- 0.10 g (Van der Stocken et al. 2015); we assumed 3.28 g.

## Real PX4 flights vs our simulator (fetch_px4logs.py, px4_real_tracking.csv)

40 public real multicopter logs (PX4 Flight Review, auto mission or offboard, flying at 3 to 8 m/s)
were measured on the user's PC with the same code as our simulator logs. 21 used old firmware
(before v1.12), where the logged setpoint runs about 1 s ahead of the drone (position error equal to
speed x 1.05 s), so only the 19 flights with v1.12 to v1.17 are used.

| Median over flights | Real PX4 (19 flights, IQR in brackets) | Our PX4 simulator |
| --- | --- | --- |
| Position error | 0.38 m (0.14 to 1.39) | 0.54 m |
| Speed error | 0.30 m/s (0.17 to 1.06) | 0.51 m/s |
| Straight flight: position / speed | 0.22 m / 0.17 m/s | 0.44 m / 0.20 m/s |
| Manoeuvres: position / speed | 0.38 m / 0.43 m/s | 0.57 m / 0.64 m/s |

Our simulated drone follows its path a little worse than the typical real drone, but inside the real
range. So the simulator results are, if anything, slightly pessimistic for in-flight release.
Caveats: real flights mostly follow PX4's smooth mission paths (ours are sharper minimum-time
paths), and their wind is unknown.

## Other files

| File | What it does |
| --- | --- |
| seeding_sim.py | Seed fall physics and hit model |
| planner_best.py | Final planner: wedge (sweep) or nearest-neighbour sorties, GLKH (Noon-Bean + LKH) per sortie, exact DP headings |
| planner_v2.py | ALNS planner ("ALNS (old)" in figures), DP over headings, GLKH, leg costs |
| planner_v3.py | Sites, payloads, tide windows, Lee replica |
| fetch_wind.py | Real ERA5 wind (run on your own PC) |
| results_old_model/ | All results from the old time model, kept for the record |
| planner.py, sensitivity.py | First versions, kept as history |

Tides (planner_v3.py; tide_results.csv and tide_results.png, rerun with the new model): a 2,000-site
field, one drone, one tide cycle. The planner and ideal stop-and-drop seed every seedable site.
Lee-style stopping (12 s per seed) seeds 54% to 99%, and FLY-NN with the 30-seed tank misses up to 15%
at spring tide. Tides rarely limit a well-planned single drone, so they stay a side section.
TPXO tide data will replace the placeholder tidal ranges.


## Trying to close the model vs simulator gap (smooth paths and others)

Why the gap shrinks: flight time in the simulator matches the model within 1%, so the routes are fine.
The loss is all in the hit rate. At the release moment the drone drifts slightly sideways (median
release miss 0.13 m, almost all of it sideways, 0.12 m, vs 0.03 m along the track). This lowers the
in-flight hit rate from 0.76 (model) to 0.70. Stop-and-drop hovers, so it hardly loses anything.
With a perfect release the simulator ratio would be about 1.20, the same as the model.

What we tried (sitl_improvement_tests.csv, quick_test.py, summarise_cache.py):
- Smooth (jerk-limited) paths: TrajBuilder(smooth=(w1, w2)) averages the whole trajectory over a moving
  window. This keeps speed and acceleration inside the limits and adds only w1 + w2 seconds per sortie.
  With 0.3 + 0.3 s: Chakaria +0.8%, Nijhum Dwip -2.5% on the same sorties, so no real gain. Wider
  windows follow the plan more closely (0.23 m vs 0.53 m) but bend the straight release line, so the
  miss gets worse (0.21 to 0.28 m).
- Live sideways aiming (sitl_fly.fly_traj(aim=...)): shift the set-point sideways by the predicted
  landing error. The drone over-reacts; misses got worse at every gain tried.
- Stiffer or softer PX4 position gains: both worse.

Conclusion: with the default PX4 controller the simulator result stays at 1.10 to 1.12. The limit is
the drone's own sideways speed wobble at release, not the route. Real PX4 drones track better than our
simulator (see the real flight log section), so a real drone should land somewhere between the
simulator (1.10) and the model (1.18 to 1.40).

## Fairer stop-and-drop baseline (5 Dec 2026)

STOP-IDEAL now gets the same planning effort as BEST (experiments.stop_ideal): the same candidate
sortie partitions (nearest-neighbour chunks and three wedge cuts), each sortie ordered by LKH on the
exact minimum-time rest-to-rest leg times, and the partition with the least flight + turnaround time
kept. This cut STOP-IDEAL's flight time by about 5% (tank 30) and 8% (tank 100) against its old
nearest-neighbour route, so every ratio to STOP-IDEAL went down a little.

- 80 random fields (exp_summary_best.csv, exp_fields_best.csv, fig_fields_best.png): BEST vs STOP-IDEAL
  1.16 / 1.32 (Chakaria, tank 30 / 100) and 1.15 / 1.31 (Nijhum Dwip); per field 1.14 to 1.35; 80 of 80.
- Sensitivity (exp_sensitivity.csv): rescaled exactly with the new STOP-IDEAL times (same hit model).
- Real blocks (real_results.csv): BEST vs STOP-IDEAL 1.17 to 1.32.
- Lee replica: STOP-IDEAL 4.09 s per seed (was 4.23).
- PX4: STOP-IDEAL re-flown with its planned routes (sitl_offboard_cache_stopopt*.jsonl; merged main
  cache sitl_offboard_cache_final.jsonl).
- Old numbers are kept in results_old_model/*_stopNN.csv.

## Extra sensitivity (reviewer checks, 5 Dec 2026)

build_D_tables.py builds leg-time tables for other numbers of headings (pmm_table_D8/16/24.npz,
reusing rows already solved). sens_extra.py runs Chakaria, tank 30, fields 0 to 2, BEST vs STOP-IDEAL
(exp_sensitivity_extra.csv). Seeds on target per hour relative to STOP-IDEAL:

| Setting | Gain |
| --- | --- |
| D = 8 / 12 / 16 / 24 headings | 1.15 / 1.16 / 1.18 / 1.20 (flight 20.5 to 18.2 min per field) |
| Seed drag coefficient 0.3 / 1.0 (default 0.47) | 1.18 / 1.14 |
| Hit radius 1.0 m (default 0.5 m) | 1.20 |

fig_graphical_abstract.py draws graphical_abstract.png.
