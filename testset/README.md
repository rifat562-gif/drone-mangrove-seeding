# Moving-drop-point routing: test set

A drone must drop one object on every target. It does not stop. The place where it must let go of the object
depends on how fast and in which direction it is flying, and on the wind, so **the points to visit move with the
way the drone flies**. Find the flights, the order of targets, the speed and direction at every drop, and the path
between drops, so that the whole job ends as soon as possible.

* `instances/` one JSON file per field
* `solutions/` best plan known so far for each field
* `check.py`   checks any plan by flying it again from its accelerations (Python 3 + numpy only)
* `RESULTS.csv` best known scores

```
python check.py                    # checks all plans in solutions/
python check.py my_plan.json       # checks yours
```

## Instances

| name | what | fields |
|---|---|---|
| `chakaria_n300_*`, `nijhum_n300_*` | mangrove seeding, 300 seeds on 145 x 145 m, tank 30 or 100, drop from 5 m | 20 |
| `*_n20_*`, `*_n50_*`, `*_n100_*` | smaller seeding fields, tank 10 | 12 |
| `real_*` | ten layouts on a 3 m grid, from Sentinel-2 images of mudflats (nobody has planted them) at Chakaria (c1, c2) and Nijhum Dwip (n1 to n3), all suitable spots or only the best ones, 194 to 1,156 seeds, tank 30 or 100 | 20 |
| `sensor_n200_*` | 150 g sensors dropped from 30 m, 200 points on 600 x 600 m, 25 per flight | 6 |

Fields of an instance: `targets` (m), `base`, `capacity`, `turnaround` (s per flight), `v_max`, `a_max`,
`run_in` (s flown straight at constant speed before each drop), `weight` (s per lost hit), and three small polynomials.
With x = vx/v_max and y = vy/v_max at the drop:

* landing point = release point + (sum offset_x[k] x^i y^j, sum offset_y[k] x^i y^j), with (i, j) = offset_powers[k]
* chance to hit p = p_hit[0] + p_hit[1] s + p_hit[2] s^2, with s = x^2 + y^2

## Score (seconds, smaller is better)

flight time + turnaround x number of flights + weight x sum over targets of (p at zero speed - p at the drop speed)

## Plan file

```
{"instance": "...", "flights": [{"targets": [order of target numbers],
  "legs": [{"time": seconds, "acc": [[ax, ay], ...]}, ...]}]}
```

Each flight starts at the base at rest. Every leg is a list of equal-length pieces with constant acceleration. After each
leg except the last, the drone flies straight for `run_in` seconds and drops. The last leg returns to the base and stops.

## Notes

The fields are random, except the `real_*` layouts, which come from satellite images and not from a survey on the ground. There is no limit on
the duration of a flight. All other numbers come from a computer model of falling seeds and sensors. The best known plans come from all our own runs (corner search
with free velocities, also with other leg costs, joint improvement, and for 20 targets a nearly complete search) and are not proven to be
optimal. They are up to 0.6% better than the plans behind the tables of the paper. The field `method` of a plan says how it was found.

`test_check.py` gives the checker a dozen broken plans, which it must reject.
