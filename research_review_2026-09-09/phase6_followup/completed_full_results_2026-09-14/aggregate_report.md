# Completed Phase-6 matched experiment results

Main experiment: five independently trained policy seeds, box `(1, 1, 0.3)`, 50 held-out evaluation episodes per scenario and policy seed. Values below are means across policy-seed means; `±` is the sample standard deviation across the five policy seeds.

## Selected checkpoints

| Policy seed | A Clean | B Uniform DR | C RARL eta=0 | D RDDPG eta=2 |
|---:|---:|---:|---:|---:|
| 1 | 2000k | 1500k | 900k | 1300k |
| 2 | 1800k | 1500k | 1800k | 1700k |
| 3 | 1600k | 1000k | 1100k | 1600k |
| 4 | 1900k | 1300k | 1000k | 800k |
| 5 | 1300k | 1400k | 1000k | 1800k |

## Primary-scenario aggregate

### J_user (lower is better)

| Arm | Mean ± SD across policy seeds | Per-seed values |
|---|---:|---|
| A Clean single-Q | 25,942 ± 5,781 | 34,437, 18,703, 24,909, 23,828, 27,836 |
| B Uniform-DR single-Q | 26,871 ± 5,771 | 28,331, 25,726, 35,355, 19,384, 25,558 |
| C RARL (eta=0) | 27,407 ± 9,738 | 25,140, 44,206, 26,027, 19,498, 22,162 |
| D RDDPG (eta=2) | 26,594 ± 6,892 | 18,549, 34,184, 21,192, 26,259, 32,788 |

### Mission success (higher is better)

| Arm | Mean ± SD across policy seeds | Per-seed values |
|---|---:|---|
| A Clean single-Q | 0.000 ± 0.000% | 0.000, 0.000, 0.000, 0.000, 0.000 |
| B Uniform-DR single-Q | 0.000 ± 0.000% | 0.000, 0.000, 0.000, 0.000, 0.000 |
| C RARL (eta=0) | 3.400 ± 5.165% | 2.000, 0.000, 0.500, 12.500, 2.000 |
| D RDDPG (eta=2) | 6.300 ± 10.196% | 0.000, 0.000, 1.500, 6.000, 24.000 |

### Takeoff fraction (higher is better)

| Arm | Mean ± SD across policy seeds | Per-seed values |
|---|---:|---|
| A Clean single-Q | 95.000 ± 3.000% | 98.000, 95.000, 98.000, 92.000, 92.000 |
| B Uniform-DR single-Q | 97.400 ± 3.305% | 99.500, 96.500, 100.000, 92.000, 99.000 |
| C RARL (eta=0) | 97.700 ± 4.117% | 100.000, 90.500, 100.000, 100.000, 98.000 |
| D RDDPG (eta=2) | 83.500 ± 36.616% | 100.000, 18.000, 100.000, 100.000, 99.500 |

### Operational failure: termination or no takeoff (lower is better)

| Arm | Mean ± SD across policy seeds | Per-seed values |
|---|---:|---|
| A Clean single-Q | 13.300 ± 5.381% | 12.500, 8.000, 22.000, 14.000, 10.000 |
| B Uniform-DR single-Q | 10.900 ± 5.213% | 8.500, 10.500, 20.000, 8.000, 7.500 |
| C RARL (eta=0) | 11.100 ± 19.565% | 4.000, 46.000, 2.500, 0.000, 3.000 |
| D RDDPG (eta=2) | 25.600 ± 42.217% | 0.000, 100.000, 18.000, 1.000, 9.000 |

### Mean position error, m (lower is better)

| Arm | Mean ± SD across policy seeds | Per-seed values |
|---|---:|---|
| A Clean single-Q | 2.03 ± 0.26 | 2.36, 1.68, 2.11, 1.87, 2.14 |
| B Uniform-DR single-Q | 1.89 ± 0.13 | 1.80, 1.97, 2.08, 1.79, 1.84 |
| C RARL (eta=0) | 1.85 ± 0.65 | 1.63, 2.99, 1.68, 1.36, 1.63 |
| D RDDPG (eta=2) | 2.37 ± 1.49 | 1.30, 4.99, 2.04, 1.71, 1.81 |

## Scenario detail: J_user / mission success

| Scenario | A Clean single-Q | B Uniform-DR single-Q | C RARL (eta=0) | D RDDPG (eta=2) |
|---|---:|---:|---:|---:|
| clean | 21,230 / 0.0% | 21,829 / 0.0% | 21,967 / 9.6% | 22,375 / 12.4% |
| uniform | 29,161 / 0.0% | 30,601 / 0.0% | 30,555 / 1.6% | 29,060 / 4.8% |
| delayed | 25,808 / 0.0% | 26,862 / 0.0% | 27,795 / 2.0% | 26,748 / 5.2% |
| reverse | 27,571 / 0.0% | 28,191 / 0.0% | 29,309 / 0.4% | 28,194 / 2.8% |
| horizontal | 28,077 / 0.0% | 29,998 / 0.0% | 30,640 / 2.0% | 30,809 / 7.2% |
| vertical_up | 21,621 / 0.0% | 22,122 / 0.0% | 23,294 / 2.8% | 22,780 / 8.0% |
| vertical_down | 22,885 / 0.0% | 21,534 / 0.0% | 21,607 / 10.4% | 22,756 / 10.0% |
| box_half | 22,543 / 0.0% | 24,194 / 0.0% | 24,036 / 4.0% | 24,217 / 11.6% |
| box_double | 47,423 / 0.0% | 52,440 / 0.0% | 52,219 / 0.0% | 46,553 / 0.0% |
| box_isotropic | 31,751 / 0.0% | 33,631 / 0.0% | 35,800 / 0.0% | 32,917 / 0.4% |

## Paired effect decomposition on primary scenarios

Negative J difference is an improvement. Mission-success difference is percentage points.

| Contrast | Mean paired ΔJ (95% t-CI) | J wins / 5 seeds | Mean paired Δsuccess (95% t-CI) | Success wins / ties / losses |
|---|---:|---:|---:|---:|
| B - A | 928 [-8,203, 10,059] | 3/5 | 0.0 pp [0.0, 0.0] | 0/5/0 |
| ↳ per seed | -6,107, 7,024, 10,447, -4,444, -2,277 |  | 0.0, 0.0, 0.0, 0.0, 0.0 |  |
| C - B | 536 [-12,614, 13,686] | 3/5 | 3.4 pp [-3.0, 9.8] | 4/1/0 |
| ↳ per seed | -3,190, 18,479, -9,328, 114, -3,396 |  | 2.0, 0.0, 0.5, 12.5, 2.0 |  |
| D - C | -812 [-11,961, 10,336] | 3/5 | 2.9 pp [-10.8, 16.6] | 2/1/2 |
| ↳ per seed | -6,591, -10,022, -4,835, 6,761, 10,626 |  | -2.0, 0.0, 1.0, -6.5, 22.0 |  |

## Cube `(1, 1, 1)` training ablation (policy seed 1 only)

The held-out direction and target seeds are matched. Legacy-trained policies use `uniform` for the legacy box and `box_isotropic` for the cube. Cube-trained policies use `box_legacy` and `uniform`, respectively.

| Arm | Selected update | Train legacy → test legacy | Train cube → test legacy | Train legacy → test cube | Train cube → test cube |
|---|---:|---:|---:|---:|---:|
| B Uniform-DR single-Q | 1600k | 31,250 | 27,664 | 34,663 | 31,812 |
| C RARL (eta=0) | 1800k | 27,590 | 22,777 | 31,934 | 26,691 |
| D RDDPG (eta=2) | 2000k | 21,921 | 23,096 | 25,111 | 26,505 |

### Cube ablation mission success

| Arm | L→L | C→L | L→C | C→C |
|---|---:|---:|---:|---:|
| B Uniform-DR single-Q | 0.0% | 0.0% | 0.0% | 0.0% |
| C RARL (eta=0) | 2.0% | 6.0% | 0.0% | 0.0% |
| D RDDPG (eta=2) | 0.0% | 0.0% | 0.0% | 0.0% |
