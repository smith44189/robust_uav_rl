# Common-evaluation bridge

Descriptive comparison; historical/current selection rules differ. End policies have no performance-based selection.
Five training seeds per group, 50 shared test targets per scenario. J_user is an unpadded episode sum.

| Group | primary J mean ± seed SD | mission % | failure % | clean J | clean mission % |
|---|---:|---:|---:|---:|---:|
| current/end/clean | 34,594 ± 7,660 | 0.0 | 26.5 | 30,641 | 0.0 |
| current/end/rddpg_dr | 25,336 ± 5,715 | 0.5 | 30.8 | 22,156 | 2.0 |
| current/selected/clean | 25,942 ± 5,781 | 0.0 | 13.3 | 21,230 | 0.0 |
| current/selected/dr_only | 26,871 ± 5,771 | 0.0 | 10.9 | 21,829 | 0.0 |
| current/selected/rarl_dr | 27,407 ± 9,738 | 3.4 | 11.1 | 21,967 | 9.6 |
| current/selected/rddpg_dr | 26,594 ± 6,892 | 6.3 | 25.6 | 22,375 | 12.4 |
| historical/end/clean | 48,392 ± 47,172 | 0.0 | 25.2 | 42,193 | 0.0 |
| historical/end/rddpg_dr | 23,280 ± 4,781 | 4.0 | 7.1 | 18,989 | 12.8 |
| historical/selected/clean | 32,635 ± 4,884 | 0.0 | 13.3 | 27,231 | 0.0 |
| historical/selected/rddpg_dr | 22,124 ± 5,811 | 13.2 | 3.0 | 16,368 | 42.0 |

## Per training seed

| Group | seed | update | J | mission % | failure % | duration s |
|---|---:|---:|---:|---:|---:|---:|
| current/end/clean | 1 | 2000000 | 34,437 | 0.0 | 12.5 | 18.11 |
| current/end/clean | 2 | 2000000 | 26,362 | 0.0 | 21.5 | 17.14 |
| current/end/clean | 3 | 2000000 | 27,798 | 0.0 | 18.0 | 17.17 |
| current/end/clean | 4 | 2000000 | 43,833 | 0.0 | 32.0 | 16.72 |
| current/end/clean | 5 | 2000000 | 40,541 | 0.0 | 48.5 | 14.82 |
| current/end/rddpg_dr | 1 | 2000000 | 18,663 | 0.5 | 3.0 | 19.48 |
| current/end/rddpg_dr | 2 | 2000000 | 28,968 | 0.0 | 100.0 | 0.11 |
| current/end/rddpg_dr | 3 | 2000000 | 23,816 | 2.0 | 28.0 | 14.79 |
| current/end/rddpg_dr | 4 | 2000000 | 22,127 | 0.0 | 15.5 | 17.73 |
| current/end/rddpg_dr | 5 | 2000000 | 33,103 | 0.0 | 7.5 | 18.83 |
| current/selected/clean | 1 | 2000000 | 34,437 | 0.0 | 12.5 | 18.11 |
| current/selected/clean | 2 | 1800000 | 18,703 | 0.0 | 8.0 | 18.50 |
| current/selected/clean | 3 | 1600000 | 24,909 | 0.0 | 22.0 | 16.14 |
| current/selected/clean | 4 | 1900000 | 23,828 | 0.0 | 14.0 | 17.93 |
| current/selected/clean | 5 | 1300000 | 27,836 | 0.0 | 10.0 | 18.61 |
| current/selected/dr_only | 1 | 1500000 | 28,331 | 0.0 | 8.5 | 19.26 |
| current/selected/dr_only | 2 | 1500000 | 25,726 | 0.0 | 10.5 | 18.22 |
| current/selected/dr_only | 3 | 1000000 | 35,355 | 0.0 | 20.0 | 17.90 |
| current/selected/dr_only | 4 | 1300000 | 19,384 | 0.0 | 8.0 | 18.47 |
| current/selected/dr_only | 5 | 1400000 | 25,558 | 0.0 | 7.5 | 18.82 |
| current/selected/rarl_dr | 1 | 900000 | 25,140 | 2.0 | 4.0 | 19.54 |
| current/selected/rarl_dr | 2 | 1800000 | 44,206 | 0.0 | 46.0 | 14.17 |
| current/selected/rarl_dr | 3 | 1100000 | 26,027 | 0.5 | 2.5 | 19.79 |
| current/selected/rarl_dr | 4 | 1000000 | 19,498 | 12.5 | 0.0 | 20.07 |
| current/selected/rarl_dr | 5 | 1000000 | 22,162 | 2.0 | 3.0 | 19.49 |
| current/selected/rddpg_dr | 1 | 1300000 | 18,549 | 0.0 | 0.0 | 20.07 |
| current/selected/rddpg_dr | 2 | 1700000 | 34,184 | 0.0 | 100.0 | 0.47 |
| current/selected/rddpg_dr | 3 | 1600000 | 21,192 | 1.5 | 18.0 | 16.55 |
| current/selected/rddpg_dr | 4 | 800000 | 26,259 | 6.0 | 1.0 | 19.90 |
| current/selected/rddpg_dr | 5 | 1800000 | 32,788 | 24.0 | 9.0 | 19.32 |
| historical/end/clean | 1 | 2000086 | 23,010 | 0.0 | 8.0 | 18.57 |
| historical/end/clean | 2 | 2000585 | 31,414 | 0.0 | 4.0 | 19.41 |
| historical/end/clean | 3 | 2000170 | 27,553 | 0.0 | 10.5 | 18.88 |
| historical/end/clean | 4 | 2000004 | 27,373 | 0.0 | 10.5 | 18.85 |
| historical/end/clean | 5 | 2000068 | 132,607 | 0.0 | 93.0 | 8.22 |
| historical/end/rddpg_dr | 1 | 2000536 | 24,466 | 5.0 | 19.5 | 16.69 |
| historical/end/rddpg_dr | 2 | 2000170 | 25,690 | 0.0 | 5.0 | 19.51 |
| historical/end/rddpg_dr | 3 | 2000355 | 28,885 | 0.5 | 9.0 | 18.37 |
| historical/end/rddpg_dr | 4 | 2000174 | 16,388 | 14.5 | 2.0 | 19.70 |
| historical/end/rddpg_dr | 5 | 2000360 | 20,974 | 0.0 | 0.0 | 20.07 |
| historical/selected/clean | 1 | 1500024 | 35,039 | 0.0 | 8.0 | 19.06 |
| historical/selected/clean | 2 | 1300017 | 39,087 | 0.0 | 22.5 | 17.55 |
| historical/selected/clean | 3 | 2000170 | 27,553 | 0.0 | 10.5 | 18.88 |
| historical/selected/clean | 4 | 1200078 | 33,493 | 0.0 | 20.5 | 17.53 |
| historical/selected/clean | 5 | 1100547 | 28,002 | 0.0 | 5.0 | 19.45 |
| historical/selected/rddpg_dr | 1 | 1200341 | 24,681 | 16.5 | 11.0 | 18.46 |
| historical/selected/rddpg_dr | 2 | 1400038 | 29,968 | 0.5 | 1.0 | 19.89 |
| historical/selected/rddpg_dr | 3 | 1000514 | 23,198 | 9.0 | 1.0 | 19.87 |
| historical/selected/rddpg_dr | 4 | 2000174 | 16,388 | 14.5 | 2.0 | 19.70 |
| historical/selected/rddpg_dr | 5 | 1800105 | 16,384 | 25.5 | 0.0 | 20.07 |
