# Figure 4 comparison

The bottom panel is the reference for the stretched union-cone calculation at unit stretch. It pools triangulations into one spectrum per Hodge number from 1 through 100. The upper panels use the ambient cone and extend to 491. [Figure 4 and Section 4.1](https://arxiv.org/pdf/2103.06812#page=22)

The local sweep used 140 decimal digits and a target of 100 favourable polytopes and ten distinct fair triangulations each. Polytopes were sampled from the downloaded catalogue prefix. All plotted curves use the same mass cutoffs, 2-dex zero-padded Gaussian smoothing, and unit-area normalization. Dashed curves use the geometries available when the case ended.

## Initial five-hour run

The table below records the first pass. The current counts appear under Continuation.

| Hodge number | Polytopes represented | Geometries | Masses inside cutoffs | Peak log₁₀(m/eV) | Peak density per decade | Coverage |
|---:|---:|---:|---:|---:|---:|---|
| 5 | 96/100 | 577 | 2,687 | 13.98 | 0.0426 | Partial |
| 10 | 100/100 | 1,000 | 8,628 | 18.05 | 0.0324 | Complete |
| 15 | 100/100 | 1,000 | 11,116 | 20.01 | 0.0282 | Complete |
| 20 | 100/100 | 1,000 | 13,408 | 24.69 | 0.0345 | Complete |
| 25 | 100/100 | 1,000 | 17,201 | 24.59 | 0.0356 | Complete |
| 30 | 100 polytopes | — | 11,999 | 24.29 | 0.0592 | Sirius mass data |
| 35 | 90/100 | 859 | 16,837 | 24.04 | 0.0386 | Partial |
| 40 | 74/100 | 721 | 14,837 | 24.24 | 0.0428 | Partial |
| 45 | 60/100 | 560 | 11,426 | 24.29 | 0.0479 | Partial |
| 50 | 42/100 | 409 | 9,415 | 24.14 | 0.0482 | Partial |
| 55 | 38/100 | 343 | 8,120 | 24.24 | 0.0521 | Partial |
| 60 | 26/100 | 230 | 5,965 | 24.19 | 0.0529 | Partial |
| 65 | 22/100 | 172 | 4,738 | 24.14 | 0.0542 | Partial |

The calculated peaks for the partial curves from 35 through 65 range from 24.04 to 24.29 in log₁₀(m/eV). The darker cluster in the reference panel peaks visually near 23, around 0.05 per decade. The local curves share the long low-mass tail and the high-mass peak, with differences in peak height and location. The comparison is visual, and the partial coverage at higher Hodge numbers limits the inference. [Figure 4](https://arxiv.org/pdf/2103.06812#page=22)

The five-hour limit interrupted h = 70 before the first geometry. The sweep had not reached 100 or begun backfilling. Each local archive was checked against every saved triangulation checkpoint for its run.

## Continuation

Dashed curves show partial samples. For small Hodge numbers the target is up to ten eligible
triangulations per sampled polytope.

| Hodge number | Polytopes represented | Geometries | Peak log₁₀(m/eV) | Peak density per decade |
|---:|---:|---:|---:|---:|
| 1 | 5 | 5 | 26.25 | 0.2792 |
| 2 | 36 | 48 | 25.10 | 0.1207 |
| 3 | 100 | 221 | 24.04 | 0.0933 |
| 4 | 100 | 313 | 23.89 | 0.0572 |
| 5 | 100 | 621 | 13.98 | 0.0427 |
| 6 | 100 | 909 | 21.98 | 0.0353 |
| 7 | 100 | 978 | 14.48 | 0.0331 |
| 8 | 100 | 991 | 14.18 | 0.0287 |
| 9 | 100 | 982 | 12.67 | 0.0290 |
| 10 | 100 | 1,000 | 19.26 | 0.0281 |
| 11 | 100 | 1,000 | 17.45 | 0.0307 |
| 12 | 100 | 1,000 | 20.17 | 0.0258 |
| 13 | 100 | 1,000 | 18.50 | 0.0266 |
| 14 | 100 | 1,000 | 19.36 | 0.0272 |
| 15 | 100 | 1,000 | 22.58 | 0.0266 |
| 16 | 100 | 1,000 | 21.32 | 0.0309 |
| 17 | 100 | 1,000 | 20.82 | 0.0285 |
| 18 | 100 | 1,000 | 21.62 | 0.0285 |
| 19 | 100 | 1,000 | 24.34 | 0.0282 |
| 20 | 100 | 1,000 | 24.69 | 0.0345 |
| 21 | 100 | 1,000 | 24.49 | 0.0322 |
| 22 | 100 | 1,000 | 24.29 | 0.0344 |
| 23 | 100 | 1,000 | 24.14 | 0.0336 |
| 24 | 100 | 1,000 | 24.54 | 0.0354 |
| 25 | 100 | 1,000 | 24.39 | 0.0359 |
| 26 | 100 | 1,000 | 23.99 | 0.0333 |
| 27 | 100 | 1,000 | 24.19 | 0.0344 |
| 28 | 100 | 1,000 | 24.09 | 0.0356 |
| 29 | 100 | 1,000 | 23.99 | 0.0349 |
| 30 | 100 | 1,000 | 23.84 | 0.0329 |
| 31 | 100 | 1,000 | 23.99 | 0.0371 |
| 32 | 100 | 1,000 | 23.99 | 0.0396 |
| 33 | 100 | 1,000 | 24.14 | 0.0402 |
| 34 | 100 | 1,000 | 24.24 | 0.0418 |
| 35 | 100 | 1,000 | 24.04 | 0.0384 |
| 36 | 100 | 1,000 | 24.39 | 0.0426 |
| 37 | 100 | 1,000 | 24.04 | 0.0420 |
| 38 | 100 | 1,000 | 24.24 | 0.0417 |
| 39 | 100 | 1,000 | 24.09 | 0.0423 |
| 40 | 100 | 1,000 | 24.19 | 0.0420 |
| 41 | 100 | 1,000 | 24.04 | 0.0443 |
| 42 | 100 | 1,000 | 24.14 | 0.0433 |
| 43 | 100 | 1,000 | 24.34 | 0.0497 |
| 44 | 100 | 1,000 | 24.14 | 0.0434 |
| 45 | 100 | 1,000 | 24.24 | 0.0472 |
| 46 | 100 | 1,000 | 24.19 | 0.0462 |
| 47 | 100 | 1,000 | 24.19 | 0.0482 |
| 48 | 100 | 1,000 | 24.19 | 0.0480 |
| 49 | 100 | 1,000 | 24.24 | 0.0505 |
| 50 | 100 | 1,000 | 24.14 | 0.0476 |
| 51 | 100 | 1,000 | 24.19 | 0.0504 |
| 52 | 100 | 1,000 | 24.24 | 0.0487 |
| 53 | 100 | 1,000 | 24.14 | 0.0513 |
| 54 | 100 | 1,000 | 24.24 | 0.0528 |
| 55 | 100 | 1,000 | 24.14 | 0.0509 |
| 56 | 100 | 1,000 | 24.09 | 0.0516 |
| 57 | 100 | 1,000 | 24.14 | 0.0540 |
| 58 | 100 | 1,000 | 24.14 | 0.0541 |
| 59 | 100 | 1,000 | 24.09 | 0.0535 |
| 60 | 100 | 1,000 | 24.19 | 0.0544 |
| 61 | 100 | 1,000 | 24.24 | 0.0547 |
| 62 | 100 | 1,000 | 24.14 | 0.0550 |
| 63 | 100 | 1,000 | 24.14 | 0.0548 |
| 64 | 100 | 1,000 | 24.09 | 0.0551 |
| 65 | 100 | 1,000 | 24.14 | 0.0572 |
| 66 | 100 | 1,000 | 24.14 | 0.0578 |
| 67 | 100 | 1,000 | 24.14 | 0.0573 |
| 68 | 100 | 1,000 | 24.24 | 0.0601 |
| 69 | 100 | 1,000 | 24.04 | 0.0599 |
| 70 | 100 | 1,000 | 24.14 | 0.0591 |
| 71 | 100 | 1,000 | 24.04 | 0.0599 |
| 72 | 100 | 1,000 | 23.94 | 0.0590 |
| 73 | 100 | 1,000 | 23.99 | 0.0607 |
| 74 | 100 | 1,000 | 23.94 | 0.0601 |
| 75 | 100 | 1,000 | 24.04 | 0.0601 |
| 76 | 100 | 1,000 | 23.99 | 0.0597 |
| 77 | 100 | 1,000 | 23.94 | 0.0609 |
| 78 | 100 | 1,000 | 23.89 | 0.0615 |
| 79 | 100 | 1,000 | 23.89 | 0.0634 |
| 80 | 100 | 1,000 | 23.79 | 0.0607 |
| 81 | 100 | 1,000 | 23.94 | 0.0614 |
| 82 | 100 | 1,000 | 23.89 | 0.0624 |
| 83 | 100 | 1,000 | 23.79 | 0.0629 |
| 84 | 100 | 1,000 | 23.79 | 0.0628 |
| 85 | 100 | 1,000 | 23.69 | 0.0626 |
| 86 | 100 | 1,000 | 23.79 | 0.0647 |
| 87 | 100 | 1,000 | 23.69 | 0.0639 |
| 88 | 100 | 1,000 | 23.64 | 0.0643 |
| 89 | 100 | 1,000 | 23.64 | 0.0633 |
| 90 | 100 | 1,000 | 23.74 | 0.0641 |
| 91 | 100 | 1,000 | 23.69 | 0.0643 |
| 92 | 100 | 1,000 | 23.69 | 0.0633 |
| 93 | 100 | 1,000 | 23.69 | 0.0639 |
| 94 | 100 | 1,000 | 23.69 | 0.0657 |
| 95 | 100 | 1,000 | 23.59 | 0.0660 |
| 96 | 100 | 1,000 | 23.59 | 0.0656 |
| 97 | 100 | 1,000 | 23.49 | 0.0656 |
| 98 | 100 | 988 | 23.54 | 0.0646 |
| 99 | 100 | 368 | 23.39 | 0.0625 |
| 100 | 100 | 1,000 | 23.44 | 0.0646 |
