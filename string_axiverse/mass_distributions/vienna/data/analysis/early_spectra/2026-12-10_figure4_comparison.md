# Figure 4 comparison

The bottom panel is the reference for the stretched union-cone calculation at unit stretch. It pools triangulations into one spectrum per Hodge number from 1 through 100. The upper panels use the ambient cone and extend to 491. [Figure 4 and Section 4.1](https://arxiv.org/pdf/2103.06812#page=22)

The local sweep used 140 decimal digits and a target of 100 favourable polytopes and ten distinct fair triangulations each. Polytopes were sampled from the downloaded catalogue prefix. All plotted curves use the same mass cutoffs, 2-dex zero-padded Gaussian smoothing, and unit-area normalization. Dashed curves use the geometries available when the case ended.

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

Counts below reflect the latest checkpointed pass. Dashed curves on the plot mark partial samples.
For h = 5, the target is ten or all eligible triangulations per polytope, whichever is fewer. The enumeration certifies 621 eligible slots under this cap.

| Hodge number | Polytopes represented | Geometries | Peak log₁₀(m/eV) | Peak density per decade |
|---:|---:|---:|---:|---:|
| 1 | 5 | 5 | 26.25 | 0.2792 |
| 2 | 36 | 48 | 25.10 | 0.1207 |
| 3 | 100 | 221 | 24.04 | 0.0933 |
| 4 | 100 | 313 | 23.89 | 0.0572 |
| 5 | 100 | 621 | 13.98 | 0.0427 |
| 6 | 99 | 901 | 22.03 | 0.0354 |
| 7 | 100 | 977 | 14.48 | 0.0331 |
| 8 | 99 | 990 | 14.18 | 0.0287 |
| 9 | 98 | 980 | 12.72 | 0.0289 |
| 10 | 100 | 1,000 | 18.05 | 0.0324 |
| 11 | 100 | 1,000 | 17.45 | 0.0307 |
| 12 | 100 | 1,000 | 20.17 | 0.0258 |
| 13 | 100 | 1,000 | 18.50 | 0.0266 |
| 14 | 100 | 1,000 | 19.36 | 0.0272 |
| 15 | 100 | 1,000 | 20.01 | 0.0282 |
| 16 | 100 | 1,000 | 21.32 | 0.0309 |
| 17 | 100 | 1,000 | 20.82 | 0.0285 |
| 18 | 100 | 1,000 | 21.62 | 0.0285 |
| 19 | 100 | 1,000 | 24.34 | 0.0282 |
| 20 | 100 | 1,000 | 24.69 | 0.0345 |
| 21 | 100 | 1,000 | 24.49 | 0.0322 |
| 22 | 100 | 1,000 | 24.29 | 0.0344 |
| 23 | 100 | 1,000 | 24.14 | 0.0336 |
| 24 | 100 | 1,000 | 24.54 | 0.0354 |
| 25 | 100 | 1,000 | 24.59 | 0.0356 |
| 26 | 100 | 1,000 | 23.99 | 0.0333 |
| 27 | 100 | 1,000 | 24.19 | 0.0344 |
| 28 | 100 | 1,000 | 24.09 | 0.0356 |
| 29 | 100 | 1,000 | 23.99 | 0.0349 |
| 30 | 100 | — | 24.29 | 0.0592 |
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
| 45 | 100 | 1,000 | 24.24 | 0.0472 |
| 50 | 100 | 1,000 | 24.14 | 0.0476 |
| 55 | 100 | 1,000 | 24.14 | 0.0509 |
| 60 | 100 | 1,000 | 24.19 | 0.0544 |
| 65 | 100 | 1,000 | 24.14 | 0.0572 |
| 70 | 100 | 986 | 24.14 | 0.0590 |
| 75 | 100 | 970 | 24.04 | 0.0599 |
| 80 | 95 | 859 | 23.84 | 0.0600 |
| 85 | 82 | 648 | 23.74 | 0.0609 |
