# Rate tables

The Python simulation uses the 2,934 original scattering tables in `self_interactions/rates/` and the seven `channels_nmax_*.json` manifests. `provenance.json` records the upstream commit, archive digest, conventions and checksum for each table. Their original line endings are significant.

The [generators](../rates/README.md) describe the origin and destination of each dataset. The 15 tables for the Julia comparison are under `julia/figure5/`. The native ten-alpha sweep manifest is a reference for the optional generated bundles. Continued-fraction data are shared by the reference plots and analytical calculations. Their presence does not imply all evolution models use interpolated relativistic rates.

Detector sensitivities, PBH abundance bounds and reference reach tables live under [data](../data). Population histories and checkpoints belong in `runs/`.
