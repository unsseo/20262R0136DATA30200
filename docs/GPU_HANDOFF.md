# DATA302 GPU handoff

The latest progress and experiment settings are in [the December 5 log](PROGRESS_2026-12-05.md). Use the [Linux setup guide](../reproduce/README.md) to prepare the new GPU machine.

| Saved package | Location |
| --- | --- |
| Current project submission | `submissions/current/` |
| Legacy submission and continuity experiment | `submissions/legacy/` |
| Pre-penalty submission | `submissions/pre-penalty/` |
| Uniform early-mesh submission and diagnostics | `submissions/uniform-early-mesh/` |

The reported legacy leaderboard score was **55.2** overall. The weighted category scores were Object 57.3, Hand 47.3 and Interaction 66.7.

If you transferred `working-cache.tar.gz` from the source machine, extract it from the repository root. It contains feed-forward outputs, the selected optimization reports and the latest uniform early-mesh working files. Use a fresh clone for extraction. The GPU pipeline still needs the six course MP4s and the licensed model files listed in the Linux setup guide. To rerun the uniform early-mesh experiment, extract the input frames with the pipeline and pass a fresh output directory to `reproduce/run_uniform_early_mesh.py`.

Historical experiment scripts that reference `/home/ubuntu/DATA302_legacy_text.*` or `/home/ubuntu/DATA302_pre_penalty.*` need their paths updated on the new machine. The submission ZIPs preserve the result files used by those comparisons. Some historical runs also require experiment-specific intermediate files from the source machine.
