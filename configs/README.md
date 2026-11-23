# Configuration provenance

- `diffusion_training_args.json`: actual B2D July 8 training args; machine paths
  changed to relative paths. This is a reference for the upstream trainer, not
  a scene pipeline configuration.
- `diffusion_normalization.json`: current privileged-only DP normalization file.
  Exact agreement with a specific paper checkpoint remains to be confirmed.
- `instructdriver_sft.yaml`: actual LlamaFactory baseline settings with portable
  model/data/output paths; see custom trainer patch status in source selection.

For the paper's v0.0.3 preprocessing, explicitly pass `--legacy-map-repairs`.
For offline raster compatibility, also use `--stationary-policy full_log` and
`--include-targets`. Inference must use its observed-data policy and an explicit
planned route.
