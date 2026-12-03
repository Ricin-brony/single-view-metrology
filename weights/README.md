# Weights

ArUco and manually annotated measurement run on CPU using geometry and require no model weights.

The markerless entry uses Grounding DINO and SAM 2.1 checkpoints. Cache the pinned checkpoints locally or pass their directories with `--detector-model` and `--segmenter-model`. Model binaries and local bottle-training artifacts are kept outside the tracked repository. See [markerless runtime setup](../docs/markerless_observation.md#local-runtime).
