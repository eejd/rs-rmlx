# Fork changes

The `local` branch carries `topic/mlx-c-global-scale` over upstream v0.4.5
(b15fa42), adapting `mlx_gather_qmm` to the system mlx-c global-scale ABI.

`topic/mlx-0325-sdpa` adds support for the MLX 0.32.5 window-size SDPA
signature in the overlay's patched mlx-c. It checks a dedicated versioned
runtime ABI marker before making the call and retains the older 9- and
10-argument APIs. The patch is local to this fork and has not been submitted
upstream.
