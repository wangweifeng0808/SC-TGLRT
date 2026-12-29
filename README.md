# SC-TGLRT

[中文说明](README_zh.md)

Single-file MATLAB implementation of **Spatially Correlated Tensor GLRT for Multipixel Hyperspectral Anomaly Detection**.

Place `SC_TGLRT.m` on the MATLAB path. For a real hyperspectral cube `data` of size rows × columns × bands, run:

```matlab
[scores, rho, info] = SC_TGLRT(data, 3, 9);
```

The second and third arguments are the inner and outer window side lengths in pixels. Choose positive odd integers with the inner window smaller than the outer window. The example uses 3 and 9; these are not universal optima.

The function performs per-band min–max scaling and PCA (at least 99.99% retained variance) internally. Supply the original cube, not a preprojected one. It estimates the spatial correlation and spectral covariance from the surrounding ring using GEM. No ground truth is required.

- `scores`: detection map; higher values indicate stronger anomalies.
- `rho`: estimated spatial correlation at each pixel.
- `info`: retained dimension, variance fraction, window sizes and estimation settings.

Serial execution is the default. An optional fourth argument sets the maximum number of parallel workers, e.g. `SC_TGLRT(data, 3, 9, 4)` with Parallel Computing Toolbox.
