Comparison images (all coordinates are in each output's full-resolution canvas)

old B+C output: /tmp/opencode/stitch-test/warmBC_affine.tif
  command: stitch-6x17 warmB_ICE.tif warmC_ICE.tif -o warmBC_affine.tif --overwrite --match-overlap
  options: existing affine matcher, path seam, feather 48px

new B+C output: /tmp/opencode/stitch-test/warmBC_spatial_v2.tif
  command: stitch-6x17 warmB_ICE.tif warmC_ICE.tif -o warmBC_spatial_v2.tif --overwrite --match-mode spatial --seam-method dp --lit-coverage
  options: spatial gain, DP seam partition, lit coverage, signed-distance feather 48px (clamped spatial field)

baseline A-B-C: provided warmA_ICE_matched_stitched.tif
new A-B-C output: /tmp/opencode/stitch-test/warmABC_spatial_v2.tif
  command: stitch-6x17 coldA_ICE.tif warmB_ICE.tif warmC_ICE.tif -o warmABC_spatial_v2.tif --overwrite --match-mode spatial --seam-method dp --lit-coverage
  (three-scan runs the new pipeline per adjacent pair via intermediate)

BC_same_crop_old_vs_new.jpg
  B+C only. Same canvas crop x=12300..13300, y=3000..4000.
  Left: old affine + path. Right: new spatial + DP + lit-coverage.
  Seam positions differ: old path seam median x=13019; new DP seam median x=12735.

BC_overlap_old_vs_new.jpg
  B+C only. Entire overlap region x=8800..13200, full height, 4x downsampled.
  Left: old affine + path. Right: new spatial + DP + lit-coverage.

ABC_BC_overlap_baseline_vs_new.jpg
  A-B-C full outputs. Same canvas crop x=18500..21200, y=3000..4000 (B-C overlap).
  Left: provided baseline. Right: new spatial + DP + lit-coverage.

ABC_full_baseline_vs_new.jpg
  A-B-C full outputs, 16x downsampled side by side.

ABC_C_only_baseline_vs_new.jpg
  A-B-C C-only region x=22000..29500, y=1500..5000, 2x downsampled.
  Shows tone/highlight difference after clamping the spatial field.
