# Projection examples

Example output of the projection stage, for demos. Regenerate with:

```
python -m ProjectiveProjection.examples.make_examples
```

- `stages.jpg`: one label through the projection stage: generated label with word boxes, then a clean virtual-camera view, then the same view with a beetle body above the label, lens distortion, shadows, lighting, blur and noise, and finally the ground-truth boxes after projection. Red boxes are partly hidden by the beetle.
- `long_names/`: three labels from the label generator's long-name run (`inputs/`). These came as images only, so the word boxes in `labels.json` are found from the ink, split at the widest gaps. `projected/` holds 5 oblique camera views per label (tilts a few degrees apart), all with a beetle body, plus `preview_sheet.jpg`. Projection no longer writes a metadata sidecar.
- `sample_labels/`: one view of each of the sample labels (from `final_output_labels_samples_backup/` when present). Word boxes are optional; beetle placement uses preset templates over the lettering area.

Photos are saved as JPEG (quality 90) to keep the repo small. The pipeline itself writes PNG.
