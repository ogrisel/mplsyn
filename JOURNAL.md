# Journal

Iteration log. Newest at the top. Each entry: item addressed, what changed,
what the re-render showed, and follow-ups.

### 2026-11-30 01:32 — Validate epoch 0 and the last epoch in notebooks 06-09

- The validation guard is now `epoch % VALIDATION_EVERY == 0 or epoch == EPOCHS - 1`,
  so every run records the score after the first epoch and after the last one. The last gap is
  shorter than the step when the length is not a multiple of it (06: 0, 5, ..., 25, 29; 07: 0, 5,
  ..., 15, 19; 08: 0, 10, ..., 90, 99; 09: 0, 10, ..., 60, 69). The 64 px ablation in 08 uses the
  same rule over its 40 epochs (0, 5, ..., 35, 39).
- Re-executed 06, 07, 08 and 09. 06 keeps the same best checkpoint (epoch 29, validation mIoU 0.577,
  test 0.569); the curve now shows the epoch-0 score (0.14) and a dip to 0.43 at epochs 20 and 25.
- 07: the old best point (epoch 9, IoU 0.913) is no longer sampled. The best is now the last epoch
  (0.912), test IoU 0.903 (was 0.907). The validation IoU no longer shows the epoch-14 dip. ECE is
  0.015 before temperature scaling and 0.004 at T=0.69 (was 0.063 / 0.011 at T=0.49). Worst scenes
  are IoU 0.22 to 0.61.
- 08: epoch 99 is now evaluated (mAP@0.5 0.546) and is below epoch 90 (0.559), so the checkpoint and
  the reported 0.559 / 0.534 are unchanged, and the curve is no longer described as still rising.
  The validation loss is lowest at epoch 99, not at the best-mAP epoch. The 64 px ablation is
  0.225 / 0.181 (was 0.22 / 0.24).
- 09: the best instance IoU is now epoch 40 (0.722) rather than epoch 59 (0.719). Validation count
  MAE is 1.13 (8 %) and test 1.02 (7 %), worse than the previous checkpoint (0.81 / 0.69), because
  the checkpoint is chosen on instance IoU. Detection rate 0.94 / 0.95.
- README rows 07 and 09 updated. 05 already validates every epoch, so it was left as is.

### 2026-11-30 01:18 — Text review of notebooks 05-09; learning-rate exercise in 06

- Re-executed 05, 06, 07 and 09 with the published `v4` artifacts (downloaded, no local
  generation): the numbers of 05, 07 and 09 are identical to the locally generated runs, so the
  v4 files are equivalent to the previous data. 06 now runs in about 85 s (training 19 s).
- 06: the training cell had been left half-edited (50 epochs in the code, 30 in the recipe, stale
  outputs). It now trains 30 epochs with validation after epochs 5, 10, ..., 30 (guard
  `(epoch + 1) % VALIDATION_EVERY`, like 07 and 09, so that the last epoch is validated and epoch 0 is
  not). New results: validation 0.818 accuracy / 0.577 mIoU, test 0.828 / 0.569. The best
  checkpoint is the last evaluation, so the model is not converged. Read-outs rewritten for the new
  curves, per-class IoU, confusion matrix, prediction grid and failure gallery; the sample-figure
  text now counts all ten images.
- 06: new exercise at the end, "how sensitive is the training to the learning rate?" (helpers
  `train_with_lr`, `plot_lr_runs`, `print_lr_runs`; predictions first, then the solution cells for
  x10 / x100 and /10 / /100 against a reference, 15 epochs each, about 20 s per solution cell).
  Findings: x10 learns faster at first but ends higher (0.72 vs 0.66 training loss) with an erratic
  validation score; x100 stalls (1.15); /10 is smooth but about 5 times slower (1.21 after 15 epochs,
  reached by the reference in 3); /100 has barely started (1.97). The validation mIoU is too noisy to
  rank the rates by itself (the /10 run is above the reference in the middle of training). `evaluate`
  takes an optional `network` argument for this.
- 05: typos in the exercise questions and a wrong figure in the seed-study read-out (the accuracy
  drop between epochs 9 and 10 is 0.75 to 0.67, not 0.76 to 0.67).
- 07: the "Interpreting these numbers" section blamed the 0.5 probability threshold for the target
  definition; the target is `occlusion > 0.4`. Both thresholds are now named.
- 09: epochs in the read-out are counted from 0 like the printed log (best at epoch 59, not 60).
- README row 06 and `LEARNING_OBJECTIVES.md` updated.
- Not changed: 08 still validates at `epoch % VALIDATION_EVERY == 0` (epochs 0, 10, ..., 90); the last
  epoch (99) is never validated. Fixing it means a 5 min re-run and a rewrite of the 08 numbers.

### 2026-11-30 00:55 — Published datasets v4; boxes under 4 px removed from 08

- Boxes whose two sides are both strictly smaller than 4 px are not annotated
  (`MIN_BOX_SIDE_PX = 4`, `_box_strictly_smaller_than`). On the 624-image detection set this
  removes 2,464 of 13,635 boxes, 1,891 of them boats. Longer thin boxes are kept.
- Generator bumped to `DATASET_VERSION = "v4"` (the v3 cache is not reused). Staging regenerated.
- Published GitHub release `v4` with the seven artifacts the loaders request (the other staged
  versions are not uploaded). The default `DEFAULT_DATA_URL` now resolves. A fresh cache downloads
  the 624-image detection file (13.9 MB) in about 4 s.
- Notebook 08 re-executed on v4 (about 4.7 min):
  validation mAP@0.5 0.56 (was 0.40 on the uncapped v3 data), test 0.53 (was 0.43).
  Boats 0.67, building 0.79, tree 0.68, parking 0.46, rock 0.42, car 0.34 (the most boxes, lowest AP).
  The 64 px ablation gives 0.22 / 0.24.
- Validation cadence: the training loop in 08 now validates when `epoch % VALIDATION_EVERY == 0`,
  i.e. at epochs 0, 10, ..., 90. The earlier `(epoch + 1)` guard validated at 9, 19, ..., 99. The
  guard was not changed in this session; the read-outs describe the current schedule. Epoch 99 is not
  validated, so the best checkpoint is the epoch-90 one.
- README: row 08 is 0.56 / 0.53; the dataset link now points to the `v4` release.
- Open: the miss-factor analysis (object size, scene, cloud) was run on the v3 model. It has not
  been repeated on v4, so the attribution claims in the notes above come from v3.

### 2026-11-30 00:20 — 08: every visible object annotated; partly clouded objects dropped at 50 %

Visual check of the 08 annotations (scratch replay of the generator, not in the repo) confirmed
that boxes under cloud are missed, but showed a larger defect:

- The 90 % rule left annotated boxes that are 50 to 90 % under opaque cloud: 61 in validation, recall 0.05.
- The cap of 24 objects per image dropped 1,337 of 3,847 visible validation objects (35 %;
  2,050 of 7,264 in train), mostly small boats (679 in validation) and cars (431). The
  detector was trained to treat them as background, and the scores counted them as nothing.

Changes:

- `DETECTION_MAX_OBJECTS = None`: every visible object is annotated.
- `HIDDEN_BOX_SHARE = 0.5`: an object at least half under opaque cloud (alpha >= 0.8) is not annotated.
- `DATASET_VERSION` bumped to `v3`. The v2 cache is not reused: the artifact names are cache keys,
  and the detection content changed. Staging regenerated (28 files).
- Test updated: a 71 % hidden box is hidden at 0.5, a 29 % hidden box is not.

Results (08 re-executed on v3; about 3.5 min):

- Validation mAP@0.5 0.40 (was 0.60), test 0.43 (was 0.59). The earlier numbers were inflated: the
  dropped objects were the tiny ones. Training curve still rising at epoch 99 (0.40).
- Per class: building 0.70, tree 0.59, parking 0.42, rock 0.34, car 0.30, boat 0.05.
  Boats have a median side of 2.5 px at 96 px (cars 4.9 px). Boat precision drops to about 0.3 after the first detections.
- Failure causes: localisation 721, background 438, duplicates 111, classification 11; 2,104 misses.
- 64 px ablation: 0.22 / 0.22 (was 0.25 / 0.27 on the capped set).

Audit of the misses (validation, 3,752 annotated boxes, 2,012 missed, scratch copy):

- Recall by share of box under opaque cloud: 0 % 0.47, 0 to 25 % 0.35, 25 to 50 % 0.10.
- Recall by mean cloud alpha: alpha < 0.05 0.49, 0.25 to 0.5 0.18, 0.5 to 0.8 0.07.
- Only 186 of the 2,012 misses (9 %) have a mean alpha of at least 0.25 in the box.
- Recall by box area: under 0.002 (about 4 px square) 0.20; 0.002 to 0.005 0.54; 0.005 to 0.02 0.69.
- Class recall: boat 0.15, rock 0.37, car 0.45, parking 0.44, tree 0.64, building 0.71.

Open:

- Staged `v3` artifacts are not published. `DEFAULT_DATA_URL` now points at a `v3` release
  that does not exist, and the README dataset paragraph still links `v1`.
- 05, 06, 07 and 09 use the v3 names for their unchanged data (content verified identical for
  classification, cloud, forest and segmentation in the v2 check; not re-executed).

### 2026-11-29 23:49 — Review of the 05-09 text after the doubled data and the hidden-object rule

Checked every read-out, recipe table and prose number of 05-09 against the outputs of
the latest runs, and the figure-based claims against the regenerated figures (07 sweep,
worst gallery and reliability diagram; 06 prediction grid and worst gallery; 09 prediction
grid and histogram). Numbers, sizes, epochs and validation cadence were already consistent.
Fixed:

- 07: after temperature scaling the upper-middle bins sit 0.1 to 0.2 below the diagonal,
  not "slightly, up to 0.1".
- 08: the training paragraph said the augmentation stops overfitting "after ~30 epochs";
  validation mAP is still rising at epoch 100. The dataset section now states the
  hidden-object rule (at least 90 % of the box under opacity >= 0.8, not annotated).
- 06: validation mIoU plateaus from epoch 14 (0.558 at epoch 14, 0.557 at the end), so
  "still rising / under-trained" became "plateau, not clearly overfitting".
- 09: "irreducible (a fully occluded crown)" contradicted the relabeling that drops fully
  hidden crowns; it now says almost entirely hidden.
- 05: epoch-to-epoch accuracy jitter is typically 0.03 to 0.05 with dips of about 0.1.
- README: "~20 % cloud cover for all tasks" replaced by the actual situation (about 40 %
  of the images in 06 and 08, clouded scenes in 07, no clouds in 05 and 09).

Not changed: `VISUAL_QA.md` and `ROADMAP.md` stop at Round 43 (older numbers such as
mAP 0.41 and 20 % clouds); the README dataset paragraph still links the `v1` release
until `v2` is published.

### 2026-11-29 23:44 — Detection: drop objects hidden by opaque clouds; dataset v2

- `make_detection_data` no longer annotates an object whose box is at least 90 %
  (`HIDDEN_BOX_SHARE`) under opaque cloud (occlusion alpha >= 0.8, `OPAQUE_OCCLUSION`).
  `degrade_image(..., return_occlusion=True)` returns the cloud occlusion map; the
  default image path is unchanged (identical images for 60 of 60 seeds). On the
  generated detection set this removes 259 of 14,229 objects (about 1.8 %).
- 09 forest tiles have no cloud layer, so this rule is a no-op there. Its only
  occlusion is crown overlap, and fully hidden crowns were already not annotated by
  the relabeling in `make_forest_data`. Adding clouds to forest tiles is an open
  decision.
- `DATASET_VERSION` bumped to `v2` (artifact names change). Staging regenerated
  (21 files; v1 files kept for reference). The v2 classification, cloud, forest and
  segmentation artifacts are content-identical to their v1 counterparts, so 05, 06,
  07 and 09 results are unchanged. Only the detection artifacts changed.
- 08 re-executed on the v2 data (about 3 min): validation mAP@0.5 0.60 (was 0.58),
  test 0.59 (was 0.56). Part of the gain comes from the metric, not the model: the
  removed objects were unreachable and were counted as misses before. Training
  curves now have two panels (the redundant validation-loss panel is gone).
- 08 failure analysis (validation): 1,370 false positives: localisation 689 (50 %),
  background 526 (38 %), duplicate 146 (11 %), classification 9. 894 misses.
  IoU sweep: mAP 0.60 / 0.42 / 0.19 at IoU 0.5 / 0.65 / 0.75. Score threshold
  0.05 to 0.5: precision 0.54 to 0.73, recall 0.64 to 0.60, objects 2,986 to 2,055.
  The 64 px ablation: val 0.25 / test 0.27 (96 px: 0.60 / 0.59).
- 08 prose and read-outs rewritten from these numbers. The "irreducible" bullet now
  says objects under opaque cloud are removed from the annotations, not scored as
  irreducible errors. Added prints of the sweep values and class counts to make the
  read-outs traceable. README row 08 updated to 0.60 / 0.59.
- Open: `DEFAULT_DATA_URL` points at the `v2` release, which is not published yet.
  Until it is, loaders warn and generate locally. The README dataset paragraph still
  links `v1` and should move to `v2` at release.

### 2026-11-29 23:50 — 05: 28 epochs, validation every epoch

- Training loop of 05 reduced from 30 to 28 epochs and validated after every epoch
  (the every-5-epochs guard is removed in the template and the solution; the exercise
  text is back to "at the end of each epoch"). The 15-epoch seed study is unchanged.
- Results (last-epoch weights, no checkpoint): validation accuracy 0.732, test 0.702
  (was 0.679 / 0.679 with validation every 5 epochs). Validation loss is lowest at
  epoch 14 (0.475) and rises afterwards while the training loss falls to 0.23: the
  model overfits after about 14 epochs. Accuracy stays in 0.64 to 0.79 from epoch 3.
- The dominant error is `urban` taken for `coastal` (16 of 32 validation urban scenes,
  11 of 24 test). Read-outs of the confusion matrix, class counts, curves and both
  galleries and the ceiling paragraph were rewritten from these numbers.
- README row 05 updated to 0.73 / 0.70.

### 2026-11-29 23:30 — Doubled data for 05-09, validation every 5/10 epochs

- Sizes (train / val / test): 05 616 / 224 / 168 (144 per class, was 44 / 16 / 12 per
  class-balanced split); 06 and 07 440 / 160 / 120 (720 images); 08 336 / 160 / 128
  (624 images, FAST 252; train unchanged, val and test doubled; 64 px ablation 288
  images); 09 300 / 112 / 88 (500 forests). `stage_datasets.NOTEBOOK_DATASETS` updated
  and the files generated into `staging/` (about 6 min); the `v1` release does not
  contain them, `DATASET_VERSION` is not bumped yet.
- Validation every `VALIDATION_EVERY` epochs: 5 in 05, 06, 07 (07 now runs 20 epochs
  so that the last epoch is validated), 10 in 08 and 09. Curves are plotted with
  markers since they now have 3 to 7 points.
- Fixed two small leaks found on the way: the anchors of 08 (full and 64 px runs) were
  fitted on boxes that included part of the validation images, and those of 09 on all
  forests; both now use the training images only.
- Cost of a full run (wall time): 05 16 s, 06 36 s, 07 12 s, 09 63 s, 08 204 s. Slowest
  cells: 06 training 21 s, 07 training 7 s, 09 training 57 s, 08 training 113 s (was 85 s).
- Results (val / test): 05 acc 0.68 / 0.68 (was 0.76 / 0.79), 06 mIoU 0.558 / 0.552
  (0.542 / 0.558), 07 IoU 0.913 / 0.907 (0.824 / 0.804), 08 mAP@0.5 0.580 / 0.559
  (0.525 / 0.566), 09 instance IoU 0.719 / 0.720 (0.728 / 0.726).
- Stability check (final val / test score over seeds, old = previous notebooks, new =
  these ones; mean +/- sample std; 5 seeds, 4 for 06): 05 val 0.732+/-0.022 -> 0.738+/-0.040,
  test 0.757+/-0.025 -> 0.706+/-0.016; 06 val 0.545+/-0.015 -> 0.568+/-0.023, test
  0.564+/-0.017 -> 0.558+/-0.026; 07 val 0.863+/-0.022 -> 0.915+/-0.010, test
  0.866+/-0.035 -> 0.911+/-0.014. Only 07 gets clearly better and more stable; doubling the
  data halves the sampling error of the evaluation sets but does not remove the
  epoch-to-epoch jitter of the constant learning rate. A trial with cosine learning-rate
  decay on the new setup (not adopted yet): 06 val 0.599+/-0.004, test 0.593+/-0.006;
  07 val 0.930+/-0.002, test 0.927+/-0.003; no effect on 05 (val 0.730+/-0.041), which
  overfits after about 10 epochs (last-epoch weights are evaluated).
- Analysis cells re-written from the new figures in 05 to 09 (read-outs, recipe tables,
  README results table).

### 2026-11-29 10:00 — Dice removed from 07/09, explicit torchinfo answers in 06

- Dice is gone from the teaching notebooks; IoU is the only overlap metric. 06 and
  08 never mentioned Dice. 07: removed it from the objectives, exercises, key
  terms, maths, the demo, `evaluate` (now returns loss, IoU, accuracy), the
  baselines and the threshold sweep (the plot shows IoU only). 09: removed the
  soft-Dice term, so the mask loss is mask BCE only (`objectness + 2*box +
  4*mask BCE`), updated the formula, recipe table, objectives and exercise 1 (now
  "why is the mask target box-relative?"). README and LEARNING_OBJECTIVES updated;
  ROADMAP items trimmed; older JOURNAL/VISUAL_QA entries are left as history.
- Re-execution: 07 is numerically unchanged (val/test IoU 0.824 / 0.804). 09
  without the Dice term is equivalent: val / test instance IoU 0.728 / 0.726
  (was 0.723 / 0.733), detection 0.93 / 0.94, count MAE 0.82 / 0.77 (was 0.91 /
  0.80). The density read-out in 09 was updated to the new numbers.
- 06: the torchinfo take-aways are now a "Solution" cell that answers the four
  exercise questions explicitly (shape per block, channels, spatial dimensions,
  parameters vs multiply-adds). Answer 4 now shows how the 57,600 weights of each
  3x3 convolution of `encoder4` are counted (BatchNorm parameters are mentioned,
  not detailed). Markdown only, so no re-execution.
- Follow-up: the 09 training cell takes about 56 s, above the 15 s per-cell target.

### 2026-11-23 01:35 — 05/06 review fixes, cell-time rule

- Review of notebooks 05 and 06; prose fixes (no code or outputs changed):
  06 recipe table now says 30 epochs (the code is right); 06 evaluation text and
  figure read-out no longer claim that learning saturates or that gravel/wetland are
  near zero (training is still improving, the validation curves are noisy, snow is 0
  and gravel/wetland are below 0.2); 05 no longer promises model selection (the last
  epoch is evaluated), the least-confident gallery is described as such (3 of 10 are
  predicted correctly, most are two-scene mixtures, one is a blurred meadow); 05 uses
  the computed 0.825 ceiling instead of "~0.75" and no longer mentions augmentation.
  README: the validation split monitors training, and selects the checkpoint only in
  the notebooks that say so.
- `AGENTS.md`: individual cell execution time is now capped at around 15 seconds
  (was 10); the 06 training cell takes about 13 s.

### 2026-11-23 01:10 — 05/06: data grids, named block arguments

- Notebooks 05 and 06 now show a compact grid of random training samples right after
  the data is loaded: class labels as titles in 05; RGB images alternating with their
  colour-coded label masks and a class legend in 06. The sample is drawn with a local
  `np.random.default_rng(0)` so it does not change the training results. Figures
  rendered at about 1.3x (127 KB and 180 KB PNGs); each has a figure read-out cell.
- 06: `EncoderBlock`/`DecoderBlock` are built with named arguments, `EncoderBlock`
  defaults to `stride=2` (`encoder1` passes `stride=1`); the palette is defined once.
- The environment now has torch 2.15.0 (committed outputs came from 2.14.1), which
  explains the 06 drift (val mIoU 0.494 -> 0.542) noticed earlier. Re-executing 05 gives
  val accuracy 0.759 (was 0.777), test 0.786; seeds 0.759 / 0.714 / 0.652. README row
  for 05 updated (0.76 / 0.79).
- All plots of notebooks 05 and 06 use matplotlib's default font size and DPI (explicit
  `fontsize=` and `dpi=` arguments removed, `figsize` kept). Both notebooks re-executed;
  the new grids remain legible. Figure PNGs are now rendered at the default 100 DPI and
  total about 0.85 MB (06) and 0.75 MB (05) of image payload.

### 2026-11-23 00:45 — 06: encoder/decoder blocks and U-Net diagram

- `SmallUNet` is now built from `EncoderBlock` and `DecoderBlock` (template and
  solution updated). A `DecoderBlock` takes the map to upsample and the skip
  connection, and does the nearest-neighbour upsampling and the concatenation itself,
  so `forward` only wires blocks (`self.decoder3(enc4, enc3)`). An inline note explains
  that a transposed convolution (`nn.ConvTranspose2d`) could learn the upscaling.
- New `mplsyn.diagrams.plot_unet` (matplotlib, U-Net paper style: channels above and
  height x width below each box, skip connections, legend) with tests in
  `tests/test_diagrams.py`; displayed in 06 before the exercise instructions.
- Checked that the refactored class has the same weights (same seed) and outputs as
  the previous one. Re-executing the notebook (and the previously committed version of
  it) now gives val mIoU 0.542 / test 0.558 instead of 0.494 / 0.501 (run-to-run drift
  of the environment, not of the code); README table updated.

### 2026-11-22 23:55 — Notebook formatting and 06 exercises

- Formatted all code cells of the notebooks with `ruff format` (black-compatible,
  `line-length = 100` from `pyproject.toml`); AST of the 83 code cells of the
  non-modified notebooks verified identical. New task `pixi run format-check`.
- The hidden-solution cells of 05 and 06 start with `# fmt: off` so that the
  blank-line padding is not collapsed by the formatter.
- 06: exercise "write the rest of the U-Net forward pass" (template with `__init__`
  and first block), exercise "predict then confirm the input/output shapes of
  `model(some_random_input_batch)`" and exercise "answer questions, then write
  the `torchinfo.summary` call". The shape check cell runs in
  `torch.random.fork_rng()` so it does not change training. Re-executed: val mIoU
  0.494, test 0.501 (unchanged).

### 2026-09-24 22:00 — BSD 3-Clause license

- Added `LICENSE` (BSD 3-Clause, Copyright 2026 Olivier Grisel) and referenced it
  from `[project]` metadata via `license = { file = "LICENSE" }` plus the
  "BSD License" classifier; added a License section to the README.

### 2026-09-24 21:40 — Rename mlpsyn -> mplsyn

- Renamed the package directory `src/mlpsyn` -> `src/mplsyn` and updated
  `pyproject.toml` (project name, hatch wheel packages, pixi editable dependency).
- Replaced every `mlpsyn` reference in code, tests, notebooks, README, ROADMAP,
  VISUAL_QA and LEARNING_OBJECTIVES with `mplsyn`; notebook sources were edited
  via nbformat (cell sources only).
- Updated the pixi lock (`pixi lock`) and the editable-install artifacts in the
  dev env. `import mplsyn` works and the full test suite passes (180 tests).
- Re-ran all eight notebooks to confirm they execute with the renamed package.
- (Historical JOURNAL entries above still mention the old name.)

### 2026-09-24 21:10 — Extract dataset generation into mlpsyn.datasets

- Added `src/mlpsyn/datasets.py`: a numpy-only module with the reusable builders
  used by the modeling notebooks — `make_classification_data` (+ `split_classification`,
  `blend_two_scenes`, scene/class mappings), `make_segmentation_data`,
  `make_cloud_data`, `make_detection_data` (+ `shape_iou`, `kmeans_anchors`,
  `encode_targets`, detection class/label maps) and `make_forest_data`
  (+ `tree_box`, `forest_targets`). Torch/scikit-learn are not imported at module
  scope (sklearn is lazy), so `import mlpsyn` stays light.
- Rewired notebooks 05-08 to import these helpers and keep only model/training
  code; torch tensor wrapping happens in the notebook.
- Added `tests/test_datasets.py` (7 tests). All metrics are unchanged
  (05 0.804/0.714, 06 0.785/0.497, 07 0.838/0.848, 08 detection 0.406/0.390,
  instance/ablation unchanged), confirming a behaviour-preserving refactor.
- Fixed one dropped import (`SEGMENTATION_CLASSES`) in notebook 06 discovered by
  the re-run.

### 2026-09-24 20:45 — Focus learning objectives on the modeling notebooks

- Rewrote `LEARNING_OBJECTIVES.md` around the four modeling notebooks (05-08)
  only, with prerequisites, objectives, key concepts, exercises,
  "after this notebook" outcomes, and an educational-value review. The dataset
  QA notebooks (01-04) are now out of scope there.
- README now points to the file as the *modeling* objectives.

### 2026-09-24 20:30 — Split notebooks into dataset_qa/ and modeling/

- Moved the four generator/QA notebooks (01-04) to `notebooks/dataset_qa/`
  and the four model notebooks (05-08) to `notebooks/modeling/` (filenames
  unchanged).
- Updated every path reference: README notebook index, ROADMAP, VISUAL_QA, and
  a note in LEARNING_OBJECTIVES.md.
- Smoke-tested execution from the new location (notebook 01 re-ran cleanly).

### 2026-09-24 20:00 — Educational review + LEARNING_OBJECTIVES.md

- Reviewed the educational value of all eight notebooks: the bottom-up
  progression, stated objectives/exercises/self-checks, per-figure read-outs and
  the honest evaluation toolkit (baselines, val loss, confusion matrices +
  class histograms, PR curves, calibration, error taxonomy, resolution
  ablation) all hold up.
- Extracted every notebook's **learning objectives, key concepts, exercises and
  "after this notebook" outcome** into a new file `LEARNING_OBJECTIVES.md`,
  including derived objectives for the generator notebooks 01-04, plus an
  educational-value review (strengths and gaps) and a learning-path table.
- Cleaned stale text found during the review: notebook 03's intro now states the
  fourteen scene types, a duplicated "Ten scene types" read-out was removed, and
  notebook 01's "three seeds" became "five".
- README links to the new file and no longer says "Apple MPS" for the training
  notebooks (device is auto-selected).

### 2026-09-24 19:10 — Round 42 (model-notebook top-5)

Iteratively implemented the five highest-priority review items:

1. **Read-out/title fixes** — 07's evaluation read-out moved below its figure;
   06/07 protocol notes; missing read-outs for 06's colour legend and 08's
   `colorize_instances`; 06/07/08 retitled (device is auto-selected).
2. **05 seed-variance figure** — three seed accuracies with mean ± std
   (0.685 ± 0.055) and a read-out.
3. **Recipe tables** in 05-08 (model/params, input, loss, optimiser, epochs,
   batch, augmentation, splits); 08 has detection and instance tables.
4. **Detection error taxonomy (08)** — FP causes: localisation 524, background
   252, duplicates 75, class confusion 2.
5. **Resolution ablation (08)** — 64 px: 0.13/0.12 mAP vs 96 px: 0.41/0.39.

Fixed a bug where the ablation's local `predictions` shadowed the global used by
the metric cell (renamed and moved the ablation after the detection section).
173 tests pass; ruff clean; 08 = 4.0 MB.

### 2026-09-24 17:40 — Round 41 (confusion matrices + class histograms)

- **06 semantic segmentation**: added a **pixel-level confusion matrix**
  (validation, row-normalised, class 0 excluded) beside a log-scale **class
  histogram**. It makes systematic confusions explicit (`rock` -> `gravel`,
  `road` <-> `built`, `wetland` <-> `water`) instead of leaving them buried in
  mIoU.
- **05 classification**: the confusion-matrix figure gained a **class-count**
  panel (true vs predicted).
- **08 detection**: the metric-behaviour figure gained a **per-class
  ground-truth histogram**, to interpret AP asymmetries against data frequency.
- Re-ran 05/06/08; new figures described below the figure. 173 tests pass;
  ruff clean.

### 2026-09-24 17:20 — Round 40 (opaque cloud cores, ~25% partial)

- `cloud_alpha`/`clouds`/`apply_sensor` gained `opacity=None`; `_sample_opacity`
  draws an **opaque core for 75 %** of cloudy scenes (0.95-1.0) and a
  **semi-transparent veil for 25 %** (0.45-0.6). Measured ~72/28 over 400 draws.
- Removed the forced `cloud_opacity=0.55` from 06/08 so the mix applies.
- Re-ran 03/04/06/07/08: segmentation mIoU 0.50, cloud IoU 0.84/0.85, detection
  0.41/0.39 (opaque clouds hide small objects), instance unchanged.
- Updated the cloud wording in 03/04/06/07/08 and the README table. 173 tests
  pass; ruff clean.

### 2026-09-24 16:40 — Round 39 (vehicles, muted materials, semi-arid, notebook QA)

Requested batch:

- **Vehicles**: added a dedicated `_VEHICLE_COLORS` palette (neutrals + a few
  saturated colours) for cars/trucks and a new `bus` object placed in urban
  scenes; detection maps `bus -> car`.
- **Materials**: `sand`/`grass`/`foliage`/`crop` pick a per-seed muted base tone
  from small palettes, for more diversity and less saturation.
- **Arid diversity**: a per-scene `vegetation_level` moves arid scenes from bare
  desert to semi-arid (grass, many bushes, scattered trees). Fixed a bug where a
  missing `"grass"` material made `_ground_patches` draw the default blue colour.
- **Notebooks**: `pick_device()` selects cuda -> mps -> xpu -> cpu; added a
  "Why BCE for a multi-class head?" explanation; legends on every bounding-box
  figure; per-figure read-outs below each figure (removed end-of-notebook
  duplicates).
- Re-run all notebooks. Metrics: 05 0.80/0.71, 06 mIoU 0.41 (muted tones lower
  separability), 07 IoU 0.82/0.85, 08 detection 0.52/0.50, instance IoU 0.56.
  173 tests pass; ruff clean.

### 2026-09-24 15:30 — Round 38 (wadi colour, urban richness, more clouds)

Three requested changes:

1. **Wadi closer to sand** — `arid_scene` now uses the sand base tone for the
   apron, draws the braided gravel threads at 50 % alpha (blended toward the
   sand) and uses sandy pebbles, so the dry bed no longer reads as a grey road.
2. **Concrete + urban richness** — `concrete` no longer draws large
   expansion-joint lines (aggregate-scale texture only). Added `crossing`,
   `pavement` and `planter` objects and placed them in `urban`, plus more trees
   and second buildings, so blocks are busier (`object.py`, `scene.py`, test
   label set updated).
3. **Semi-transparent clouds, more often** — added `opacity` to
   `cloud_alpha`/`clouds`/`apply_sensor` (default 0.6, was capped at 0.9); cloud
   frequency 0.2 -> **0.4** in 06/08 and 28 % -> **48 %** in 04.

All eight notebooks re-run. Metrics: 05 0.78/0.82, 06 mIoU 0.49, 07 IoU
0.72/0.76, 08 detection 0.46/0.47, instance IoU 0.57. 172 tests pass; ruff
clean; README/ROADMAP/VISUAL_QA updated.

### 2026-09-24 14:10 — Round 37 (harder scene classification)

- Added three **transitional scenes**: `savanna` (arid ground, nearly
  forest-dense trees), `woodland_pasture` (meadow half woodland), `scrubland`
  (rocky dry, no trees). Registered in `SCENES`, rendered in 03, sampled in 04,
  mapped into the classification palette.
- Made the 05 dataset **half mixtures**: half the images blend two scene
  types with a soft boundary at a near-equal share; the rival comes from a
  hand-picked **confusable** set, and light blur/noise removes texture shortcuts.
- Near-balanced mixtures are **label-ambiguous** (target with prob 0.65, rival
  otherwise), so the task has an irreducible ceiling.
- Result: validation accuracy **0.74** (was 1.00) with a clearly off-diagonal
  confusion matrix (coastal->urban, mountain->arid, forest/pasture/cropland).
  Explained in-notebook; README/ROADMAP/VISUAL_QA updated; 169 tests pass.

### 2026-09-24 12:40 — Round 36 (validation loss and less noisy curves)

- **Validation loss** is now plotted alongside the validation metric in every
  model notebook: 05/06/07 (loss panel + metric panel) and 08 for both the
  detection and the instance model.
- **Larger splits** to reduce oscillation: 05 N_PER_CLASS 46->72, val 10->16,
  test 8->12; 06/07 N_SAMPLES 240->360, val 48->80, test 40->60; 08 detection
  360->480 (val 64->80, test 48->64) and forest 320->400 (val 40->56, 32->44).
- **Epochs reduced** to keep runtimes flat: 05 40->30, 06 30->16, 07 20->12,
  08 detection 150->100, forest 100->70. Also dropped 05's learning rate
  2e-3 -> 1e-3, which removed a BatchNorm transient (val loss once spiked to
  10.4; now a single mild bump).
- **Outcome**: runtimes 54 / 87 / 44 / 188 s (was ~38 / 83 / 39 / 190 s);
  validation curves are smooth and monotone-ish; detection test mAP 0.50,
  instance test IoU 0.57; 05 seed variance 0.95 ± 0.07 (was 0.84 ± 0.11).
- Docs (README table, ROADMAP, VISUAL_QA) refreshed; 162 tests pass; ruff clean.

### 2026-09-24 11:50 — Round 35 (clarity of the model notebooks)

Four clarity-focused changes to the model notebooks:

1. **Anchor-assignment figure (08)** — for three training images, draws each GT
   box, the grid cell its centre falls in and the matched anchor index, so the
   abstract `(cell, anchor)` target becomes visible.
2. **Box-relative mask target figure (08)** — image / instance map / one
   fully-visible instance with its box / the `24x24` crop+resize target, making
   the Mask R-CNN-style target concrete.
3. **Key terms** — a compact glossary cell in 05, 06, 07 and 08 defining the
   jargon each notebook introduces.
4. **Exercise self-checks** — a "what to expect" note appended to every exercise
   set so learners can verify their own experiments.

All model notebooks re-run; 162 tests pass; ruff clean. New figures described
in-notebook; results in `ROADMAP.md` / `VISUAL_QA.md`.

### 2026-09-24 10:40 — Round 34 (review-driven: wadi, greenhouse, instance-by-density)

Fresh inspection (scene/object re-renders + notebook figure review) surfaced
three issues; one commit each:

1. **Arid wadi** — the dry riverbed drew a single gravel ribbon with a dark
   centre line, so it read as a road. It is now a pale sandy apron with two or
   three **braided gravel threads** and scattered pebbles, no centre line.
2. **Greenhouse** — drew plain light ellipses (white blobs). Now parallel gabled
   **glazed ranges** with a bright apex ridge, frame ribs and a soft shadow.
3. **Instance quality by density (08)** — the instance metrics are now split by
   canopy density: count MAE 2.29 / 3.54 / 4.33 and mean IoU 0.596 / 0.592 /
   0.554 for sparse / medium / dense, plus an IoU histogram.

Also refreshed the stale generator read-outs (02: conifer, greenhouse, parking;
03: arid wadi). All eight notebooks re-run; 162 tests pass; ruff clean.

### 2026-09-24 00:05 — Round 33 (experiments and metric behaviour)

Second educational round: after Round 32 taught how to *read* a score, this one
teaches how to *run* an experiment and what the metrics hide.

1. **Augmentation gallery (08)** — one training image under horizontal flip,
   vertical flip and brightness/contrast, with boxes transformed the same way,
   showing why flips preserve labels.
2. **Seed variance (05)** — retrained the classifier with 3 seeds: validation
   accuracy 0.843 / 0.971 / 0.700, **mean 0.838 ± 0.111**.
3. **Class-weighted loss (06)** — plain CE mIoU 0.465 vs class-weighted 0.564;
   rarest classes improve most (gravel 0.03 -> 0.15, wetland 0.17 -> 0.29).
4. **Detection metric behaviour (08)** — mAP@0.5 0.472, @0.65 0.247, @0.75 0.060,
   plus a score-threshold precision/recall/count sweep.
5. **Calibration (07)** — reliability diagram + ECE, then temperature scaling:
   ECE **0.117 -> 0.006** (T = 0.30).

Cells inserted with `nbformat` (avoids hand-editing JSON); notebooks 05–08
re-run, new figures described in-notebook. 162 tests pass; ruff clean.
Plan/results in `ROADMAP.md`; read-out in `VISUAL_QA.md`.

### 2026-09-23 23:20 — Round 32 (educational value of the model notebooks)

Reviewed notebooks 05–08 and found the teaching gap was in **interpreting**
results, not in the mechanics. Implemented five items:

1. **Training curves everywhere** — 06, 07 and both 08 models now plot loss and
   the task metric vs epoch with the best epoch marked (05 already did).
2. **Trivial baselines** — 05 majority-class accuracy (0.14 vs model 0.97);
   06 most-frequent-class baseline (high accuracy, near-zero mIoU); 07 all-clear
   / all-cloud (all-clear scores 0.78 accuracy while detecting no cloud); 08
   no-object mAP 0 and mean-count MAE (5.66 vs model 3.00).
3. **Operating point for clouds (07)** — threshold sweep of IoU / Dice /
   precision / recall, showing 0.5 is a convention.
4. **Class prevalence vs per-class IoU (06)** — shows why rare classes dominate
   mIoU even when pixel accuracy looks high.
5. **Per-class precision-recall curves (08)** — refactored
   `average_precision` into `precision_recall_curve` and plotted AP per class,
   showing what mAP averages.

All notebooks re-run; 05–08 outputs refreshed; every new figure is described in
its notebook. 162 tests pass; ruff clean.

### 2026-09-23 18:25 — Round 31 (5-item review-driven iteration)

Fresh review of all scenes/objects/materials + notebooks, then five prioritized
items, one commit each:

1. **Conifer**: the spiky dahlia/star with a dark hole is replaced by a soft
   radial fir crown (concentric smooth blobs + batched needle streaks + small
   dark top). Used in forest/wilderness/mountain/pasture.
2. **Ground materials**: `soil` gains clods and dry cracks, `grass` gains blade
   ticks and a second tonal mottle, `crop` gains finer plough bands and grain,
   and `sand` gains a faint cross-ripple family plus finer grain.
3. **Rock + mountain**: rock slabs are smaller/denser with lighter facets and
   gravel grain; the mountain lowers its relief-overlay alpha (0.7 -> 0.45) and
   adds more grass/soil patches so it stops washing out to flat grey.
4. **Water/coast**: three shoreline harmonics, a two-band wet-sand gradient and
   foam broken into short segments; rivers lose the single bright centre line for
   faint dashed highlights.
5. **Detection anchors**: `kmeans_anchors` now clusters `(log w, log h)` for the
   varied detection boxes (`log_space=False` for the uniform forest crowns).
   Detection mAP@0.5 recovered 0.42 -> **0.47** val / 0.44 -> **0.45** test
   (rock 0.17 -> 0.29, car 0.18 -> 0.24, tree 0.32 -> 0.49).

All eight notebooks re-run; 162 tests pass; ruff clean. Results table in README
and Round-31 read-out/backlog in `VISUAL_QA.md` updated.

### 2026-09-23 12:10 — Round 30 (scale consistency, legend, boulders, avenues)

- **Scale consistency (R28-5)**: parking-lot cars were `size*0.09-0.12` (~0.006-0.012
  of the frame) vs roadside cars `0.04-0.056` — 4-6x too small. `draw_parking_lot`
  now scales cars to `size*0.24-0.30` with matching stall spacing, and pads were
  enlarged (urban `step*0.85-1.0`, coastal `0.12-0.18`). A close-up confirms lot
  cars now match the standalone road car.
- **Trade-off**: the larger pads shifted the k-means anchors toward bigger boxes,
  dropping detection mAP@0.5 (val 0.46 -> **0.42**, test 0.50 -> **0.44**; rock
  0.27 -> 0.17, car 0.22 -> 0.18). Annotating the car-sized lot cars was tested and
  *lowered* car AP further (0.18 -> 0.16) — packed overlapping boxes — so they stay
  drawn-but-unlabelled. Visual realism kept; the notebooks state the trade-off.
- **Legend**: the detection figures now carry an on-image legend (green = ground
  truth/prediction; the failure gallery adds yellow = missed).
- **Boulders**: sparse/medium forests in `make_forest_data` now scatter grey
  boulders under the canopy, not counted as instances.
- **Avenues**: a fourth `avenue` layout puts street trees in near-regular rows
  along a road (dashed centre line) — the order/discipline test. Instance IoU held
  (0.572 vs 0.576), MAPE 23 %.
- All notebooks re-run (`01`-`08`); 162 tests pass; ruff clean. Report updated in
  `VISUAL_QA.md` (Round 30) and the README results table.

### 2026-09-23 09:40 — Round 29 (dataset-generation profiling + 3x speedup)

- **Profiled** 96 px scene generation (`/tmp/time08.py`): 360 mixed scenes took
  **76 s** (~211 ms/scene), dominated by per-artist matplotlib bookkeeping and
  repeated texture synthesis.
- **Optimization 1 — material-texture cache warmth**: `_compose` now requests
  `material_textures(size, (seed or 0) % 8, needed_materials)` for all materials
  a scene needs, so the per-material LRU cache is populated once instead of
  re-synthesizing textures on each fill.
- **Optimization 2 — batched road dashes**: `draw_road` collects all centre-line
  dash segments and inserts them as a single `LineCollection` (new
  `ShapeBudget.add_line_collection`) instead of one `plot` per dash.
- **Optimization 3 — skip limit bookkeeping**: `_compose` no-ops
  `ax._update_patch_limits` / `_update_line_limits` / `_update_collection_limits`
  (autoscaling is irrelevant because the axes limits are set explicitly).
- **Result**: urban 242 -> **84 ms**, forest 210 -> **154 ms**, fields 189 ->
  **122 ms**, coastal_city 211 -> **128 ms**; 360 mixed scenes 76 s -> **25 s**
  (**~3x**). Rendered `/tmp/opt_quality.png` (8 scenes) and confirmed no visual
  regression. 162 tests pass; ruff clean.

### 2026-09-22 16:00 — Round 28 (traffic, harder forests, MAPE)

- **Traffic**: urban and coastal-city scenes now place many more cars/trucks on
  the roads, kerbside parking and occasional **traffic jams** (queues of cars).
  Car AP rose 0.15 -> **0.22**.
- **Forest instance task**: `make_forest_data` zoomed out (smaller crowns), more
  trees (up to ~32) with a wider density range, plus light blur/detector noise.
  The task is deliberately harder: instance IoU 0.64 -> 0.58.
- **MAPE**: tree-count evaluation now reports **MAPE** in addition to MAE
  (validation MAE 3.4 / MAPE 20 %; test 3.1 / 19 %).
- **Bug fix (critical)**: adding vehicles exposed a NaN divergence — edge-clipped
  cars produced **zero-size boxes** and `log(0)` in the box targets poisoned the
  detection loss (and the resulting NaNs made MPS ~35x slower). Fixed by
  bounds-checking vehicles in `_place_vehicle` and skipping degenerate boxes in
  `encode_targets`.
- **Parking-lot cars**: annotated them, but they are sub-pixel (pads are drawn
  too small), which *lowered* car AP to 0.11, so the annotation was reverted. The
  remaining item is a **scale-consistency** fix (larger parking pads).
- Final: detection mAP@0.5 val 0.46 / test 0.50; instance val IoU 0.58 / MAE 3.4
  (MAPE 20 %). All notebooks re-run; 162 tests pass; ruff clean.


### 2026-09-22 12:30 — Round 27 (cropland boundaries, simplify 08, notes)

- **Cropland boundary defect**: confirmed in notebook 06 that cropland stopped
  short of the frame. Root causes: (a) `urban_fringe` inset its field mosaic by
  6 %, so cropland touched **0 %** of the frame edges; (b) the `fields` scene
  biased land use to grass/woodland (low/steep cells) and filled woodland with
  the *soil* material (bare_soil), leaving large non-crop borders. Fixed: mosaic
  boxes span the full frame, `fields` defaults to cropland with rare grass /
  woodland, woodland filled with foliage. Edge cropland fraction: `urban_fringe`
  0 -> 0.73 (left); `fields` 0.35 -> ~0.75.
- **Simplified notebook 08**: removed the prototype (YOLACT) head, the learned
  prototype-mask display and the prototype-vs-per-anchor comparison; only the
  per-anchor instance head remains. Validation MAE 1.8 / IoU 0.64 / det 0.86;
  test MAE 1.5 / IoU 0.63 / det 0.84; detection mAP@0.5 val 0.50 / test 0.54.
- **Contextual notes**: rewrote "Interpreting these numbers" in 05/06/07 with
  task-relevant examples (no cars where cars are not predicted).
- Re-ran 03/04/05/06/07 and 08; 162 tests pass; ruff clean.


### 2026-09-22 09:00 — Round 26 (prioritized plan: E1/E2/E3, D1/D2)

Executed the Round-25 priorities:

- **E1 — test split + protocol** in 05-08 (train / validation / test; validation
  selects the checkpoint, test reported once). Val and test are close everywhere.
- **E2 — failure galleries**: 05 least-confident (boundary scenes), 06 worst
  pixel-error (clouded scenes dominate), 07 worst cloud-IoU (missed/over edges).
- **E3 — results table + guidance** added to the README ("Results at a glance").
- **D1 — mountain** less washed: hillshade alpha 0.7, more grass/soil patches,
  snow softer, and the rock material's bright facets toned down.
- **D2 — pasture/arid densified**: more hedgerows/tree clumps/plants; arid gets a
  wadi in 85 % of scenes plus more rocks, scrub and gravel patches.

Test metrics: 06 acc 0.79 / mIoU 0.54; 07 IoU 0.91 / Dice 0.96; 08 detection
mAP@0.5 0.50; prototype IoU 0.72 / MAE 6.47; per-anchor IoU 0.63 / MAE 1.78.
Notebooks 03/04 re-run; all notebooks clean; 162 tests pass; ruff clean.


### 2026-09-22 05:45 — Round 25 (backlog review + prioritization)

- Reviewed `VISUAL_QA.md`, removed stale backlog entries that predate the R17
  detection-class change, and consolidated the rest into a prioritized table.
- Priorities set by teaching value: **E1** test split + protocol, **E2** failure
  galleries for 05/06/07, **E3** results table/guidance, then dataset realism
  (D1 mountain, D2 pasture/arid), then a **resolution ablation** (M1) that
  demonstrates the resolution ceiling rather than chasing mAP.
- Recorded the plan in `ROADMAP.md` (Round 25).


### 2026-09-22 05:15 — Round 24 (interpreting noisy/low-res metrics)

- Added an **"Interpreting these numbers"** closing section to notebooks 05-08
  making the educational point explicit: high accuracy on clean renders can
  mislead, noise/clouds/low resolution bound recoverable accuracy, some errors
  are irreducible (~4 px cars, fully occluded crowns), and evaluation means
  choosing an operating point. Tailored to each task (64 vs 96 px, clouds,
  soft cloud masks, dense forests).
- Markdown-only change; no re-execution needed. 162 tests pass; ruff clean.


### 2026-09-22 04:30 — Round 23 (noise, dense forests, 5 steps)

Five top-priority, inspection-driven steps:

1. **Sensor noise in 06** — `apply_sensor` (light blur/haze + Poisson/Gaussian)
   plus ~20 % partial cloud cover; label masks unchanged. Segmentation acc 0.81,
   mIoU 0.58; the prediction grid segments through haze/clouds.
2. **Sensor noise in 08** — first pass was too strong (mAP 0.60 -> 0.43), so it
   was softened to "a small amount"; detection mAP lands at **0.54**.
3. **Diverse tree instance data** — `make_forest_data` now samples sparse (6-11),
   medium (11-20) and dense (16-28) regimes with soil/grass/foliage backgrounds
   and occasional autumn trees; 400 scenes, `top_k` 45.
4. **Visible-instance relabel** — fully occluded crowns are dropped so the count
   is over visible trees; prototype count MAE 5.9 -> 4.4.
5. **Per-anchor masks** — `MASK_SIZE` 16 -> 24 and decode NMS 0.5 -> 0.4 removed
   the over-fragmentation: per-anchor count MAE 8.7 -> **1.7**.

- Final: detection mAP@0.5 0.54 (noise + clouds); instance prototype IoU 0.73 /
  MAE 4.40, per-anchor IoU 0.64 / MAE 1.69.
- All notebooks execute; 162 tests pass; ruff clean.


### 2026-09-22 01:00 — Round 22 (educational improvements)

- **Learning objectives + exercises** added as a markdown box to notebooks 05-08
  (what each notebook teaches, plus 2-3 exercises).
- **Failure gallery** added to notebook 08: greedy TP/FP/FN matching, drawn as a
  3x5 grid (green = matched, red = false positive, yellow = missed). Re-ran the
  notebook (mAP@0.5 0.599; car 0.196). The gallery shows the model's real errors:
  false positives in dense urban blocks, missed buildings in coastal cities.
- **Fast mode**: a `FAST` flag in notebook 08 scales samples/epochs for a quick
  smoke run.
- **README**: documented the pip-installed `torch`/`scikit-learn` extras and the
  training-notebook runtime exception.
- All notebooks execute cleanly; 162 tests pass; ruff clean.


### 2026-09-21 23:30 — Round 21 (training-notebook inspection + educational review)

- Re-ran all training notebooks after the dataset-generation fixes.
  - 05 classification: val accuracy **0.80** (grid now spans all classes).
  - 06 segmentation: pixel accuracy **0.86**.
  - 07 cloud: IoU **0.91**, Dice **0.96**.
  - 08 detection: mAP@0.5 **0.60** (car 0.20, building 0.88, parking 0.88);
    instance prototype IoU **0.82** (det 0.98), per-anchor **0.69** (0.94).
- Fixed the classification qualitative grid (was dominated by arid/coastal):
  now samples round-robin across classes.
- Wrote an educational review in `VISUAL_QA.md`: missing objectives boxes,
  exercises, a test split, failure galleries, a fast mode, and README notes on
  the pip extras.


### 2026-09-21 18:30 — Round 20 (dataset-generation iterations)

Visual inspection of notebooks 01-04, then four fixes (one per iteration):

1. **Hillshade** — `_terrain` now emits a continuous grayscale relief (faded in
   mainly on slopes) instead of a binary white/black mottle; mountains read as
   ridges/valleys.
2. **Water** — new `_ripples` helper replaces the straight `_lines` streaks, so
   water no longer looks banded.
3. **Urban density** — a second, smaller building is placed in ~60 % of blocks
   (with road clearance), so blocks are no longer large bare-concrete slabs.
4. **Shadows** — object shadow alpha 0.30 -> 0.42 and building shadow
   0.14/0.24 -> 0.18/0.30, giving darker, more consistent drop shadows.

All four dataset notebooks re-executed; 162 tests pass; ruff clean.


### 2026-09-21 15:40 — Round 19 (inspection-driven, 3 iterations)

Visual inspection of notebooks 03 and 08 + code review, then three iterations:

1. **Coastal city realism** — buildings now sit on a jittered block grid kept
   clear of the coast road and cross streets (no slabs on roads); the marina
   basin is water-filled with a quay edge.
2. **Car realism / detectability** — cars and trucks are drawn at a realistic
   ~4-6 px (96 px frames) instead of ~3 px. Detection mAP@0.5 0.555 -> **0.593**
   and car AP 0.12 -> **0.18** (building 0.89, parking 0.84, boat 0.68, rock
   0.50, tree 0.46).
3. **Propagation + docs** — re-ran notebooks 03/04/06/07 with the new scenes and
   car sizes; updated the diversity analysis (eleven scene types incl.
   `coastal_city`) and the detection read-out; refreshed `VISUAL_QA.md`.

- Note: a `base=48` detection model reached 0.576 offline but made the notebook
  too slow (>20 min with data generation), so it was reverted to `base=32`.
- Next: class-frequency-weighted loss for rare classes; test-time flip TTA;
  trim detection runtime; 128 px for cars.


### 2026-09-21 11:30 — Round 18 (coastal cities, field boundaries, docs)

- **Coastal cities**: new `coastal_city` scene — sea + beach, a rubble
  **breakwater**, **piers** on pilings, a sheltered **marina** with finger docks
  and moored boats, plus a coast road, waterfront buildings, parking, cars and a
  park. Registered in `SCENES`, covered by a new test, inspected in notebook 03.
- **Field boundaries**: `forest_fields` now fills the agricultural half to the
  top/bottom/right frame edges (was inset by 6 %) and fills the woodland half
  with canopy instead of bare soil. Inspected in notebook 03.
- **Anchors**: notebook 08 `kmeans_anchors` uses scikit-learn `KMeans(n_init=10)`
  (added as an `install-sklearn` pixi task) instead of a hand-rolled k-means.
- **Docs/comments**: short docstrings added to notebook helpers and key `mlpsyn`
  helpers; 1-5 line inline comments added to the modelling notebooks.
- **Qualitative grids**: detection (08) and classification (05) now show a
  `3 x 5` validation grid; segmentation/cloud/instance grids already qualify.
- **Detection**: `coastal_city` added to the dataset (breakwater->rock,
  pier->building, marina->parking); mAP@0.5 **0.555** on the richer mix
  (building 0.84, parking 0.78, boat 0.70, tree 0.45, rock 0.44, car 0.12).
- All notebooks re-executed; 162 tests pass; ruff clean.


### 2026-09-21 09:05 — Round 17 (urban/coastal detection refocus)

- **Change**: notebook 08 detection task refocused on **building, rock, tree,
  car, boat, parking** with a dataset that is mostly dense `urban` blocks plus
  `urban_fringe` and `coastal (beach)` scenes (mapping silo->building,
  truck->car, conifer/bush/orchard->tree). Added per-image brightness/contrast
  jitter and raised the detection resolution to **96 x 96 (24 x 24 grid)**, while
  the forest instance section stays at 64 px via new `FOREST_SIZE`/`FOREST_GRID`.
- **Iterations / results**:
  - 64 px, new classes, 6 anchors, flips: mAP@0.5 **0.406**;
  - + photometric jitter + more data (600): **0.454**;
  - + 96 px (360 samples, 150 epochs): **0.594** (building 0.96, parking 0.93,
    boat 0.67, tree 0.53, rock 0.37, car 0.09).
  Cars stay hard even at 96 px (car ~4 px); 128 px is the next lever.
- **Also**: tried a stride-2 (32x32) head at 64 px — it did not train (mAP
  collapsed to ~0.03 even for buildings), and focal loss / 8 anchors were
  slightly worse than BCE with 6 anchors.
- **Cost**: notebook now runs ~7 min (detection data ~3 min + training ~2 min).


### 2026-09-20 21:10 — Round 16 (prototype vs per-anchor masks)

- **Change**: notebook 08 gained a second instance head, `AnchorMaskDetector`,
  that predicts one `16 x 16` mask per `(cell, anchor)` directly (no prototypes),
  trained on GT masks cropped to their box and decoded by resizing to the
  predicted box. Added a tradeoff table (params, train time, ms/image, IoU,
  detection, count MAE) and a GT/prototype/per-anchor figure.
- **Result** (same detector, data, flips, 120 epochs):
  - prototype masks: 144.8k params, 109.6 s train, 2.3 ms/img, IoU **0.816**,
    detection **0.99**, count MAE 1.12;
  - per-anchor masks: 153.6k params, 69.9 s train, 1.9 ms/img, IoU **0.687**,
    detection 0.92, count MAE **0.98**.
  The prototype head gives the best masks at ~1.6x training cost; the per-anchor
  head is cheaper and counts slightly better but masks overlapping crowns worse.
- **Note**: the per-anchor target/decode must both be box-relative, otherwise
  the model learns full-image masks and decode fails (a first attempt scored
  IoU 0.32).


### 2026-09-20 19:40 — Round 15 (detection + instance improvements)

- **Change**: notebook 08 improved with random flips (images and targets together),
  more data (detection 360, forest 360), 6 detection anchors, 140 / 120 epochs
  and best-checkpoint selection by mAP / instance IoU.
- **Bug fixed**: `flip_forest_batch` flipped objectness/boxes/masks but not the
  instance-id tensor, so mask targets were mismatched on flipped batches and the
  mask head collapsed (eval IoU 0). Flipping the ids too fixed it.
- **Result**: detection mAP@0.5 **0.41** (was 0.26; water 0.85, boat 0.60,
  building 0.39, field 0.28, vegetation 0.19, rock 0.14); instance **IoU 0.82**
  (was 0.67), detection **411/417 = 0.99**, count MAE **1.12**.
- **Follow-up**: vegetation/rock still weak (few-pixel objects at 64 px); runtime
  ~5 min, could be trimmed.


### 2026-09-20 18:05 — Round 14 (mask head on the detector)

- **Change**: notebook 08 instance section rebuilt. The two-headed U-Net +
  centre heatmap + watershed decoder is replaced by a **multi-head anchor
  detector**: objectness head, box head, an **extra mask head per anchor**
  (`P` coefficients per `(cell, anchor)`) and a **prototype branch with
  upscaling layers** (`16 -> 32 -> 64`). Instance mask =
  `sigmoid(sum_p coeff_p * proto_p)` cropped to the predicted box, painted in
  score order. Anchors are k-means tree boxes (3); `P = 16` prototypes.
- **Result**: count MAE **1.28** trees, instance IoU **0.67**, detection
  **234/281 = 0.83** (60 epochs, ~63 s). Detection head unchanged (mAP@0.5
  0.26).
- **Debug note**: an earlier version of the loop collapsed the mask branch
  (instance IoU 0.35); rewriting the batch/mask-target lines fixed it. Watch for
  mask collapse; consider ROI-cropped mask logits for sharper boundaries.

### 2026-09-20 16:45 — Round 13b (object detection to last position)

- **Change**: `06_train_object_detection.ipynb` -> `08_...` (last), so `07`
  semantic segmentation -> `06` and `08` cloud occlusion -> `07`. README index
  updated. No code/output changes.

### 2026-09-20 16:35 — Round 13 (renumber training notebooks)

- **Change**: `08_train_scene_classification.ipynb` -> `05_...` (simplest task
  first); the other training notebooks shift down: `05_object_detection` -> `06`,
  `06_semantic_segmentation` -> `07`, `07_cloud_occlusion` -> `08`. README now
  lists the full notebook index. No code/output changes.

<!-- entries below -->

### 2026-09-20 16:10 — Round 12 (anchor detection + tree instance segmentation)

- **Change**: notebook 05 reworked.
  - **R12-1 anchors**: 16x16 grid x 5 anchors/cell (k-means on training box
    shapes, shape-IoU distance); per-slot objectness/class/box targets
    (`tx,ty,tw,th`); loss `obj + 2*class + 2*box`; decode with sigmoid/exp + NMS;
    mAP@0.5 per class.
  - **R12-2 instance segmentation**: new section on overlapping forest canopies.
    Self-contained generator (soil material + irregular crowns, later crown wins
    on overlap) with exact instance masks; two-headed U-Net predicting canopy +
    centre heatmap; decode = top-hat peaks + nearest-peak (watershed) labelling;
    metrics = count MAE, per-instance IoU, detection rate; GT/pred colour figures.
- **Result**: detection mAP@0.5 = 0.261 (peaks ~0.266 at epoch 29, overfits
  after); water/boat strong (0.60/0.30), field weak (0.08). Instance
  segmentation: count MAE 0.00, instance IoU 0.98, detection 301/301.
- **Follow-up (R12-3)**: add a larger anchor / more field samples; more epochs
  worsen mAP, so consider mild augmentation or best-checkpoint selection.

### 2026-09-20 15:25 — Round 11 (explicit variable names in training notebooks)

- **Change**: notebooks 05–08 rebuilt with explicit names:
  `cx/cy`→`center_x/center_y`, `ci`→`class_idx`, `ix/iy`→`cell_x/cell_y`,
  `gx/gy`→`grid_x/grid_y`, `w/h`→`width/height`, `X/Y`→`images/labels`,
  `tp/fp`→`true_positives/false_positives`, `dets/gts`→
  `detections/ground_truths`, `mrec/mpre`→`recall_curve/precision_curve`,
  `perm/idx`→`permutation/batch_indices`, `cm`→`confusion`, and descriptive
  encoder/decoder names. Short names kept only where dense arithmetic needs them
  (`dx/dy` Gaussian offsets, `enc1..enc4`/`dec1..dec3`) with comments above.
- **Verified**: all four notebooks re-executed with no errors and equivalent
  metrics (detection mAP@0.5 0.35, segmentation acc 0.84 / mIoU 0.60, cloud IoU
  0.93 / Dice 0.97, classification acc 0.93).
- **Housekeeping**: ROADMAP Round 11 and VISUAL_QA updated.

### 2026-09-20 14:57 — Round 10 (loss/metric math + pre-training demos)

- **Change**: each training notebook (05 detection, 06 segmentation, 07 cloud,
  08 classification) gained a markdown section describing the **prediction and
  target spaces** and the **mathematical definition of the losses and metrics**,
  followed by a self-contained code cell that computes loss/metric values on
  toy prediction/ground-truth pairs *before any training*.
  - 05: CenterNet focal heatmap loss + L1 size/offset, IoU and mAP@0.5
    (all-point interpolation). Demo: focal 0.009 (correct cell) vs 5.544 (wrong
    cell), IoU 0.818 vs 0.0, AP 1.0.
  - 06: cross-entropy with `ignore_index=0`; pixel accuracy, per-class IoU and
    mIoU. Demo: CE 3.185 = manual, perfect logits -> 0, acc/mIoU 1.0.
  - 07: BCE-with-logits; IoU, Dice, pixel accuracy. Demo: BCE 0.273 = manual.
  - 08: categorical cross-entropy; accuracy, per-class accuracy, confusion
    matrix. Demo: CE 0.687 = manual.
- **Housekeeping**: all four notebooks re-executed with no errors; a small
  `gather` bug in the segmentation demo was fixed. Docs updated
  (ROADMAP Round 10, VISUAL_QA).

### 2026-09-20 14:01 — Round 9 (classification, multi-class detection, legend)

- **R9-1**: new `08_train_scene_classification.ipynb` — 7 scene classes
  (arid, coastal, cropland, forest, mountain, pasture, urban), one label per
  image; ambiguous `forest_fields` -> cropland and `urban_fringe` -> urban
  (documented). Balanced sampling (44/class), small CNN, cross-entropy; val
  accuracy 0.93 + per-class accuracy + confusion matrix. ~55 s.
- **R9-2**: reworked `05_train_object_detection.ipynb` to 6 classes (building,
  field, vegetation, rock, water, boat) with a per-class heatmap; evaluation is
  now **mAP@0.5 IoU** (precision-recall per class, all-point interpolation) plus
  a per-class colour legend on the predictions. mAP@0.5 = 0.35 (~100 s).
- **R9-3**: `06_train_semantic_segmentation.ipynb` gained a class colour legend
  and a manual seed + 30 epochs: pixel accuracy 0.87, mIoU 0.64.
- **Housekeeping**: all notebooks re-executed with no errors; `src`/`tests` still
  pass; ROADMAP/VISUAL_QA updated. Note: an initial detection run hung in
  nbconvert (a one-off MPS/kernel stall); re-running completed in 1m42s.

### 2026-09-20 12:26 — Round 8 (roads, segmentation, training notebooks)

- **R8-1 dead-end roads**: added `_close_network(tree, edges)` (raise every
  degree-1 cell to degree >= 2 using an unused edge) and used it in
  `fields_scene` and `_field_mosaic`. Test added.
- **R8-2/8-3 masks**: new `mlpsyn._mode` render flag; `generate_scene(..., mask=True)`
  draws flat semantic-class colours (relief/soft-alpha/rows suppressed);
  `mlpsyn.segmentation` maps the flat render to 13 classes (0 = unlabeled).
  `mlpsyn.sensor.cloud_alpha` + `clouds(..., return_mask=True)` expose the
  occlusion field. 5 new tests.
- **R8-4 notebook**: nb04 gained a 4-row figure (original, +boxes, semantic
  labels, cloud mask) for five scenes (4.63 MB, still < 5 MB).
- **R8-5 training notebooks**: installed torch 2.14 (pip, cp314 macOS arm64
  wheel; `pixi run -e dev install-torch`) and added three MPS notebooks:
  - nb05 object detection — class-agnostic CenterNet-lite; P 0.59 / R 0.52 /
    F1 0.55 / matched mIoU 0.62 (~100 s). Fixed a channel-broadcast bug in the
    heatmap MSE that had made the first run meaningless.
  - nb06 semantic segmentation — small U-Net; pixel acc 0.81, mIoU 0.56
    (~100 s).
  - nb07 cloud occlusion — small U-Net; IoU 0.94, Dice 0.97, acc 0.99 (~65 s).
  - Env needs `KMP_DUPLICATE_LIB_OK=1` and `OMP_NUM_THREADS=1` (set in the
    notebooks) to avoid a libomp crash.
- **Housekeeping**: 159 tests pass, ruff clean on `src`/`tests`; `pyproject`
  gains `pip` and the `install-torch` task; ROADMAP/VISUAL_QA updated.

### 2026-09-20 03:50 — Round 7, Iter 22 (R7-8 automatic diversity metrics)

- **Change**: new `mlpsyn.metrics` with `label_histogram`, `objects_per_scene`,
  `spatial_coverage` and `diversity_report` (label entropy + mean spatial
  coverage); exported from `mlpsyn`. nb04 gained a section printing a 30-scene
  report.
- **Result**: over 30 random scenes the vocabulary is well covered — 16 labels
  present, 7–61 objects/scene, label entropy 1.8, mean 4×4 spatial coverage
  0.71.
- **Tests**: 4 new metric tests (153 pass), ruff clean. nb04 max cell 7.0 s.
- **Next**: pixel-level segmentation masks (R5-13) — the remaining tooling item.

### 2026-09-20 03:30 — Round 7, Iter 21 (R5-12 COCO/YOLO export + split)

- **Change**: new `mlpsyn.annotations` with `category_index`, `yolo_lines`,
  `scene_to_coco`, `coco_dataset` and `train_val_test_split`; exported from
  `mlpsyn`. Boxes convert from the scene's bottom-left normalised format to
  pixel top-left (COCO) and normalised top-left (YOLO).
- **Notebook**: nb03 gained an "Exporting annotations and splitting a dataset"
  section printing COCO images/categories/annotations, a YOLO line and the split.
- **Tests**: 7 new annotation tests (149 pass), ruff clean. Coverage grid reduced
  to size 100 / dpi 60 so nb03 stays well under 10 s/cell (now 7.6 s max).
- **Next**: pixel-level segmentation masks (R5-13).

### 2026-09-20 03:05 — Round 7, Iter 20 (R7-7 orchard + greenhouse)

- **Change**: added `draw_orchard` (a soil block planted with a regular grid of
  small trees) and `draw_greenhouse` (a row of pale polytunnels) to `object.py`,
  `__all__` and `OBJECTS` (`orchard`, `greenhouse`). `fields_scene` now always
  plants one orchard on its flattest eligible cell (guaranteed appearance,
  elevation-consistent); `pasture_scene` places a greenhouse row ~45 % of the
  time.
- **Verified**: fields grid — the orchard reads as a planted block on level
  ground; pasture greenhouses read as rows of polytunnels. Object notebook now
  covers both.
- **Housekeeping**: 142 tests pass, ruff clean; roadmap object list updated.
- **Next**: tooling (COCO/YOLO export, segmentation masks) or more vocabulary.

### 2026-09-20 02:45 — Round 7, Iter 19 (R7-6 gentle-grade roads)

- **Item**: R7-6 — route roads/tracks along gentle ground.
- **Change**: `_spanning_tree(n, edges, weight=None)` now sorts edges by weight
  (minimum spanning tree). `fields_scene` and `_field_mosaic` weight by boundary
  height difference; `_field_mosaic` gained a `terrain` argument and the two
  boundary scenes pass their terrain. Added `_gentle_path` (lowest-slope
  candidate meander); forest tracks and the pasture farm track use it. Rivers
  already use `_low_valley_path`.
- **Verified**: 3×5 grid — forest/pasture tracks run along valleys and gentle
  ground; field roads cross level boundaries. New test for weighted MST and the
  terrain/valley/gentle helpers; 139 tests pass, ruff clean.
- **Next**: tooling (COCO/YOLO export, segmentation masks) or vocabulary.

### 2026-09-20 02:20 — Round 7, Iter 18 (R7-4/R7-5 elevation map)

- **Change**: replaced `_hillshade` with `_terrain(rng) -> (height, slope,
  hillshade)` and added `_sample`, `_pick_by_elevation`, `_low_valley_path` and
  `_relief_overlay`. The hillshade light is fixed upper-left so it agrees with
  the object drop shadows (shadow consistency).
- **Applied**: `mountain` places snow on high ground, conifers on mid slopes,
  boulders on steep slopes and ponds in low basins; `forest`/`wilderness`/
  `fields` route rivers along the lowest candidate meander; `fields` assigns
  crop/woodland/fallow from cell height/slope; `forest`, `wilderness`,
  `pasture` and `fields` draw a soft relief overlay.
- **Verified**: 4×5 terrain grid — rolling relief, valley-following streams and
  elevation-consistent mountain features. 139 tests pass.
- **Open**: roads still do not follow contours (R7-6).

### 2026-09-20 02:10 — Round 7, Iter 17 (R7-3 wilderness + pasture)

- **Change**: added `wilderness_scene` (foliage background, road-less continuous
  canopy, clearings, optional valley stream, high density) and `pasture_scene`
  (meadow tone variation, gravel farm track, hedgerows, tree clumps, farmstead
  buildings + silo, pond). Registered both in `SCENES` (10 types) and tests.
- **Verified**: 2×5 grid — wilderness reads as a continuous canopy; pasture as
  open farmland with a farm and hedges.
- **Housekeeping**: density floors later trimmed for notebook speed.

### 2026-09-20 02:00 — Round 7, Iter 16 (R7-2 parking, plazas, parks)

- **Change**: new `draw_parking_lot` (asphalt pad + stall lines + parked cars)
  and `draw_plaza` (paved square + fountain or planted centre + corner trees),
  added to `__all__` and `OBJECTS` (`parking`, `plaza`). Urban reserves 2–4 park
  blocks, 1–2 parking lots and 0–1 plaza per seed; rejected amenity cells fall
  through to buildings.
- **Verified**: 2×5 urban grid and close-ups — parking stalls with cars and
  fountains/planting are clearly readable; empty concrete blocks are reduced.

### 2026-09-20 01:50 — Round 7, Iter 15 (R7-1 buildings off roads)

- **Item**: buildings crossed roads and some roads looked like they led nowhere.
- **Change**: urban tracks each road as `(centreline, width)` in `corridors`;
  added `_distance_to_polyline`, `_road_clearance` and `_near_road`. Building,
  pool, parking and plaza sizes are derived from the local road clearance, so
  footprints fit inside blocks. The grid and arterial span the frame, so no road
  dead-ends inside it.
- **Verified**: 5-seed urban grid — no building crosses a street.
- **Next**: amenities (parking/plaza/parks).

### 2026-09-19 16:30 — Round 6, Iter 14 (R5-10 continuous wadi)

- **Item**: R5-10 — the arid wadi read as a chain of grey patches.
- **Change**: `arid_scene` now draws the wadi as one continuous feature: a pale
  bank ribbon (`width*1.6`), a full-opacity gravel bed (`width`, alpha 1) and a
  darker thalweg centreline; meander resolution raised (n=26) and orientation
  randomised. Removed the low-alpha gravel fill that let sand show through.
- **Verified**: 5-seed grid and a 420 px close-up — an unbroken dry riverbed
  with a bank; no patchiness.
- **Housekeeping**: nb03 arid analysis updated; `VISUAL_QA.md` R5-10 marked done.
- **Next**: R5-11 per-seed global parameters + shadow consistency, then tooling.

### 2026-09-19 16:15 — Round 6, Iter 13 (R6-6/R6-7 tests, speed, docs)

- **Tests**: added mosaic-tiling, Voronoi-area, spanning-tree-frontage, sensor
  ordering, mild/bounded-noise and clamping tests; removed the obsolete
  "trees not inside plots" test (fields now tile). 131 tests pass, ruff clean.
- **Speed**: the scene coverage cell had grown past 10 s. Added a small
  `_material_cached` LRU (size ≤ 256), disabled axes autoscale in `_compose`,
  reduced crop-row density (spacing 0.02–0.035, ≤ 45 rows, no rows on fallow
  grass), and switched all coverage grids to **5 columns** per `AGENTS.md`.
  Largest cell is now 6.2 s; notebooks: nb01 4.4 s, nb02 3.1 s, nb03 19.2 s,
  nb04 14.8 s.
- **Docs**: `ROADMAP.md` Round 6 plan marked done; `VISUAL_QA.md` Round 6
  backlog/progress/inspection notes added.
- **Next**: R5-10 continuous wadi, then R5-11 per-seed global parameters.

### 2026-09-19 16:05 — Round 6, Iter 12 (R6-5 boundary scenes)

- **Change**: extracted `_field_mosaic` (Voronoi cells + road spanning tree +
  hedgerows) and reused it for the farmland half of `forest_fields` and
  `urban_fringe`; removed their 2×3 rectangle grids and the now-unused
  `draw_field_plot` import and dead scene helpers.
- **Verified**: 5-seed grids — the farmland halves are irregular road-bounded
  mosaics abutting the soft region boundary.
- **Next**: tests, speed and docs.

### 2026-09-19 15:50 — Round 6, Iter 11 (R6-3/R6-4 fields mosaic)

- **Change**: rebuilt `fields_scene`. Jittered sites → `_voronoi_cells`
  (pure-numpy half-plane clipping) tile the frame; each cell is crop / soil /
  fallow grass / woodland with polygon crop rows (`draw_field_polygon`, new in
  `object.py`). `_shared_edges` + Kruskal `_spanning_tree` give a road network
  (asphalt country roads + gravel dirt tracks, `shoulder=False`) so every field
  has frontage; hedgerows line a subset of the remaining edges; a river crosses;
  silos sit by roads; woodland cells are tree-filled via `Path.contains_points`.
- **Why**: the old layout was a lattice of rectangles each surrounded by grass,
  with no road access.
- **Verified**: 5-seed and 420 px close-ups — irregular parcels that tile the
  ground, bounded by roads/tracks/hedges/river/woodland. No rectangle-in-grass.
- **Next**: reuse the mosaic in the boundary scenes.

### 2026-09-19 15:35 — Round 6, Iter 10 (R6-1/R6-2 sensor order + bounded noise)

- **Change**: `mlpsyn.sensor` reworked. `apply_sensor` now owns the physical
  chain **atmosphere (haze → clouds) → optics (blur) → detector (noise)** and
  accepts `haze_strength`/`cloud_coverage`, so noise is never applied before
  atmospheric effects. Added `atmosphere()`. Noise defaults are fixed and
  clamped: `GAUSSIAN_SIGMA=8`, `MAX_GAUSSIAN_SIGMA=14`, `POISSON_SCALE=600`,
  `MIN_POISSON_SCALE=220` (both give a comparable ~7–8/255 std). Notebook 04 now
  applies one mild noise to every frame via a single `apply_sensor` call.
- **Verified**: ordering test (`apply_sensor == gaussian(atmosphere(...))`),
  mild/bounded and comparable-strength tests, clamping test. Visual: fine grain
  sits on top of cloud/haze in the zoom; no frame over-noised.
- **Next**: agricultural layout realism.

### 2026-09-19 14:22 — Round 5, Iter 9 (R5-9 mountain elevation shading)

- **Item**: R5-9 — `mountain` read as a flat rocky plateau; the thin ridge
  shadow/highlight bands were almost invisible.
- **Change**: added `_elevation_field` (summed random sinusoids + a few Gaussian
  hills) and `_hillshade`, a Lambertian shaded-relief RGBA overlay (white on lit
  slopes, black on shaded ones, alpha growing with deviation from the mean).
  The overlay is drawn at zorder 1 over the rock ground; ground patches moved to
  zorder 2. Removed the old ridge-band loop.
- **Verified**: 5-seed and 10-seed mountain rows show broad lit/shaded slopes
  with soft transitions; light azimuth varies per seed. No hard banding.
- **Housekeeping**: nb03 mountain analysis updated; all four notebooks
  re-executed (nb03 3.33 MB, nb04 3.69 MB, every grid < 5 MB); 125 tests pass;
  ruff clean on `src`/`tests`.
- **Next**: R5-10 continuous wadi channel, then R5-11 per-seed global parameters.

### 2026-09-19 14:15 — Round 5, Iter 8 (R5-8 soft region boundaries)

- **Item**: R5-8 — the `forest_fields` and `urban_fringe` region boundaries were
  hard lines (a straight/rectangular fill edge).
- **Change**: added `_organic_edge` (the existing wavy split plus a smoothed
  high-frequency wobble) and `_soft_edge`, which draws three nested,
  increasingly wide bands of the region material on the neighbour side with
  alpha 0.45/0.25/0.10. All bands share one wobble field so they nest smoothly
  (independent wobbles produced visible contour stripes). Applied soil↔grass in
  `forest_fields` and concrete↔grass in `urban_fringe`.
- **Verified**: 5-seed and 400 px close-up renders — the boundary is now a
  mottled transition band, no hard line and no stepped contours. Trees sit in
  the transition, reading as woodland thinning into farmland.
- **Housekeeping**: nb03 scene analysis updated (both defects removed); nb01–nb04
  re-executed (nb03 3.3 MB, all grids < 5 MB); 125 tests pass; ruff clean on
  `src`/`tests` (pre-existing notebook import-order warnings remain).
- **Next**: R5-9 mountain ridge/elevation shading, then R5-10 continuous wadi.

### Round 5 (cont.) — scenes, 10-seed grids, diversity notebook

- **Sensor**: removed `vignette` and `jpeg` (camera artefacts, not satellite);
  `EFFECTS` now {clean, gaussian, poisson, blur, haze, clouds}.
- **New scenes**: `coastal` (shore, foam, boats, rocks), `mountain` (rock ground,
  snow patches, conifers), `arid` (sand, gravel wadi, rocks, scrub) and two
  boundary scenes `forest_fields` (woodland next to farmland) and `urban_fringe`
  (city next to fields, optionally split by a river). `SCENES` now has 8 types.
- **Notebooks**: coverage grids use **10 seeds** per type; added a
  `check_figure_size` helper (prints and asserts PNG < 5 MB) called before every
  `plt.show()`. Fixed a single-row subplot indexing bug (13 objects now).
- **Notebook 04**: new `04_scene_diversity.ipynb` — 5x5 grid of 25 random scene
  types with random sensor treatment and controlled cloud cover (7/25 cloudy,
  72 % clear).
- **Roadmap**: added milestone 9 (Visual QA & diversity); updated materials,
  objects and scene lists.
- **Visual findings**: boundary scenes have hard straight region edges (R5-8,
  medium); mountain lacks ridge shading (R5-9, medium); arid wadi is a chain of
  patches (R5-10, low).
- **Sizes**: nb01 1.85 MB, nb02 1.03 MB, nb03 3.28 MB, nb04 1.85 MB; every grid
  < 5 MB. 125 tests pass, ruff clean.

### Iter 3 — new materials (R5-3)

- **Change**: added `gravel` (dense small rounded stones on a grey-brown base)
  and `mud` (dark wet soil, bent cracks, pale puddle patches) to `materials.py`,
  `MATERIALS`, `MATERIAL_DESCRIPTIONS` and `__all__` (14 materials total).
- **Verified**: 5-seed grids — gravel reads as loose stones; mud as wet ground
  with cracks/puddles. A first mud version showed faint coloured specks; clod/
  mottle/speckle jitter was reduced.
- **Housekeeping**: nb01 gallery made dynamic (5 columns) to fit 14 materials;
  analyses updated; 116 tests pass; ruff clean; notebooks re-executed.

### Iter 2 — new objects (R5-2)

- **Change**: added `draw_silo`, `draw_pool`, `draw_truck`, `draw_hedgerow` to
  `object.py` and `OBJECTS` (now 12 objects). Integrated into scenes: `fields`
  gets 1–2 silos and 1–2 bush hedgerows on the margins (plus `concrete` as a
  material); `urban` gets backyard `pool`s (6% of blocks) and `truck`s (22% of
  vehicles).
- **Verified**: object grid (3 figures of 4 objects × 5 seeds) — truck reads as a
  box truck, silo as a ribbed circular structure with a domed roof (rebuilt from
  the first concentric-ring version), pool as a water rectangle with a tiled
  deck, hedgerow as a line of bushes. Scenes show silos/hedgerows on field
  margins and trucks/pools in the city.
- **Housekeeping**: updated the scene label test; nb02 materials list gained
  `concrete`/`asphalt`; nb02/nb03 analyses updated; 112 tests pass, ruff clean;
  notebooks re-executed.

## Round 5

### Iter 1 — sensor + atmosphere module (R5-1)

- **Change**: new `src/mlpsyn/sensor.py` with `gaussian_noise`, `poisson_noise`,
  `blur`, `vignette`, `jpeg`, `haze`, `clouds`, `apply_sensor` and an `EFFECTS`
  registry. Exported from `mlpsyn.__init__`. Schelling clouds use a multi-octave
  field, soft alpha and an offset ground shadow.
- **Notebook**: added a "Sensor and atmospheric effects" section to nb03 with an
  8-effect × 5-seed grid (fields scene) plus a visual analysis.
- **Verified**: grid inspected — poisson/blur/haze/clouds obvious; gaussian,
  vignette, jpeg subtle but present. Notebook size kept to ~5 MB by using
  size=120/dpi=70.
- **Housekeeping**: 108 tests pass (12 new in `tests/test_sensor.py`), ruff clean.

### Iter 12 — snow relief + asphalt cracks (P2)

- **Change**: added `_cracks` (short bent random-walk polylines) and used it for
  `asphalt` instead of long `_lines`. Added a second low-alpha blue-grey mottle
  to `snow` for relief.
- **Verified**: 5-seed grids — asphalt no longer has edge-long scratches; snow is
  no longer featureless white.
- **Housekeeping**: nb01 asphalt/snow analyses updated; tests/ruff clean;
  notebooks re-executed.

### Round 4 summary (start 08:26, ~45 min)

12 iterations, one item each; notebooks re-executed and analyses refreshed along
the way. All P0 (rotated-clip, rock material, rock object, conifer), P1
(tree/bush highlights, sand, field rows, forest clearings, urban variety) and P2
(pond sheen, building shadow, snow, asphalt) items are done. 96 tests pass, ruff
clean. Only roadmap items remain (linear-feature masks, seamless materials,
satellite background alignment).

### Iter 11 — building shadow softening (P2)

- **Change**: `draw_building` shadow is now two offset layers (scale 1.0 α0.24,
  scale 1.07 α0.14) instead of one hard α0.35 rectangle.
- **Verified**: 5-seed grid — softer shadow fringe; buildings still read cleanly.

### Iter 10 — pond sheen softening (P2)

- **Change**: `draw_pond` sheen replaced by 2–3 overlapping translucent ellipses
  (α0.35) instead of a single hard-edged light polygon.
- **Verified**: 5-seed grid — sheen reads as soft reflected light, no floating
  sheet.
- **Housekeeping**: nb02 pond/building analyses updated; notebooks re-executed;
  removed a now-unused `_blob` import in `object.py` (ruff); tests/ruff clean.

### Iter 9 — urban building variety / greenery (P1#9)

- **Change**: `urban_scene` building size range widened to 0.32–0.62·step, tree
  probability 0.12→0.16, park blocks now 1–3 at 0.75 probability.
- **Verified**: 5-seed grid — more varied building sizes/colours and more
  greenery; seed 3 is park-heavy (9 objects) but still plausible.
- **Housekeeping**: nb03 urban analysis updated.

### Iter 8 — soft forest clearings + density (P1#8)

- **Change**: added `alpha` to `fill_patch`; `_ground_patches` now nests three
  low-alpha (0.18) fills per clearing so edges fade into the ground. Forest base
  density raised to `size²/4600` (clamp 45–120) and stands to 4–7.
- **Verified**: 5-seed forest grid — counts 77–86 at 600px (consistent), soft
  clearings, no paint-splotch edges.
- **Housekeeping**: nb03 forest analysis updated; a first ruff run flagged a long
  line in `_ground_patches`, fixed; tests/ruff clean; notebooks re-executed.

### Iter 7 — `field_plot` row contrast + rotated clip (P1#7)

- **Change**: row colour in `draw_field_plot` is now the fill colour darkened to
  55% (instead of a jittered `_CROP_COLORS` entry), and rows are clipped with
  `TransformedPatchPath(plot)` so they stay inside rotated plots.
- **Verified**: crop and grass fills at 25° all show clear parallel rows; no
  rows spilling outside the footprint.
- **Housekeeping**: nb02/nb03 field analyses updated; tests/ruff clean; notebooks
  re-executed.

### Iter 6 — `sand` full-tile ripples (P1#6)

- **Change**: extended the ripple parameter range in `materials.sand` from
  `t = linspace(-0.8, 0.8)` to `t = linspace(-1.2, 1.8)`, so each ripple spans
  the whole projected width of the tile.
- **Verified**: 5-seed grid — ripples now cover the full tile at every seed; the
  plain quadrant/left-half boundary is gone.
- **Housekeeping**: notebook sand analysis updated; tests/ruff clean; notebooks
  re-executed.

### Iter 5 — `tree`/`bush` highlights (P1#5)

- **Change**: removed the single large bright highlight from `draw_tree`; two
  loops now add 3–5 medium and 2–3 small foliage highlights. In `draw_bush`,
  satellite blobs shrank to 0.08–0.14·size and 2–3 small highlights were added.
- **Verified**: 5-seed grid — canopies are mottled with small highlights instead
  of one flat bright blob.
- **Housekeeping**: notebook tree/bush analysis updated.

### Iter 4 — `conifer` object (P0#4)

- **Change**: `draw_conifer` now draws three overlapping jagged foliage rings
  (14–20 vertices, alternating outer/inner radius, inner ≈ 0.5–0.66·outer) over
  a base canopy, plus mid/dark centre discs. Replaced the thin-tine rosette.
- **Verified**: 5-seed object grid — reads as a dense fir crown, not a black
  spiky starburst. Scenes show jagged dark-green crowns in the forest.
- **Housekeeping**: tests/ruff clean; notebooks re-executed; nb02 conifer/rock
  analyses updated; `VISUAL_QA.md` P0 cleared.

### Iter 3 — `rock` object (P0#3)

- **Change**: `draw_rock` rebuilt as a rounded `_smooth_blob` boulder with a
  shadow ellipse, a lit facet (top-left), a shaded facet (bottom-right) and a
  subtle outline.
- **Verified**: 5-seed object grid — plausible boulder, no folded-paper look or
  grey wedges.

### Iter 2 — `rock` material (P0#2)

- **Change**: `rock` material rebuilt from small confetti plates to large
  overlapping angular slabs (n ≈ size²/500, radius 0.11–0.26) with lit/shaded
  facet polygons; removed the long straight crevice lines.
- **Verified**: 5-seed material grid — reads as a rocky/scree face in muted
  brown/grey. (First attempt with many small 0.07–0.18 slabs still looked like
  shattered glass; enlarged slabs fixed it.)
- **Housekeeping**: notebook gallery + coverage rock analyses updated.

## Round 4

### Iter 1 — `fill_patch` rotated clip (P0#1)

- **Change**: `materials.fill_patch` now clips the rotated texture with
  `TransformedPatchPath(patch)` instead of `set_clip_path(patch)`.
- **Why**: the texture image was rotated about the object centre but the clip
  stayed axis-aligned, so material spilled outside rotated footprints
  (axis-aligned octagon) and the true footprint outline appeared as an "extra"
  rotated rectangle. Visible on buildings/plots at 20°/55°.
- **Verified**: rotation demo at 0/20/55° — fill, outline and bbox now coincide.
- **Housekeeping**: 96 tests pass, ruff clean, all three notebooks re-executed,
  the nb02 rotation/coverage analyses updated, `VISUAL_QA.md` backlog updated.

## 2026-11-22 19:31 — Maths review of the modeling notebooks

- **Scope**: notation and correctness review of the formulas in notebooks 05-08
  (plus the diversity metrics of dataset_qa/04); formulas are now recalled where
  the quantity is used (softmax, cross-entropy, weighted CE, BCE, IoU/Dice,
  precision/recall, ECE, temperature scaling, shape IoU, target encoding and
  decoding, Smooth-L1, mAP, mask BCE + soft Dice, count MAE/MAPE, ceiling accuracy
  of the noisy labels, sample std over seeds). One notation block per notebook
  (`B`, `C`, `S`, `A`, `P`, `N`, `\sigma`, `\mathbf 1[\cdot]`).
- **Bugs found and fixed**:
  - 08: boxes were trained on raw `t_x, t_y` but decoded through a sigmoid;
    decoding is now raw in `decode_predictions` and `decode_anchor`. Test mAP@0.5
    0.417 -> 0.566, forest test count MAE 2.80 -> 1.27, instance IoU 0.572 -> 0.722,
    detection rate 454/654 -> 624/654.
  - 08: class-loss formula was normalised by `P` instead of `P*C`; the toy
    "manual BCE" omitted `pos_weight` (0.049 vs 0.052, now equal); "at most 16
    objects" -> 24; `mplsyn.metrics` cited for AP (it is the notebook function).
  - 07: text said the best-IoU checkpoint is kept but the final epoch was used
    (unstable after the torch 2.15 upgrade: IoU 0.673). Now validates every epoch
    and restores the best checkpoint (val IoU 0.824, test 0.804). ECE last bin is
    closed on the right. Wording on calibration fixed (fitted `T = 0.3 < 1` means
    under-confident, not over-confident).
  - 05: `np.std` -> sample std (`ddof=1`) for the 3-seed spread; added the label
    noise accuracy ceiling `(1-m) + m*c = 0.825`.
  - 06: mIoU text corrected (classes with non-empty union; IoU pools unlabeled
    pixels, unlike loss/accuracy); weighted-CE formula; baseline wording.
- **Stale text updated** from the new outputs (08 read-outs, 07 ~79 % baseline).
- **Open point**: 06 IoU counts predictions on unlabeled pixels as false positives;
  restricting IoU to labelled pixels would be more standard (not changed here).

## 2026-11-22 21:20 — IoU on labelled pixels (06)

- **Change**: the per-class IoU in notebook 06 (toy example, `evaluate`,
  `per_class_iou`) now ignores unlabeled pixels (class 0), as the loss and the
  pixel accuracy already did. A prediction on an unlabeled pixel no longer counts
  as a false positive. The maths block and the key-terms text say so.
- **Checkpoint fix**: the text promised the checkpoint with the best validation
  mIoU, but the loop kept the last epoch. It now validates every epoch and
  restores the best checkpoint (validation mIoU 0.494).
- **Results (re-executed)**: validation mIoU 0.492 -> 0.494, test mIoU 0.499 ->
  0.501 (pixel accuracy 0.801 unchanged); plain vs class-weighted CE mIoU
  0.342/0.449 -> 0.343/0.451. The read-outs still hold.
- This closes the open point of the previous maths-review entry.

## 2026-11-22 22:00 — Split notebook 08 into detection (08) and instance segmentation (09)

- **Change**: `08_train_object_detection` keeps the urban/coastal anchor detector
  (41 cells); the new `09_train_instance_segmentation` holds the per-anchor mask
  head on forests (27 cells). Each has its own intro, objectives, exercises, key
  terms, Colab install cells, setup cell and "Interpreting these numbers".
- **Self-contained maths in 09**: a recap cell restates the anchor encoding and
  decoding (shape IoU, `t_x, t_y, t_w, t_h`, raw regression) with the notebook's
  own notation (`S=16`, `A=3`), and the loss cell now writes the objectness and
  Smooth-L1 terms explicitly instead of pointing to the detection section.
  `box_iou` and the `torchinfo` / `kmeans_anchors` imports are local to 09.
- **Text fixed on the way**: 08's resolution read-out said halving the resolution
  quarters a car's pixel area, but 96 -> 64 px divides it by 2.25; 09 no longer
  claims cloud cover for forests (the forest generator only adds noise and blur).
  08's exercise on `decode_anchor` became one on `decode_predictions`.
- **Results (re-executed)**: 08 is unchanged (val/test mAP@0.5 0.525 / 0.566).
  09 now starts from a fresh random state instead of the one left by the detector
  training: test count MAE 0.80 (MAPE 6 %), instance IoU 0.733, detection 624/654
  (before the split: 1.27 / 0.722 / 624/654); the error now grows monotonically
  with canopy density, and the read-out was updated.
- **Docs**: README (list + results table refreshed with the current numbers),
  `LEARNING_OBJECTIVES.md` (08 and 09 sections), `ROADMAP.md` (Round 46).
