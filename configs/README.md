# Configuration files

All settings are here. `src/config.py` is the only file that reads them, and every value is
written once.

| File | Content |
|---|---|
| `settings.json` | Paths, image size, split, noise levels, baselines, evaluation, failure rules |
| `pipeline_a.json` ... `pipeline_f.json` | Parameters of each pipeline; D and F also have their training settings |
| `experiments.json` | Parameter studies, ablations, noise and restoration studies |
| `final.json` | The pipeline used by `run_pipeline.py`. Written by `evaluate.py --select-final` |

`"base"` in a pipeline file means: take all parameters of that pipeline, then apply the
ones below. B starts from A, C from B, and D and F from C. After changing the file of the
final pipeline, run `evaluate.py --split val --select-final` again to update `final.json`
(`--split dev` compares only A, B and C, because D and F were trained on it).

All values were chosen on the development set (A, B, C) or its validation part (D, F).

## Pipelines A, B and C

| Setting | Meaning and reason |
|---|---|
| `channel` | `red` or `gray`. Polyps differ more from the tissue in red |
| `use_roi`, `roi_dark_thresh`, `roi_erode_size` | Ignore the black border: gray level up to 20 is border, and the valid area shrinks by a 15 px ellipse to drop its edge |
| `exclude_highlights`, `highlight_thresh` | Remove specular reflections (gray >= 230). Only in C, because the holes they leave need `fill_holes` |
| `enhancement` | `none`, `negative`, `log`, `gamma`, `stretch`, `hist_eq`, `clahe`, `laplacian`, `gradient`, `unsharp` |
| `gamma`, `clip_limit`, `tile_grid_size` | Used by `gamma` and `clahe` |
| `denoise` | `none`, `mean`, `gaussian`, `median`, `alpha_trimmed`, `butterworth` |
| `kernel_size`, `alpha_trim` | Window of the spatial filters; values dropped by `alpha_trimmed` |
| `cutoff_d0`, `order` | Butterworth low-pass filter |
| `segmentation` | `otsu`, `global`, `adaptive`, `edge` |
| `global_threshold` | Used by `global` |
| `block_size`, `c` | Used by `adaptive`; a negative `c` keeps pixels brighter than the local mean |
| `detector` | Used by `edge`: `roberts`, `prewitt`, `sobel`, `laplacian`, `log`, `canny` |
| `op_order` | `none`, `erode`, `dilate`, `open`, `close`, `open_then_close`, `close_then_open` |
| `se_shape`, `se_size` | Structuring element: `rect`, `ellipse` or `cross` |
| `min_area` | Remove objects smaller than this number of pixels |
| `fill_holes` | Fill holes, mainly those left by the reflections |
| `keep_largest` | Keep one object, because most images show one polyp |

## Pipelines D and F

| Setting | Meaning |
|---|---|
| `probability_threshold` | Probability above which a pixel is polyp. Chosen by `train.py` |
| `refine` | Apply the morphology of C to the mask. Chosen by `train.py` |
| `object_choice` | F: `largest` object (used) or most `confident` one (failure-fix study) |
| `prefilter`, `prefilter_size` | F: median filter before the U-Net, off (noise study) |
| `blur_sigmas`, `texture_window` | D: Gaussian sigmas and window of the context and texture features |
| `training` | Read by `train.py` only. `alphas` is the L2 strength tested for D |
| `notes` | Result of the last training |

## settings.json

| Setting | Meaning |
|---|---|
| `image_size`, `learning.work_size` | Working size of all pipelines; input size of the two models |
| `ground_truth_threshold` | A mask pixel above this value is polyp. Run `data.py` again after changing it |
| `external` | Second dataset (CVC-ClinicDB): its folders and mask threshold. Its masks have gray edges, so 127 is used |
| `split` | 30 % test; 20 % of the development set is validation; images with a thumbnail correlation above `duplicate_similarity` count as copies |
| `degradation` | Gaussian and speckle sigma, salt-and-pepper fraction, Poisson levels, blur kernel |
| `evaluation.failure_rules` | Limits that sort the worst images into failure categories |
