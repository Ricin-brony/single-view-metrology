# Markerless measurement and observation

Both commands take a photo, separate descriptions for a reference and a target, and the reference height in meters. The measurement command checks scene directions and shared support before calculating height. The inspection command exports the object masks and edge proposals for diagnosis.

## Local runtime

Use a separate Python 3.12 environment. The Windows runtime that successfully imported both model APIs was Python 3.12.10, PyTorch 2.6.0 with CUDA 12.4, and TorchVision 0.21.0. For other devices, use a matched build from the [official installation selector](https://pytorch.org/get-started/locally/).

```powershell
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-markerless.txt
```

Cache the following public checkpoints once. Both published repositories specify Apache 2.0. Model execution uses local files only. Grounding DINO locates each description, and SAM 2.1 segments its box.

```powershell
hf download IDEA-Research/grounding-dino-tiny --revision a2bb814dd30d776dcf7e30523b00659f4f141c71 --include "*.json" "*.txt" "model.safetensors"
hf download facebook/sam2.1-hiera-tiny --revision de431c4043854a71d8101e17995dfe596bf101a5 --include "*.json" "model.safetensors"
```

[Grounding DINO checkpoint and license](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) · [SAM 2.1 checkpoint and license](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5)

Complete checkpoint directories can also be passed with `--detector-model` and `--segmenter-model`. The default `--device auto` uses CUDA when available. Use `--device cpu` to run on CPU explicitly.

## Measure one photo

Run from the repository root. Use two upright objects with visible tops and feet on the same horizontal surface. Include independent straight edges along two horizontal directions and along the vertical. Use `--output` for the result folder and `--save-debug` to export an accepted case for replay.

```powershell
python -m src.metrology --mode markerless --image data/raw/markerless/2026-12-02-white-board/take-02/image.jpg --reference "right cardboard box" --target "left cardboard box" --reference-height-m 0.2058 --output results/markerless/take-02 --save-debug results/markerless/take-02/replay
python -m src.metrology --mode manual --input results/markerless/take-02/replay --output results/markerless/take-02/manual-replay
```

- `run.json` records model metadata, role assignments, edge candidates, scene directions and line residuals, support evidence, selected endpoints, and the final status. The same line cannot serve as both a measurement axis and independent evidence for the vertical. If competing scene fits remain, a rectangular support with four observed sides can corroborate the horizon before the final contact check.
- `overlay.png` shows the accepted endpoints and recovered geometry. `heights.csv` records a height for accepted runs. Rejections return exit code 1 with an empty height and an explanation. Capture or description suggestions are printed to stderr and included as `suggestion` in `run.json` when applicable.
- Replay stores the observed line segments and exact fitted vanishing points. The replay uses those points when the source image and lines match. After an edit to the lines, manual mode fits the edited lines again.

### December 2 development photos, Round 3 baseline

The same two role descriptions were used on all 15 full-resolution photos. The right box supplied the 20.58 cm scale. For take 02 the left box measured 30.84 cm against a tape reading of 30.76 cm, an absolute error of about 0.08 cm. The height solver received the reference height only.

| Photos | Accepted | Role ambiguity | Incomplete top or base evidence |
| --- | ---: | ---: | ---: |
| No markers in frame (9) | 1 | 6 | 2 |
| Spare marker board visible in background (6) | 0 | 3 | 3 |

All cases used natural image geometry. The spare board was outside the supporting surface, and marker identification was used only to audit the photos. The cohort uses the same objects and room, and was used during development.

### Round 4 development check

The same 15 originals, role descriptions, and 20.58 cm reference height were reused. The candidate stage retries unresolved pairs with corroborated views. Edge extraction combines line segments and image contrast at multiple scales and checks whether the observed top and bottom rims meet the same upright. The contact check still requires both feet to touch one visible support.

| Photos | Correct role pairs | Accepted | Still rejected |
| --- | ---: | ---: | --- |
| No markers in frame (9) | 9, up from 3 | 5, up from 1 | 3 edge-to-scene consistency checks and 1 competing scene frame |
| Spare marker board visible in background (6) | 6, up from 3 | 0 | 3 edge extractions, 2 competing scene frames, and 1 edge-to-scene consistency check |

The accepted takes were 01, 02, 08, 09, and 10. Their mean absolute error was 0.27 cm, the median absolute relative error was 0.89%, and the largest absolute error was 0.72 cm. Each saved scene replayed the same height. These are same-scene development photos. Future independent validation will use new physical setups and photos.

Ten real negative runs returned no height. They covered missing or ambiguous descriptions, reuse of one instance, cropped or occluded objects, and objects on different supports. The three appliance queries that could previously label the same refrigerator as a second oven or microwave now return an unresolved role. The different-support photo was rejected during scene-direction fitting. Shared-support rejection is also tested directly with synthetic separated and elevated contacts.

An isolated calibration probe used approximate manual endpoints and the EXIF focal-length tag to check scene-direction hypotheses. Take 11 remained unresolved with that prior. GeoCalib was reviewed as a source of independent focal-length and gravity evidence. The local checkpoint download did not complete, so there is no GeoCalib inference result for this cohort. [GeoCalib paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5636_ECCV_2024_paper.php) · [Official GeoCalib implementation](https://github.com/cvg/GeoCalib)

### Geometry close-out

The same nine fully marker-free development photos yielded seven heights. Take 06 gained a longer observed front rim connected to the same measured upright. Take 03 still has an occlusion ambiguity at the corner, and take 07 lacks a verified foot for its shorter box.

If scene fits compete and a full rectangular perimeter cannot arbitrate, the measurement can compare the retained fits. It requires a completed search with one rectangular support proposal, the same verified support and image endpoints in every fit, and a full height range no wider than 2.5% of the selected estimate. `run.json` records this check in `scene_measurement_agreement`. The result and manual replay use the highest-ranked scene fit. Take 11 produced 30.49 cm, with ten fits spanning 30.25–30.83 cm. The range describes variation across those fits.

All previously accepted marker-free cases retained their heights. Take 05 also yielded a height and has a spare marker board in the background. All ten real negative runs still returned no height. The retained development scenes can be replayed before independent evaluation on new objects and scenes.

### Shared-support follow-up

The edge observer now uses both selected object masks to determine whether a supplementary top rim is obscured or visually aligned with a stripe on the neighboring object. It requires image contrast along the continuation and pixels on both sides of it to belong exclusively to the neighboring object. The candidate upright and its endpoints are found before this check. The original scene direction and shared-support checks still determine whether to report a height. This use of contour ownership follows the distinction between occlusion boundaries and region texture in single-image occlusion research. [Hoiem et al., ICCV 2007](https://dhoiem.cs.illinois.edu/publications/iccv07hoiem.pdf)

On the same nine marker-free development originals and five fixed negative originals, the count of visually verified measurements rose from seven to eight. The seven earlier heights and their overlays were identical. All five negative photos were still rejected. Take 03 measured 31.54 cm against a tape reading of 30.76 cm and replayed the same value. Across the eight checked results, the median absolute relative error was 0.88%, versus 12.97% for the same-endpoint pixel ratio. One physical setup supplies all nine valid photos.

Take 07 remains a refusal in the default command. A diagnostic with the shorter box's own visible edge verified both feet on the same board, but nine competing fits produced heights from 31.24 to 32.27 cm, a 3.25% spread above the existing 2.5% limit. The board perimeter has two measured fragments on its least visible side. Their combined observed coverage is 18.20% when the gap is excluded. Parallel surfaces can share a vanishing line, so horizon evidence and foot contact serve separate purposes. [Criminisi, Reid and Zisserman, IJCV 2000](https://ora.ox.ac.uk/objects/uuid:9b99df78-df75-49a9-a1b8-1b38e1b173a8)

An offline experiment combined the observed perimeter fragments with a check that rejects a candidate box edge which follows the neighboring box's contour past the candidate foot. A full replay with the pinned detector and segmenter measured Take 07 at 31.61 cm against 30.76 cm. The earlier eight heights and overlays matched exactly, and the same five negative photos were refused. A replay with the perimeter change alone still refused Take 07. The perimeter experiment supported 35 fragmented and 35 intact synthetic rectangles and refused 47 negative configurations across 35 camera poses. These projected fixtures used exact masks. The 14 tagged archival board photos gave the same perimeter decisions in both versions. Local commands and input hashes are recorded under `results/markerless-acceptance/perimeter-study/`. New unmarked photos from distinct physical setups are needed to compare the default and experimental versions for independent acceptance.

## Inspect one photo

Run from the repository root. Replace the photo, descriptions, and known reference height with values for your scene. Short English descriptions are a starting point for the selected detector. Look at the mask overlay to verify each match.

```powershell
python -m tools.inspect_markerless --image data/raw/room.jpg --reference "wooden cabinet" --target "cardboard box" --reference-height-m 0.45 --output results/markerless/room
```

- `run.json` records the image hash, each role's detector query and selected index, all qualifying candidates, and the diagnostic status. It also records model metadata and elapsed observation time. CUDA runs include peak memory allocated by PyTorch.
- `edge_observations` in `run.json` records each role's measurements in pixels. Each candidate has a top point and a base point on a common observed segment, supporting boundary lines, and a ranking score. An empty candidate list includes the reason, such as a cropped mask or insufficient visible edges. The top-level status describes object selection and segmentation. Each role has its own edge status.
- `overlay.png` shows the selected boxes or unresolved candidates. It highlights the segmented reference in green and target in blue. Circles mark the top and base of candidate edges.
- `reference-mask.png` and `target-mask.png` are binary masks at the original image size. The command exports these when both roles have unique, distinct matches.
- Ambiguous descriptions, missing matches, and unavailable local models return status and exit code 1. Use the status and candidate count to choose a more specific description or identify a missing runtime or checkpoint.

The package and model transfer are separate from image inspection. Images stay on the local machine during inspection.

### Describe similar objects

Use `left chair`, `rightmost bookshelf`, or `chair on the right`. With multiple matching instances, the qualifier refers to their relative left-to-right order in the image. With a single instance, its center must fall clearly within the specified half. The first pass leaves candidates unresolved when their centers differ by less than 3% of image width or the chosen positional candidate scores more than 0.20 below another match. The complete candidate list remains in `run.json`.

When complementary left and right descriptions share the same object phrase, the detector can retry an unresolved role in overlapping views and in the mirrored photo. Its candidates map back to original-image coordinates. A recovered object needs agreement across crop windows and matching phrase evidence in an uncropped view. A strong competing instance can still leave the role unresolved. `run.json` records the views that corroborate the selected detection.

The built-in Chinese noun vocabulary is 椅子、柜子、箱子、纸箱、书架、冰箱、烤箱、桌子、花瓶、小柜、高柜. You can combine these nouns with supported side phrases, for example `左边的椅子` and `右边椅子`. The detector receives longer descriptions outside this vocabulary directly.

The role check also rejects apparent reuse of one instance or one of its parts when at least 95% of the smaller mask overlaps the other. Candidate edges use natural lines and mask evidence around the intersections. A visible cabinet-door edge can end above the floor, so measurement also checks whether the chosen feet contact one shared support surface.

## Development smoke tests

On an RTX 4060 Laptop, the two pinned models localized and segmented a cabinet and a vase on the same photo. The first standalone run took 8.98 s including model loading, with 1.69 GiB peak CUDA allocation reported by PyTorch. The same two objects were also returned with the reference and target roles reversed. Asking for a chair returned two candidates and an ambiguity status. [Photo source](https://www.loc.gov/item/2016825249/)

Nine public unmarked photos were checked at the default thresholds, with one prompt pair per photo and three additional prompts on the cabinet photo. Two photos returned masks for both selected objects, four reported ambiguous candidates, and three reported a missing match in their first run. The additional prompts verified role reversal, ambiguity, and a missing object. The reference-height input was a placeholder for these localization tests. The images include objects whose feet are occluded or cropped.

| Reference prompt | Target prompt | Observation | Source |
| --- | --- | --- | --- |
| china cabinet | vase | Both segmented | [Interior with cabinet and chairs](https://www.loc.gov/item/2016825249/) |
| refrigerator | stove | Two stove candidates | [Modern kitchen](https://commons.wikimedia.org/wiki/File:Newly_renovated_kitchen_with_cabinets_refrigerator_stove_and_hardwood_floor.jpg) |
| sofa | coffee table | Missing table match | [Living room](https://commons.wikimedia.org/wiki/File:Home_decor_accessories.jpg) |
| bookshelf | desk | Multiple bookshelf candidates | [Residential library](https://www.loc.gov/item/2012647919/) |
| bed | chair | Multiple candidates for both roles | [Bedroom](https://www.loc.gov/item/2015651660/) |
| reading table | chair | Missing chair match | [Main reading room](https://www.loc.gov/item/2016819413/) |
| chandelier | chair | Missing chair match | [East Room](https://www.loc.gov/item/2002713051/) |
| woman | stove | Both segmented | [Woman at stove](https://www.loc.gov/item/2016893361/) |
| box | chair | Multiple candidates for both roles | [Street scene](https://www.loc.gov/item/2010650525/) |

The recorded weight hashes are `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` for Grounding DINO and `48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7` for SAM 2.1. Transformers 4.57.6 prints a configuration-type warning because the published SAM 2.1 checkpoint is tagged for video. The image model loaded and returned masks at the original resolution in the observed runs.

## Role and edge development checks

The pinned models were rerun on six unmarked photos with 14 prompt pairs, including role swaps and deliberately ambiguous cases. Eleven runs resolved both roles, two remained ambiguous, and one detected that the descriptions referred to one appliance or its parts. These are object-selection results. The candidate edges still require scene geometry and support-plane verification.

| Check | Result | Photo |
| --- | --- | --- |
| `left chair` and `chair on the right` | Selected the two distinct chairs. English role reversal and the Chinese prompts 左边的椅子 and 右边椅子 gave the corresponding selections. The plain prompt `chair` left the target ambiguous. | [Interior with chairs](https://www.loc.gov/item/2016825249/) |
| `left white column pedestal` and `right white column pedestal` | Selected both pedestals. The highest-ranked left edge ran from (572.65, 638.29) to (570.77, 678.12) pixels. Approximate manual endpoints on the same edge were (574, 642) and (571, 677). The right pedestal lacked evidence for both intersections on one segment. | [East Room](https://www.loc.gov/item/2002713051/) |
| `left white pedestal` and `right white pedestal` | Retained a weak leftmost candidate in the record and reported ambiguity. | [East Room](https://www.loc.gov/item/2002713051/) |
| `gas range oven` and `oven` | Reported one appliance or its parts and produced no edge result for the pair. | [Kitchen](https://commons.wikimedia.org/wiki/File:Newly_renovated_kitchen_with_cabinets_refrigerator_stove_and_hardwood_floor.jpg) |
| `refrigerator` and `microwave` | Recovered the microwave edge from two aligned fragments. The refrigerator lacked adequate base evidence. The microwave is mounted above the floor. | [Kitchen](https://commons.wikimedia.org/wiki/File:Newly_renovated_kitchen_with_cabinets_refrigerator_stove_and_hardwood_floor.jpg) |
| `sofa` and `leftmost side table` | Both edge results reported cropping at the image border. | [Living room](https://commons.wikimedia.org/wiki/File:Home_decor_accessories.jpg) |
