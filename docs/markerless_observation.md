# Markerless observation

The observation command takes an unmarked photo, separate descriptions for a reference and a target, and the known reference height in meters. It identifies candidates for each role and writes pixel masks for an unambiguous pair. The later geometry stage will use those observations to estimate height.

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

## Inspect one photo

Run from the repository root. Replace the photo, descriptions, and known reference height with values for your scene. Short English descriptions are a starting point for the selected detector. Look at the mask overlay to verify each match.

```powershell
python -m tools.inspect_markerless --image data/raw/room.jpg --reference "wooden cabinet" --target "cardboard box" --reference-height-m 0.45 --output results/markerless/room
```

- `run.json` records the image hash and resolution, the two roles, all qualifying candidates, model metadata, elapsed observation time, and the diagnostic status. CUDA runs additionally record peak memory allocated by PyTorch in the command process.
- `overlay.png` shows candidate boxes and highlights a successfully segmented reference in green and target in blue.
- `reference-mask.png` and `target-mask.png` are binary masks at the original image size. The command exports these when both roles have unique, distinct matches.
- Ambiguous descriptions, missing matches, and unavailable local models return status and exit code 1. Use the status and candidate count to choose a more specific description or identify a missing runtime or checkpoint.

The package and model transfer are separate from image inspection. Images stay on the local machine during inspection.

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
