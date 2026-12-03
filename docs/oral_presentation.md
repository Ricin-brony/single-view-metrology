# December 10 project introduction

One member presents the project in up to five minutes. Use one example image and a simple overlay to explain the idea. Submit the slide file to Moodle as required by the course.

## Team and question

Introduce both team members and their proposed roles. State the question in plain language: can we estimate the height of a vertical object in a photograph if a second object's actual height is known?

## Example and method

Use the annotated near-position photo from the three-position retake. Point out the small box measured at **20.58 cm**, the large box measured at **30.76 cm**, and the ground-plane vanishing line. The program uses the small box to set the scale. As the large box moves, its apparent height in pixels changes. The vanishing geometry transfers the reference scale to the large box's position.

Show the automatic flow in one diagram. The program detects the printed tags, derives the ground directions and the two pairs of object endpoints, and returns a height and a geometric overlay. If a required tag cannot be detected, it reports the tag ID and rejects the measurement. Manual mode accepts annotated endpoints and lines for an unmarked image.

## Measured example for one slide

| Large-box position | Automatic geometry | Direct pixel ratio |
| --- | ---: | ---: |
| Front faces aligned | 30.871 cm | 32.138 cm |
| About 3.9 cm closer | 30.887 cm | 33.634 cm |
| About 4.4 cm farther | 30.927 cm | 30.708 cm |

Both methods use the same detected endpoints. The spread across the three estimates was **0.57 mm** for automatic geometry and **29.27 mm** for direct pixel ratios. At the farther position, the pixel estimate was closer to the tape reading. Use the table to explain how the two methods respond to a depth change in this scene. The positions were estimated from the board tags.

The near-position overlay is available locally at `results/recalculation/20.58-30.76/acceptance/runs/005-a5/auto/overlay.png`. The recalculated values come from `results/recalculation/20.58-30.76/acceptance/same-detected-endpoints.csv`.

## How the result will be evaluated

In the six attempts with the same two boxes, including retakes, five produced an automatic estimate (83.3%). In the remaining attempt, the detector missed the reference foot tag, ID 4. Among the five successful estimates, the median absolute relative error was 0.36%. These counts cover this particular setup. The report also records a manual-annotation comparison on the three depth positions. [Report evidence](report_map.md#comparison-with-manual-annotation)
