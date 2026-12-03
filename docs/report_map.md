# Final report map

Use the course LaTeX template and write the report in English. Submit one PDF per team with a Chinese file name containing both names and student IDs.

| Section | Content |
| --- | --- |
| Abstract | State the problem, method, data, and measured results. Put the team GitHub URL on the final line. |
| Introduction | Explain scale ambiguity in a single image, the reference height, and the questions tested. |
| Related work | Cite the original single-view metrology method, fiducial detection, and the line estimation used for unmarked images. |
| Technical solution | Show the tag profile, automatic measurement pipeline, manual baseline, homogeneous coordinates, geometry checks, and quality states. Explain the source of the metric scale and document the optional focal-length check. |
| Experiments | Describe synthetic checks, public development examples, and held-out marker-equipped captures. Record shared inputs, ground truth sources, thresholds, height errors, zero-click success rate, and rejection reasons. Report unmarked images separately. |
| Discussion | Explain perspective, annotation error, weak line groups, lens distortion, and departures from the assumed geometry. Discuss which results support each claim and how rejected cases affected coverage. |
| Conclusion | Summarize the completed method, evidence, and practical limitations. |
| Member contributions | List both members' actual implementation, data, review, and writing contributions. |
| References | Cite every external method, image, and data source at its point of use and in the bibliography. |

Use the output figure, a compact comparison table, and an annotated failure case. If the report shows a perturbation interval, state the assumed noise model and its limitations. Report empirical coverage on cases with ground truth if evaluated. [Development acceptance criteria](development_plan.md)

## Current captured-image evidence

- **Development captures.** The folder contains 20 images from setup and retake rounds. With the revised tape readings, the latest seven produced automatic estimates with a median absolute relative error of 0.46%. Direct pixel ratios using the same detected endpoints gave 5.34%. Use this comparison to discuss the geometry step. In the four earlier rejections, the detector missed at least one required foot tag. See `results/recalculation/20.58-30.76/development/same-detected-endpoints.csv` and `results/development/validation/auto-rerun.csv`.
- **Same-box captures after development.** Across all six submitted attempts, automatic measurement succeeded on five (83.3%). The denominator includes the attempt in which the detector missed reference foot tag 4. The median absolute relative error for successful cases was **0.36%**, and the maximum absolute error was **1.67 mm**. This set reaches the proposed 5% median-error target and falls below the proposed 90% zero-click success target. Its scope is a single pair of boxes and one scene. See `results/recalculation/20.58-30.76/acceptance/comparison.csv`.
- **Depth comparison.** The retakes cover aligned, closer, and farther positions with the same boxes. Across these three captures, automatic estimates span 0.57 mm and direct pixel estimates using the same ArUco endpoints span 29.27 mm. The approximately 3.9 cm and 4.4 cm displacements were estimated using the nominal rectangle formed by the board tags. See `results/recalculation/20.58-30.76/acceptance/same-detected-endpoints.csv`.

The recalculation commands, Git revision, and dependency versions are in `results/recalculation/20.58-30.76/protocol-and-summary.json`. For the failure figure, use `results/recalculation/20.58-30.76/acceptance/runs/002-a2/auto/overlay.png` and identify the visible reference foot tag that the detector missed. Describe the blurry capture as an observed condition when discussing the failure.

### Comparison with manual annotation

One set of user annotations covers the three depth positions. Each image has four marked board centers and endpoints along the outer vertical edges of the two boxes. Both manual geometry and the pixel ratio use those marked endpoints. Automatic geometry uses the detected ArUco corners on the matching original photographs. The revised reference height is 20.58 cm and the target tape reading is 30.76 cm.

| Target position | Manual geometry | Automatic geometry | Pixel ratio from manual endpoints |
| --- | ---: | ---: | ---: |
| Aligned | 31.070 cm | 30.871 cm | 32.473 cm |
| Closer | 31.231 cm | 30.887 cm | 34.152 cm |
| Farther | 31.186 cm | 30.927 cm | 31.242 cm |

Median absolute relative errors were 1.38%, 0.41%, and 5.57%, respectively. The shared manual endpoints make the comparison between manual geometry and pixel ratios a check of the perspective correction. The automatic workflow also differs in where it takes its endpoints. See `results/recalculation/20.58-30.76/three-methods/comparison.csv`.

Course template header and formatting follow `Final_report_template.tex`. An offline demo recording is optional.
