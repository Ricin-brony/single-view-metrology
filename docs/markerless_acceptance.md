# 无标记测高独立验收

测量模块的开发基准为 `c60327f`。开发照可用于验证命令和界面。独立验收使用后来拍摄的新物体和场景，按实物组合划分数据。

## 当前识别与测高范围

首轮验收以**同一块哑光长方形板上的两个直立硬纸盒**为主。先复现已验证过的布景，再用不同的盒子和场地做独立验收。

| 检查项 | 纳入首轮验收的条件 |
| --- | --- |
| 物体识别 | 单张原图中完整拍到两件盒子，四周留空。参考物和目标物各有一个明确描述，优先用颜色、外观和左右位置区分，例如 `left brown cardboard box` 与 `right white box`。画面中避免有第三件同样符合描述的物体。 |
| 测量顶脚 | 每件盒子至少露出一条从**实际测量顶面到真实落脚点**的完整直棱，能看清与它相接的顶边和底边。盒子贴边、被裁切或脚点被挡时单列。参照高度应与这条棱对应，例如量铅笔盒盒身时，高度量到盒盖。 |
| 支撑面 | 两盒直接放在同一块水平板面，脚点附近及两脚之间露出板面。尽量拍到长方形板的四边，让程序有机会用它辅助确认方向。盒子可以同深，也可以前后错开。 |
| 场景方向 | 手机保持端正，从正面略偏左或右、轻微俯拍，画面里可见盒子的正面、相邻侧面和少量顶面。保留清楚的竖直线，以及现场两个相互垂直的水平走向的直线，例如板边和柜边。 |

先拍一张近正视或轻斜视的对照图，再拍左右轻斜视和前后错位。选图时检查对焦和边缘清晰度。玻璃强反光、强俯视或侧倾、紧贴边框、遮挡、圆桶、遥控器和不同高低的支撑面单列为扩展测试或预设拒测。当前实拍结果还不足以设定一个可靠的拍摄角度、距离或像素阈值。

**两项分别验收。** 判断识别成功时，核对程序选中的两个物体与描述是否对应，有没有互换或选到背景中的相似物体。即使随后拒测，也记录这一项。判断测高成功时，再核对标注图中的顶脚及支撑关系，并用卷尺读数计算误差。预期可测图在运行前按上表选定，自动拒测后仍计入该组分母。

默认流程的历史复跑中，20 张预期可测图全部通过程序的选物阶段，13 张得到高度。7 张拒测中，3 张停在参考物的完整棱检查，4 张停在场景方向检查。同一白板纸盒开发布景的 9 张图均出数，另一组板面图为 3/6，玻璃桌组为 1/5。上述数据用于确定首轮布景与待核查的环节，新场地的识别准确率与测高误差由独立验收记录。对应的本地回放位于 `results/markerless-acceptance/learned-models/expanded-replay/stock/summary.json`。

## 拍摄与记录

- 准备至少三组不同的实物组合，每组约八张有效照片，共至少 24 张。两件物体直立在同一块可见的平面上，各有一根从顶到底都可见的竖棱。用卷尺量两件物体的实际高度，并记录每张照片中哪一件是参考物。
- 同组内覆盖近正视、左斜拍、右斜拍以及前后错位。把参考物和目标物分别摆近一次，改变背景或场地。保留原图和足够的场景直线，拍摄画面内移开纸标和备用码板。
- 另拍至少八张预设拒测图。可各拍两张遮住所有可测脚点、把关键顶脚裁掉、两物放在不同高度的支撑面上、按描述找不到唯一目标的照片。拍摄时就记下应拒测的具体原因。
- 整理时记录照片编号、实物组、两件物体的自然描述、视角和前后位置。记录卷尺高度时可使用厘米，输入批量验收清单时用米。保留原图字节，避免导出后再裁切、压缩或旋转。

每组按下面的顺序拍摄即可，角度可随场地调整。

| 数量 | 视角 | 物体前后关系 |
| ---: | --- | --- |
| 2 | 近正视 | 同深一张，错开一张 |
| 2 | 左斜拍 | 参考物近一张，目标物近一张 |
| 2 | 右斜拍 | 参考物近一张，目标物近一张 |
| 2 | 轻微改变俯视幅度 | 任选两种搭配，保留完整顶脚和可辨的场景直线 |

交付照片时，可按 `A`、`B`、`C` 和 `negative` 分文件夹。附上两件实物的卷尺读数和每组参考物说明即可。若照片之间交换了左右位置，在文件名或清单里标明。整理验收清单时再计算 SHA-256。

## 验收清单

把清单放在照片的上级目录，`photo` 写相对于清单的路径。原图和清单可放在 Git 忽略的 `data/raw/` 下。验收要求每张照片有 SHA-256。以下两项展示字段格式。

```json
{
  "schema_version": 1,
  "cohort_id": "markerless-holdout",
  "cases": [
    {
      "id": "a-01",
      "setup_id": "setup-a",
      "photo": "setup-a/a-01.jpg",
      "sha256": "<原图 SHA-256>",
      "reference_description": "right cardboard box",
      "target_description": "left wooden crate",
      "reference_height_m": 0.2058,
      "expected": "measure",
      "target_truth_m": 0.3076,
      "pose": {"view": "oblique-left", "placement": "reference-nearer"}
    },
    {
      "id": "n-01",
      "setup_id": "setup-b",
      "photo": "negative/n-01.jpg",
      "sha256": "<原图 SHA-256>",
      "reference_description": "floor cabinet",
      "target_description": "cardboard box",
      "reference_height_m": 0.42,
      "expected": "reject",
      "reject_reason": "different support surfaces"
    }
  ]
}
```

只向测量器传入照片、两个描述和参考物高度。目标物实测高度、预期结果和视角标签由评估器用于核对。

## 运行与判定

从仓库根目录运行。模型配置和安装方法见 [本地运行说明](markerless_observation.md#local-runtime)。模型已缓存时可直接使用默认模型，也可用 `--detector-model` 和 `--segmenter-model` 指定本地目录。

```powershell
python -m src.evaluate_markerless --manifest data/raw/markerless-holdout/manifest.json --output results/markerless-holdout
```

自动阶段保留每张的结果和标注图。复核人员用 `review_template.json` 检查每张出数的有效图，在副本中填写 `roles_correct` 和 `endpoints_correct`。保留原有的清单、运行记录和标注图哈希，重算时核验对应文件。复核完成后重算汇总。

```powershell
python -m src.evaluate_markerless --manifest data/raw/markerless-holdout/manifest.json --output results/markerless-holdout --score-existing --review data/raw/markerless-holdout/review.json
```

汇总包括正确选物并出数率、成功图的平均绝对误差和绝对相对误差中位数、预设拒测图的误放行数。像素比例基线使用同一组自动顶脚。技术故障单独记录。复核前先确定门槛，24 张有效图至少 20 张正确出数，成功图绝对相对误差中位数不超过 10%，8 张预设拒测图最多误放行 1 张。样本数扩大时，按 20/24 向上取整和 1/8 向下取整。小批量试跑使用 `--development`。

保留 `comparison.csv`、`summary.json`、`protocol.json`、复核文件和 `runs/` 作为复跑证据。重新推理时使用独立的输出目录。

## 定位测量误差

从成功图的重放目录复制两份场景。一份只修订 `objects.txt`，对照人工顶脚和原自动几何。另一份只修订 `lines.txt`，对照自动顶脚和人工场景方向。为 `h1`、`h2` 和 `v` 分别选取可见的独立物理边，在原图坐标下记录。

```powershell
python -m src.metrology --mode manual --input results/diagnostics/manual-points --output results/diagnostics/manual-points-result
python -m src.metrology --mode manual --input results/diagnostics/manual-lines --output results/diagnostics/manual-lines-result
```

在同一张图上比较两组重放、原自动高度和像素比例基线。把这些诊断结果记到独立输出目录，验收汇总仍使用首次自动测量与绑定的人工复核。

## 本地演示

```powershell
python -m tools.markerless_web --port 8765
```

在浏览器打开终端打印的本地地址。上传照片，输入两个自然描述和参考物的实际高度（厘米）。页面显示高度及标注，或显示拒测原因和补拍建议，并可下载 JSON 和 CSV。该服务在本机运行，支持与命令行相同的本地模型目录和设备参数。
