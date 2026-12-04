# 单视图测高

用一张照片和一件已知高度的参考物，估算同一水平支撑面上另一件直立物体的高度。本地应用提供 ArUco 自动测高、人工点选后计算和无标记试验。各入口共用射影几何求高，并输出测量高度、标注图及拒测原因。

澳门科技大学计算机视觉课程 CS460 / EIE460 / SE460 自选期末项目。

**Pre 交接。** 纸标自动和人工点选可在 CPU 上离线演示，无标记模式已有纸箱实拍成功和可解释拒测。书本、收口瓶、圆罐已完成独立尺量的人工试拍和公开图分阶段验证。课上可用同一对纸箱的前后位置对照讲清透视，再用三类实拍和公开数据说明系统遇到新形状时的表现。

[Pre 提纲与队友交接](docs/oral_presentation.md) · [实验证据与复跑索引](docs/public_data_progress.md) · [英文报告提纲](docs/report_map.md)

## 快速开始与现场演示

### 1. 启动本地应用

已有本项目运行环境的开发电脑，从仓库根目录启动。ArUco 和人工点选在 CPU 上运行。

```powershell
& .\results\markerless-runtime\.venv\Scripts\python.exe -m tools.markerless_web
```

打开 `http://127.0.0.1:8765/`。第一次使用的队友可用以下命令安装依赖并生成可分享的合成样例。

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m tools.prepare_measurement_samples
& .\.venv\Scripts\python.exe -m tools.markerless_web
```

| 模式 | 怎样操作 |
| --- | --- |
| ArUco 自动 | 上传按 [0–7 号纸标协议](#纸标怎么摆) 拍好的照片，填写参考物实测高度（厘米），开始测量。 |
| 人工标注 | 上传照片后，顺时针点一个水平矩形的四角。然后依次点参考物的脚和顶、待测物的脚和顶。每对顶脚须落在同一条真实竖直线上。填参考高度后计算。 |
| 无标记试验 | 需要本地检测和分割模型，输入参考物、目标物的描述及参考高度。可按下方说明配置。 |

人工点选需要一个可辨认的水平矩形和两个同面直立的物体。矩形提供水平方向，物体顶脚提供竖直方向。程序据此转移参考高度。支持撤销和重新标注。网页只在本机运行，终端按 `Ctrl+C` 退出。

| 物品形状 | 怎样选顶脚 |
| --- | --- |
| 箱体、立放书本 | 找一条从支撑面通到顶面的竖棱，取这条棱的两端。 |
| 直壁圆罐 | 选一侧可见的直线轮廓，分别点它和上、下圆边相接处。底板或其他水平矩形提供水平方向。 |
| 收口瓶、异形刚体 | 在同一支撑面上立一把直尺或铅垂标杆，用水平触杆把实物最高点传到标杆上。点标杆的落脚处和这个等高点。 |

### 2. 代表性演示照片

切换测量模式时，示例列表只显示当前模式的照片。ArUco 示例含纸标，人工示例用无纸标的底板或箱顶练习点选，无标记示例是自动流程已测成功的无纸标实拍。无标记样例会自动填入两件物体的描述和参考高度。

开发电脑已有配套照片时，可生成三组完整图库。

```powershell
& .\results\markerless-runtime\.venv\Scripts\python.exe -m tools.prepare_measurement_samples `
  --captured-root data/raw/recalculation/20.58-30.76/acceptance `
  --markerless-root data/raw/markerless/2026-12-02-white-board
```

| 图库 | 代表例 | 已核对的结果 |
| --- | --- | --- |
| ArUco 纸标 | 实拍 `a4`–`a6`，对齐、较近、较远。`a2` 展示拒测。 | 30.871、30.887、30.927 cm。`a2` 未检出参考脚标 ID 4。 |
| ArUco 纸标 | 合成 · 立放书本与瓶子。用平面标架传递瓶盖的顶点高度。 | 参考书高 20 cm，瓶高真值 30 cm，实算 29.830 cm。 |
| 人工标注 | 合成无纸标底板和两箱。另有 `take-07` 实拍，点左侧大箱顶面。 | 合成投影点复算 30.000 cm。实拍已保存的人工点复算 30.977 cm。 |
| 人工标注 | 合成 · 立放书本与直壁圆罐。用底板四角和两条可见的竖直线点选。 | 参考书高 20 cm，圆罐高真值 30 cm，投影点复算 30.000 cm。 |
| 无标记识别 | 实拍 `take-02`、`take-06`，两种视角的白板纸箱。 | 30.844、30.595 cm。参考物为右侧小箱。 |

实拍拍摄中参考物卷尺高 **20.58 cm**，目标卷尺高 **30.76 cm**。无实拍目录时，省略两个目录参数即可生成 ArUco 和人工标注的合成样例。无标记模式可以上传自己的无纸标照片。[三种方法的实拍对照](docs/report_map.md#comparison-with-manual-annotation)

### 3. 命令行演示备用入口

从仓库根目录在 PowerShell 运行。首次安装依赖后，演示可在 CPU 离线运行，只使用仓库内的合成器。已有环境可直接用其 Python 运行最后两条命令。

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m tools.generate_synthetic --output results/classroom-demo/synthetic
& .\.venv\Scripts\python.exe -m src.metrology --mode auto --input results/classroom-demo/synthetic/pitched_staggered --output results/classroom-demo/aruco --save-debug results/classroom-demo/aruco/replay
```

打开 `results/classroom-demo/aruco/overlay.png` 和 `heights.csv`。图中参考物高 **20 cm**，目标真值为 **30 cm**。两件箱子前后错开，ArUco 自动结果约 **29.74 cm**，同一组检测端点直接按像素高度比约 **24.60 cm**。在标注图上沿底板消失线讲解参考高度如何转移到目标位置。[动态原理图](#立体动态演示)

在开发电脑上，可以用本地实拍代替合成图。下面一张的卷尺读数为 **30.76 cm**，自动实测 **30.853 cm**。

```powershell
& .\results\markerless-runtime\.venv\Scripts\python.exe -m src.metrology --mode auto `
  --input data/raw/recalculation/20.58-30.76/acceptance/a1 --output results/classroom-demo/aruco-real
Invoke-Item .\results\classroom-demo\aruco-real\overlay.png
```

### 4. 配置无标记试验

在已装好依赖和两个模型的电脑上，从仓库根目录运行。开发电脑已有完整本地 checkpoint 时会直接加载。也可以使用以下参数指定模型目录。[无标记环境安装与模型下载](docs/markerless_observation.md#local-runtime)

```powershell
& .\results\markerless-runtime\.venv\Scripts\python.exe -m tools.markerless_web --port 8765 `
  --detector-model .\results\markerless-runtime\models\dino `
  --segmenter-model .\results\markerless-runtime\models\sam
```

浏览器打开 `http://127.0.0.1:8765/`。网页仅监听本机，终端按 `Ctrl+C` 关闭。开发电脑演示使用 `data/raw/markerless/2026-12-02-white-board/take-02/image.jpg`。输入参考物 `right cardboard box`、目标物 `left cardboard box`，参考高度填 **20.58 cm**。这个样例的无标记 CLI 实测 **30.844 cm**，卷尺值 **30.76 cm**。网页填写厘米，CLI 的 `--reference-height-m` 填米。原图在开发电脑本地，队友可使用自己的照片，或直接演示步骤 1 的合成图。

同一张图的命令行入口可把结果保存下来，便于展示或复查。

```powershell
& .\results\markerless-runtime\.venv\Scripts\python.exe -m src.metrology --mode markerless `
  --image data/raw/markerless/2026-12-02-white-board/take-02/image.jpg `
  --reference 'right cardboard box' --target 'left cardboard box' --reference-height-m 0.2058 `
  --detector-model .\results\markerless-runtime\models\dino `
  --segmenter-model .\results\markerless-runtime\models\sam `
  --output results/classroom-demo/markerless --save-debug results/classroom-demo/markerless/replay
```

## 已实现与当前成果

| 能力 | 实现和可见结果 |
| --- | --- |
| 共同几何 | 从平面消失线和竖直消失点转移参考高度，支持有限和无穷远消失点。将允许范围内的端点跨度投影到像素竖线后求高。新增测试确认轻微横向噪声下像素原点平移不改变高度，并覆盖有限消失点附近和穿过投影平面的退化情况。 |
| ArUco 自动测高 | 用八个纸标定位四个底板点及两组物体顶脚，检测后直接给出高度。缺标、重复编号和几何退化时记录原因。 |
| 人工标注与回放 | 网页按顺序点水平矩形、参考物顶脚和目标顶脚，支持撤销和重新标注。CLI 能从已保存点位复算，单独核对方向、端点和尺寸误差。 |
| 无标记自动测高 | Grounding DINO 按描述选物，SAM 2.1 分割。候选端点需得到图像边缘支持，再验证独立场景方向和两脚共同支撑。相似物体可用左右和外观区分。 |
| 本地网页与评估 | 三种模式提供独立示例。可上传、填参考高度、查看测高叠图或拒测信息。CLI 导出 `overlay.png`、`heights.csv`、`run.json`，评估入口汇总成功率、绝对误差与相对误差。 |

### 有卷尺真值的实拍

| 样本 | 结果 | 适用范围 |
| --- | --- | --- |
| ArUco 同一对实拍纸箱，6 次含重拍 | 5 次自动出数，成功图绝对相对误差中位数 **0.36%**，最大绝对误差 **1.67 mm** | 参考 20.58 cm、卷尺目标 30.76 cm。有一次遗漏参考脚标 ID 4。 |
| 同一对纸箱的三个前后位置 | 自动估计 **30.871–30.927 cm**，跨度 **0.57 mm**。同一批检测端点直接算像素比，跨度 **29.27 mm** | 两个方法共用端点，可以单独比较透视校正对深度变化的敏感性。 |
| 人工标注同一组三个位置 | 31.070、31.231、31.186 cm，绝对相对误差中位数 **1.38%**。同一批人工点做像素比，中位数 **5.57%** | 参考与目标卷尺读数同上。 |
| 12 月 3 日同一对纸箱的 34 张复拍 | 纸标 **13/13**，平均绝对误差 **1.57 mm**。预选人工图 **5/5**，其中一张复核后改点。无标全自动 **0/21**。 | 一次同场复拍，三组的拍摄和选图范围不同。 |
| 无标记纸箱的 20 张开发图 | **13/20** 自动出数。20 张均通过选物，3 张缺可靠参考棱，4 张缺独立方向 | 包含白板和玻璃桌场景。展示可选 `take-02`、`take-06`。 |

12 月试拍用同一个 **20.58 cm** 纸箱作参照，对立书、收口瓶和圆罐各做两张无纸标照片。人负责点选，程序负责几何计算。

| 目标 | 卷尺 | 两张人工点选读数 | 主要取点难处 |
| --- | ---: | --- | --- |
| 立放硬壳书 | 27.74 cm | 30.18、30.02 cm | 选择同一条书脊或封面竖边，避免跨面点选。 |
| 白色收口瓶 | 13.05 cm | 14.31、13.80 cm | 瓶脚中心被自身轮廓遮住，盖顶中心和可见前脚可能不在同一条竖线。 |
| 直壁圆罐 | 13.30 cm | 14.34、14.39 cm | 上下卷边、遮挡和反光会改变可见圆缘。 |

六张人工图均出数，**4/6** 的绝对误差在 2 cm 内，绝对相对误差中位数 **8.20%**。单独用白板边与 EXIF 标称焦距的事后诊断把这批中位数降至 **1.53%**，该试算依赖方向和焦距假设。对 07、09、12 三张无纸标图跑通用自动入口，三张均检出两件物体，均在端点阶段拒测。试拍按原卷尺值评分，现场展示可复用人工标注。

[同端点像素比例实验](docs/report_map.md#current-captured-image-evidence) · [书、瓶、罐验收口径](docs/object-category-acceptance/README.md) · [逐类实拍与公开图记录](docs/public_data_progress.md)

### 公开数据和无标记开发

| 研究内容 | 已有进展 |
| --- | --- |
| 书本 | VGMDataset 对 117 张有唯一标注的 RGB 建档。一本高 28.7 cm 的硬壳书以 13 个视角整组留出。三图中的相机高度对照和距离假设对照平均绝对误差分别为 2.88 cm 和 0.72 cm。 |
| 收口瓶 | YCB-V 六张瓶图的目标瓶匹配 **6/6**，双物体匹配 **5/6**，原版自动测高 **0/6**。PhoCaL 第 24 序列的柔顺剂瓶有扫描模型和位姿，两个视角的模型点及独立深度方向复算为 26.77、26.89 cm，模型高 27.03 cm。CORSMAL 保留一只 295 mm 实测瓶的两个视角，用于端点可见性对照。 |
| 圆罐 | HOPE 和 PhoCaL 提供罐沿可见、低视角边缘过平、横放与遮挡等例子。YCB-V `50/1874` 用人工 Cheez-It 参照棱、官方内参、深度方向及自动分割后的罐体取点，读数 **101.70 mm**，汤罐模型高 **102.04 mm**。换成全自动通用入口时，参照盒缺少顶脚，正确留空。 |
| 端点及遮挡 | YCB-V 长直棱的白瓶模型轴对照误差为 **+1.16% 至 +2.12%**，短棱对照出现拒测或偏高 **29%–37%**。拆解发现短棱可能先被最小轴长过滤，阴影下的长棱则容易在底部接合失去证据。HOPE 原版测试包的四个新摆放另冻结了两张可见和两张遮挡图。 |
| 训练与筛查 | 使用合成数据、HOPE 和 Objectron 训练过箱体端点候选，用 SUN RGB-D 检查轮廓和真实背景。保持物体／场景分组，并用公开图进行旧权重复跑。对当前 PhoCaL 的三张可见直棱，两个旧候选权重均拒测。需要同时考核正确端点、遮挡拒测和测高成功率。 |

公开数据评分会注明真值来源。卷尺、作者实测表和扫描模型各自对应不同的实验条件。提供已知内参、深度方向、人工框或 CAD 端点的回放是组件诊断。多视角和不同曝光按物体与摆放合组。[公开数据、训练、拒测的详细记录](docs/public_data_progress.md) · [无标记验收范围](docs/markerless_acceptance.md)

## 开发过程与课程交付

1. 用合成图验证齐次几何、尺度转移、有限与无穷远消失点，以及异常输入拒测。保留像素比例作为基线。
2. 完成 ArUco、人工点选、批量评估和本地网页，实拍核对物品在不同深度下的高度。
3. 完成无标记的选物、分割、候选边生成、场景方向和支撑面检查。用通过和拒测样本记录每一步证据。
4. 扩展到书、瓶、罐及带三维标定的公开数据，建立人工、模型投影、学习取点和独立方向的可比输入。外部数据优先补物体与场景差异。
5. Pre 交付保留主讲数据、原理动画、演示命令、实拍和拒测备图。后续完整验收继续按类别和独立摆放计分。[Pre 交接](docs/oral_presentation.md) · [验收清单](docs/object-category-acceptance/README.md)

## 立体动态演示

![单视图测高动画：立体布置、平移 20 cm 标尺、求底板消失线、定位等高点 Q、校正高度](docs/assets/single-view-geometry.gif)

[互动版 HTML](docs/assets/single-view-geometry.html)可从文件页下载，在浏览器打开后可点「播放」连续观看、点「重播」从头观看，或逐步切换。前两步可以拖动模型旋转。第三步起使用本项目合成图的实际检测坐标。

## 数学原理

底板和两个箱脚所在的共同平面取为 $`Z=0`$，两个箱子的测量轴都沿 $`Z`$ 方向。参考箱真实高度是 $`H_r`$，待测高度是 $`H_t`$。照片中的脚点和顶点分别记为 $`b_r,t_r`$ 和 $`b_t,t_t`$。

### 1. 底板为什么能给出消失线

在针孔模型中，用 $`P=[p_x\ p_y\ p_z\ p_0]`$ 表示相机投影矩阵。空间点 $`X=(X_1,X_2,X_3)^\top`$ 投影为图像齐次点 $`x\sim P[X^\top,1]^\top`$，其中 $`\sim`$ 表示相差一个非零比例。叉乘可用于连接两个图像点，也可用于求两条图像直线的交点。

沿空间方向 $`d=(d_x,d_y,d_z)^\top`$ 从任意起点 $`X_0`$ 出发，令 $`X=X_0+\tau d`$。随着 $`\tau`$ 增大，投影由方向项决定，消失点为

```math
v(d)\sim P[d^\top,0]^\top=d_xp_x+d_yp_y+d_zp_z.
```

式中没有起点 $`X_0`$。因此，地上的直线和离地 20 cm 的直线，只要在空间中平行，就共用一个消失点。底板上的方向都满足 $`d_z=0`$，对应的消失点都落在由 $`p_x`$ 和 $`p_y`$ 张成的图像直线上。

实际计算时，连接四个底板纸标的中心，延长矩形的两组对边，得到两个水平方向的消失点 $`v_x,v_y`$。底板的消失线为 $`\ell\sim v_x\times v_y`$。四个纸标的投影中心取各自对角线的交点。竖直消失点由两箱的顶脚连线求交，$`v_z\sim (b_r\times t_r)\times(b_t\times t_t)`$。[单视图测高论文](https://www.robots.ox.ac.uk/~vgg/publications/2000/Criminisi00a/)

### 2. 把参考高度移到目标箱脚边

在目标箱脚边想象一把高度同为 $`H_r`$ 的竖直标尺。参考箱顶与这把尺的顶端等高，因此这条顶端连线与两箱脚的连线在空间中平行。两条线在照片里共享同一个消失点 $`U`$。

1. 把两箱脚的连线延长到消失线，得到 $`U\sim(b_r\times b_t)\times\ell`$。
2. 从参考箱顶 $`t_r`$ 连到 $`U`$，再和目标箱的竖线求交，得到 $`Q\sim(t_r\times U)\times(b_t\times t_t)`$。

现在，$`b_t`$ 到 $`Q`$ 就是放在**目标位置**的 $`H_r`$ 高度在图像里的投影。底板给出等高线的方向，参考箱顶决定这条等高线的位置。

### 3. 用交比修正目标竖线上的比例

在目标箱的图像竖线上选一个有符号的一维坐标 $`s`$，以箱脚为原点，朝箱顶为正。记 $`B=b_t`$、$`T=t_t`$、$`V=v_z`$。针孔投影中，齐次坐标的分子和分母都随真实高度 $`h`$ 线性变化。以箱脚为零点就可写成 $`s(h)=\alpha h/(1+\beta h)`$。若 $`\beta\ne0`$，无限远的高度对应 $`s_V=\alpha/\beta`$，所以 $`h`$ 与 $`s(h)/(s_V-s(h))`$ 成正比。

对目标顶 $`T`$ 和参考高度点 $`Q`$ 取比值，得到交比形式：

```math
H_t=H_r\,
\frac{s_T-s_B}{s_Q-s_B}\,
\frac{s_V-s_Q}{s_V-s_T}.
```

第一项比例比较目标高度与同位置的参考标尺在照片里的长度。后一项修正竖线方向上的透视。当竖直消失点位于无穷远时，后一项的极限为 1。照片之外的有限消失点仍按实际坐标计算。

### 4. 代码使用的等价公式

对任一个箱子，把脚点 $`b`$ 和顶点 $`t`$ 的齐次末坐标归一为 1。用 $`w_b`$ 表示脚点投影归一化前的末坐标，即 $`P[X_b^\top,1]^\top=w_b b`$。竖直上升真实高度 $`H`$ 后有

```math
t\sim b+\lambda v_z,\qquad \lambda=H/w_b
```

这里可取 $`v_z=p_z`$。程序沿通过脚点的像素竖直方向取有符号跨度，以消除顶点轻微横向偏移对读数的影响。记 $`q`$ 为脚点处的竖直方向，$`s`$ 为顶脚跨度在该方向上的投影。

```math
q=v_{z,xy}-v_{z,w}b_{xy},\qquad
s=\frac{(t_{xy}-b_{xy})^\top q}{\lVert q\rVert},\qquad
\lambda=\frac{s}{\lVert q\rVert-sv_{z,w}}.
```

由于两脚都在 $`Z=0`$，且 $`\ell^\top p_x=\ell^\top p_y=0`$，所以 $`w_b\,\ell^\top b=\ell^\top p_0`$，对底板上的任何脚点都是同一常数。于是 $`\lambda/(\ell^\top b)`$ 与真实高度 $`H`$ 成正比。取目标与参考的比值就消去了未知常数：

```math
H_t=H_r\,\frac{\lambda_t/(\ell^\top b_t)}{\lambda_r/(\ell^\top b_r)}.
```

这个公式可以直接使用齐次消失点，包括末坐标为 0 的无穷远点。参考和目标用同一个 $`v_z`$ 时，$`v_z`$ 的齐次尺度会在比值中抵消。参考箱的实测高度提供厘米尺度。ArUco 提供点、线及其对应关系。[几何实现](src/geometry.py) · [等高点绘制](src/results.py)

### 5. 演示中的一次计算

在这张俯拍的合成图里，$`U\approx(2361.57,353.98)`$，落在原图右边界之外。等高点 $`Q\approx(899.31,722.93)`$。沿目标轴从箱脚量起，$`s_T\approx106.23`$ px，$`s_Q\approx71.23`$ px，$`s_V\approx-12141.41`$ px。把这些有符号坐标代入交比，真实参考高度为 20 cm 时：

```math
H_t\approx20\times\frac{106.23}{71.23}
\times\frac{-12141.41-71.23}{-12141.41-106.23}
\approx29.74\ \mathrm{cm}.
```

同一组自动检测端点若直接比较两个箱子的像素高度，得到约 24.60 cm。合成目标的真值是 30 cm，用于核对结果。实拍采用针孔透视近似，要求两箱脚共面、顶脚标记对准同一条竖线，且画面能可靠定位所需角点。缺标、重复标记，或箱脚落在消失线上等退化情况，都会留下拒测原因。

## 实拍纸标布置

实拍使用手机后置 1× 主摄、三脚架、两只硬质平底纸箱和 **60 × 80 cm、5 mm 厚**的哑光白色 PVC 发泡板。四张平面标的中心可摆成约 **44 × 35 cm** 的矩形。两箱直接落在板上，顶脚对应同一条竖线。用卷尺量参考箱和待测箱，测量程序只接收参考箱的实测高度。

纸标使用 `DICT_4X4_50`，按 A4 黑白单面、100% 实际大小打印。剪下时保留白边，拍摄时检查八张纸标的四角、对焦和遮挡。比较透视影响时，保留一张前脸对齐，再拍目标较近和较远各一张。[可打印纸标 0–7](docs/assets/aruco-4x4-50-80mm.pdf)

### 纸标怎么摆

| 编号 | 摆放位置 |
| --- | --- |
| `0`、`1`、`2`、`3` | 从手机一侧看，按后左、后右、前右、前左摆在底板上，四张的中心组成矩形。 |
| `4`、`5` | 参考物的脚标、顶标。 |
| `6`、`7` | 待测物的脚标、顶标。 |

八张纸标都使用 OpenCV 的 `DICT_4X4_50` 字典，同一场景中每个编号只出现一次。每张顶脚纸标都取**印刷方向的左上黑框角**作为测量点。脚标平放在支撑面上。顶标竖贴在平整物体表面或独立平面托片上。对每件物体，顶标取点必须与实物顶部等高，并与脚标取点在同一条铅垂线上。曲面瓶罐用立在支撑面上的平面标架和水平触杆定位顶标。用卷尺沿竖直方向量两个物体的高度，计算时只输入参考物高度。[场景文件格式](data/README.md) · [OpenCV ArUco 字典说明](https://docs.opencv.org/4.12.0/de/d67/group__objdetect__aruco.html)

## 实验怎么做

- **核对几何计算。** 用已知正确结果的合成图测试水平和俯仰拍摄、有限和无穷远消失点，以及几何条件不足的输入。
- **试跑公开样例。** 选择有来源记录、已知参考尺寸和可核对目标高度的照片。[牛津图书馆样例，论文图 21](https://www.robots.ox.ac.uk/~vgg/publications/2000/Criminisi00a/criminisi00a.pdf)
- **拍摄独立验收样例。** 用三脚架保持构图稳定，独立量取待测物的实际高度。同一物体挪位置拍摄时继续用同一份实测值。先用开发照片确定方法和参数，再评测保留的验收照片。
- **做方法对比。** 在同一批照片上对比直接按像素高度比例计算、手动标注后做透视校正、全自动纸标测高。另做一组固定顶脚点的实验，单独比较辅助线估计对结果的影响。记录高度误差、零点击成功率、失败原因和人工操作量。无纸标照片的手动和半自动结果单独统计。

## 分工与展示

| 组员 | 学号 | GitHub | 计划分工 |
| --- | --- | --- | --- |
| 刘军威 | 1230025933 | [Ricin-brony](https://github.com/Ricin-brony) | 射影几何、消失点估计和测高流程。 |
| 许彦熙 | 1230023419 | [cdwfb](https://github.com/cdwfb) | 场景布置、实物测量、像素比例对照方法和实验评估。 |

两人一起检查自动测高演示、复现实验，并参与展示和报告。

课堂上用一张实拍标注图讲透视校正，随后展示书、瓶、罐的人工读数。再用无标记的成功图和拒测图说明识别之后为什么还要验证顶脚和支撑面。[五分钟展示提纲与备图](docs/oral_presentation.md)

## 软件要求

几何及纸标模式使用 Python 3.10+、NumPy、OpenCV 和 Matplotlib，支持 CPU。无标记开发环境使用 Python 3.12、PyTorch、TorchVision 和 Transformers。源码和合成器随仓库分发，原始实拍、评估输出和模型权重在本地保存。[几何依赖](requirements.txt) · [无标记运行环境](docs/markerless_observation.md#local-runtime)

## 预训练模型

无标记模式使用 `IDEA-Research/grounding-dino-tiny` 根据文字描述选择物体，`facebook/sam2.1-hiera-tiny` 生成可见掩膜。项目在模型之后完成顶脚候选、方向、同面验证与公制测高。可通过 `--detector-model` 和 `--segmenter-model` 指定本地副本，现场演示建议提前做好缓存。ArUco 与人工点选的 CPU 演示只依赖传统图像处理及几何。研究用的箱体和瓶体候选权重由单独实验入口加载。[模型配置及版本](weights/README.md) · [训练实验与数据](docs/public_data_progress.md#训练取点复核及当前限制)

## 测试准备

在仓库根目录用已安装依赖的 Python 运行。合成数据包含水平同深度、俯拍且前后错开、缺少目标箱顶标三种场景。目标实测值单独放在 `truth.txt`，由评估命令读取。[场景文件协议](data/README.md)

```bash
python -m tools.generate_synthetic --output results/synthetic
python -m src.metrology --mode manual --input results/synthetic/level_equal_depth --output results/manual
python -m src.evaluate --scene results/synthetic/level_equal_depth --scene results/synthetic/pitched_staggered --scene results/synthetic/missing_marker --output results/comparison
python -m unittest discover -s tests -v
```

拒测时命令返回退出码 1，结果文件保留原因和空高度。批量对比输出 `comparison.csv` 与 `summary.json`。由自动模式保存的调试场景可直接作为 `--mode manual --input` 的输入。

## 验收标准

正式验收按立放硬壳书、直壁圆罐、收口硬瓶做独立尺量。下表是完整记录所用的设计门槛，每种模式各 24 张可测图和 4 个无效输入。现阶段人工点选已有六张试拍，逐类完整验收仍待补齐。

| 组内门槛 | ArUco 自动 | 人工点选 |
| --- | ---: | ---: |
| 首次合格数 | ≥22/24，每类 ≥7/8 | ≥22/24，每类 ≥7/8 |
| 合格图绝对误差上限 | 10 mm | 20 mm |
| 可测组出数照片的绝对相对误差中位数 | ≤5% | ≤5% |
| 可判定的无效输入正确拒测 | 4/4 | 4/4 |

按类保留首次读数、叠图和失败原因。已有纸标实验作为课程对照，当前三类实拍以人工点选为主，无纸标自动与公开标定回放另有逐阶段记录。[实拍验收](docs/object-category-acceptance/README.md) · [无标记独立验收](docs/markerless_acceptance.md)

## 开发计划与报告

- [开发顺序和验收要求](docs/development_plan.md)
- [数据和标注格式](data/README.md)
- [期末报告提纲](docs/report_map.md)
