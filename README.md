# 单视图测高

用一张照片和一件已知高度的参考物，估算同一水平支撑面上另一件直立物体的高度。本地应用提供 ArUco 自动测高、人工点选后计算和无标记试验。各入口共用射影几何求高，并输出测量高度、标注图及拒测原因。

澳门科技大学计算机视觉课程 CS460 / EIE460 / SE460 自选期末项目。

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
| ArUco 自动测高 | 读入照片、参考物高度和纸标角色，检测角点，恢复底板和竖直方向，计算高度。缺标、重复编号或退化几何会留下拒测原因。 |
| 人工标注与回放 | 网页点选板角和两件物体的顶脚，程序自动计算。CLI 读取已保存的线组和顶脚，能重放自动或人工得到的几何输入。 |
| 无标记自动测高 | Grounding DINO 根据描述选物，SAM 2.1 分割。接着检查完整直棱、独立方向和两脚的共同支撑。支持用左右、颜色和外观区分物体。 |
| 本地网页与评估 | 上传照片或选择样例，填写参考高度，显示尺寸或拒测原因。命令行导出 `overlay.png`、`heights.csv`、`run.json`。评估命令支持批量计算成功率和误差。 |

### 实拍与公开图结果

| 样本 | 结果 | 适用范围 |
| --- | --- | --- |
| ArUco 同一对实拍纸箱，6 次含重拍 | 5 次自动出数，成功图绝对相对误差中位数 **0.36%**，最大绝对误差 **1.67 mm** | 参考 20.58 cm、卷尺目标 30.76 cm。有一次遗漏参考脚标 ID 4。 |
| 同一对纸箱的三个前后位置 | 自动估计 **30.871–30.927 cm**，跨度 **0.57 mm**。同端点像素比跨度 **29.27 mm** | 用于展示前后位置改变时透视校正的作用。 |
| 无标记纸箱的 20 张历史开发图 | 20 张通过选物阶段，13 张自动出数。3 张缺可靠参考棱，4 张卡在场景方向 | 包含白板和玻璃桌布景的开发回放。独立验收按新实物组合划分。 |
| YCB-V 瓶类的 6 张图，2 个实物组合 | 目标瓶匹配 **6/6**，目标和参考物同时匹配 **5/6**，上一轮基线自动出数 **0/6** | 圆罐参考物与瓶顶、瓶底测量轴仍是研究范围。 |

[实拍纸箱数据口径与对照](docs/report_map.md#current-captured-image-evidence) · [无标记开发证据与拒测样例](docs/markerless_observation.md) · [当前实拍选图范围](docs/markerless_acceptance.md#当前识别与测高范围)

历史无标记瓶类试验用已知相机内参及独立的支撑面方向，使圆罐参考物在 6 张图中提出 5 条候选轴。仅凭 RGB 的姿态校正在 4 个 HOPE 遮挡或横放反例中，把轴阶段的正确拒测从 3/4 提到 4/4。二维轮廓增强重训未恢复 3 张芥末瓶的测量轴，冻结候选的 46 项对照中提案和拒测决定均未改善。书本、直壁圆罐和收口瓶目前用纸标或人工点选的合成样例验证，仍待补独立尺量的实拍。

## 开发过程

1. 统一场景输入、参考高度和输出格式，用合成样例验证齐次几何、无穷远消失点与尺度传递。
2. 加入手动标注、ArUco 自动检测、调试回放及评估。采集不同前后位置的纸箱实拍，核对卷尺、像素比例和几何结果。
3. 接入本地 Grounding DINO 和 SAM 2.1，增加相似物体的左右消歧、可见顶脚、自然线、支撑面和拒测检查。提供网页入口。
4. 使用 HOPE、Objectron、SUN RGB-D 和 YCB-V 做公开图实验。分别检查选物、轮廓、端点、支撑面和测高，保留遮挡与横放反例。共享同一摆放的多帧按一个场景统计。

## 使用范围与后续规划

- **优先打磨 ArUco 和人工点选。** 在同一支撑面上用书本、直壁圆罐、收口瓶检查不同的顶脚定位方式，保留实测高度、标注图、误差和失败原因。[实拍验收计划](docs/object-category-acceptance/README.md)
- **课程交付。** 保留可复跑命令、标注图、失败图和实测对照。报告分别呈现合成开发样例、实拍对照和独立验收。[验收流程](docs/markerless_acceptance.md) · [报告提纲](docs/report_map.md)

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

这里可取 $`v_z=p_z`$。与 $`t`$ 叉乘得到 $`b\times t+\lambda(v_z\times t)=0`$。程序用一维最小二乘求 $`\lambda`$，这样检测角点有少量误差时也能计算：

```math
\lambda=-\frac{(b\times t)^\top(v_z\times t)}{\lVert v_z\times t\rVert^2}.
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

课堂上先展示一张已验证的自动实拍和标注图，再说明同端点的像素比为何随前后位置变化。之后可用无标记网页演示选物、测高和拒测信息。[展示提纲](docs/oral_presentation.md)

## 软件要求

几何及纸标模式使用 Python 3.10+、NumPy、OpenCV 和 Matplotlib，支持 CPU。无标记开发环境使用 Python 3.12、PyTorch、TorchVision 和 Transformers。源码和合成器随仓库分发，原始实拍、评估输出和模型权重在本地保存。[几何依赖](requirements.txt) · [无标记运行环境](docs/markerless_observation.md#local-runtime)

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

首轮用立放硬壳书、直壁圆罐、收口硬瓶做独立尺量的实拍验收。每种模式各 24 张可测图和 4 个无效输入。

| 组内门槛 | ArUco 自动 | 人工点选 |
| --- | ---: | ---: |
| 首次合格数 | ≥22/24，每类 ≥7/8 | ≥22/24，每类 ≥7/8 |
| 合格图绝对误差上限 | 10 mm | 20 mm |
| 可测组出数照片的绝对相对误差中位数 | ≤5% | ≤5% |
| 可判定的无效输入正确拒测 | 4/4 | 4/4 |

按类保留首次读数、叠图和失败原因。拍摄安排、计分口径和提交提醒见[实拍验收 README](docs/object-category-acceptance/README.md)。无纸标全自动保留历史实验记录。[无标记独立验收文档](docs/markerless_acceptance.md)

## 开发计划与报告

- [开发顺序和验收要求](docs/development_plan.md)
- [数据和标注格式](data/README.md)
- [期末报告提纲](docs/report_map.md)
