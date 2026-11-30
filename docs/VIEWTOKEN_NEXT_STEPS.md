# ViewToken 后续工作计划

更新时间：2026-12-01

## 1. 项目目标

ViewToken 研究的是主动三维重建中的下一最佳视角选择问题。系统在当前时刻只能看到已经采集的图像及其形成的重建记忆，并根据候选相机位姿和候选射线，预测每个候选视角加入后可能带来的新增表面收益，以及它对已有重建区域的影响，最后选择下一视角。

核心问题不是判断候选图像本身“好不好”，而是：

1. 当前观测中的哪些信息能够帮助预测候选视角的重建收益；
2. 视觉几何 token 是否比 XYZ、置信度等简单几何量提供额外的视角排序能力；
3. 如何同时考虑新增表面、已有区域保持情况和预测不确定性，减少错误的下一视角选择。

## 2. 当前状态

### 已经完成

- VGGT-1B 冻结特征提取链路已经跑通，能够输出 patch token、深度、置信度、点云和相机信息。
- Phase-0 的 4-view smoke test 已验证：patch token 形状为 `[1, 4, 1036, 2048]`，patch grid 为 `28 x 37`，数值有效。
- oracle-gain 生成、重建缓存、相机锚定、可见性审计和增量重建影响分析代码已经建立。
- Stage C7.1 的固定基线尺度校准已经通过：C/D 两种追加式记忆下，非 control candidate 的 novel gain 在 5 cm 和 10 cm 阈值下保持为正。
- `00384` 的历史扰动仍然明显为负，应作为单独的 disturbance consequence 目标，而不是简单并入 novel gain。
- `00369` 与 `00437` 的排序存在不确定性重叠，不能强行生成严格的二者排序标签。
- 当前仓库测试为 79 个，`compileall` 和 `git diff --check` 已通过。
- 官方 `vggt/` 目录未修改。

### 尚未完成

- 尚未在多个物体或场景上形成小规模、可复现的 oracle-gain 数据集。
- 尚未训练候选视角收益预测器。
- 尚未验证视觉几何 token 在未见场景或未见物体上的独立贡献。
- 尚未训练完整的闭环 NBV policy，也不能声称 ViewToken 已经完成端到端主动重建。
- 3090 新机器还需要完成模型权重、数据集和一次真实 VGGT smoke test 的部署验证。

## 3. 当前必须遵守的约束

### 决策时的信息边界

策略在选择候选视角时只能使用：

- 已观测图像形成的 token 与几何记忆；
- 已观测视角的深度、空间位置、置信度和相机信息；
- 候选相机位姿、候选射线以及与当前记忆的空间关系。

候选视角的 RGB、深度、VGGT 特征和 GT 可见性只能在离线阶段用于生成 oracle label，不能作为策略输入。

### 实验与代码约束

- 不修改官方 `vggt/` 目录。
- 不把模型权重、原始数据、缓存和大规模输出提交到 Git。
- baseline 与 candidate 必须使用相同的初始观测、候选集合、重建后端、采样规则、对齐规则和评价预算。
- 主要实验采用 known-pose 设置；估计位姿结果单独报告，不能混为同一结论。
- 重建缓存必须包含同一次 VGGT 前向得到的 `points`、`confidence`、`pose_enc`、元数据和 fingerprint，禁止用不同运行的结果拼接缓存。
- 在标签稳定性和跨场景可重复性通过前，不扩展完整数据集，不训练最终 policy。

## 4. 近期部署任务：3090 机器

### 4.1 检查环境

在 `/data1/cjy/ViewToken` 中使用 `viewtoken` 环境，确认：

```bash
python -m unittest discover -s tests -v
python -m compileall -q viewtoken scripts tests
```

当前已验证 79 个测试通过，PyTorch 为 `2.3.1+cu121`，GPU 为 RTX 3090，CUDA 可用。

### 4.2 准备 VGGT 权重

权重保存在服务器本地，不提交到 Git：

```text
/data1/cjy/models/vggt/model.pt
```

下载时可通过本地反向代理 `127.0.0.1:7899` 使用：

```bash
curl -x http://127.0.0.1:7899 \
  -L --fail --retry 5 --retry-delay 5 -C - \
  -o /data1/cjy/models/vggt/model.pt \
  https://hf-mirror.com/facebook/VGGT-1B/resolve/main/model.pt
```

### 4.3 准备最小数据

GPU smoke test 只需要同一场景的 4 张 RGB 图像。正式 oracle label 还需要处理后的 ScanNet 数据：

```text
ScanNet_processed/
├── posed_images/
│   └── <scene_id>/
│       ├── <view_id>.jpg
│       ├── <view_id>.txt
│       └── intrinsic.txt
└── points/
    └── <scene_id>.bin
```

其中 `.txt` 是相机位姿，`intrinsic.txt` 是相机内参，`.bin` 是用于离线评价的场景点云真值。第一轮只准备一个场景，不要立即下载完整 ScanNet。

### 4.4 运行真实 VGGT smoke test

```bash
cd /data1/cjy/ViewToken

python scripts/extract_vggt_features.py \
  --checkpoint /data1/cjy/models/vggt/model.pt \
  --images <view_000.png> <view_001.png> <view_002.png> <view_003.png> \
  --output-dir outputs/token_cache/3090_smoke
```

需要检查 `patch_tokens.pt`、`depth.pt`、`depth_conf.pt`、`world_points.pt`、`pose_enc.pt` 和 `metadata.json` 是否生成，并记录 GPU 峰值显存。

## 5. 下一阶段：小规模 oracle-gain 数据集

不要直接进入完整数据集和 policy 训练。先建立一个小规模 pilot：

1. 选择约 5 个互不相同的物体或场景，优先保证场景和物体类别有变化；
2. 每个样本使用 3--4 个初始观测和一组可达候选相机位姿；
3. 候选图像只用于离线重建和生成标签；
4. 每个候选至少记录 novel gain、已有区域保持情况、历史扰动和标签不确定性；
5. 训练、验证和测试必须按物体或场景划分，不能按相邻视频帧随机划分；
6. 首先固定 known-pose 和统一的 camera-anchor 对齐，估计位姿作为独立附加实验。

标签需要至少区分两个目标：

- **新增表面收益**：候选视角对当前未覆盖表面的覆盖或 F-score 提升；
- **历史扰动**：加入候选后，已有观测区域的精度、完整性或覆盖是否下降。

Chamfer、accuracy 和 completeness 可以作为辅助指标，但不能只依赖 Chamfer 给出最终 NBV 标签。阈值覆盖和 F-score 需要重点报告 5 cm 与 10 cm 结果，2 cm 结果只作为附加诊断。

## 6. 诊断预测器：先验证 token 是否有用

第一阶段只实现等容量、低复杂度的诊断网络，控制隐藏维度、池化方式、训练轮数和输出头，逐步增加输入信息：

1. 候选位姿；
2. 当前观测的几何与可见性统计；
3. XYZ 加置信度；
4. 多视图 VGGT token 加三维位置、置信度和候选射线。

候选 RGB、候选深度和候选 VGGT 特征不得进入这些网络的输入。

主要评价：

- per-scene Spearman 和 Kendall tau-b 排序相关；
- Top-1/Top-3 命中率，明确处理并列候选；
- Top-1 regret：oracle 最佳可行候选真实收益减去模型选择候选的真实收益；
- 固定视角预算下的 coverage、F-score 和 coverage-vs-views 曲线；
- 历史扰动的识别率、误报率和扰动幅度；
- 多随机种子和逐场景结果，而不是只报告总体平均值。

只有当 token 输入相对于 XYZ+confidence 基线在未见场景或物体上稳定改善排序和 regret，才进入下一阶段。建议目标是 Top-1 regret 相对下降至少 5%，并且不能只由单个场景贡献。

如果 token 没有稳定优势，应优先检查：

- token 与三维位置是否正确对应；
- 观测历史是否被无序池化破坏；
- candidate pose/ray 与观测 memory 的空间关系是否编码充分；
- oracle label、对齐、采样和尺度协议是否仍有问题。

此时不继续增加交叉注意力层数，也不训练完整 policy。

## 7. 完整 ViewToken 模型

只有诊断实验验证 token 的独立贡献后，才实现完整模型：

1. 对已观测 token 进行带三维位置的记忆编码；
2. 用候选射线或候选位姿构造查询；
3. 通过空间关联和交叉注意力预测新增收益、历史扰动和不确定性；
4. 使用多目标或风险约束的候选选择规则；
5. 在相同候选集合和视角预算下与几何基线比较闭环重建结果。

完整模型不是简单增加一个评分函数，而是研究候选视角在“新增表面收益—已有区域扰动—预测不确定性”之间的可预测关系。

## 8. 最终验收标准

在声称 ViewToken 可行之前，至少需要满足：

- 单场景的标签、对齐、采样和重复性检查通过；
- 小规模多场景 pilot 可以稳定生成，不依赖 candidate RGB 作为策略输入；
- token 诊断网络在未见物体或场景上相对于 XYZ+confidence 有稳定优势；
- 结果在多个随机种子、多个场景和多个候选预算下保持一致；
- 报告新增收益和历史扰动，不能只报告单一平均误差；
- 闭环实验与 oracle label 实验严格区分；
- 所有缓存、配置、随机种子、模型版本和评价结果可复现。

如果 token 诊断没有通过，项目仍可收敛为“几何表征驱动的主动三维重建视角评价”研究，但不能声称视觉几何 token 已经带来稳定增益。

## 9. 当前执行顺序

```text
3090 环境确认
    ↓
下载 VGGT 权重
    ↓
准备一个场景的 RGB、位姿、内参和 GT 点云
    ↓
4-view VGGT smoke test
    ↓
生成同一运行配置下的完整 v3/v4 cache
    ↓
复核 camera-anchor、尺度、采样和 visibility sanity
    ↓
建立 5 个场景/物体的 pilot oracle-gain 数据集
    ↓
训练等容量诊断网络，比较几何输入与 token 输入
    ↓
根据 go/no-go 结果决定是否实现完整交叉注意力模型
    ↓
最后才进行闭环 NBV policy 和更大规模实验
```

