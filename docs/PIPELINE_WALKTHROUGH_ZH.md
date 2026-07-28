# PC²-AD 代码级流程说明：训练与正式分辨率对齐

> 本文基于仓库源码快照逐文件核对，目标不是复述论文概念，而是把实际代码的数据流、张量形状、关键函数、参数、约束与设计原因按执行顺序翻译清楚。
>
> 主要核对路径：
>
> - `approach/data_preparation/`
> - `approach/train/candidate_generator/`
> - `approach/train/contrastive_normality/`
> - `approach/generate/common/`
> - `configs/train/`
> - `configs/normality_data/`
> - `approach/generate/configs/`

---

## 1. 一句话理解整个系统

PC²-AD 不是一个“输入稀疏点云、网络一次前向直接输出最终稠密点云”的端到端上采样器。它把任务拆成两类学习和两类推理约束：

1. **候选生成器学习局部正常表面的距离场**：先对稀疏点云做中点插值，再用 P2PNet 预测每个查询点到正常表面的非负距离；正式生成时沿该距离预测对坐标的梯度迭代更新查询点。
2. **对比正常性模型学习正常局部 patch 的特征分布**：正常训练云先经过同一个候选生成器，再提取 1024 点 patch，经过 Contrastive Normality Pretraining InfoNCE 和 Mean-Shifted Contrastive Fine-Tuning Mean-Shifted Contrastive 得到类别专用正常特征空间与 Feature Bank。
3. **几何模块决定哪些候选点在坐标上安全、覆盖上合理**。
4. **正常性模块只在几何安全候选之间做同锚点一进一出的校正**，不删除输入点、不改变输出点数，也不破坏每个锚点的局部配额。

完整主链：

```text
正常训练云 ─┬─> Candidate Generator 训练数据 ─> P2PNet 距离场微调
             │
             └─> 稀疏化 ─> 冻结 Candidate Generator 恢复
                        ─> 正常 patch ─> Contrastive Normality Pretraining ─> Mean-Shifted Contrastive Fine-Tuning ─> Feature Bank

低分辨率 test_input
  ─> Candidate Generator 产生 4× 完整候选池
  ─> 几何安全选择出精确新增点数
  ─> 对锚点、已选点、未选候选计算 D_msc
  ─> 同锚点严格 1-to-1 replacement
  ─> test_output + is_input_point + round_id + source_index + metadata
```

---

# 第一部分：正式数据准备

## 2. 为什么先生成 plan，而不是边遍历数据边决定点数

对应文件：

- `approach/data_preparation/anomaly_shapenet/build_plan.py`
- `approach/data_preparation/real3d_ad/build_plan.py`
- `approach/data_preparation/common/plan_schema.py`

代码先把每个测试样本的协议写进 CSV plan，包括：

- 数据集、子集、类别、样本名；
- 原始点数；
- 稀疏输入点数；
- 最终目标点数；
- 生成轮数；
- 源测试点云和 GT 路径；
- `test_input`、`gt_projected`、`fps_indices`、`source_index`、`is_input_point`、`round_id`、`metadata` 的绝对输出路径；
- FPS 的 block size、batch size、Morton bits 与随机种子。

这样做的原因是：

1. 在计算前冻结每个样本的输入和目标点数，防止执行中临时改变协议；
2. 队列和审计都以相同 plan 为真值；
3. 三套数据可以复用同一生成代码，但不会混用路径和资源；
4. 每个输出文件都能追溯到 plan 中唯一一行。

## 3. Anomaly-ShapeNet 的点数协议

`anomaly_shapenet_resolution()` 的实际公式是：

```python
mean = sum(train_point_counts) / len(train_point_counts)
input_points = floor(mean / 4)
output_target_points = 4 * input_points
generation_rounds = 1
```

因此它不是简单恢复到浮点训练均值，也不是恢复到某个测试样本自身点数，而是：

```text
类别正常 train 点数均值 M
    ↓
floor(M / 4) 个 test_input 点
    ↓
4 × floor(M / 4) 个 test_output 点
```

这样最终目标一定能由一次 4× 补偿精确得到，且同一类别的训练尺度与测试尺度一致。

## 4. Real3D-AD 的点数协议

`real3d_ad_resolution()` 的实际公式是：

```python
input_points = original_points // 4
output_target_points = original_points
generation_rounds = 1
```

因此每个样本独立处理：

```text
原始测试样本 N 点
  ─FPS─> floor(N/4) 点 test_input
  ─PC²-AD─> N 点 test_output
```

它不使用类别训练均值，也没有中间分辨率和多轮恢复。

## 5. 稀疏输入和 GT 为什么必须使用同一组 FPS 索引

对应文件：

- `approach/data_preparation/*/prepare.py`
- `approach/data_preparation/common/fps_sampling.py`
- `approach/data_preparation/common/output_writer.py`

处理顺序是：

```python
indices = hierarchical_spatial_fps_indices(original, input_points, ...)
test_input = original[indices]
gt_projected = aligned_gt[indices]
```

如果点云和 GT 分别采样，即使点数相同，也不能保证 `test_input[i]` 与 `gt_projected[i]` 描述同一个原始点。点级 AUROC/AUPRC 就会失去语义。

数据准备阶段还立即生成输入分支的来源字段：

```text
is_input_point = 全 1
round_id       = 全 0
source_index   = FPS 对应的原始索引
```

正式生成后，输入点仍作为输出前缀原样保留。

---

# 第二部分：Candidate Generator 训练

## 6. 候选训练数据入口

主文件：

```text
approach/train/candidate_generator/build_candidate_data.py
```

主要入口：

```python
python -m approach.train.candidate_generator.build_candidate_data \
  --config configs/train/anomaly_shapenet_new_pcd.yaml \
  --device cuda:0
```

该程序只读取正常训练点云，并为每个正常云构造：

```text
candidate_1024  → 网络输入
     gt_1024    → 真实正常表面监督
```

二者都保存为 `[patch_count, 1024, 3]` 的 float32 H5 数据。

## 7. `build_candidate_pairs_for_cloud()` 的逐步数据流

设一个正常训练点云有 `A` 个点。

### 7.1 生成四分之一稀疏云

```python
sparse_count = floor(A / 4)
sparse = FPS(raw_cloud, sparse_count)
```

代码要求原始云至少能支持 1024 点 GT patch，稀疏云也必须足以支撑 256 点局部基元。

为什么用 FPS：它尽量保留全局表面覆盖，模拟的是整体采样分辨率下降，而不是随机制造局部空洞。

### 7.2 全局归一化稀疏云

```python
centroid = mean(sparse)
furthest = max(||sparse - centroid||_2)
sparse_norm = (sparse - centroid) / furthest
```

作用：去除全局平移和绝对尺度，使网络学习局部表面关系。

### 7.3 中点插值产生粗候选

Vendored Grad-PU 的 `midpoint_interpolate()` 实际执行：

```python
k = 2 * up_rate         # up_rate=4，因此 k=8
knn_pts = KNN(sparse, sparse, k=8)
mid_pts = (knn_pts + sparse[..., None]) / 2
mid_pts = flatten(mid_pts)       # 约 8A/4 个中点
interpolated = FPS(mid_pts, 4 * sparse_count)
```

这一步没有学习参数，只是在每个稀疏点及其邻居之间放置中点，再 FPS 到精确 4× 点数。

为什么需要它：P2PNet 不负责从零生成大量坐标，而是在已有局部候选上学习表面距离，搜索空间更稳定。

### 7.4 从粗候选云选择 patch 中心

配置固定：

```text
source_sparse_points = 256
up_rate              = 4
candidate_points     = 1024
patch_rate           = 3
```

候选云中 patch 数量：

```python
seed_count = max(1, int(candidate_total / 1024 * 3))
seed_xyz = FPS(interpolated, seed_count)
```

`patch_rate=3` 表示候选 patch 有重叠覆盖，而不是把点云刚好无重叠切块。

### 7.5 提取候选 patch

围绕每个 seed，从粗候选云取 1024 个最近邻：

```text
candidate_patch_global: [P, 3, 1024]
```

然后每个 patch 独立归一化：

```python
patch_centroid = mean(candidate_patch_global)
patch_furthest = max(||point - patch_centroid||)
candidate_patch = (candidate_patch_global - patch_centroid) / patch_furthest
```

### 7.6 提取对应 GT patch

原始完整正常云先使用**稀疏云的全局 centroid 和 furthest**归一化，然后围绕与候选完全相同的 seed 取 1024 个最近邻。

最关键的代码约束是：GT patch 不使用自己的局部尺度，而使用候选 patch 的局部 centroid/furthest：

```python
gt_patch = (gt_patch_global - candidate_patch_centroid) \
           / candidate_patch_furthest
```

为什么这样做：网络监督必须表达“当前候选位置距离真实表面多远”。如果候选与 GT 各自独立归一化，两者会被分别拉到单位球，真实的局部位移误差会被消掉。

### 7.7 H5 和 split

按类别做确定性 train/validation split，默认：

```text
validation_ratio = 0.2
seed             = 42
```

输出：

```text
training_artifacts/<dataset>/candidate_data/
├── train_candidate_data.h5
├── validation_candidate_data.h5
├── sample_manifest.csv
├── failed_samples.csv
└── summary.json
```

H5 核心键：

```text
candidate_1024: [P,1024,3]
gt_1024:        [P,1024,3]
```

## 8. P2PNet 到底预测什么

主模型：

- `vendor/gradpu/models/FeatureExtractor.py`
- `vendor/gradpu/models/P2PNet.py`
- `vendor/gradpu/models/P2PRegressor.py`
- `vendor/gradpu/models/utils.py`

### 8.1 它不是直接预测三维 offset

网络输出形状：

```text
pred_p2p: [B,1,N]
```

每个查询点只输出一个非负标量：预测该点到正常表面的距离。

### 8.2 FeatureExtractor

默认 PU1K 参数：

```text
KNN k          = 16
feat_dim       = 32
block_num      = 3
layer_num      = 3
growth_rate    = 32
bn_size        = 1
```

执行：

1. `Conv1d(3→32)` 得到初始点特征；
2. 一次计算 16-NN 索引；
3. 进入 3 个 dense block；
4. 每个 dense block 包含 3 个 DenseLayer；
5. 每层同时编码相对坐标与邻居特征，逐元素相乘后在邻居维求和；
6. DenseLayer 将新特征与旧特征拼接；
7. Transition 再压回 32 维；
8. 保存初始局部特征和每个 block 的局部特征，共 4 组；
9. 最后一组特征在点维 max-pool，得到 32 维全局特征。

Point3DConv 的逻辑可以写成：

```text
几何分支：Δx_ij → MLP
特征分支：f_j   → MLP
融合：几何编码 × 邻居特征编码
聚合：对 K 个邻居求和
```

### 8.3 查询点特征插值

对于每个 query point，P2PNet 在原始 candidate patch 中找 3 个最近邻，用逆距离权重插值每一层局部特征：

```python
weight_j = (1 / (distance_j + 1e-8)) / sum_j(...)
interpolated_feature = sum_j(weight_j * neighbor_feature_j)
```

随后拼接：

```text
query xyz                       3 维
4 组插值后的局部特征        4×32 维
重复到每个 query 的全局特征   32 维
-----------------------------------
总输入维度                     163 维
```

### 8.4 P2PRegressor

逐点 1×1 Conv/MLP：

```text
163 → 64 → 32 → 16 → 1
```

每层后使用 ReLU，包括最后一层，因此输出非负。

## 9. 候选生成器训练时的查询点和监督

正式训练入口：

```text
scripts/train_candidate_generator_5gpu.sh
  └─ torch.distributed.run
      └─ approach.train.candidate_generator.train
```

输入 H5 的 `candidate_1024` 已经是粗候选。训练器不再次中点插值。

每个 batch：

```python
sample_pts = candidate_1024
query_pts = sample_pts + Normal(0, local_sigma)
pred_p2p = model(sample_pts, query_pts)
```

默认：

```text
local_sigma = 0.02
```

真实监督不是 GT 坐标，而是每个 query 到 `gt_1024` 最近点的欧氏距离：

```python
nearest_gt = KNN(gt_pts, query_pts, k=1)
gt_p2p = ||nearest_gt - query_pts||_2
```

默认损失：

```python
loss = L1(pred_p2p, gt_p2p)
loss = 每个 patch 内对 1024 点求和，再对 batch 求均值
```

当前正式配置：

```text
initialization        = Grad-PU PU1K epoch 60
optimizer             = Adam
learning_rate         = 1e-5
weight_decay          = 0
formal epochs         = 90
scheduler             = StepLR(step=20, gamma=0.5)
per-GPU batch size    = 8
validation batch size = 32
AMP                   = fp16
TF32                   = enabled
seed                  = 42
```

### 9.1 数据增强

候选 patch 与 GT patch 使用相同的：

- 随机三轴旋转；
- 各向同性缩放，范围 0.8–1.2。

必须成对增强，否则候选与 GT 坐标系会被破坏。

### 9.2 五卡 DDP 的 exact-once 策略

代码不是常见的 DistributedSampler 补齐模式。它由 rank 0 生成全局随机排列并广播，每个样本一轮只出现一次，不为整除 world size 重复 padding。

最后一个 global batch 可能导致不同 rank 样本数不相等，因此每个 rank 的损失乘：

```python
ddp_weight = world_size * local_count / global_batch_count
```

经过 DDP 梯度平均后，等价于精确 global sample mean。

输出包括：

```text
best.pth
last.pth
周期 checkpoint
train/validation 日志
最终选择记录
```

---

# 第三部分：正常性训练数据

## 10. 为什么正常性模型不直接学习原始完整正常点云

主文件：

```text
approach/train/contrastive_normality/build_normality_data.py
```

正式测试时，正常性模型评分的是 Candidate Generator 产生的候选局部。如果训练时只看原始干净扫描点，训练/测试分布不同。

所以正常性数据的 canonical 数据流是：

```text
正常 train cloud
  ─FPS到1/4─> sparse normal cloud
  ─冻结候选生成器一次4×恢复─> refined normal cloud
  ─提取1024点patch─> normality H5
```

这使正常性模型学习“经过当前生成器之后，正常表面局部应该呈现什么特征”。

## 11. `build_normality_patches_for_one_cloud()`

设正常云有 A 点：

1. FPS 到 `floor(A/4)`；
2. 加载数据集专用 Candidate Generator；
3. 一次 4× refinement；
4. patch 数量 `max(1, int(refined_count/1024*3))`；
5. FPS 选 patch seed；
6. 每个 seed 精确 KNN 1024 点；
7. 每个 patch 做中心化与最大半径归一化。

保存字段：

```text
patch_1024       [P,1024,3]
seed_xyz         [P,3]
patch_centroid   [P,3]
patch_furthest   [P]
class_name       [P]
sample_name      [P]
patch_idx        [P]
```

Anomaly-ShapeNet 两套数据走 `normal_clouds` 模式。Real3D-AD 的当前配置使用已审计的 `prebuilt_sparse_patches` 作为输入适配层，但进入统一 H5 后，Contrastive Normality Pretraining/Mean-Shifted Contrastive Fine-Tuning/Feature Bank 逻辑完全相同。

---

# 第四部分：Contrastive Normality Pretraining 对比预训练

## 12. 模型结构

文件：

```text
approach/train/contrastive_normality/contrastive_core.py
approach/train/contrastive_normality/train_contrastive_pretrain.py
```

### PointNetEncoder

```text
输入 [B,3,1024]
Conv1d 3→64  + BN + ReLU
Conv1d 64→128 + BN + ReLU
Conv1d 128→256 + BN + ReLU
Conv1d 256→512 + BN + ReLU
全局 max-pool
输出 h [B,512]
```

### ProjectionHead

```text
512 → 256 → 128
```

对比损失使用 L2 归一化后的 128 维 `z`，不是 512 维 `h`。

## 13. 两个增强视图

同一个正常 patch 独立生成 view1、view2。默认增强：

```text
绕 Z 轴随机旋转
尺度 0.9–1.1
jitter std=0.002，clip=0.01
最大 dropout=0.1
```

被 dropout 的点不是删除，而是替换为一个保留点，因此仍保持 1024 点固定输入。

## 14. Symmetric InfoNCE

对 batch 中 B 个 patch：

```text
z1: [B,128]
z2: [B,128]
logits = z1 @ z2^T / temperature
```

对角线 `(i,i)` 是同一 patch 的正样本，其余 batch patch 是负样本。

双向损失：

```python
loss = 0.5 * (CE(z1→z2) + CE(z2→z1))
```

正式参数：

```text
epochs       = 60
temperature  = 0.25
optimizer    = SGD
lr           = 0.001
weight decay = 5e-5
momentum     = 0
scheduler    = none
batch size   = 64（代码中为每卡 batch）
seed         = 42
```

五卡时有效 global batch 为 320。训练索引按 rank 切分，rank 内不足一个完整 64 样本 batch 的尾部会被丢弃；验证集只在主 GPU 上运行且不丢尾部。训练和验证都会生成两次随机增强，因此验证损失衡量的是增强后的一致性，并由 epoch/seed 控制其可复现性。Contrastive Normality Pretraining 会保存每一轮 checkpoint，尤其必须保留：

```text
epoch_0050.pth
```

Mean-Shifted Contrastive Fine-Tuning 固定从它初始化，而不是自动使用 Contrastive Normality Pretraining `best.pth` 或 epoch 60。

## 15. Contrastive Normality Pretraining 为什么必要

它先让表示对正常扫描扰动保持稳定：

- 旋转不改变局部正常性；
- 轻微尺度变化不改变正常性；
- 少量测量噪声和点缺失不改变正常性；
- 不同局部结构仍需可区分。

---

# 第五部分：Mean-Shifted Contrastive Fine-Tuning Mean-Shifted Contrastive

## 16. 初始化与类别中心

文件：

```text
approach/train/contrastive_normality/train_contrastive_msc.py
```

初始化强制校验 `epoch_0050.pth` 的元数据与 SHA256。

先对全部正常训练 patch 编码：

```python
z_i = normalize(projector(encoder(x_i)))
```

每个类别计算中心：

```python
c_k = mean(z_i for class k)
```

配置 `center_normalization=false`，所以均值中心本身不再次单位化。

## 17. Mean shift 后的特征

对每个增强视图：

```python
z = normalize(z)
shifted = normalize(z - c_class)
```

这一步去除类别共有的平均方向，把学习重点放到同一类别内部的局部偏差。

## 18. Mean-Shifted Contrastive Fine-Tuning 损失

把两个视图拼成 `[2B,128]`，计算完整的 `2B×2B` 相似度矩阵：

- 自身位置 mask 掉；
- 同一 patch 的另一个视图为正样本；
- 其余 2B−2 个向量为负样本。

正式参数：

```text
epochs       = 50
temperature  = 0.25
optimizer    = SGD
lr           = 0.001
weight decay = 5e-5
momentum     = 0
scheduler    = ReduceLROnPlateau
patience     = 2
factor       = 0.5
min lr       = 1e-6
global batch = 64
seed         = 42
```

与 Contrastive Normality Pretraining 不同，Mean-Shifted Contrastive Fine-Tuning 配置中的 64 是 global batch，程序再按 rank 切分，并通过加权保持全局平均。

---

# 第六部分：Feature Bank 和正常性距离

## 19. Feature Bank 构建

文件：

```text
approach/train/contrastive_normality/build_feature_bank.py
```

冻结 Mean-Shifted Contrastive Fine-Tuning `best.pth`，对所有 train/validation patch 计算 L2 归一化的 128 维 `z`。

每个类别保存：

```text
bank_<class>.npy
bank_<class>_meta.csv
```

同时保存全局 metadata、类别中心、训练/验证距离、feature collapse/same-cross 统计和 p95 阈值。

## 20. `D_msc` 的实际定义

配置：

```text
distance          = cosine
nearest_neighbors = 2
```

对查询特征 z，在相同类别 bank 中找余弦相似度最大的 2 个特征：

```text
D_msc(z) = Σ_(y in top-2) [1 - cosine(z,y)]
```

含义：

```text
D_msc 小 → 靠近正常训练局部
D_msc 大 → 偏离正常训练局部
```

训练样本查询 bank 时排除自身，否则最近距离会固定为 0，导致训练正常距离分布虚假偏小。

p95 阈值会被构建并纳入资源校验与 fingerprint，但当前正式 replacement 决策使用原始 `D_msc` 排名、rank gap 和 distance gap，不读取 percentile 阈值作为接受门。

### 已发现的诊断文件命名不一致

Feature Bank 构建器写：

```text
training_distance_by_patch.csv
字段 normality_distance
```

生成 scorer 的可选诊断读取器期待：

```text
train_distance_by_patch.csv
字段 D_msc
```

因此 `Q_msc` percentile 诊断可能为空。它不参与几何选点、排名或 swap 接受，不影响已生成正式输出，但应在后续非算法维护中做向后兼容读取。

---

# 第七部分：正式上采样/分辨率对齐

## 21. 队列和 GPU 调度

文件：

```text
approach/generate/common/build_queue.py
approach/generate/common/scheduler.py
approach/generate/common/pipeline.py
```

### 21.1 SQLite queue

`build_queue.py` 读取 plan，把每个样本写成独立任务。任务主键来自数据集、类别、样本和阶段轮次。

### 21.2 一个 GPU worker 处理一个完整样本

正式 runtime：

```text
physical_gpus  = [0,1,2,3,4]
workers_per_gpu = 1
```

每个 GPU 一个常驻进程，动态领取样本；一个样本不会被五卡拆分。这样可避免跨进程交换大点云，也保证样本级确定性。

### 21.3 调度器做什么

- 任务原子 claim；
- worker heartbeat；
- stale task 回收；
- 单样本文件锁；
- GPU 空闲显存门；
- 成功、重试、最终失败状态；
- worker 异常后恢复其未完成任务。

### 21.4 OOM 重试为什么不改变算法

重试只减小：

- 一批处理多少 Morton blocks；
- Candidate Generator patch batch；
- 正常性查询 chunk；
- 正常性 batch；
- replacement anchor chunk。

固定不变：

- FPS block size 4096；
- Morton 排序；
- patch size 1024；
- KNN k；
- 几何阈值；
- replacement gates；
- 目标点数。

所以它只降低峰值显存，不改变候选集合和算法语义。

---

# 第八部分：Candidate Generator 正式生成

## 22. `GradPUGPUFirstRuntime` 的完整执行

主文件：

```text
approach/generate/common/candidate_generator.py
```

设当前输入云为 `N×3`，一次正式目标通常是 `4N`。

## 23. 全云归一化

```python
centroid = mean(points)
furthest = max(||points - centroid||)
points_norm = (points - centroid) / furthest
```

后续所有 patch 更新都在这个归一化空间完成，最终再反归一化。

## 24. 中点插值到 4N

与训练数据构造相同：

1. 每个输入点取 8 个近邻；
2. 计算输入点与近邻的中点；
3. 展平；
4. FPS 到精确 `4N`。

这得到粗候选云，而不是最终输出。

## 25. 确定性 Morton-block FPS

大型点云不能直接构造全局 FPS 的巨大距离状态。代码采用：

1. 将 xyz 映射到固定 bit 的整数网格；
2. 交错三轴 bit 形成 Morton/Z-order code；
3. 按 `(Morton code, 原始索引)` 稳定排序；
4. 每 4096 点形成一个空间块；
5. 根据各块大小按比例分配精确采样 quota；
6. 余数按小数部分从大到小确定性分配；
7. 每块内部执行 GPU FPS；
8. 合并后保持精确目标点数。

作用：减少单次显存和计算规模，同时保持空间局部性和确定性。

## 26. 提取候选 patch

```python
seed_count = max(1, int(4N / 1024 * 3))
seed_xyz = deterministic_morton_block_fps(...)
```

围绕每个 seed 用 SciPy `cKDTree` 得到精确 1024-NN 索引，CPU 只生成索引，实际点张量在 GPU 上 gather 和归一化。

## 27. 正式 refinement 不是一次网络输出

每个候选 patch：

```python
original_patch = normalized_patch
fixed_features = model.extract_feature(original_patch)
updated_points = original_patch
```

然后迭代 10 次：

```python
pred_p2p = model.regress_distance(
    original_patch,
    updated_points,
    fixed_global_features,
    fixed_local_features,
)
loss = mean(pred_p2p)
grad = autograd.grad(loss, updated_points)
updated_points = updated_points - 500 * grad
```

关键含义：

- P2PNet 是一个学习到的正常表面距离场；
- `pred_p2p` 越小，query 越接近训练分布中的正常表面；
- 对 query 坐标求梯度，得到让预测距离下降的方向；
- 以 step size 500 迭代移动点；
- 原始 patch 特征固定，query 坐标变化。

最后每个 patch 反归一化，所有 refined patches 合并，再执行一次确定性 Morton FPS 到精确 `4N`。

因此候选生成阶段的输出是一个完整 `4N` 候选池。

---

# 第九部分：几何安全选择

## 28. 为什么不能直接把 4N 候选全部作为输出

当前输入 N 点需要新增的通常是 3N 点，而候选池有 4N 点。且候选可能：

- 与原始点过近，形成重复；
- 离表面过远；
- 在简单平坦区域过度集中；
- 在边缘或薄结构覆盖不足。

所以先进行几何选择。

## 29. 局部尺度基准

先计算原始输入点的平均最近邻距离：

```text
mean_nn
```

所有几何阈值都乘以它，避免绝对坐标单位不同导致参数失效。

正式参数：

```text
strict near       = 0.30 × mean_nn
strict far        = 2.50 × mean_nn
dedup radius      = 0.30 × mean_nn
region voxel size = 4.00 × mean_nn
refill near       = 0.15 × mean_nn
refill far        = 3.00 × mean_nn
```

## 30. strict band

每个候选找最近输入锚点并计算距离 d：

```text
0.30 mean_nn ≤ d ≤ 2.50 mean_nn
```

- 小于 near：很可能几乎复制原始输入点；
- 大于 far：更可能漂离局部表面；
- 中间：几何主池。

然后以 `0.30 mean_nn` 的 voxel radius 去重。

若 strict pool 已足够，直接 FPS 到精确新增点数。

## 31. dual-pool 与 secondary dedup

正式 stateful backend 将候选分为：

- strict pool；
- relaxed/refill pool：`0.15–3.0 mean_nn`；
- strict pool 与首轮已选点之间用 `0.5 × dedup_radius` 做 secondary exclusion。

该 0.5 常数让剩余 strict 候选不与首轮已选点完全重复，同时不过度清空补充池。

## 32. 区域预算

输入锚点按 `4.0 mean_nn` voxel 分区。每个区域的新增预算与该区域锚点数成比例：

```python
raw_budget = region_anchor_count / total_anchor_count * new_count
floor(raw_budget)
剩余配额按小数余数最大者依次补 1
```

这样总预算恰好等于 `new_count`。

## 33. Stateful hierarchical refill

首轮 strict 选择不足时，程序按确定性层级补点：

1. strict、同区域；
2. strict、26 邻域区域；
3. relaxed、同区域；
4. relaxed、邻域区域；
5. strict、全局；
6. relaxed、全局。

每层开始时冻结当前 deficit，区域按 deficit 从大到小处理；选中后更新 voxel 占用和区域计数。

为什么需要 stateful：每次选择都会改变“哪些区域还缺点”和“哪些 voxel 已被占用”，不能把所有 refill 独立计算后一次合并。

## 34. 最终 exact-count fallback

若仍不足：

1. 去重当前已选点；
2. 从未使用的候选中优先取不靠近原始点的点；
3. 排除已占用 voxel；
4. 优先选择离原始点较远、能提供覆盖的候选；
5. 必要时使用原始 backup pool；
6. 最终 FPS 到恰好 `new_count`。

几何阶段输出：

```text
selected_added_geometry: [new_count,3]
```

---

# 第十部分：正常性评分

## 35. 哪些点会被评分

构造 context：

```text
输入锚点 + 完整 4N 候选池
```

查询集合：

```text
anchors
geometry-selected added points
unselected candidate points
```

每个查询点在 context 中提取 1024-NN patch，按训练相同规则归一化，再编码为 128 维 z，并在当前类别 Feature Bank 中计算 `D_msc`。

## 36. 为什么锚点也要评分

锚点不会被删除，但它的 `D_msc` 是局部参考：replacement 不是简单选择全局最低 `D_msc` 候选，而是比较候选、已选点与同一锚点在全局异常排序中的相对位置。

---

# 第十一部分：同锚点严格一换一

## 37. 先建立锚点归属和配额

每个已选新增点、未选候选点都分配给最近输入锚点。

```text
quota[anchor] = 几何阶段该锚点拥有的 selected 数量
```

replacement 完成后会重新计算并断言 quota 完全不变。

## 38. 全局排序

将 anchors、selected、candidates 按原始 `D_msc` 从高到低稳定排序：

```text
rank 小 → D_msc 高 → 更偏离正常
rank 大 → D_msc 低 → 更接近正常
```

排序稳定，平分时保持确定性原索引顺序。

## 39. 每个锚点只看同锚点邻居

对一个 anchor，在全局 rank 表中分别向上、向下搜索，找到每个方向第一个：

```text
不是 anchor 本身
nearest_anchor_id == 当前 anchor
```

的点。

跨空间区域、仅仅分数接近的点不能参与当前锚点替换。

## 40. Selected-first protection

如果上述两个最近同锚点邻居中任意一个已经是 geometry-selected 点：

```text
该 anchor 不做 replacement
```

理由：已有几何点在正常性排序上已经紧邻锚点，没有必要被更远的未选候选扰动。

## 41. 候选和 outgoing selected 的选择

只有邻居里存在未选 candidate 且没有 selected，才进入交换判断。

- incoming candidate：上下两个候选中 rank gap 更小者；平分时选空间距离锚点更近者；
- outgoing selected：当前锚点已选点中 rank gap 最大者，即与锚点正常性关系最不匹配者。

## 42. 正式接受门

基础 rank 改善：

```text
selected_rank_gap - candidate_rank_gap >= 1
```

候选与锚点的绝对正常性距离差：

```text
candidate_anchor_d_gap = |D_candidate - D_anchor|
```

### 安全区

```text
candidate_anchor_d_gap <= 0.025
```

可进入后续一致性检查。

### 强改善区

若：

```text
0.025 < candidate_anchor_d_gap <= 0.03
```

必须同时满足：

```text
rank 改善 >= 5000
rank 改善 >= 0.5 × outgoing selected rank gap
candidate rank gap <= 0.5 × outgoing selected rank gap
```

### 拒绝区

```text
candidate_anchor_d_gap > 0.03
```

直接拒绝。

此外，candidate 的绝对 D gap 不能比 outgoing selected 的绝对 D gap 更差。

## 43. 碰撞消解

所有可接受 pair 按：

1. rank 改善降序；
2. D gap 改善降序；
3. candidate 空间距离升序；

排序。然后保证：

- 一个 selected 只能被换出一次；
- 一个 candidate 只能被换入一次。

正式配置 `max_swap_count_per_sample=-1`，即不设置人工交换上限。

## 44. 为什么必须 1-to-1

每次：

```text
同一锚点一个 selected 出
同一锚点一个 candidate 入
```

所以严格保持：

- 新增点总数不变；
- 每锚点 quota 不变；
- 输入锚点不变；
- 输出目标点数不变；
- 点级评测 mask 语义不变。

---

# 第十二部分：输出与审计

## 45. 输出拼接

初始：

```text
points       = test_input
mask         = 1
round_id     = 0
source_index = 0..N-1
```

新增调整后：

```text
points       += selected_added
mask         += 0
round_id     += 1
source_index += -1
```

最终：

```text
test_output = [原始输入点前缀, 生成点后缀]
```

## 46. 强制验证

`pipeline.py` 在原子提交前检查：

- `test_output.shape == (target_points,3)`；
- 无 NaN/Inf；
- mask 为 uint8，长度正确；
- round_id 为 int16；
- source_index 为 int64；
- 输入 prefix 与 `test_input` 坐标逐点一致；
- 输入 mask 全 1，生成 mask 全 0；
- 输入 round 0，生成 round 1；
- 输入 source 为 0..N−1，生成 source 为 −1；
- plan、资源、代码参数和 checkpoint fingerprint 一致。

输出使用临时文件后原子 rename，避免进程中断留下“文件存在但内容不完整”的假成功状态。

## 47. 下游评测语义

物体级：

```text
使用 test_output 全部点
```

点级：

```text
只使用 is_input_point == 1 的位置
标签来自 gt_projected
```

生成点没有真实采集 GT，不能通过最近邻伪标签参与点级指标。

---

# 第十三部分：三套数据共享与隔离

## 48. 共享的内容

- 相同的训练代码结构；
- 相同 P2PNet/PointNet 模型；
- 相同 H5 字段；
- 相同正式几何与 replacement 算法；
- 相同输出 contract。

## 49. 严格隔离的内容

每套数据必须独立：

- Candidate Generator checkpoint；
- Contrastive Normality Pretraining/Mean-Shifted Contrastive Fine-Tuning checkpoint；
- 类别中心；
- Feature Bank；
- 距离统计与阈值；
- generation plan；
- SQLite queue；
- cache、log、summary、formal output。

原因：不同数据集的正常局部特征分布和候选生成分布不同，跨数据集混用会使 `D_msc` 和距离场失去语义。

---

# 第十四部分：仓库当前需要明确的 canonical 入口

## 50. 建议公开文档锁定的入口

| 阶段 | Canonical 入口 |
|---|---|
| Anomaly-ShapeNet plan | `approach.data_preparation.anomaly_shapenet.build_plan` |
| Real3D-AD plan | `approach.data_preparation.real3d_ad.build_plan` |
| Candidate pair | `approach.train.candidate_generator.build_candidate_data` |
| Candidate training | `approach.train.candidate_generator.train` |
| Normality data | `approach.train.contrastive_normality.build_normality_data` |
| Contrastive Normality Pretraining | `approach.train.contrastive_normality.train_contrastive_pretrain` |
| Mean-Shifted Contrastive Fine-Tuning | `approach.train.contrastive_normality.train_contrastive_msc` |
| Feature Bank | `approach.train.contrastive_normality.build_feature_bank` |
| Queue | `approach.generate.common.build_queue` |
| Formal worker/scheduler | `approach.generate.common.scheduler` |
| Per-sample pipeline | `approach.generate.common.pipeline` |

当前仓库仍存在兼容或迁移接口，如：

- `train_candidate_generator.py`；
- `approach/data_preparation/normality_training/`；
- Candidate Generator 文件中的旧 multi-GPU patch-worker 路径。

在没有做 import/call-site 全量迁移审计之前，不应直接删除；但 README 必须把上表标为 canonical，避免用户进入错误入口。

---

# 第十五部分：最核心的因果关系

## 51. 为什么整个顺序不能打乱

```text
先训练 Candidate Generator
```

因为正常性训练数据必须由冻结的 Candidate Generator 产生，才能匹配正式候选分布。

```text
先做 Contrastive Normality Pretraining，再从 epoch 50 做 Mean-Shifted Contrastive Fine-Tuning
```

因为 B1先学习增强不变性，B2再围绕类别中心塑造可用于 normality distance 的空间。

```text
先几何选择，再正常性 replacement
```

因为正常性相似不保证坐标安全和表面覆盖；正常性只能在几何安全池里校正。

```text
只做同锚点一换一
```

因为要保持局部密度、输出点数、输入点和可追踪评测协议。

最终方法可以精确概括为：

> PC²-AD 先从正常训练点云学习一个局部正常表面距离场，并在该生成分布上学习类别正常性表示；正式推理时保留全部稀疏输入点，用距离场产生过完备候选，用几何规则建立安全且覆盖均衡的新增集合，再以 Feature Bank 正常性距离在同一锚点配额内进行严格一换一校正，输出固定目标分辨率且来源可审计的点云。
