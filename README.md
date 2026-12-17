# Assignment 4: Trainium2 / NKI 编程（本地 / legion 模拟器适配版）

本作业改编自 Stanford CS149 的 [asst4-trainium2](https://github.com/stanford-cs149/asst4-trainium2)（原英文讲义保留在 [README.en.md](README.en.md)）。原作业要求在 AWS 的 Trainium2 实例上用 **NKI（Neuron Kernel Interface）** 为 AWS 自研的机器学习加速器写 kernel，并用 `neuron-profile` 做性能分析。

> **先读这一段：本地和 `ssh legion` 都没有 Trainium 硬件。**
> 本机（Intel i5-11300H）和 `ssh legion`（Core Ultra 9 275HX，24 逻辑核，WSL2）都没有 NeuronCore；legion 的 RTX 5060 是 NVIDIA GPU，与 Trainium 无关，不能跑 NKI。因此本改编版用 **NKI 的 CPU 功能模拟器** `nki.simulate_kernel()` 来验证 kernel 的**数值正确性**：可以完整地写代码、调正确性、理解 Trainium 编程模型；但 **kernel 的实际耗时（μs）、吞吐、`neuron-profile` 剖析、MFU 等性能数据必须要有 Trainium2 硬件**（AWS 的 `trn2.3xlarge` 实例），本机/legion 上无法测量。本改编版在 `part1/run_benchmark.py` 和 `part2/test_harness.py` 中加入了 `--simulate`（以及 `--quick`）选项；原版面向 AWS 的 `cloud_readme.md`、`capacity-block.md`、`install.sh`、`reset_influx.sh` 都保留在仓库里，作为将来上云的参考。

| 原作业内容 | 本机 / legion 上能否完成 |
|---|---|
| 阅读 Part 0 架构说明；Part 1 Step 1、Step 2a、Step 3 的代码（`kernels.py`） | ✅ 可以（用 `--simulate` 验证正确性） |
| Part 2 融合 Conv2D + MaxPool kernel（`conv2d.py`） | ✅ 代码与正确性可以（`test_harness.py --simulate --quick`；完整 `--simulate` 很慢但可行） |
| 需要实测耗时的题目（Step 1/2a 的 μs、速度比，Step 3 的 1024×1024 耗时，Part 2 性能阈值） | ❌ 需要 Trainium2 硬件 |
| Step 2b `neuron-profile` 剖析、Part 2 MFU / profiling、性能分数与加分 | ❌ 需要 Trainium2 硬件 + `neuron-profile` |
| 代码正确性分数与写报告（概念题） | ✅ 可以（报告里注明哪些数字来自硬件、哪些是分析） |

**换句话说**：把本仓库当成“能在两台 Linux 机器上离线编写、用 CPU 模拟器调试 NKI kernel”的版本；拿到 Trainium2 实例后，去掉 `--simulate`、按原版 `cloud_readme.md` 配置 AWS 实例就能测性能和剖面。

| 阶段 | 原版分值 | 内容 | 入口 |
|---|---|---|---|
| Part 0 | 阅读 | Trainium2 / NeuronCore 架构、内存层次、NKI 编程模型 | 本 README 的“Part 0”节 + `handout/*.png` |
| Part 1 Step 1 | 6 | 修改 `vector_add_tiled` 的 `ROW_CHUNK` | `part1/kernels.py` |
| Part 1 Step 2a | 4 | 修改 `vector_add_stream` 的 `FREE_DIM` | `part1/kernels.py` |
| Part 1 Step 2b | 5 | 学习 `neuron-profile`（需要硬件） | `part1/run_benchmark.py --profile_name ...` |
| Part 1 Step 3 | 15（10 代码 + 5 写报告，另有 1 分加分） | 实现 `matrix_transpose` | `part1/kernels.py`，`run_benchmark.py --kernel transpose -n ...` |
| Part 2 代码 | 10 正确性 + 50 性能（性能需要硬件） | 实现 `fused_conv2d_maxpool` | `part2/conv2d.py`，`part2/test_harness.py` |
| 报告与加分 | 30 + 最多 6 | Part 1 问题 20 分、Part 2 问题 10 分；transpose 性能 1 分、Part 2 小图 5 分 | `writeup.pdf` |

## 支持的机器

| | 本机（`ygtqtree-Yoga`） | `ssh legion` 远端 |
|---|---|---|
| CPU | i5-11300H，4 核 / 8 线程（`T=8`） | Core Ultra 9 275HX，24 逻辑核（WSL2 下 `T=24`） |
| 内存 | 约 16 GB | 约 21 GB |
| Trainium2 / NeuronCore | **无**（只有 MX450 NVIDIA GPU，不能跑 NKI） | **无**（只有 RTX 5060 NVIDIA GPU，不能跑 NKI） |
| Python 环境 | mamba `trainium`：Python 3.11 + `neuronx-cc==2.21.33363.0` + `numpy<2` + `torch==2.0.1+cpu` | 同左（配方相同） |
| 能做什么 | NKI CPU 模拟（`--simulate`），编写/调试全部代码 | 同左，且核多、CPU 模拟更快（推荐在 legion 上跑 `--simulate` 全量正确性测试） |

- **为什么固定 `neuronx-cc==2.21.33363.0` 和 Python 3.11？**
  - 本作业的代码用的是 `import neuronxcc.nki as nki`，并调用 `nki.jit`、`nki.baremetal`、`nki.benchmark`、`nki.simulate_kernel`、`nki.compiler.skip_middle_end_transformations`。这些 API 在 **neuronx-cc 2.21**（该版本自带 `neuronxcc.nki`）里都有。
  - 较新的 `neuronx-cc`（2.22 之后，例如 2.29）把 NKI 拆成了独立的 `nki` 包，API 也变了：没有 `neuronxcc.nki`，也没有 `nki.simulate_kernel`/`nki.baremetal`/`nki.benchmark`，直接跑起始代码会报 `ModuleNotFoundError: No module named 'neuronxcc.nki'` 或 `AttributeError`。所以**不要**装最新版，脚本已经固定为 2.21.33363.0。
  - 2.21 只提供 cp310/cp311 的 wheel，本作业用 **Python 3.11**。
  - `torch==2.0.1+cpu` 只用于 `part2/conv2d_numpy.py` 的参考实现（`test_harness.py` 会 `import torch`），和作业本体的 NKI 无关；必须 `numpy<2` 才能和这个 torch 搭配。
- 安装包比较大：`neuronx-cc==2.21.33363.0` 的 wheel 约 **686 MB**，首次下载需要一点时间（本机走代理更快，见下）。装好之后可离线使用。
- 模拟器只做**功能模拟**（按 NKI 语义在 CPU 上用 NumPy 执行 kernel），不模拟硬件时序、DMA 引擎并行和流水线，所以 `--simulate` 模式只检查正确性、不打印耗时。

## 环境搭建（mamba 管理 Python）

所有命令都在 `asst4-trainium2/` 仓库根目录（本机）或远端快照目录中运行。

```bash
./scripts/install_env.sh       # 用 mamba 创建名为 trainium 的环境（Python 3.11），装 neuronx-cc==2.21.33363.0、numpy<2、torch==2.0.1+cpu
source ./scripts/env.sh        # 把 trainium 环境的 python 放到当前 shell 的 PATH
./scripts/machine_info.sh      # 打印 CPU/内存/Python/neuronx-cc/numpy/torch/是否有 Trainium 设备
```

- 本机下载 686 MB 的 wheel 建议走本地代理：

  ```bash
  export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897
  ./scripts/install_env.sh
  ```

  legion 可直连（速度较慢）。若在两台机器间切换，也可以把一台机器上缓存好的 wheel 拷到另一台再安装；脚本在环境已可用时会直接跳过。
- 脚本用 `--extra-index-url https://pypi.org/simple` 解决依赖（`networkx`、`scipy` 等在 PyPI 上；只用 Neuron 的 index 会报 `ResolutionImpossible ... networkx`）。
- 不用每次都 `mamba activate`：`source ./scripts/env.sh` 会找到 `~/miniforge3/envs/trainium` 并把 `bin/` 加进 `PATH`。**每个新开的 shell（包括 `ssh legion` 之后）都要重新 source 一次。**
- 脚本可以用环境变量改名字/版本：`ASST4_ENV=... NEURONXCC_VERSION=... PYTHON_VERSION=... ./scripts/install_env.sh`（一般不需要改）。
- 可选自检：

  ```bash
  source ./scripts/env.sh
  python3 -c "import neuronxcc.nki as nki; print(nki.simulate_kernel)"
  ```

## 从这里开始（5 分钟冒烟测试）

先确认起始代码能在 CPU 模拟器里跑通（**起始代码的 `matrix_transpose` 没有给输出写任何值（模拟器会报 `has no store def`）、`fused_conv2d_maxpool` 会主动抛 `RuntimeError`，所以后面两个失败是预期的**）：

```bash
source ./scripts/env.sh
cd part1

python3 run_benchmark.py --kernel naive -n 128 --simulate
# 应看到 Correctness passed? True，然后 [simulate] Skipping performance benchmark ...

python3 run_benchmark.py --kernel tiled -n 1024 --simulate
python3 run_benchmark.py --kernel stream -n 1024 --simulate

python3 run_benchmark.py --kernel transpose -n 128 --simulate
# 起始代码没有写 out，应报 AssertionError: ... has no store def（预期！实现 matrix_transpose 后通过）

cd ../part2
python3 test_harness.py --simulate --quick
# 起始代码会抛 RuntimeError: Please fill your implementation ...（预期！）
```

看到 `UserWarning: Unable to read MLA target. Assuming cross compile to trn1.` 是正常的：没有硬件时 NKI 编译器会假设交叉编译到 trn1 目标来做模拟，不影响功能结果。

**关于 `--simulate`**（本改编版新增/调整）：

- `part1/run_benchmark.py --simulate`：不用 `nki.baremetal(kernel)`，改用 `nki.simulate_kernel(kernel, *args)` 在 CPU 上执行 kernel 并与 NumPy 结果比对；随后跳过 `nki.benchmark`（它需要真实 Trainium），并打印说明。
- `part2/test_harness.py --simulate`：这个选项原版就有（把学生 kernel 包成 `nki.simulate_kernel` 调用）。本改编版在正确性测试全部通过后**跳过性能与加分测试**（它们调用 `nki.benchmark`，没有硬件会失败），并打印说明。
- `part2/test_harness.py --quick`（本改编版新增）：只跑一个最小的正确性配置（32×16 图像、batch=1、128→128 通道、3×3 卷积，`--test_maxpool` 时再加一个小的 maxpool 用例），方便在 CPU 模拟器上快速迭代。它**不能替代**原版的完整正确性测试（`--simulate` 不带 `--quick` 会跑 128/256 通道组合和 224×224 大图；在 CPU 模拟器上 224×224 会非常慢，建议先用 `--quick` 调通，再在 legion/硬件上跑全量）。
- 在模拟模式下可以用 `nl.device_print(str, tensor)` 打印 kernel 内的中间张量帮助调试（见原版提示）。

## 在远程主机 `legion` 上工作

`legion` 有 24 个逻辑核，CPU 模拟比本机快，推荐在 legion 上跑较重的正确性测试。流程与其它作业相同：

1. 在**本机**仓库根目录运行同步脚本（需要 `ssh legion` 可登录、两端有 `rsync`）：

   ```bash
   ./scripts/check_legion.sh
   ```

   它把当前源码/脚本/文档复制到远端一个**新的** `/tmp/asst4-trainium2.XXXXXXXX` 快照（不复制 `.git`、`__pycache__`、`.neff/.ntff`），没有 `trainium` 环境时会先运行 `scripts/install_env.sh`，打印 `machine_info.sh`，然后依次跑 `part1` 的三个 `--simulate` 冒烟测试和 `part2/test_harness.py --simulate --quick`（起始代码后两者失败是预期的）。脚本最后打印快照路径。

2. 登录并在快照目录工作：

   ```bash
   ssh legion
   cd /tmp/asst4-trainium2.XXXXXXXX
   source ./scripts/env.sh
   cd part1
   python3 run_benchmark.py --kernel transpose -n 1024 --simulate
   ```

3. 真正的仓库以本机为准。在远端改了代码想保留时，先 `rsync` 回本机再提交：

   ```bash
   # 在本机执行（示例）
   rsync -av legion:/tmp/asst4-trainium2.XXXXXXXX/part1/kernels.py part1/
   rsync -av legion:/tmp/asst4-trainium2.XXXXXXXX/part2/conv2d.py part2/
   ```

## Part 0：Trainium2 / NeuronCore 架构速览

（结合 `handout/trainium_chip.png`、`handout/neuroncore_v3.png`、`handout/memory_hierarchy.png`、`handout/neuron_core.png`、`handout/sbuf_layout.png`、`handout/tensor_engine.png` 阅读；原版 `README.en.md` 的 Part 0 有完整原文。）

- 作业用的 `Trn2.3xlarge` 实例有一块 Trainium 设备，包含 **8 个 NeuronCore**；每个 core 有自己的 HBM 和计算引擎，可以看作独立处理器。本作业的 kernel 只跑在**单个 NeuronCore** 上。
- **内存层次**（从慢到快、从大到小）：
  - **HBM**（设备主存，约 96 GiB）：kernel 外创建的 NumPy 数组、输入输出张量默认都在 HBM。
  - **SBUF（State Buffer）**：片上存储，约 28 MiB，带宽远高于 HBM。kernel 里用 `nl.ndarray(..., buffer=nl.sbuf)` 显式分配，再用 `nisa.dma_copy` 在 HBM 和 SBUF 之间搬运。
  - **PSUM（Partial Sum Buffer）**：更小的片上存储（约 2 MiB），专门存放 Tensor Engine 矩阵乘的结果；Tensor Engine 可以读-加-写 PSUM 中每个地址，适合分块矩阵乘的累加。
- **计算引擎**：Tensor Engine（128×128 systolic 阵列，读 SBUF、写 PSUM，做矩阵乘/矩阵转置）、Vector Engine（128 宽向量运算，如 `tensor_scalar`、`tensor_tensor`、`tensor_reduce`）、Scalar/GpSimd 引擎等。
- **软件管理的片上存储**：和 GPU 的“硬件缓存自动搬运”不同，NeuronCore 的 SBUF/PSUM 需要程序（或编译器）显式用 DMA 搬运数据；怎样编排数据搬运是性能的关键。
- **SBUF 的二维布局**：SBUF/PSUM 中的张量是二维的 `(P, F)`：
  - 第一维是 **partition 维**（`P`），硬件沿它并行处理，**大小最多 128**；
  - 第二维是 **free 维**（`F`），单条向量指令的 free 维最大 64K 个元素。
  - 所以 `vector_add_naive` 里一维向量只能当 partition 维，长度最多 128；更长就要分块/reshape。
- **NKI 编程模型**：kernel 是 Python 函数，加 `@nki.jit`（类似 CUDA `__global__`）和 `@nki.compiler.skip_middle_end_transformations`（关闭一些可能改变行为的中端优化，便于调试）。函数参数是 HBM 中的张量；kernel 内用 `nl.ndarray` 分配 HBM/SBUF/PSUM 张量，用 `nisa.dma_copy` 搬数据，用 `nisa.*` 做计算，用 `nl.affine_range`（无迭代间依赖，编译器可激进优化）或 `nl.sequential_range`（有循环携带依赖）循环。
- 在模拟器里，NKI 操作按语义在 CPU 上执行，方便验证结果；它**不会**告诉你真实耗时或 DMA/引擎并行情况。

## Part 1：向量加与矩阵转置（30 分）

代码在 `part1/kernels.py`，测试/基准脚本在 `part1/run_benchmark.py`。

### 先读 `vector_add_naive`

`vector_add_naive(a_vec, b_vec)` 展示了一个 NKI kernel 的标准三步：

1. 在 HBM 分配输出 `out = nl.ndarray(shape=a_vec.shape, dtype=a_vec.dtype, buffer=nl.hbm)`；
2. 在 SBUF 分配 `a_sbuf`、`b_sbuf`（shape `(N, 1)`），用 `nisa.dma_copy(src=a_vec, dst=a_sbuf)` 从 HBM 搬到 SBUF；
3. 用 `nisa.tensor_scalar(a_sbuf, nl.add, b_sbuf)` 做向量加（第二个操作数是向量或标量）；再 `nisa.dma_copy(src=res, dst=out)` 写回 HBM。

因为一维向量只有一个维度、它被当作 partition 维，所以这个 kernel 只能处理 ≤128 个元素。

### Step 1（6 分）：`vector_add_tiled` 的 `ROW_CHUNK`

- `vector_add_tiled` 用循环按 `ROW_CHUNK` 行一块地搬入/计算/写回。起始值 `ROW_CHUNK = 1` 是正确的，但每次 `dma_copy` 只搬 1 个元素，循环 `M // ROW_CHUNK` 次，效率极低。
- **你的任务**：把 `ROW_CHUNK` 改成 **128**（partition 维上限），然后验证正确性：

  ```bash
  cd part1
  python3 run_benchmark.py --kernel tiled -n 1024 --simulate
  ```

  （`M` 必须能被 `ROW_CHUNK` 整除；`1024 = 128×8` 可以。模拟器上也可以试 `-n 25600`，会慢一些。）
- 原题要你用 `-n 25600` 在真实硬件上测 `ROW_CHUNK=1` 和 `=128` 的耗时并解释为什么 128 更快（提示：一次搬运 128 个元素，partition 维 128 个 lane 并行处理，DMA 次数和循环次数都从 25600 降到 200）；没有硬件时请结合架构原理解释，并在报告里说明数字来自硬件或无法测量。
- 原题还问：把 `ROW_CHUNK` 改成 **256** 为什么报错？用一句话回答即可（提示：partition 维最大 128）。在模拟器里也可以实际试一下 `ROW_CHUNK = 256` 看编译器报错。

### Step 2a（4 分）：`vector_add_stream` 的 `FREE_DIM`

- `vector_add_stream` 把一维向量 `reshape((PARTITION_DIM, M // PARTITION_DIM))` 成二维（`PARTITION_DIM = 128`），每次用 `dma_copy` 搬一个 `(128, FREE_DIM)` 的 tile，并用 `nisa.tensor_tensor(a_tile, b_tile, op=nl.add)` 做逐元素加。这样每条 DMA 搬运 128×FREE_DIM 个元素，DMA 的建立/拆除开销被摊薄，也减少了 DMA 传输次数。
- **你的任务**：在 `FREE_DIM = 2` 时先验证正确性：

  ```bash
  python3 run_benchmark.py --kernel stream -n 1024 --simulate
  ```

  然后选一个**尽量大的 `FREE_DIM`** 来减少 DMA 次数（原题对 `M = 25600`）。约束：
  - 循环是 `for m in nl.affine_range(M // (PARTITION_DIM * FREE_DIM))`，索引是 `[:, m*FREE_DIM : (m+1)*FREE_DIM]`；如果 `FREE_DIM` 不整除 `M // PARTITION_DIM`，会丢掉尾部元素、结果错误。对 `M = 25600`，`M // 128 = 200`，所以 `FREE_DIM` 必须整除 200；
  - 单条向量指令的 free 维上限是 64K；SBUF 容量 28 MiB，要能放下 `a_tile`、`b_tile`、`res`（每个 tile 是 `128 × FREE_DIM` 个元素；例如 `FREE_DIM=200` 时每个 tile 100 KiB）。
  - 因此可以取 `FREE_DIM = 200`（一次 tile 就覆盖全部 25600 个元素）。注意如果改了 `FREE_DIM`，测试时 `-n` 要满足整除关系（例如 `-n 25600`，或 `-n 1024` 时 `FREE_DIM` 要整除 `1024 // 128 = 8`，如 `FREE_DIM=8`）。
- 原题问：`FREE_DIM=2` 时的耗时、以及你选的 `FREE_DIM` 相比 `FREE_DIM=2` 和相比 `ROW_CHUNK=128` 的加速比。这些耗时数字需要 Trainium2 硬件；在模拟器上验证“结果正确（`np.allclose`）”和“DMA 次数随 `FREE_DIM` 增大而减少（数一数循环次数：`M // (128*FREE_DIM)` 轮，每轮 3 次 `dma_copy`）”。

### Step 2b（5 分）：`neuron-profile`（需要 Trainium2 硬件）

这一节学习用 `neuron-profile` 看 kernel 执行轨迹和指标。**本机/legion 无法运行**（没有 Trainium 硬件、没有 `neuron-profile`、也没有 `install.sh` 安装的 InfluxDB 和 AWS Neuron 虚拟环境）。在有硬件的 AWS 实例上按原版 `README.en.md` 做：

1. 把 `vector_add_stream` 的 `FREE_DIM` 设为 2000（向量长度 256000 = 128×2000，正好 1 个 tile），用 `python3 run_benchmark.py --kernel stream -n 256000 --profile_name stream_256k_fd2k` 生成 `stream_256k_fd2k.neff`/`.ntff`；再设 `FREE_DIM=1000` 生成 `stream_256k_fd1k.*`。
2. 用 `neuron-profile view --output-format summary-text -n ... -s ...` 看 `dma_transfer_count`（DMA 次数）和 `total_time`（kernel 时间）。
3. 用 `neuron-profile view -n ... -s ...` 打开 GUI（需要 ssh 端口转发 3001/8086），按原版步骤调整显示，观察 DMA-E79、VectorE、Pending DMA Count、DMA Throughput 等。
4. 原题问：为什么 `FREE_DIM=1000` 虽然 DMA 次数更多却比 `FREE_DIM=2000` 快？——这是关于**流水线（pipelining）**的问题：一个大 tile 意味着一次搬完所有数据才开始算（DMA 与计算难以重叠），而拆成两个 tile 后，后一个 tile 的 DMA 可以与当前 tile 的向量计算重叠；此外过大的 tile 会增加 SBUF 压力。没有硬件的同学可以只回答概念部分，并注明没有实测数据。

### Step 3（15 分 = 10 代码 + 5 报告，另有 1 分性能加分）：`matrix_transpose`

- 目标：实现 `matrix_transpose(a_tensor)`，输入 `(M, N)`，输出 `(N, M)` 的转置；`M`、`N` 都是 128 的倍数。
- 允许的计算指令**只有** Tensor Engine 的 `nisa.nc_transpose`（128×128 或更小的 tile 的 PF 转置：把 partition 维和 free 维交换）。**不允许**用 `nisa.dma_transpose`、`nl.transpose` 等其他计算指令。`nisa.dma_copy`、`nl.ndarray` 等数据搬运/分配当然可以用。
- 提示（NKI 2.21 语义）：
  - `nisa.nc_transpose(data)` 的输入是 SBUF 中的 tile（例如 `(128, 128)`），结果在 **PSUM** 中；
  - `nisa.dma_copy` 用于 HBM↔SBUF；把 PSUM 结果复制到 SBUF 可以用 `nisa.tensor_copy(src=psum_tile, dst=sbuf_tile)`，或者按文档用返回形式（默认返回 SBUF 的 tile，除非赋给预声明的 PSUM tile）；
  - 用两重 `nl.affine_range` 循环遍历 tile：`for i in nl.affine_range(M // 128): for j in nl.affine_range(N // 128):`。读入 `a_tensor[i*128:(i+1)*128, j*128:(j+1)*128]`，转置后写到 `out[j*128:(j+1)*128, i*128:(i+1)*128]`（注意输出坐标交换！）。
  - `nc_transpose` 的完整文档可以在 Python 里用 `help(nisa.nc_transpose)` 查看。
- 验证正确性（模拟器）：

  ```bash
  cd part1
  python3 run_benchmark.py --kernel transpose -n 128 --simulate
  python3 run_benchmark.py --kernel transpose -n 1024 --simulate
  ```

  正确时打印 `Correctness passed? True`，并跳过性能测试。`-n 128` 只有一个 tile（1×1），`-n 1024` 有 8×8 个 tile，能发现坐标写反等错误。
- 报告题 2：不看 profiler，你认为你的 kernel 是 memory-bound 还是 compute-bound？解释；然后在硬件上用 `neuron-profile` 验证（例如看 DMA Throughput、引擎利用率与时间线；没有硬件就写清论证，并说明需要硬件验证）。
- 加分（1 分，需要硬件）：优化到 4096×4096 转置 < 700 μs（不传 `--profile_name` 时测），并写简短说明。

## Part 2：实现融合的 Convolution + MaxPool 层（70 分 = 10 正确性 + 50 性能 + 10 报告）

只改 `part2/conv2d.py` 里的 `fused_conv2d_maxpool`。参考实现在 `part2/conv2d_numpy.py`（PyTorch/NumPy），测试在 `part2/test_harness.py`。

### 规格

```python
fused_conv2d_maxpool(X, W, bias, pool_size=1)
```

- `X`：`(batch_size, in_channels, input_height, input_width)`，`in_channels` 是 128 的倍数；
- `W`：`(out_channels, in_channels, filter_height, filter_width)`，`out_channels` 是 128 的倍数，`filter_height == filter_width`（测试里是 3），权重可以完整放进 SBUF；
- `bias`：`(out_channels,)`；
- `pool_size`：1 或 2（同时是池化窗口和步长）；保证 `(input_height - filter_height + 1) % pool_size == 0`（宽度同理）。
- 输出：`(batch_size, out_channels, out_pool_height, out_pool_width)`，其中
  `out_height = input_height - filter_height + 1`，`out_width = input_width - filter_width + 1`，
  `out_pool_height = out_height // pool_size`，`out_pool_width = out_width // pool_size`。
- 卷积步长固定为 1，不需要处理 padding（测试不会传 padding）。
- `pool_size = 1` 时 maxpool 是恒等操作，此时就是普通卷积。

### 算法思路：把卷积写成多次矩阵乘

原版 README 给了一种适合 Trainium 的分解（与课上“im2col 每个 patch 一行”的方法不同）：

- 把输入的空间维展平：把 `X[b]` 看成 `(in_channels, input_height * input_width)`（或者按行/块重排成适合硬件的形式）。
- 把权重按 filter 位置 `(i, j)` 切片：`W[:, :, i, j]` 形状 `(out_channels, in_channels)`，转置成 `(in_channels, out_channels)`（因为 `nisa.nc_matmul(lhsT, rhs)` 计算的是 `lhsT^T @ rhs`，第一个参数是转置形式！）。
- 对每个 `(i, j)`：
  - 把输入空间位置平移 `(i, j)`（`input_shifted`）后与对应的权重切片做矩阵乘，形状 `(out_channels, ...)`；
  - 把 9 个 `(i, j)` 位置的矩阵乘结果累加起来就是卷积输出（`Σ_{i,j} W_slice @ X_shifted`）。
- 最后加 `bias`（每个 out_channel 一个标量），再按 `pool_size` 做 maxpool，**整个过程中间结果尽量留在片上（SBUF/PSUM），不写回 HBM**——这就是“融合”。

### 硬件约束（NKI 2.21 / Tensor Engine）

- `nisa.nc_matmul(stationary, moving)` 计算 `stationary^T @ moving`：
  - 两者都必须在 **SBUF**；输入类型支持 float32/float16 等；累加和结果在 float32，写入 **PSUM**；
  - `stationary`（左矩阵的转置形式）tile 形状 `(K, M)`，最大 `(128, 128)`；
  - `moving`（右矩阵）tile 形状 `(K, N)`，最大 `(128, 512)`；
  - 输出 PSUM tile 形状 `(M, N)`，最大 `(128, 512)`。
  - 参考原版 README 中的 `nki_matmul_tiled_` 示例：`TILE_M = nl.tile_size.gemm_stationary_fmax`（128）、`TILE_K = nl.tile_size.pmax`（128）、`TILE_N = nl.tile_size.gemm_moving_fmax`（512）；输出分块循环 `m, n`，规约维循环 `k` 在 PSUM 中累加 `res_psum += nisa.nc_matmul(lhsT_tile, rhs_tile)`，最后 `nl.copy(res_psum, dtype=...)` 转回 SBUF 再 `dma_copy` 写 HBM。
- 因为 `in_channels`、`out_channels` 都是 128 的倍数，可以沿它们分块；`H*W` 不一定被 512 整除，需要处理尾部（mask 或缩小循环上下界），测试保证空间尺寸和 filter 能整除（`out_height % pool_size == 0`）。
- 大图 `224×224` 的数据放不进 28 MiB SBUF，必须分块（tile）处理，比如每次处理一部分输出通道 × 一部分输出空间；小图 `32×16` 也建议用通用的分块写法，不要假设整图能放下。
- 权重可以完整放在 SBUF：可以考虑在 kernel 开头一次性 `dma_copy` 权重（和 bias）到 SBUF，反复使用；或者按需搬。

### 实现步骤建议（从易到难）

1. **最小可用版本**：先支持小图、无 bias、`pool_size=1`。用模拟器的 `--quick` 验证：

   ```bash
   cd part2
   python3 test_harness.py --simulate --quick
   ```

   目标：看到 `Passed 😎`，然后 `[simulate] Skipping performance ...`。
2. **支持任意 batch**：外层循环 `for b in nl.affine_range(batch_size)`，对 `X[b]` 做同样的计算；每个 batch 的输出写到 `X_out[b]`。
3. **支持更大的图（224×224）**：把输出按空间维和/或通道维分块，每块只加载需要的输入区域到 SBUF，计算结果写回 HBM。保证分块覆盖整个输出而不越界。
4. **加 bias**：在卷积累加完、maxpool 之前，把 bias 广播加到每个输出通道的每个空间位置（`nisa.tensor_tensor`，或先 reshape 成 `(out_channels_tile, 1)` 再广播；注意 NKI 2.21 的广播规则要求 partition 维一致）。
5. **融合 maxpool**：`pool_size=2` 时，对每个卷积输出 tile 的 2×2 空间窗口取最大值（`nisa.tensor_reduce(nl.max, ...)` 沿 free 维做规约，或 reshape/重排后比较）。注意 maxpool 会改变空间尺寸（`out_height = conv_height // pool_size`），写回 `X_out` 时坐标要对应；`pool_size=1` 时直接写出卷积结果。
6. **优化（需要硬件才能量化）**：调整循环顺序使中间结果留在 PSUM、减少 HBM 往返；复用权重；考虑 `float16` 输入/输出（测试会对 float32 和 float16 都测性能，且 float16 阈值更严）；用 `--profile_name`/`neuron-profile` 找 Tensor Engine 空闲阶段；考虑小图的额外优化（原版加分题：`nisa.nc_matmul` 的 moving 可以接受 >2D 张量等）。

### 测试

```bash
cd part2
python3 test_harness.py --simulate --quick                 # 快速正确性（小配置）
python3 test_harness.py --simulate --quick --test_maxpool  # 快速正确性 + bias + maxpool
python3 test_harness.py --simulate                         # 完整正确性（含 32x16 和 224x224、bias、maxpool），CPU 模拟可能很慢
```

- 完整正确性测试包含：小图 `32×16`（128/256 通道组合，无 bias、无 maxpool）、大图 `224×224`（无 bias / 有 bias）、以及 `--test_maxpool` 时的 224×224 + bias + maxpool。
- 建议多试几个 `--seed`（默认 42）。
- **性能测试**（`nki.benchmark`）只能在 Trainium2 硬件上跑：`python3 test_harness.py`（不带 `--simulate`）会先测正确性，再测 `float32/float16`、`pool_size=1/2` 的 p99 延迟并与阈值（见 `test_performance_conv2d_kernel` 里的表：例如 224×224 float32 需 < 4964 μs 拿到 95%，< 4596 μs 拿满）比较；`--profile <name>` 会生成 `.neff` 并用 `neuron-profile capture` 保存 trace。没有硬件的同学在报告里说明性能测试无法在本地运行。
- 报告（10 分，完整回答需要硬件做 profiling）：描述你的实现和优化过程；用 `neuron-profile view -n <name>.neff -s <name>.ntff` 查看 trace，报告达到的 **MFU**（Model FLOPs Utilization，float16 和 float32 各一份；GUI 里在 Estimated MFU 的 Cumulative Utilization 线最右端读取）。没有硬件时可以写清算法与理论分析（FLOPs、数据搬运量、为何某策略更好），并注明无法实测 MFU。

## 报告与评分

原版 100 分 + 加分：

- 报告 30 分：Part 1 问题 20 分、Part 2 问题 10 分；
- `matrix_transpose` 正确性 10 分（+1 分性能加分，硬件）；
- `fused_conv2d_maxpool` 正确性 10 分（小图 2.5 + 大图 2.5 + bias 2.5 + maxpool 2.5）；
- `fused_conv2d_maxpool` 性能 50 分（无 maxpool float16/float32 各 17.5，有 maxpool float16/float32 各 7.5；需硬件）；
- 加分：小图性能最多 5 分（需硬件）。

在**本改编版**中，本机/legion 能拿到的是正确性相关的部分；性能分和基于剖面的问题需要 Trainium2 硬件。建议报告结构（`writeup.pdf` 或 `writeup.md`）：

1. **环境与硬件**：贴 `./scripts/machine_info.sh` 输出；明确说明本次是在无 Trainium 硬件上用 `nki.simulate_kernel` 验证正确性，哪些测量无法在本地完成。
2. **Part 0**：简述 Trainium2 的 NeuronCore、HBM/SBUF/PSUM 层次、软件管理内存、NKI 的 partition/free 维（用你自己的话）。
3. **Part 1**：
   - Step 1：`ROW_CHUNK=128` 的选择与正确性验证结果；为什么 128 更快（硬件上的数字如有则给出）；`ROW_CHUNK=256` 的报错原因。
   - Step 2a：`FREE_DIM` 的选择、整除/容量推理、正确性验证；如能测，给出与 `FREE_DIM=2`、tiled 的对比。
   - Step 2b：`neuron-profile` 观察（有硬件则给出 `dma_transfer_count`、`total_time` 和流水线解释；无硬件则解释概念并注明未实测）。
   - Step 3：`matrix_transpose` 的实现说明（tile 循环、`nc_transpose`→PSUM→`tensor_copy`→SBUF→DMA 写回）；memory-bound/compute-bound 分析；模拟正确性结果；加分优化（如做）。
4. **Part 2**：`fused_conv2d_maxpool` 的映射与分块设计（哪些维度分块、如何 shift 输入、权重/偏置放置、如何融合 maxpool、如何避免把中间卷积结果写回 HBM）；正确性测试结果（`--quick` 与完整 `--simulate` 覆盖了哪些 case）；性能优化与 MFU（如有硬件；否则写理论分析）。
5. **测试命令与日志摘要**：列你跑过的命令和关键输出（`Correctness passed? True` 等）。

交付物：

- `part1/kernels.py`、`part2/conv2d.py`；
- 报告 `writeup.pdf`（或 `writeup.md`）；原版要求 PDF，有条件可导出 PDF；
- 用原版脚本打包代码：

  ```bash
  sh create_submission.sh    # 生成 asst4.tar.gz，包含 part1/kernels.py 和 part2/conv2d.py
  ```

  注意 `create_submission.sh` 是原版脚本，只打包这两个 `.py`；报告单独交。

## 常见错误

| 现象 | 原因与解决 |
|---|---|
| `ModuleNotFoundError: No module named 'neuronxcc.nki'` | 装了新版 `neuronx-cc`（2.22+ 把 NKI 拆成了单独的 `nki` 包）。需要 `neuronx-cc==2.21.33363.0` + Python 3.11；运行 `./scripts/install_env.sh` 重建环境。 |
| `ERROR: ResolutionImpossible ... networkx` | pip 只从 Neuron 仓库找依赖找不到 `networkx`。脚本已加 `--extra-index-url https://pypi.org/simple`；手动安装时也要加上。 |
| `AttributeError: module 'nki' has no attribute 'simulate_kernel'` / `no attribute 'baremetal'` | 同上：环境里是新的独立 `nki` 包而不是 2.21 的 `neuronxcc.nki`。 |
| `ModuleNotFoundError: No module named 'torch'`（在 `part2/test_harness.py`） | 环境里没装参考实现需要的 torch；`./scripts/install_env.sh` 会装 `torch==2.0.1+cpu`。 |
| `UserWarning: Unable to read MLA target. Assuming cross compile to trn1.` | 无硬件时 NKI 编译器的正常警告，模拟器会按 trn1 目标编译，可忽略。 |
| `RuntimeError: Please fill your implementation ...` | 起始代码故意抛出的；实现 `fused_conv2d_maxpool` 后消失。 |
| `nki.baremetal` / `nki.benchmark` / `neuron-profile` 报错或找不到 | 这些需要真实 Trainium2 硬件和 AWS Neuron 环境；在本地/legion 请加 `--simulate`（`run_benchmark.py` / `test_harness.py`）。 |
| 模拟器跑 224×224 特别慢 / 内存占用高 | CPU 模拟按 NKI 语义逐块执行，大图计算量很大；先用 `--quick` 调通小配置，完整测试放 legion 或硬件上跑。 |
| `AssertionError: Correctness passed? False` | 检查：输出坐标是否写反（转置）、dtype/累加精度、是否漏了 bias、卷积输出与 maxpool 的尺寸/坐标、`nc_matmul` 的 `lhsT` 转置约定（第一个参数应是转置形式 `(K, M)`）。 |
| `matrix_transpose` 报 partition 维 >128 | tile 必须是 128×128 或更小；`ROW_CHUNK`/tile 超过 128 会超硬件限制。 |
| `could not broadcast` / 形状不匹配 | NKI 的 tensor 形状必须满足 partition 维一致（第一个维度）；注意 `tensor_scalar`/`tensor_tensor` 要求操作数形状兼容（broadcast 仅沿 free 维）。 |
| pip 下载太慢或失败 | 本机先 `export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897`；legion 直连。wheel 约 686 MB。 |

## 与原版（Stanford CS149 / AWS Trainium2）的差异

1. **运行方式**：原版在 AWS `trn2.3xlarge` Trainium2 实例上运行；本改编版面向**没有 Trainium 硬件**的本机和 `ssh legion`，新增了 CPU 功能模拟路径：
   - `part1/run_benchmark.py` 新增 `--simulate`：用 `nki.simulate_kernel` 跑正确性，跳过需要硬件的 `nki.benchmark` 和 profiling；
   - `part2/test_harness.py` 原有的 `--simulate` 模式下，正确性通过后跳过性能/EC 测试并给出说明；新增 `--quick` 做一个极小的快速正确性用例。
2. **环境**：新增 `scripts/install_env.sh`（mamba 环境 `trainium`：Python 3.11 + `neuronx-cc==2.21.33363.0` + `numpy<2` + `torch==2.0.1+cpu`）、`scripts/env.sh`、`scripts/find_env.sh`、`scripts/machine_info.sh`、`scripts/check_legion.sh`。固定 2.21 的原因是它自带本作业使用的 `neuronxcc.nki` API（新版的 `nki` 包 API 不兼容）。
3. **文档**：原英文 README 保留为 `README.en.md`；本文件是中文新手向改编说明。原 AWS 相关的 `cloud_readme.md`、`capacity-block.md` 顶部加了说明并保留为存档；`install.sh`、`reset_influx.sh` 未改动（仅适用于 AWS Neuron 实例）。
4. **作业内容**：`part1/kernels.py`、`part2/conv2d.py`、`part2/conv2d_numpy.py`、`create_submission.sh` 的起始代码和作业要求保持原样（TODO 位置不变）；分值和测试配置保持原版。没有 Trainium2 时无法完成硬件耗时/剖面/MFU 相关的测量题，报告里应如实说明。
5. **提交**：不通过 Gradescope；代码用 `sh create_submission.sh` 打包，报告单独放 `writeup.pdf`/`writeup.md`。

## 资料

- 原仓库与讲义：<https://github.com/stanford-cs149/asst4-trainium2>（本仓库 `README.en.md`）
- AWS Neuron / NKI 文档：
  - NKI 编程模型：<https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/programming_model.html>
  - NKI API 参考：<https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/api/index.html>
  - NKI 教程（含矩阵乘）：<https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/tutorials.html>
  - `neuron-profile` 用户指南：<https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/neuron-profile-user-guide.html>
  - NKI 性能指南：<https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/nki_perf_guide.html>
- 课程图片都在 `handout/` 目录下（架构、内存层次、卷积/maxpool 示意、profiler 截图等）。
- 本机/legion 上可用 `python3 -c "import neuronxcc.nki.isa as nisa; help(nisa.nc_transpose)"` 直接查看 NKI 2.21 的 API 文档字符串。

## 致谢

本作业基于 Stanford CS149 的 Assignment 4（Programming a Machine Learning Accelerator，AWS Trainium2 / NKI），感谢课程组提供的框架、讲义图片和测试脚本。本地/legion 的 CPU 模拟适配、mamba 环境脚本和中文引导由本仓库维护者补充。
