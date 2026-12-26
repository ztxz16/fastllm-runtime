# FastLLM Runtime

当前版本见 [VERSION](VERSION)，维护范围和升级原则见[跨引擎复用方案](SHARING.md)。四个推理引擎共用 C++17 / CUDA 组件。引擎保持独立源码、二进制和版本。公共主机代码编成静态库，CUDA 模板由使用它的引擎编译。Runtime 可独立离线构建，无需常驻进程或 Python。

| 共用组件 | 当前边界 |
|---|---|
| `host.h` | Linux 的 CPU 集、内存节点和策略权限，Windows 处理器组和节点分配。只在多个节点可用时分片或交错放置。单节点、受限环境走本地主机内存。 |
| `file.h`、`readers.h`、`range.h` | 按偏移并行读取、异常取消与线程回收。DSV41 使用区间读取，Linux 冷数据优先尝试对齐直读。 |
| `placement.h`、`upload.h` | Q4、Nano 和 Muse 按目标设备调度加载任务。CPU 数据读入最终地址，GPU 数据经双页锁定缓冲区异步上传。分片布局、格式转换及预算由引擎决定。 |
| `memory/` | 每卡预算、KV 空间借还、主机和锁页池、CUDA 工作区、虚拟映射与分配保护。各引擎按需组合。 |
| `kv/` | 通用页管理、可回滚的草稿写入、分层 KV 传输与稀疏存储。模型负责选取历史、索引语义和设备张量的生命周期。 |
| `moe/` | 专家槽位映射、GPU LRU 淘汰、缓存更新、NVFP4 分配和交换、FP4 解包、Block16 投影及量化。模型选择支持的形状和计算路径。 |
| `sampling/` | Top‑K 候选选择和归并。并发调用各自持有工作区，融合路径复用归并空间作行计数器。 |
| `router.cuh` | 256 专家 Top 8 小批路由的通用 CUDA 实现。通过形状检查才可进入。模型特有形状与专用内核仍留在引擎。 |
| `draft_stats.h`、`adaptive_draft.h` | 接受率校准、成本拟合、块式和逐步决策。引擎传入冷启动策略及容量，持有状态并负责回滚。 |
| `hub/` | Engine API、Metrics、Launch 和 CLI v1 的公共头文件。引擎保留权重检查、设备限制、预算和参数映射。 |

## 独立构建

在运行时仓库根目录执行。需要 CMake 3.24+、C++ 编译器。以下 GPU 示例使用 Ninja 和支持目标架构的 CUDA 工具链。省略 FLRT_TEST_SM 可仅构建主机组件。

```sh
cmake -S . -B out/runtime -G Ninja -DCMAKE_BUILD_TYPE=Release -DFLRT_TEST_SM=120
cmake --build out/runtime --parallel 8
ctest --test-dir out/runtime --output-on-failure
cmake --install out/runtime --prefix "$PWD/out/sdk"
```

引擎构建时可显式指定 `-DFASTLLM_RUNTIME_DIR=/path/to/fastllm-runtime`。未指定时依次查找引擎内的 `third_party/fastllm-runtime`、相邻源码目录、已安装的同版本 CMake 包（可设 `CMAKE_PREFIX_PATH`）。若这些位置均不可用，引擎可以通过 Git 获取其 CMake 脚本中锁定的 Runtime 提交。首次获取需要仓库读取权限。传入 `-DFASTLLM_RUNTIME_FETCH=OFF` 可禁止回退到联网获取。引擎的其他开发依赖见各自 README。

### 独立升级

版本号由 `VERSION` 提供。改动公开接口时更新版本，在 Runtime 提交并发布后，从该提交的干净检出运行以下命令。每个引擎可以选择不同的提交。第一条命令仅更新指定仓库的 `cmake/Runtime.cmake`，第二条只校验。正式离线打包会执行相同的校验。

```sh
cmake -DENGINE=../fastq4 -P cmake/Pin.cmake
cmake -DENGINE=../fastq4 -DCHECK=ON -P cmake/Pin.cmake
```

相邻源码仅在版本匹配时自动采用。显式源码、包内源码、已安装 SDK 及父工程提供的目标均须匹配引擎要求。锁定提交用于 Git 获取，本地联调允许相同版本的源码修改。发布时使用干净隔离目录或通过校验的离线包。纯头文件使用者链接 `fastllm::headers`，主机库使用者链接 `fastllm::host` 即可继承头文件。

### 多架构构建

日常只编当前引擎和当前 SM。批量构建默认使用 [SM75、80、86、89 和 120](acceptance/default-sms.json)。仅声明单个主架构的引擎默认只构建该架构。可用 `-DSMS='75;89'` 显式指定目标，列表须符合引擎的 `acceptance.json`。DSV41 将附加架构合入主架构的同一个库。其他引擎按 SM 复用各自构建目录。可通过 `-DINIT=依赖路径.cmake` 传入 CMake 初始缓存。

```sh
cmake -DROOT=out/images -P acceptance/Build.cmake
cmake -DROOT=out/images -DENGINE=../fastq4 -DJOBS=12 -DRELEASE_IMAGES=ON -P acceptance/Build.cmake
```

第一条检查公共路由、Top‑K、专家缓存 LRU 和稀疏 KV 的实际镜像，同时编译 Block16。第二条构建引擎可执行文件并验收其声明的关键镜像。新架构需先保证工具链支持，再在引擎的目标表中声明。SM90、100 目前只要求普通编译，公共算子可编不代表整个引擎可用。

`RELEASE_IMAGES=ON` 对引擎启用可移植 CPU 编译、导出编译命令，并在 Linux 上使用相对库搜索路径。用 CUDA 12.9 单独指定 `-DSMS=70` 可为已声明 Volta 的引擎补充镜像。不同工具链使用独立的 SM 构建目录。每个目标的验收报告位于 `out/images/reports/<引擎>/sm<编号>/report.json`。验收时 `specialized.<配置名>` 中的同名算子替代 `kernels` 中的默认实现，其余算子继续检查。

## 按需接入 CUDA 算子

引擎链接 `fastllm::host` 后，通过 `fastllm_runtime_kernels(target block16 kv_sparse topk)` 选择所需的源文件。每个族独立编译，沿用目标的架构列表和 CUDA 编译选项。使用安装包时同样可用。普通 SM120 镜像不启用架构专用 FP4 指令，模型调用 Block16 前须确认 `supported()`，失败时沿用引擎回退路径。

## 混推内存管理

- 四个引擎使用 `DeviceBudget`。在同一设备快照上，分别扣除物理显存预留和用户限额内的余量，再取较小值。固定开销与工作区仅在尚未计入快照时扣除。每个引擎根据模型和执行阶段确定这些开销。
- Q4、DSV41 共用主机及锁页内存池、CUDA 工作区和 GPU 专家缓存管理。池耗尽时由引擎按模式处理。Q4 严格模式仍禁止封池后的受保护分配。Nano、Muse 共用 Linux 分配保护。Windows 支持公共内存池，未移植 Linux 的链接拦截。
- `moe/frequency.h` 和 `moe/transfer.cuh` 供 Q4、DSV41 共用，负责热度、替换计划、换入时序、独占槽位写回顺序和异步发布。记录寻址、反量化和具体的拷贝由布局适配器完成。`moe/refill.cuh` 提供 Nano 使用的 GPU 去重、选槽和补入路径。`moe/records.cuh` 与 `moe/homes.cuh` 定义记录复制和独占权属交换。
- `moe/loans.h` 按存储布局处理三类 KV 借还。Q4 按页和格式分区，Nano 按所有活跃序列中最小的可借行数，DSV41 按压缩 KV 写入层的 GPU 尾块计算。Q4 和 DSV41 的 Prefill 工作区只借固定、可回收的槽位。缩容需要在 KV 写入前完成失效和范围发布，独占槽位保留原有归属。
- DSV41 的压缩 KV 借还限 Linux CUDA 12.8 及以上，单卡、单请求、混推、启用 `--kvmem`、目标缓存为等长记录且具备完整的可借 GPU 块。TP、EP、分段多卡、SSD 分级缓存、纯 GPU 按需换入等路径保留原有策略。启用时日志打印 `KV loan` 和槽位范围。主存、滑窗和索引不出借。
- 通用分层 KV 在初始化时预留可能换出的整页主存及临时空间。全驻留时无需换出区。`hostBytes` 统计已有副本的字节数，预留空间可能更大。Windows 需预留足够的系统提交额度。模型自己的 QSA、滑动窗口、递归状态与动态草稿策略仍由引擎维护。

## 验收

`image` 核对配置、实际 cubin、内核符号和引擎契约。`test` 再核对可见 GPU 的真实 SM、路由数值、指定的 CTest 项。`smoke` 增加模型规划和短生成。`release` 还要求扩展回归、Top‑K 双流图回放、专家缓存图回放、内存预算、KV 回滚和专家交换检查。缺必测项或跳过必测项会失败。只有明确启用 TRACE 时才要求独立算子实测波形。主模型保持分配保护。

```sh
cmake -S ../fastq4 -B out/q -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFASTLLM_RUNTIME_DIR="$PWD" -DFASTQ4_SM=120 -DFASTQ4_TESTS=ON \
  -DFASTQ4_TEST_MODEL="$MODEL" -DFASTQ4_TEST_DRAFT="$DRAFT"
cmake --build out/q --parallel 12
cmake -DBUILD=out/q -DSM=120 -DLEVEL=release -DTRACE=ON \
  -DRUNTIME_BUILD=out/runtime -DMODEL="$MODEL" -DOUTPUT=out/reports/q120 \
  -P acceptance/run.cmake
cmake '-DENGINES=../fastq4;../fastnano;../fastdsv41;../fastmuse' \
  -DREPORTS=out/reports -DOUTPUT=out/dashboard -P acceptance/Matrix.cmake
```

用 CUDA_VISIBLE_DEVICES 选择运行卡。FastNano、FastDSV41、FastMuse 构建回归需要 BUILD_TESTING=ON，FastMuse 还需 FASTMUSE_MODEL。TRACE 依赖 Nsight Systems。规划的模拟容量由 GPU_MIB 与 HOST_MIB 指定，独立于真实卡。可传入 MIN_TPS、MAX_LOAD_MS（整数毫秒）和 TIMEOUT（秒）。短请求吞吐只用于同配置冒烟。没有设置性能线时，通过不保证吞吐达标。报告保留清单与二进制摘要，矩阵忽略清单摘要不匹配的记录。不同批次请使用不同输出目录。

### 无卡规划与镜像检查

`LEVEL=simulate` 先检查构建配置、目标 cubin、入口符号和 `--describe-json`，再隐藏 CUDA 设备，调用当前二进制的 `--plan-json`。使用实际模型配置、索引和张量头，无需加载权重到显存。每个场景记录请求、标准输出和错误输出。拒绝用例同时核对退出码和具体原因。检查失败时返回非零。

```sh
cmake -DBUILD=out/q -DSM=120 -DLEVEL=simulate \
  -DMODEL=/models/Qwen4-35B-A3B-NVFP4 -DFP8_MODEL=/models/Qwen4-35B-A3B-FP8 \
  -DOUTPUT=out/plans/q120 -P acceptance/run.cmake
```

| 引擎 | 基准权重 | 检查内容 |
|---|---|---|
| FastQ4 | Qwen4 35B A3B NVFP4 和 FP8 | 16 GiB 分层 KV 与混推、MTP、显式严格模式、W4A4/W4A8 架构限制、FP8 格式匹配 |
| FastNano | Nano 95B | 16 GiB 混推、MTP、PP 与草稿互斥 |
| FastDSV41 | DeepSeek V4.1 Flash 1017 | 主目标 DSpark 与 FP4 KV、拒绝 FP16 KV。额外 GGUF 目标只核验镜像及 Hub 拒绝行为 |
| FastMuse | Muse Glimmer 30B FP8 block | FP8 与 BF16 KV、16 GiB 预算不足、拒绝分层 KV |

批量检查同一 SM 时可传 `-DLEVEL=simulate -DMODELS=/path/to/models.json` 给 `Quick.cmake`，文件以引擎名为键，值为上表模型目录。FastQ4 的 NVFP4 目录放在 `fastq4` 键中，另传 `-DFP8_MODEL=...`。基准采用 4096 上下文、单并发，模型或预算发生变化时须复核预期。检查工具优先读取构建目录中的 CUDA 编译器路径，也可向 `run.cmake` 传入 `-DCUOBJDUMP=...`。SM70 请使用 CUDA 12.9 工具链。

模拟结果可以证明规划行为和目标镜像覆盖。FastQ4 的 `iq3_grouped` 对应 GGML 枚举值 18 的分组 MMQ 实例，`gdn_resident` 只在 SM89 和 SM120 检查。核实实际分派、图回放、专家交换和 KV 借还需采集对应设备上的 `paths` 记录。

## 快检与发版检查

在已编译的树上运行，要求目标卡与 SM 相符，且公共库已构建 flrt_device。仅需 CMake 和 CUDA 工具链。加 TRACE 才会使用 Nsight Systems。每个选中的数值探针执行一次，默认不加载权重。四个引擎对应的独立构建目标为 FastQ4 的 test_q8、test_mapped_experts，FastDSV41 的 grouped_test，FastNano 的 test_kernels 和 FastMuse 的 test_gglinear。测试目标需开启 BUILD_TESTING，并满足各引擎的构建条件。

```sh
cmake '-DBUILDS=bq;bd;bn;bm' -DSM=120 -DRUNTIME_BUILD=br \
  -DTRACE=ON -DOUTPUT=out/quick-120 -P acceptance/Quick.cmake

cmake -DBUILDS=bq -DENGINE=fastq4 -DPROBE=test_q8 -DSM=86 -DRUNTIME_BUILD=br86 \
  -DTRACE=ON -DOUTPUT=out/quick-86 -P acceptance/Quick.cmake
```

- 打开输出目录的 matrix.html，或读取 matrix.json。可以传入 MODELS 指向以引擎名为键、模型路径为值的 JSON 文件，只追加 Hub 规划。LEVEL=image 可单独核验编译产物。单个构建树也能直接用 run.cmake 的 LEVEL=quick。CASE_ID 标识固定用例，PRECISION 供 run.cmake 在规划时核对显式请求，FastQ4 的短生成也会传入该精度。
- 独立探针按 probes.json 的规则识别。每条记录依次为格式、形状所属阶段、算子名称、实现等级、Nsight 符号正则及可选最低 SM。等级来自代码审查，启动证据来自波形。分组单步按 B 标记，B 不等于逐专家。均值跨同一规则的模板变体加权，不能推算整模时间。未开启 TRACE 时只检查数值进程与输出，启动项标为未测。显式选中但无法运行的探针会失败。SM75 的 GGUF 与 SM120 原生 DSV41 使用不同路径，后者的 grouped_test 仅用于 SM120。
- 每个版本使用独立目录。Matrix.cmake 可聚合多个 SM 的 report.json，清单或探针规则摘要变化后跳过旧记录。CASE_ID 应由场景配置固定，按引擎、系统、SM 和用例筛选，发布时还应锁定 exe_sha256、image_sha256 及明确的模型版本。不可将规划、探针、短生成的结果互相替代。

### 按改动选择发版条件

策略为含 gates 数组的 JSON。match 比较报告顶层字段，至少包括 engine、platform、sm。require 按点分字段读取同一条最新记录。eq、ge、le 为数字比较，exercise 检查负载是否确实覆盖了目标路径。一个精简示例为

```json
{"gates":[{"id":"q4.decode","title":"指定请求最低吞吐","match":{"engine":"fastq4","platform":"Linux","sm":120,"case_id":"q4-fp8-single","level":"smoke"},"require":[["metrics.tokens","ge",2],["metrics.decode_tps","ge",1]]}]}
```

```sh
cmake '-DENGINES=../fastq4;../fastnano;../fastdsv41;../fastmuse' \
  -DREPORTS=out/current -DOUTPUT=out/dashboard -DPOLICY=checks.json \
  '-DONLY=^q4[.]' -DENFORCE=ON -P acceptance/Matrix.cmake
```

ONLY 对检查项编号做正则筛选，不启动推理。默认只展示，ENFORCE=ON 在写完报告后对 FAIL、INACTIVE 和 MISSING 返回非零。选择零条条件会报错。不同时间只选最新一条，同时间匹配多条视为歧义。缺少分母或计数不能按 0 填充。DSV41 的 smoke 可读取单请求的验证图、混推路由、替换次数及 KV 初始化范围。其他执行路径需先接入运行时计数。验收脚本自身可用 `cmake -P tests/acceptance.cmake` 在无卡环境检查。

## 离线源码包

```sh
cmake -DENGINE=../fastq4 -DOUTPUT=out/package-q -P cmake/Bundle.cmake
```

输出目录必须是新路径。正式包要求双方 Git 工作区干净且引擎锁定的提交与 Runtime HEAD 一致，生成源码、版本、运行时校验清单和压缩包摘要。工作区预览可加 `-DWORKTREE=ON`，会包含未被忽略的新文件，仅供本地检查。包内已固定运行时源码，仍须安装引擎各自的工具链及外部依赖。

## 无分析器的执行路径验收

四个引擎提供同一 CLI 选项 `--path-stats`。默认关闭。开启后在加载模型前配置，预热结束后开始计数，短请求完成后向 stderr 写一行 `FLRT_PATHS` 和版本 1 JSON。仅用于独立 CLI 进程。FastQ4 多轮会汇总，DSV41 套件每个请求输出一次。报告脚本要求单次请求，拒绝多条记录、缺失记录与总数不一致的行数分布。服务并发流量不启用进程级计数。

```sh
cmake -DBUILD=bq -DRUNTIME_BUILD=br -DSM=120 -DLEVEL=paths \
  -DMODEL=/models/Qwen4-35B-A3B-NVFP4 -DPRECISION=w4a4 \
  -DCASE_ID=qwen4-35b.nvfp4-w4a4.mtp.dynamic -DREQUIRE_REPLAY=ON \
  -DOUTPUT=out/candidate/q4-nvfp4 -P acceptance/run.cmake

cmake '-DENGINES=../fastq4;../fastnano;../fastdsv41;../fastmuse' \
  -DREPORTS=out/candidate -DOUTPUT=out/dashboard \
  -DPOLICY=acceptance/paths.example.json '-DONLY=nvfp4-w4a4' -DENFORCE=ON \
  -P acceptance/Matrix.cmake
```

该级别检查镜像、可见卡和一条真实请求，跳过独立算子测试与 Nsight。模型仍需加载一次。Hub 的基础规划与实际探测参数分列，生成使用引擎清单的 smoke 参数。Quick.cmake 支持 image、simulate 和 quick。不同测试使用独立目录。

| 引擎 | 实际采集 | 默认短请求 |
|---|---|---|
| FastQ4 | 长预填充、解码和验证的 GDN 分支，GGUF 多行专家及 IQ3_XXS 子集，验证图，弹性专家槽位容量变化 | 128 次重复文本片段，MTP 3，动态阈值。可用 DRAFT_MODEL 改为 DFlash2。GGUF 提供 TOKENIZER 和需要的 MTP_FILE |
| FastDSV41 | DSpark 的最终图决策、尝试构图、压缩 KV 对应的专家容量变化，以及既有的路由与替换日志 | 沿用 DSpark 的短生成。提前尝试启动被拒绝时只统计最终决策 |
| FastNano | MTP 验证批次、已接入的分组上投影和流式分支、活动槽位容量变化 | MTP 3，动态阈值 |
| FastMuse | DFlash2 图与直接执行，GGUF 的 packedDot、dot、tile 和预填充 GEMM | 指定 DRAFT_MODEL 时验证 DFlash2。无草稿时只运行常规路径，要求回放时会失败 |

### 统计口径

- 图内算子在捕获时记录到固定大小的计数表，成功启动后才汇总。热路径不创建容器、不打印、不增加 CUDA 提交或同步。共享库与可执行文件之间只导出三个控制入口。正常运行保持关闭。测试见 `paths.accounting`。
- graph.eligible 指已进入验证的目标批次，等于 replays 加 unreplayed。rows 以整个验证批的总行数分桶，超过 16 行归入 17+。没有提出草稿时的普通解码不算验证。recapture 记录验证时产生的构图尝试或新就绪图，不含预热，不能用于估算全部 CUDA 捕获 API 调用次数。REQUIRE_REPLAY 要求有真实验证、零回退、零运行时构图。
- GDN 的 eligible 只统计至少 64 行的预填充分派。完整融合、卷积后处理部分融合和拆分分别记录。验证和解码的融合按核心及输出门控分支计数。示例策略中的 30 层只适用指定的 Qwen4 35B 模型与 128 行窗口。
- GGUF 多行按已接入的算子分派计数。mmq 与 batched 分开，grouped 是两者之和。indexed、per_expert 和 streamed 作为三种其他路径分列。iq3 只覆盖权重对含 IQ3_XXS 或其 R4 布局的已接入分派。不是路由 token 数或逐层全覆盖保证。KV 计数指请求期间专家可用容量的增加和归还，不能据此推算实际搬运字节、初始借用量或缓存命中率。
- 策略文件展示按引擎、平台、架构、用例和精度选取证据的方式。发版应按变更筛选条件，锁定构建摘要和已准备好的模型目录。未运行的组合保持 MISSING，未触发的路径保持 INACTIVE。
