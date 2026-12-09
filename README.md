# ADC-007 Pipeline Lab

两条独立但在同一页面可见的实验路径：

* TypeScript **forward-only 调度模拟**保留四阶段时间线。同虚拟设备按微批次提交顺序串行，阶段依赖限制启动时间。不是1F1B训练调度，不保证最优调度，不执行GPU。总时间和吞吐使用输入的模拟毫秒。`idleMs`为完整作业窗口减阶段忙碌时间；`tailIdleMs`为全作业结束减该阶段最后结束。激活数值为假设估计，不是实际驻留峰值。
* Python标准库 **CPU真实数值训练**：8维输入、12维tanh隐藏层、标量线性输出、均方损失与一次同步SGD。每个微批次真实前向/反向，所有微批次使用同一版本参数，以实际全局样本数归一；最后才更新参数。含唯一sample ID、原序输出、完整梯度、更新参数、末批分组。原 `train_step` 是顺序执行，不提供通信、检查点迁移、GPU或跨步异步训练。
* 新增独立的 **两阶段交错数值训练入口** `native/pipeline.py`：阶段0和阶段1按微批交错执行真实前向/反向，最多两个微批的激活在途，所有事件标记同一参数版本；全部反向贡献完成后只更新一次。返回事件轨迹、样本输出、全量梯度和更新参数。执行仍是单进程CPU事件顺序，不是物理并行或跨训练步异步更新；它与前向耗时模拟互不驱动。
* 新增独立的 **参数共享 · 两位置复用数值训练入口** `native/shared.py`：同一组样本上，同一份共享参数 `S,b`（默认 8×12 矩阵加 12 偏置，共 108 个共享值；全模型 237 个参数）在一次预测的两个位置各参与一次真实前向/反向——位置0作用于原始输入 `x`，位置1作用于唯一适配层 `T,r` 由位置0激活 `a0` 产出的同维视图 `x1=r+T·a0`；独有参数为适配层 `T,r` 与双头 `w0,w1,q`。两处的局部反向贡献**分别**记录在 `position_gradients[0]`、`position_gradients[1]`（完整参数长度，非共享槽位为零），并汇入同一份梯度；所有微批、两个位置的贡献到齐后只做一次同步 SGD 更新。返回原序 `outputs`、按 sample ID 键控的 `outputs_by_id`、`sample_ids`、`microbatches`、全量 `gradients`/`parameters`、`shared_contributions` 分组核对、逐事件 `parameter_version` 与共享参数 SHA256 指纹、`parameter_reads` 两位置读取记录和参数布局。同一步内两处读到的版本号与指纹必须相同；内核只读取入参快照、不原地修改 `p['values']`。另提供独立整批参考 `reference_shared_step`（独立前向循环 + 按列 `math.fsum` 归约，同样返回两位置分项）与朴素双副本对照 `duplicated_shared_update`（把两处表示成各自更新的独立状态，量化更新后分歧）。`native/reuse.py`、`native/shared_pipeline.py`、`native/shared_parameter.py`、`native/tie.py` 是同一内核的别名入口。执行仍是单进程 CPU 顺序事件，不是物理并行。

## 运行

环境：Python 3.9+（无需numpy/GPU）；Node 22+。本次验证环境见生成JSON。

```sh
npm ci
npm run test:native
npm run benchmark
npm run benchmark:pipeline
npm run benchmark:shared
npm run dev
npm run typecheck
npm test
npm run build
```

`npm run benchmark`更新`public/training-benchmark.json`；开发页面刷新或重新构建后展示它，包括真实输出与梯度。页面调度控件仅改变模拟，不会重新执行Python。页面会明确报告JSON读取失败。文件含源代码SHA256和环境，修改内核后须重新生成；静态网页没有Python执行服务。

`npm run benchmark:pipeline`更新`public/pipeline-benchmark.json`，独立记录交错数值执行和原同步训练在同一输入上的重复墙钟、分轮`tracemalloc`分配峰值，以及对独立整批参考的输出、梯度、参数误差。事件记录含微批编号、阶段、前反向和参数版本。页面另有只读卡片展示这份命令快照；模拟控件不会重新执行数值训练。`tracemalloc`不是进程RSS或显存；该入口不能证明跨设备吞吐。

`npm run benchmark:shared`更新`public/shared-benchmark.json`，记录参数共享两位置复用内核与独立整批参考在同一输入上的重复墙钟、分轮`tracemalloc`峰值和整批参考峰值，以及输出（按sample ID核对）、总梯度、更新参数和**两个使用位置分项贡献**的最大绝对误差；另跑 3 种样本顺序（原序/反序/固定种子洗牌）× 5 种微批（含单样本、整除、默认、超大、全量）的 15 组扫描，逐组给出事件数与实际跟踪分配峰值和对整批误差，用于核查微批划分与样本顺序无关性及实际占用。报告还含同一步两位置的参数版本号/指纹一致性、可手算 tanh(0) 双位置精确 oracle（两位置 S 贡献 16 与 12、b 贡献各 4，汇总梯度 `[28,8,0,0,0,0,2]`、单次更新参数 `[-7,-2,0,3,2,2,0.5]`），以及朴素双副本分别更新后共享参数最大分歧 1.0 的对照。页面第三张只读卡片展示这份快照与扫描表；模拟控件同样不会重新执行该数值训练。

独立整批标量参考使用独立前向循环、按列归约梯度；测试还用中心差分检查每个参数梯度。正常、非整除尾批、单样本、不同微批大小、重复ID、非法维度/非有限输入、样本重排和20步更新均覆盖。有限输入仍可能导致算术溢出；原生内核检测非有限输出/梯度/更新并拒绝返回，基准禁止写入NaN/Infinity。模拟时间或派生指标超出浮点表示范围也明确拒绝。新增可手算的tanh(0)梯度与全局均值归一化测试。共享两位置链路的 `native/test_shared.py` 含 11 个用例：精确手算双位置分项贡献与单次更新、两位置版本号/指纹一致、朴素双副本分叉对照、多种微批对独立整批参考（含分项梯度）、反序与固定种子重排的身份稳定与梯度不变、中心差分全梯度、分项与隔离副本一致、20步轨迹对齐、入参不变、非法维度/重复ID/非有限/错误布局/溢出拒绝；`native/test_shared_benchmark.py` 另以子进程校验基准 JSON 的误差门槛、版本一致性、扫描与手算证据。基准最大绝对误差门槛1e-12适用于内置小规模float64负载；不宣称普遍数值误差保证。

```sh
python3 native/benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-large.json
python3 native/pipeline_benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-pipeline-large.json
python3 native/shared_benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-shared-large.json
```

每轮从相同参数重做一个训练步；预热一次，墙钟`perf_counter_ns`重复7次并保留原值。另做7次`tracemalloc`测内核新增Python分配峰值，不把内存跟踪开销混入墙钟。该值包含返回输出/梯度/参数与sample ID分组，不含预先生成的输入、初始参数、解释器及进程RSS。它不是显存，也不能代表仅激活内存。固定种子保证数据一致，不保证不同机器墙钟一致；基准不是GPU性能。所有候选题仍须逐题建立真实预算和独立P5/P6验收。

## 提示词文档

项目根目录已有[10 条 0-1 与 5 条 Feature 提示词文档](adc-007_提示词_1209.md)，采用可直接使用的标准题面版式。验收状态、预算与 P5/P6 证据单独记录在项目外审计。
