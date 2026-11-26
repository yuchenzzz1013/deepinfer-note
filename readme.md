# DeepInfer 源码学习

> 按文件夹顺序阅读代码，从入口到内核，由浅入深。

---

## 文件夹阅读顺序

### 第一梯队：入口与引擎主循环

| 顺序 | 文件夹 | 第一个要看的文件 | 一句话定位 |
|------|--------|----------------|-----------|
| 1 | `examples/` | `offline_inference.py` | 最小可运行示例，看 API 怎么用 |
| 2 | `doc/` | `inference_deployment_qa.md` | 官方设计取舍说明，比读代码快 10 倍 |
| 3 | `deepinfer/environ.py` | 整个文件 | 全局环境变量集中定义 |
| 4 | `deepinfer/entrypoints/` | `llm.py` | 公开 API，`LLM.generate()` 入口 |
| 5 | `deepinfer/engine/` | `llm_engine.py` | `step()` 主循环，一轮推理的完整流程 |
| 6 | `deepinfer/engine/` | `engine_type.py` | NORMAL / PROMPT / COMPLETION 三态 |

**核心概念**：异步流水 —— CPU 调度"下一步"和 GPU 执行"上一步"重叠，`_post_process_step(prev)` 永远处理上一步的输出。

**看懂标志**：能在纸上画出"请求入队 → step → SchedulerOutputs → Worker 执行 → 输出后处理"的闭环。

---

### 第二梯队：模型执行层

| 顺序 | 文件夹 | 第一个要看的文件 | 一句话定位 |
|------|--------|----------------|-----------|
| 7 | `deepinfer/worker/` | `model_runner.py` | 前向传播、KV cache 布局、CUDA graph |
| 8 | `deepinfer/model_executor/models/` | 你关心的模型文件 | 模型结构定义（V4.1 在 `v4_modules/`） |
| 9 | `deepinfer/model_executor/layers/` | attention/mla/moe 相关 | 各层实现 |
| 10 | `deepinfer/model_executor/parallel_utils/` | — | 并行策略 |
| 11 | `deepinfer/model_executor/eplb/` | `policy.py` | 专家负载均衡 |
| 12 | `deepinfer/model_executor/structure_output/` | — | 结构化输出（xgrammar 对接） |
| 13 | `deepinfer/ve/` | — | Vision Encoder（纯文本模型可跳过） |

**看懂标志**：能说清一层 decoder 从前向到采样经过了哪些 Python 模块。

---

### 第三梯队：C++ 调度器

| 顺序 | 文件夹 | 第一个要看的文件 | 一句话定位 |
|------|--------|----------------|-----------|
| 14 | `csrc/engine/` | `scheduler.hpp` | 核心调度：队列、KV 块分配、抢占 |
| 15 | `csrc/engine/` | `pybind_scheduler.cpp` | pybind11 桥，Python 怎么调 C++ |
| 16 | `csrc/engine/` | `zos.cpp` | Zero-overhead scheduling |

> **注意**：`csrc/` 下没有 `.cu` 文件，全是 host 侧 C++ 编排。

**关键约定**：`SchedulerOutputs.clone_states` 是借用 C++ vector 存储的 numpy 数组，Python 侧必须在下一次 `schedule()` 之前消费完，跨 step 持有 = use-after-free。

**看懂标志**：能解释为什么调度器放 C++ 而不是 Python，以及零拷贝 numpy 的生命周期归谁管。

---

### 第四梯队：算子层

| 顺序 | 文件夹 | 内容 | 说明 |
|------|--------|------|------|
| 17 | `deepinfer/model_executor/layers/tilelang_ops/` | `cuda/` + `asc/` | 同名文件双后端，运行时按平台选择 |
| 18 | `vendor/` | 6 个 git submodule | FlashMLA / DeepGEMM / DeepEP / DeepSelect (+ Ascend 变体) |

> **不要按顺序全读 vendor**。挑你最关心的（MoE → DeepEP，注意力 → FlashMLA），对照 `scripts/build_vendor.sh` 理清构建流程后再进子模块仓库。

**看懂标志**：能定位"某次前向第 N 层某个算子"落在 TileLang 还是 vendor 的哪个文件。

---

### 第五梯队：辅助系统

| 文件夹 | 定位 | 何时看 |
|--------|------|--------|
| `deep_cluster/` | 硬件拓扑发现、NUMA 绑核 | 调多卡/多机时 |
| `scripts/` | `build.sh`、`build_vendor.sh` | 改构建流程或加新算子时 |
| `tests/` | pytest -m ci 跑 GPU 核心 | 当用法示例参考 |

---
---

## 速查表


examples/          → 怎么用
doc/               → 为什么这样设计
deepinfer/
  environ.py       → 全局开关
  entrypoints/     → API 入口
  engine/          → 主循环
  worker/          → 前向 + KV cache
  model_executor/  → 模型结构 + layers + 并行
csrc/engine/       → C++ 调度器
tilelang_ops/      → 仓库内算子
vendor/            → 第三方 kernel 子模块
deep_cluster/      → 硬件拓扑
scripts/           → 构建流程
tests/             → 测试示例


---