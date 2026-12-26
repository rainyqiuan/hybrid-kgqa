# HybridPath-KGQA

**大模型语义引导 + A\*/MCTS/GA 混合搜索 + 小样本特征重排与置信度校准的知识图谱多跳问答系统**

> 《人工智能》选修课期末课程论文配套实现。面向知识图谱多跳问答（KGQA）中“关系路径组合空间大、自然语言语义鸿沟、标注数据稀缺、大模型幻觉”四个问题，构建“统一语义先验 → 混合路径搜索 → 11 维特征重排 → Platt 校准与主动拒答”的完整推理链路，并提供可交互的 Web 演示系统。

## 1. 功能特性

- **混合路径搜索**：A\* 最佳优先搜索（可采纳启发式）、MCTS（PUCT）、遗传算法（种群交叉 / 变异）各自在预算内生成关系路径候选，支持任意单路、两路组合与三路混合，可对照经典 Beam 与全枚举。
- **大模型语义引导**：本地 Qwen3-8B 输出关系路径规划，只作为两个先验特征参与重排，不直接生成答案；提示要求 JSON 与长度合法，结果落盘缓存以保证可复现。
- **对比式检索增强**：少样本记忆池（每跳 K=64 条）上，用问题嵌入与正 / 负例的 log-sum-exp 对比得分提供检索先验。
- **小样本特征重排**：11 维路径特征（语义原型、词面线索、LLM 规划、对比检索、答案结构等）经 L2 逻辑回归输出路径正确概率，按 1/2/3 跳分别训练。
- **置信度校准与拒答**：在记忆池上用分组 5 折交叉拟合获得袋外 top-1 概率，拟合 Platt 缩放；校准置信度低于 0.5 时主动拒答。所有答案均由知识图谱执行产生并可回溯到证据子图。
- **交互式可视化**：提问面板、推理结论、证据子图、A\*/MCTS/GA 搜索过程、候选路径特征表与实验总览仪表盘。

## 2. 主要结果（600 题固定测试集，Vanilla 与 NTM 各 300 题）

| 方法 | Full-Recall@1 | EM | 平均候选数 |
|---|---|---|---|
| 纯嵌入穷举（无重排） | 59.2% | 43.7% | 1.0 |
| 对比检索 kNN（无重排） | 67.2% | 47.5% | 1.0 |
| 经典 Beam（宽 4，仅先验，无重排） | 42.0% | 28.8% | 4.0 |
| Beam（宽 4）+ 重排 | 91.8% | 64.3% | 4.0 |
| 仅 A*（预算 16）+ 重排 | 93.0% | 65.5% | 13.7 |
| 仅 MCTS（28 次模拟）+ 重排 | 91.7% | 64.3% | 18.3 |
| 仅 GA（12×4）+ 重排 | 92.8% | 65.3% | 23.7 |
| 全枚举（729 条）+ 重排 | 92.8% | 65.3% | 273.0 |
| **HybridPath（三路混合）+ 重排** | **92.7%** | **65.2%** | **35.4** |

要点：增益主要来自 11 维特征重排而非搜索算法本身；单路 A* 已与三路混合持平或略高（+2 题，波动范围内）；混合搜索的候选与时延成本约为 A* 的 2.6 倍与 3.4 倍。置信度校准的实测结论见论文 4.3 节：分跳 1、2 跳 ECE 下降、第 3 跳持平，但整体 ECE 由 0.054 略升至 0.059（记忆池与测试集分布不一致）；拒答 1.3% 题目后覆盖率 98.7%、选择性准确率 93.9%。纯 Qwen3-8B 直答基线 EM 仅 5.0%，62.8% 的题目含至少一个无图谱依据答案。

## 3. 目录结构

```
hybrid-kgqa/
├── data/
│   ├── metaqa/kb.txt                 # MetaQA 知识图谱（134,741 三元组 / 43,234 实体 / 9 关系）
│   ├── eval/test.jsonl               # 固定测试集：3 跳 × {vanilla, NTM} × 100 题 = 600 题
│   ├── eval/memory.jsonl             # 少样本记忆池：3 跳 × 128 题（实验默认取前 64）
│   ├── relation_prototypes.json      # Qwen3-8B 生成的关系语义原型短语（9 关系 × 10 条）
│   ├── examples.json                 # 演示样例
│   ├── embed_cache_qwen3-embedding.npz  # 嵌入缓存（可重建）
│   └── llm_cache/{plans,llm_baseline}.jsonl  # LLM 规划 / 直答缓存
├── src/kgqa/
│   ├── kb.py                         # 知识图谱加载、头尾双向遍历、实体类型推断
│   ├── features.py                   # 11 维路径特征与对比式检索记忆
│   ├── llm_guidance.py               # Qwen3-8B 路径规划提示与缓存
│   ├── ollama_client.py              # Ollama 接口、嵌入与规划缓存（原子写）
│   ├── search.py                     # A* / MCTS / GA / Beam / 混合候选池
│   ├── ranker.py                     # 逻辑回归重排 + Platt 校准 + ECE / Brier
│   ├── pipeline.py                   # HybridQASystem 端到端流程
│   ├── experiments.py                # 评测指标聚合与参考方法
│   └── api.py                        # FastAPI 后端
├── web/                              # 前端（原生 HTML/CSS/JS + 内联 SVG）
├── scripts/
│   ├── prepare_data.py               # 生成固定评测集与记忆池
│   ├── build_embeddings.py           # 预热嵌入缓存
│   ├── run_llm_plans.py              # 批量生成规划缓存（串行）
│   ├── run_llm_plans_parallel.py     # 并发生成规划缓存（8 线程、断点续跑）
│   ├── summarize_llm_plan.py         # 规划有效性统计（plan stats）
│   ├── run_experiments.py            # main / ablation / fewshot / budget
│   └── run_llm_baseline.py           # 纯 LLM 直答基线与幻觉分析
├── tests/test_core.py                # 核心逻辑自测
├── results/                          # 实验结果 JSON 与每题目记录
├── figures/                          # 框架图、界面截图与实验结果图
└── assets/                           # 系统演示视频 demo_hybrid_kgqa.mp4
```

## 4. 环境与启动

环境要求：Python 3.11+（实际 3.13.14），[Ollama](https://ollama.com/) 本地服务，模型 `qwen3:8b` 与 `qwen3-embedding:0.6b`（8 GB 显存可运行，上下文长度 2048）。

```bash
pip install -r requirements.txt
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
export PYTHONHASHSEED=0 PYTHONPATH=src
python -m uvicorn kgqa.api:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

启动时预热图谱、嵌入与重排器，实测加载约 6.6 秒；不调用在线大模型的查询约 38 毫秒，新问题实时调用 Qwen3-8B 约 3–6 秒（已缓存问题直接命中缓存）。

## 5. 复现实验

全部实验统一设置 `PYTHONHASHSEED=0`，否则跨进程的哈希随机化会让并列候选排序出现 1 题量级的波动。

```bash
export PYTHONHASHSEED=0 PYTHONPATH=src
# 1) 准备固定测试集与记忆池（可选，文件已随仓库提供）
python scripts/prepare_data.py --raw /path/to/MetaQA_root
# 2) 预热嵌入缓存
python scripts/build_embeddings.py
# 3) 生成 LLM 规划缓存（752 个键，751 个有效，有效率 99.87%，平均 2.9 秒/条）
python scripts/run_llm_plans_parallel.py --workers 8
python scripts/summarize_llm_plan.py
# 4) 运行全部实验
python scripts/run_experiments.py --only main       # 约 50 秒
python scripts/run_experiments.py --only ablation   # 约 3 分钟
python scripts/run_experiments.py --only fewshot    # 约 1 分钟
python scripts/run_experiments.py --only budget     # 约 20 秒
python scripts/run_llm_baseline.py                  # 180 题，缓存命中时数秒
# 5) 自测
python tests/test_core.py
```

## 6. API 摘要

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 服务、知识图谱规模、模型与加载耗时 |
| GET | `/api/examples` | 演示样例（6 条，覆盖 1–3 跳） |
| POST | `/api/query` | 输入问题、跳数、搜索策略、是否启用 LLM 引导 / 置信度校准 |
| GET | `/api/metrics` | 实验数据（主结果 / 消融 / 少样本 / 预算 / 校准 / 基线 / 规划统计） |

## 7. 数据与致谢

- 知识图谱与问答数据来自 **MetaQA**（Zhang et al., AAAI 2018），遵循 CC BY 许可；仅使用文本问答部分。
- 大模型推理由本地 **Ollama** 提供，模型为 Qwen3-8B 与 qwen3-embedding-0.6b。
- 本项目为课程学习用途。论文作者：陈文伟（学号 202425220302，软件工程 24 级软件工程 3 班）；项目仓库：<https://github.com/rainyqiuan/hybrid-kgqa>。使用与引用请遵守所在机构的学术诚信规范。
