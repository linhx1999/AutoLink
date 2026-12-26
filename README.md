# AutoLink: Autonomous Schema Exploration and Expansion for Scalable Schema Linking in Text-to-SQL at Scale

<p align="center">
| <a href="https://arxiv.org/abs/2511.17190"><b>arXiv</b></a> |
</p>

## Overview
![AutoLink](assets/overview.png)

For industrial-scale text-to-SQL, supplying the entire database schema to Large Language Models (LLMs) is impractical due to context window limits and irrelevant noise. Schema linking, which filters the schema to a relevant subset, is therefore critical. However, existing methods incur prohibitive costs, struggle to trade off recall and noise, and scale poorly to large databases. We present **AutoLink**, an autonomous agent framework that reformulates schema linking as an iterative, agent-driven process. Guided by an LLM, AutoLink dynamically explores and expands the linked schema subset, progressively identifying necessary schema components without inputting the full database schema. Our experiments demonstrate AutoLink's superior performance, achieving state-of-the-art strict schema linking recall of **97.4%** on Bird-Dev and **91.2%** on Spider-2.0-Lite, with competitive execution accuracy, i.e., **68.7** EX on Bird-Dev (better than CHESS) and **34.9** EX on Spider-2.0-Lite (ranking 2nd on the official leaderboard). Crucially, AutoLink exhibits **exceptional scalability**, **maintaining high recall**, **efficient token consumption**, and **robust execution accuracy** on large schemas (e.g., over 3,000 columns) where existing methods severely degrade—making it a highly scalable, high-recall schema linking solution for industrial text-to-SQL systems.

## Folder Structure  
```
- linking_results/                     -- Results after schema linking used to SQL generation
- run/  
  - bigquery_credentials/              -- Place bigquery credentials
  - documents/                         -- Constructed column-level documents
  - embeddings/                        -- Document embeddings
  - log_path/                          -- Results of schema linking and sql generation
    - final_schema_prompts/            -- Prompts after AutoLink's schema linking process used to SQL generation
    - schema_prompts/                  -- Prompts of schema used to AutoLink's schema linking process
    - sql_gen/                         -- Candidate SQLs and execution results
    - sql_revise/                      -- Revision result of every candidates
    - sql_selection/                   -- The final SQL after cadidate selection
    - merge_candidates.json            -- The final schema linking results, used for calculating recall(The difference from unfilled_schema.json lies in whether nested columns in BigQuery are expanded)
    - unfilled_schema.json             -- The final schema linking results, used for constructing the SQL generation prompt
    - ...                              -- Other intermediate results
  - resource/                          -- Copied from Spider 2.0-Lite Repo
  - snowflake_credential/              -- Place snowflake credential
  - add_id.py                          -- Primary and foreign key rule processing
  - complete_schema.py                 -- Iterative, agent-driven schema linking
  - config.py                          -- Prompts 
  - embedding_docs.py                  -- Embedding documents
  - generate_docs.py                   -- Generate documents  
  - generate_schema.py                 -- Generate schema  
  - main.sh                            -- Main script of schema linking
  - model_manager.py                   -- Embedding model manager
  - postprocess.py                     -- Postprocess after schema linking
  - retrieve_topk_schema.py            -- Retrieve script
  - spdier2_data.json                  -- Spider 2.0-Lite test set
  - sql_execution.py                   -- Execute SQL
  - sql_gen.sh                         -- The script to generate SQL
  - sql_generation.py                  -- Generate candidate SQLs
  - sql_revise.py                      -- Revise the SQL with error execution after candidate SQL generation
  - sql_selection.py                   -- Select the final SQL via self-consistency based on SQL execution results
  - utils.py                           -- Utility functions
```

## Settint Up Environment
1. Clone the repository:
  ```bash
  git clone https://github.com/wzy416/AutoLink.git
  cd AutoLink
  ```
2. Create conda environment:
  ```bash
  conda create -n AutoLink python=3.12
  conda activate AutoLink
  pip install -r requirements.txt
  ```
3. Modify the api key:

  To use your own LLM, modify the OPENAI_API_KEY and OPENAI_BASE_URL in `run/main.sh`.


4. Copy repository from [`Spider 2.0-lite`](https://github.com/xlang-ai/Spider2/tree/main/spider2-lite)

  You should copy [`spdier2-lite/resource`](https://github.com/xlang-ai/Spider2/tree/main/spider2-lite) from [`Spider 2.0`](https://github.com/xlang-ai/Spider2) repo to `run/resource/`. Follow the [`bigquery guideline`](https://github.com/xlang-ai/Spider2/blob/main/assets/Bigquery_Guideline.md) and  [`snowflake guideline`](https://github.com/xlang-ai/Spider2/blob/main/assets/Snowflake_Guideline.md) to sign up accounts, then put the credential json files under `run/bigquery_credentials/` and `run/snowflake_credential/` separately.

## Running the code
1. Schema Linking
  ```bash
  cd ./run
  bash main.sh
  ```
  It will gradually complete the entire process from document construction, document embedding, initial schema retrieval, to schema exploration and expansion.

2. SQL Generation
  ```bash
  bash sql_gen.sh
  ```
  It will progressively complete candidate SQL generation, SQL revision, and final SQL selection.

# Citation
If you find this repo helpful, please cite our work:
```bibtex
@misc{wang2025autolinkautonomousschemaexploration,
      title={AutoLink: Autonomous Schema Exploration and Expansion for Scalable Schema Linking in Text-to-SQL at Scale}, 
      author={Ziyang Wang and Yuanlei Zheng and Zhenbiao Cao and Xiaojin Zhang and Zhongyu Wei and Pei Fu and Zhenbo Luo and Wei Chen and Xiang Bai},
      year={2025},
      eprint={2511.17190},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2511.17190}, 
}
```




## 本地模型服务

在已激活且安装 vLLM 的环境中，从 AutoLink 根目录启动：

```bash
bash scripts/start_models/Qwen3-8B.sh
```

默认模型为 `/root/autodl-tmp/models/Qwen3-8B`，服务名 `Qwen3-8B`，监听 `127.0.0.1:8000`。当前启动脚本使用 GPU 0 和 1，张量并行度 2，上下文上限 40960，最多 8 条并发序列，显存比例 0.85。已有同名的兼容服务时可以直接复用。BIRD 默认在 CPU 上编码列文档和查询，无需给嵌入模型预留显存。

每次实验使用单独命名的 run 脚本，集中设置 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`MODEL_NAME`、数据路径、预算及输出目录，并直接调用所需 Python 阶段。不要调用会覆盖环境变量的原始通用 shell 入口。本地 Qwen3-8B 实验的接口地址为 `http://127.0.0.1:8000/v1`，模型名为 `Qwen3-8B`。Mini-Dev 独立实验入口见下文；该入口只完成静态与数据准备检查，尚未执行模型实验。

## 统一数据层与实验入口

数据集由 `run/data_layer.py` 统一解析，入口为 `run_experiment.py`。各原生阶段直接读取数据层，使用明确的 `dialect` 字段选择数据库引擎。未设置数据层配置时保留原 Spider 2.0-Lite 入口的路径和ID前缀兼容。原模型名默认值不变，实验脚本通过环境变量指定模型与接口。

当前新增数据集：

| `--dataset` | `--data_root` | `--database_root` |
| --- | --- | --- |
| `bird_minidev` | 相邻 `datasets/bird/MINIDEV` | 可省略，默认 `data_root/dev_databases` |
| `spider2-lite-sqlite` | 相邻 `Spider2/spider2-lite` | `$DATA_ROOT/resource/databases/spider2-localdb` |

Spider2 使用官方问题文件、SQLite元数据和题目引用的文档；实际数据库按题目中的 `db` 字段定位到同名 SQLite 文件，旧目录若含 `local-map.jsonl` 则优先使用映射，并处理 `DB_IMDB/Db-IMDB`、`SQLITE_SAKILA/sqlite-sakila` 元数据目录别名。Mini-Dev 使用问题、evidence、CSV字段说明和每表前三行样例。在线对象不包含 gold SQL 或 difficulty；评估答案不由在线数据层加载。

```bash
# 使用已激活的 AutoLink 环境；只做全量只读校验
python run_experiment.py --dataset bird_minidev \
  --data_root ../datasets/bird/MINIDEV --stage validate
python run_experiment.py --dataset spider2-lite-sqlite \
  --data_root ../Spider2/spider2-lite \
  --database_root ../Spider2/spider2-lite/resource/databases/spider2-localdb --stage validate

# 独立实验脚本集中设置模型、端点、预算、输出目录
bash exp_bird.sh --check
bash exp_spider2_lite_sqlite.sh --check

# 无模型的数据与字段文档准备
OUTPUT_DIR=outputs/spider2_smoke bash exp_spider2_lite_sqlite.sh --limit 2 --stage prepare

# 以下显式执行才会请求嵌入服务/LLM
OUTPUT_DIR=outputs/spider2_smoke bash exp_spider2_lite_sqlite.sh --limit 2 --stage all
```

默认执行 `--stage all`（完整实验及自动续跑）；`validate` 仅检查数据；`prepare` 生成在线数据、元数据和字段文档，不下载模型、不建向量索引；`link` 继续构建索引并完成Schema探索；`sql` 要求同输出目录已有完整link阶段，再执行候选生成、执行、修订与投票；`all` 执行完整流程。`--check`、`--prepare-only` 分别等价于 validate、prepare；不再提供 `--run` 开关。默认 `limit=0`，即读取当前数据集全量样本，脚本不固定135或500。需要小样本时显式传 `--limit 2`（也兼容环境变量 `LIMIT`），并指定独立 `OUTPUT_DIR`；不能把子集结果视为全量。

两个实验脚本默认连接 `http://127.0.0.1:8000/v1`。BIRD 初检默认取 30 列，Spider2-Lite 取 100 列，可通过 `TOP_N` 覆盖。每次补检取 3 列。两个脚本均默认生成 5 条候选，单次输出上限 16384 token。探索、生成、修订、选择的默认温度分别为 0.6、1.0、0.6、0.6。客户端不显式设置随机种子或思考开关。

### BIRD 精度提示

`exp_bird.sh` 按数据集自动启用 [BIRD 精度提示](run/prompts/bird_precision.md)，MiniDev 和 Dev 共用。探索、生成和修订默认保留原始数值精度，题目或外部知识明确要求时才舍入，避免中间步骤提前舍入。

[提示构建器](run/prompt_builder.py) 只替换 [原有模板](run/config.py) 的精度段。返回列、名称与 ID、行数限制、投票和评测规则均保持原样。Spider2-Lite SQLite 直接使用原模板。BIRD 实验清单的 `prompt_hashes` 记录精度文件的哈希，模板更新后使用新的 `OUTPUT_DIR` 运行。

### BIRD 的 CPU 嵌入

在 AutoLink 根目录激活环境，首次使用时按 `requirements.txt` 安装依赖。确认 Qwen3-8B 服务已就绪后运行以下命令。

```bash
source .venv/bin/activate
./exp_bird.sh --check
./exp_bird.sh
```

默认沿用 AutoLink 上游代码的 `SentenceTransformer` 和 `model.encode(..., convert_to_numpy=True)` 接口。上游使用 BGE-Large-en-v1.5，这里改用本地 BGE-M3 权重，并指定 `device="cpu"`。列文档建索引、问题初检、探索补检共用编码配置，保留原有 FAISS 检索。各阶段是独立进程，首次编码时加载模型，进程内的并发查询共享同一份权重。使用 FP32、归一化的 1024 维稠密向量，输入从右侧截断。检查和准备阶段不会加载权重。

| 参数 | BIRD 默认值 | 用途 |
| --- | --- | --- |
| `EMBEDDING_MODEL_PATH` | `/root/autodl-tmp/models/bge-m3` | CPU 模式的本地 BGE-M3 权重目录 |
| `EMBEDDING_BASE_URL` | 空 | 留空使用 CPU，设置后调用外部 OpenAI 兼容嵌入接口 |
| `EMBEDDING_MODEL` | `bge-m3` | 模型标识，外部模式下须匹配服务端模型名 |
| `EMBEDDING_API_KEY` | `EMPTY` | 仅用于外部服务，不写入清单 |
| `EMBEDDING_DIMENSIONS` | `0` | 使用原生维度，CPU 模式支持 0 或 1024 |
| `EMBEDDING_MAX_TOKENS` | `8192` | 单条输入的 token 上限 |

实验清单的 `embedding` 和 FAISS 索引的 `embedding_config.json` 记录后端、模型和编码参数。本地模式还记录权重目录与 sentence-transformers 版本。更换后端、权重或输入上限时使用新目录重建索引。即使模型名相同，不同推理精度也可能改变排名接近的列。

如需复用原来的 vLLM 嵌入服务，可在服务就绪后执行下列命令。Spider2-Lite 启动脚本仍默认使用该服务。

```bash
EMBEDDING_BASE_URL=http://127.0.0.1:9000/v1 RUN_ID=run02 ./exp_bird.sh
```

BIRD 数据集与划分分开配置：`DATASET=bird`、`SPLIT=minidev`（默认）或 `SPLIT=dev`。`DATA_ROOT` 指向 BIRD 总目录，入口自动读取 `MINIDEV/mini_dev_sqlite.json` 或 `dev/dev.json`，数据库默认位于对应划分的 `dev_databases/`。当前只支持 SQLite；`--database_root` 可单独覆盖数据库路径。旧参数 `--dataset bird_minidev` 仍接受直接指向 Mini-Dev 的路径，Spider2 入口保持兼容。实验清单记录 dataset 和 split，防止不同划分混用检查点。

```bash
DATA_ROOT=/home/linhx/workspace/kouan/SAGE-SQL/datasets/bird \
    bash exp_bird.sh --split minidev --check
DATA_ROOT=/home/linhx/workspace/kouan/SAGE-SQL/datasets/bird \
    RUN_ID=run1 bash exp_bird.sh --split dev
```

### BIRD 并发与 SQLite 读取

各阶段依次执行。BIRD 启动脚本默认使用 `WORKERS=8` 和 `SQL_READERS=4`。直接调用 Python 入口时，`WORKERS` 默认是 1。两个参数都必须是正整数，命令行的 `--workers` 和 `--sql-readers` 优先于环境变量。

| 阶段 | 并发控制 |
| --- | --- |
| Schema 探索、SQL 修订 | 最多 `WORKERS` 个任务，每个阶段最多同时执行 `min(WORKERS, SQL_READERS)` 条 SQLite 查询。同库和跨库共用名额，每条查询使用独立只读连接。 |
| 候选生成、批量执行 | 每个阶段分别把所有题目与候选编号放入一个队列，由 `WORKERS` 控制并发。批量执行保持原有并发度。 |
| 选择 | 按题并发，共享选择日志仍有写锁。 |

`SQL_READERS=1` 可恢复探索、修订阶段逐条执行 SQL 的方式，同时保留模型请求并发。`--workers 1` 使任务串行。修订只处理执行报错的候选，等待读取名额的时间不占查询时限。探索仍不设 SQL 时限，重复 SQL 仍逐次执行。各阶段在进程内缓存只读的题目、方言和模式元数据，文件被替换后会重新读取。

基础设施出错时停止提交新任务，等待在途任务结束，保留已完成单元。两个并发参数都写入实验清单，改变参数或升级代码后，使用新的 `RUN_ID` 或 `OUTPUT_DIR`。

### 阶段进度

实验入口默认用 `tqdm` 在终端的标准错误流中显示各阶段进度。每个阶段共用一条进度条，子任务的普通日志仍写入实验目录。并发阶段按任务完成顺序更新，显示完成、超限和跳过数。没有待修订候选时会显示“无待处理任务”。续跑会提示跳过已完成的阶段。

| BIRD 阶段 | 进度单位 |
| --- | --- |
| `validate`、`prepare` | 题目 |
| `hash_inputs` | 输入文件 |
| `documents`、`embeddings` | 分别按数据库、已编码列统计，嵌入按批次更新 |
| `retrieve`、`initial_schema`、`explore`、`final_schema` | 题目 |
| `add_ids`、`merge` | 各遍历两次题目，每题共两步 |
| `generate`、`execute`、`revise` | 候选，修订只统计执行报错的候选 |
| `select`、`export` | 题目 |
| `publish` | 写出的题目记录和调用记录 |

```bash
# 默认并发配置
bash exp_bird.sh

# 对照实验，只将探索和修订的 SQLite 查询改为串行
RUN_ID=serial01 SQL_READERS=1 bash exp_bird.sh
```

BIRD 默认 `RUN_ID=run01`。CPU 模式在默认目录名中加入 `_cpu`，例如 `outputs/autolink_bird-minidev_Qwen3-8B_main_temp_explore0.6_generate1.0_revise0.6_select0.6_top30_cpu_run01/`。显式传入的 `OUTPUT_DIR` 优先。使用相同配置和目录续跑。

```bash
# 指定不同ID，启动两次独立实验
RUN_ID=run1 bash exp_bird.sh
RUN_ID=run2 bash exp_bird.sh

# 为实验命名；再次运行相同命令即可续跑
RUN_ID=trial_1 bash exp_bird.sh

# 分阶段执行必须使用同一目录
bash exp_bird.sh --output_dir outputs/bird_trial_2 --stage link
bash exp_bird.sh --output_dir outputs/bird_trial_2 --stage sql
```

多次运行使用 `RUNS`（默认1）或 `--runs` 指定次数，递增 `RUN_ID` 末尾的数字；多次运行的ID必须以数字结尾。每个run使用独立目录，run之间顺序执行，题目并发仍由 `WORKERS` 控制。如果显式传入 `OUTPUT_DIR` 或 `--output_dir`，单次运行直接使用该目录，多次运行则分别使用其下的 `<RUN_ID>/` 子目录。任一run失败后停止后续run，重新执行相同命令可利用检查点续跑；已完成的run会跳过已完成阶段。

### BIRD 运行目录

每轮成功后保留六个文件。

| 文件 | 用途 |
| --- | --- |
| `predict_dev.json` | BIRD 官方提交 |
| `output.jsonl` | 按原顺序每题一行，包含问题、证据、预测、候选 SQL、修订、执行记录、选择、错误及逐题成本 |
| `api_trace.jsonl` | 每个调用 ID 一行，保留完整 LLM 请求与回复、用量、延迟和状态，同时包含嵌入调用的元数据 |
| `summary.json` | 总计、分阶段指标、启动记录及导出文件校验值 |
| `run_config.json` | 模型、温度、运行 ID、源码与输入哈希、依赖版本 |
| `run.log` | 分阶段追加的运行输出和异常 |

运行时，`progress.sqlite` 保存逐题检查点和中间产物。原生 Schema 阶段会临时展开所需文件，结束后收回；SQL 阶段按题和候选展开、回收。进行中的调用日志和统计仍可检查。保持同一配置重新执行即可续跑。导出文件校验成功后才清理工作数据。

### Spider2 与中间日志

成功完成 SQL 导出后，程序校验预测并将候选 SQL、检索结果、错误和证据分别合并到 `candidate_sql.jsonl`、`retrieved.jsonl`、`errors.jsonl` 和 `evidence.jsonl`。完成标记为 `analysis_ready.json`。随后清理逐题中间文件、缓存及检查点。部分阶段运行和失败运行保留续跑数据。

运行中的产物位于 `outputs/`：`data/` 保存白名单在线数据、规范化元数据和运行配置；`documents/`、`embeddings/` 保存可复用产物；`logs/` 保存原生中间结果；`calls.jsonl` 保存无密钥的请求响应；`stages/` 为完成标记；最终 `predictions.json` 保留原始question_id、题目顺序与预测SQL。`manifest.json` 校验配置、输入、源码和关键依赖版本，变化时要求新输出目录，且通过文件锁防止同一实验并行覆盖。

### 实验日志与成本统计

每个运行目录会保留原始记录，并在每个执行阶段结束、整次启动正常结束或捕获失败后自动生成 `metrics/` 汇总。记录中的 `run_id` 标识实验，`session_id` 区分同一目录的多次启动；`stage_attempt_id`、`unit_attempt_id` 区分阶段和题目/候选的每次尝试。

| 文件 | 内容 |
| --- | --- |
| `calls.jsonl` | LLM 完整请求与回复，按 record_id 关联开始和结束事件，包含题目 ID、阶段和候选编号 |
| `telemetry/embedding_calls.jsonl` | 嵌入调用usage、耗时、输入数量/哈希、数据库及批次；不重复保存输入文本或向量 |
| `telemetry/sessions.jsonl` | 每次启动的起止时间、耗时、完成/失败/中断状态 |
| `telemetry/stages.jsonl` | 阶段尝试、耗时和续跑跳过记录 |
| `telemetry/units.jsonl` | 每题/候选的执行尝试、耗时和检查点跳过记录 |
| `telemetry/calls.jsonl` | 不含大段请求/响应的调用统计副本，用于快速汇总 |
| `metrics/summary.json` | 全run的LLM与嵌入调用次数、已知token总量、耗时分布及统计口径 |
| `metrics/calls.csv` | 每次API尝试一行，方便按题目/阶段/候选/启动筛选 |
| `metrics/questions.csv` | 每道登记题目一行，包含失败及未完成题目的成本与耗时 |
| `metrics/stages.csv` | 各阶段的累计耗时、LLM/嵌入调用和token统计 |
| `metrics/sessions.csv`、`metrics/units.csv` | 启动及题目任务尝试明细 |

LLM的 `candidate_index` 从0开始，`call_index` 从1开始；探索/修订的 `round_index` 是该任务尝试内模型调用的顺序，续跑重试用新的 `unit_attempt_id` 区分。选择阶段还记录 `pair_candidates`。嵌入的查询调用关联题目；共享文档嵌入只关联数据库/批次，不强行分摊给某一道题。

统计口径：

- Call数表示已记录的客户端尝试，分开统计 `returned`、`request_failure`、`interrupted` 和 `started`。`started` 可能仍在执行或被强制中断，不等于服务已完成；当前SDK重试关闭。
- Token字段按服务返回值保存，缺失为JSON `null` / CSV空格，不按0补齐。`reported_*_tokens` 只汇总已知部分，结合 `missing_total_tokens` 判断覆盖；reasoning tokens通常已包含在completion tokens中，不重复相加。
- `latency_seconds` 是客户端API往返时间，包含网络和服务排队；不代表GPU计算时间。P50/P95使用nearest-rank定义。
- `sessions.finalized_wall_seconds_sum` 是各次已结束启动的真实耗时之和，含校验、准备、阶段执行和续跑检查，排除两次启动之间的停机时间及最后一次汇总写出。强制中断而未结束的启动时长未知。
- 逐题 `active_seconds_sum` 累计任务尝试耗时；`observed_span_seconds_sum` 累计该题在每次启动中从首个任务开始到最后一个已结束任务的时间跨度，包含阶段间等待。两者均不包含共享预处理的成本分摊，不能将并发请求耗时相加冒充端到端时间。
- 当前请求非流式，`ttft_seconds=null`，不能测量首token延迟。失败、输出超限和重跑产生的已知成本均保留；检查点跳过不会产生新的API调用。
- 旧日志缺少的题目归属、嵌入usage和启动耗时无法补算，汇总会标记未归属/旧格式记录。为了取得完整统计，应使用新的运行ID。

BIRD 实验成功后，可直接查看运行目录中的 `summary.json`。

在 `summary.json` 的 `stage_metrics` 和 `output.jsonl` 每题的 `metrics` 中，`sql_read_count` 统计已记录的 SQLite 调用，`sql_queue_seconds_sum` 和 `sql_elapsed_seconds_sum` 分别累计等待读取名额和调用耗时。调用耗时包含连接、读取和处理结果，批量执行还包含写结果文件。并发调用的耗时会重叠，阶段实际用时看 `wall_seconds_sum`。每题的 `unit_attempts[].sql_reads` 保留每次调用的序号、SQL 摘要值和两项秒数。批量执行不申请读取名额，排队时间记为 0。

执行与探索、修订均通过数据层的只读SQLite连接，仅可访问登记数据库；执行/修订有SQL时间限制，探索不设置查询时限。保留原方法把空结果交给修订的行为。模型输出超限时，探索阶段记录题目失败；SQL 生成或修订阶段按候选记录到 `errors/candidates/<instance_id>/<cid>.json`，续跑跳过该候选，其他候选仍参与生成、执行和选择。若所有候选均超限，记录题目失败并导出空 SQL。选择阶段若两两比较超限，该场弃票，按已有票数选择，平票沿用原有顺序。超限调用的响应和用量保存在 `calls.jsonl`。网络/服务异常或非超限的无最终内容仍中止阶段，保留续跑能力，不把未处理尾部评分为错误。未将模型响应当作正确性标签，当前入口不自动计算EX。


验证：

```bash
python -m compileall -q run run_experiment.py
bash -n exp_bird.sh exp_spider2_lite_sqlite.sh
git diff --check
```


### 全量默认与自动续跑

API请求超时使用OpenAI SDK默认值，通过SDK的 `DefaultHttpxClient` 保留默认超时配置；不再使用 `API_TIMEOUT`。整个阶段不设置超时，不再使用 `STAGE_TIMEOUT`。`SQL_TIMEOUT=600` 控制SQLite执行及修订中的查询超时；Schema探索不设置查询时限。已完成单元通过检查点续跑。配置和代码均记录在清单中，修改后应使用新的输出目录。

阶段不设置 API 调用总次数上限，旧环境变量 `MAX_API_CALLS_PER_STAGE` 不再生效；调用日志及统计继续保留。其他独立约束仍有效：LLM 输出 token 上限、嵌入输入截断长度、服务模型预检的10秒超时，以及 API 请求失败时中止运行的处理。LLM 和嵌入客户端均设置 `max_retries=0`。这些新增运行设置不等同于原方法已有的探索10轮、修订5轮和SQL执行600秒时限。

默认输出目录不含固定题数：`outputs/autolink_bird_minidev_Qwen3-8B/` 与 `outputs/autolink_spider2-lite-sqlite_Qwen3-8B_main_temp0.6_run01/`。保持配置不变，重新执行相同命令即可自动续跑，无需额外恢复开关：

```bash
bash exp_spider2_lite_sqlite.sh
# 中断后，再次执行同一条命令
bash exp_spider2_lite_sqlite.sh
```

Spider2 的完整阶段通过 `stages/` 跳过；初始检索、Schema探索、候选生成、执行、修订和最终选择通过 `checkpoints/<stage>/` 逐题/逐候选记录完成状态，并检查产物SHA-256。仅有SQL或原始响应文件存在不视为完整单元；半写、缺失、被修改的单元会重新执行。中断的当前单元从该单元起点重跑，未声称恢复LLM内部推理状态或探索的某一轮；此前物理调用日志仍保留并计入调用上限。嵌入等未完成预处理阶段可重新执行。模型、参数、题目、输入文件、代码或依赖变化时拒绝混用原目录，需新 `OUTPUT_DIR`。旧版本结果不会绕过配置检查强行迁移。

### 数据集对应的官方预测与评估格式

BIRD 的逐题预测保存在 `output.jsonl`，Spider2 保留 `predictions.json`。官方评测使用以下文件：

| 数据集 | 官方评估输入 | 评估入口 |
| --- | --- | --- |
| BIRD Mini-Dev | `predict_dev.json`，按输入顺序编号，值为 `SQL\t----- bird -----\tdb_id` | 相邻 `mini_dev/evaluation/` 官方评估器 |
| Spider2-Lite SQLite | `submission_sql/<instance_id>.sql`，平铺目录，包含全部目标题目 | `Spider2/spider2-lite/evaluation_suite/evaluate.py` |

导出前检查ID、数据库、顺序与完整性；执行失败的已完成候选仍提交其SQL，不仅导出成功题。输出超限题保留题目 ID 并提交空 SQL（BIRD 保留数据库分隔符，Spider2 保留空 `.sql` 文件），计入评估范围；其他缺失/重复预测拒绝导出。BIRD 的 `summary.json` 中的 `export` 和 Spider2 的 `export_manifest.json` 记录格式、题目范围与文件哈希。使用官方评估器前应确认提交覆盖全部目标题目；官方脚本不会读取该清单，而是按提交交集评分。

```bash
# 从工作区根目录进入官方评估目录
cd Spider2/spider2-lite/evaluation_suite
python evaluate.py --mode sql \
  --result_dir /root/autodl-tmp/workspace/kouan/AutoLink/outputs/autolink_spider2-lite-sqlite_Qwen3-8B_main_temp0.6_run01/submission_sql
```

BIRD预测已由实验末尾导出为官方格式 `predict_dev.json`，直接使用相邻 `mini_dev` 的评估脚本。可参考 `mini_dev/run_evaluation_direct_bird_dev_Qwen2.5-Coder-7B-Instruct.sh`，将预测、数据库、gold SQL、难度文件与日志路径改为本次 Mini-Dev 实验路径；该参考脚本原本指向完整 BIRD Dev，不能原样用于 Mini-Dev。子集必须自行准备同题目、同顺序的离线gold和难度文件。AutoLink不再提供BIRD评估包装脚本，也不自动准备这些离线评估文件；Gold不进入在线状态。

Spider2直接使用官方 `evaluate.py --mode sql`，不再提供额外评估包装脚本。运行前需按照官方README，将SQLite数据库放入 `Spider2/spider2-lite/resource/databases/spider2-localdb/`。需保留官方问题清单对应的数据库文件名，并在官方 `evaluation_suite/` 目录执行，以满足其相对路径要求。

对SQLite子集采用官方输出的 `Final score`；其另一个 `Real score` 固定除以547，不是135题子集指标。按题数明确标注子集，不能据此报告完整Lite成绩。评估需使用具备官方评估依赖的Python环境；本次仅清理包装脚本，未建立数据库链接或运行评估。

### 显式模型参数

在 `exp_bird.sh` 中，可用以下环境变量设置生成温度、输出上限和本地模型路径。

```bash
export GENERATE_TEMPERATURE="${GENERATE_TEMPERATURE:-1.0}"
export MAX_TOKENS="${MAX_TOKENS:-16384}"
export EMBEDDING_MODEL_PATH="${EMBEDDING_MODEL_PATH:-/root/autodl-tmp/models/bge-m3}"
```

实验脚本仅设置客户端生成上限 `max_tokens=16384`，不设置或要求服务端返回 `max_model_len`。总上下文上限只由模型启动脚本控制；当前 Qwen3-8B 脚本默认值为 40960。模型预检仅核对服务模型名，已完成全部模型阶段的续跑不要求服务仍在线。修改生成预算后需使用新的实验输出目录。
