# 单智能体主线：设计与 τ²、Frontier-Eng 执行细节

Dec 5, 2026 · @dogecheemse

## 1. 要求清单

这份文档定义单智能体主线接下来要实现和运行的方法，并分别写明在 τ²-bench 和 Frontier-Eng 上怎么做。下面是负责人逐条确认过的要求，后文每一节都以它为准，第 6 节逐条核对。

| 编号 | 要求 |
| --- | --- |
| R1 | 搜索的对象是一张图。节点是智能体的一个动作：调用某个工具、使用某个技能（带特定提示词的一次模型调用）、做一次检查。边是顺序、分支、循环。 |
| R2a | 串行生长：每一轮看当前的图还在哪里失败，针对那部分长出一段分支；有用就留下，之前接受的部分不动。 |
| R2b | AdaBoost 式的权重：跨题目要有，单一题目内也要有（权重加在这道题里反复解决不了的难点上）。 |
| R2c | 随机森林式的派生：每一轮由一个负责规划的智能体按当前场景派生几个候选，候选之间改动的方面不同（例如用哪类工具或哪条工具链、工具调用的预算、其他细节）。候选不要求是原子改动，可以一次改几处或换整条工具链。生长是多步的。 |
| R3 | playbook：记下“什么症状，加哪段分支有用”，能合并、排序，沉淀通用方案，并在新题上使用。第一轮实验就要用起来。 |
| R4 | 看两种性能：单题突破（在一道题上把结果做上去），和迁移性（对一类问题的驾驭）。 |
| R5 | 先做出效果。用量只记录，不设上限，暂不要求和基线按预算对齐。 |
| R6 | 数据集是真正的智能体任务，需要频繁调用不同工具、走不同流程，并包含科学类问题。 |

到目前为止，这些要求在单智能体线上都还没有落实：τ²-bench 上只做过手写流程的对比和一次从固定清单里取候选的搜索；Frontier-Eng 上只跑过不带工具的基线。本文档之后的工作从这里开始。

## 2. 方法定义（两个数据集共用）

方法是一个重复执行的回合：观察当前的图哪里失败，给难点加权，由规划智能体派生几个候选分支，分别试，留下最好的，记入 playbook。下面的定义对 τ²-bench 和 Frontier-Eng 都适用，数据集特有的细节在第 4、5 节。

### 2.1 图

- **节点有三种。** 工具节点：程序调用一个工具并把结果写入上下文。技能节点：用一段特定的提示词调用一次模型，模型在这一步里可以自己选择调用哪些工具。检查节点：按规则或一次模型调用判断一个条件，结果用于分支。
- **边有三种。** 顺序、条件分支、循环。
- **节点可以带参数。** 这一步允许使用哪些工具、最多调用几次工具、采样设置、触发条件。
- **图要能存成文件。** 每张图是一份可读的结构化文件，连同它用到的所有提示词一起保存，能原样拿到另一道题上运行。
- **起点是每个数据集的基础图**，即最简单的能工作的流程。

### 2.2 一轮的流程

1. **观察。** 用当前的图运行，收集逐步记录（每一步做了什么、结果如何、失败原因）。
2. **诊断。** 把失败归入症状类别，更新权重（见 2.3）。
3. **派生。** 规划智能体看到当前的图、按权重排序的症状和实例、可用工具清单、playbook 里匹配的记录，输出 3 个候选（见 2.4）。
4. **试跑。** 每个候选和一个“不改”的对照，从同一个起始状态、在同样的数据上各跑一段。
5. **取舍。** 选出表现最好的候选；它必须好于“不改”才接受，否则这一轮不改图。
6. **冻结和记录。** 被接受的分支加入图并冻结。三个候选无论成败都写入 playbook。
7. **继续。** 回到第 1 步。最多 6 轮；连续 2 轮没有接受任何候选就停。

“不改”的对照不是预算对齐，只是为了判断一个候选是否比什么都不加更好。

### 2.3 权重

**跨题目的权重**（同时在多道题上生长时用）：题目 i 的权重为 1 / (0.1 + pᵢ)，pᵢ 是当前的图在这道题上的成功率或归一化分数；单题权重不超过平均值的 5 倍。候选的好坏按加权结果比较，所以做得差的题更有分量。

**单一题目内的难点权重**：

- 每个症状类别 c 有一个权重 w = f × 2^m。
- f 是最近一段记录里出现这类症状的比例。
- m 是“已经针对它试过分支、但它的出现比例没有下降至少 30%”的轮数，最大取 3。
- 效果：一个难点越是反复处理不掉，权重越高。
- 3 个候选里至少 2 个要针对权重最高的两个类别之一。

症状类别有一份初始清单（每个数据集不同）。规划智能体可以提出新类别，但必须同时给出从记录里识别它的办法（一条规则，或一段分类提示词）。

### 2.4 候选怎么派生

- **由规划智能体按场景决定，不从固定清单里抽取。**
- **三个候选改动的方面要不同。** 方面分三类：A 用哪类工具或哪条工具链；B 工具调用的预算和分配（每步允许几次调用、试跑用多长时限、何时停）；C 其他细节（技能的提示词、新增检查、步骤顺序、采样设置）。三个候选的主要方面各不相同，A、B、C 各一个。规划智能体认为某一类在当前场景下没有合理做法时，可以说明理由后换成另一类，但三个候选不能都属于同一类。
- **候选可以不是原子改动。** 一个候选可以一次改几处，也可以换上一整条不同的工具链。它的主要方面按改动最大的那一类记。
- **每个候选要写明**：针对哪个症状、属于哪一类方面、为什么可能有用、对图的具体改动、新写的提示词全文。
- **playbook 有匹配记录时**，排名最高的那条作为第 4 个候选一起试。
- **候选只能在已接受的部分之外增加**：在前后插入节点、加条件分支、加循环、给新节点设参数。不能删改已冻结的节点。要绕开一个已冻结的节点，只能加一个在特定症状下走另一条路的分支。
- 候选不合法（图结构不对、引用不存在的工具）时，让规划智能体改一次；仍不合法就丢弃并记录。

### 2.5 用量

每个候选、每一轮、每道题的 token、模型调用次数、工具调用次数和耗时都记录。不设预算上限，不要求和基线对齐。只保留一个防止死循环的硬上限（每一步最多 30 次工具调用）。

## 3. playbook

playbook 是一份不断增长的记录：遇到什么症状、试过哪些分支、哪些有用。它从第一道题的第一轮就开始写，从第二道题开始被使用。

### 3.1 一条记录的内容

| 字段 | 内容 |
| --- | --- |
| 症状 | 类别名、一句话描述、从记录里识别它的办法 |
| 分支 | 对图的改动（可直接套用的结构化形式）、新提示词全文、改动属于 A/B/C 哪一类 |
| 证据 | 每次试用一行：哪道题、哪一轮、候选和对照各自的结果、胜或负 |
| 统计 | 试用次数、胜出次数、平均效果、来自几道不同的题 |
| 状态 | “待验证”或“通用” |

### 3.2 写入、合并、排序

- **写入**：每一轮试过的每个候选都写一行证据，赢的和输的都记。
- **合并**：症状类别相同、分支结构相同的记录自动合并证据。每做完一道题，再由规划智能体把“想法相同、写法不同”的记录归到同一组；归组结果和理由要保存，可以人工复核。
- **排序**：同一症状下，按“(胜出次数 + 1) / (试用次数 + 2) × 平均效果”从高到低排。
- **通用**：在至少两道不同的题上胜出、且胜率不低于一半的记录，标为“通用”。

### 3.3 在新题上怎么用

- 每一轮诊断出症状后，先查 playbook。有匹配记录时，排名最高的一条作为额外的第 4 个候选参加试跑，和规划智能体新派生的 3 个候选以及对照一起比。
- playbook 里的分支不会不经试跑就装上：它每次都要在当前题目上赢过对照才被接受。这样每次使用都产生一行新证据。
- 规划智能体派生新候选时能看到匹配的 playbook 记录（包括失败的），用来避开已经证明没用的做法。

playbook 的价值用两个数字衡量：playbook 候选被接受的比例，对比新派生候选被接受的比例；以及带 playbook 和不带时，新题开局阶段的差别。

## 4. τ²-bench（零售客服）上怎么做

τ²-bench 上一段对话很短，所以这里的主要做法是在一批任务上逐轮生长一张图，再对仍然解决不了的难题单独做突破，最后检验迁移。

### 4.1 固定的环境

- 智能体：本地 Qwen3-14B，思考模式。
- 模拟顾客：deepseek-v4-flash（已验证：它造成的失败为 0；本地小模型扮演顾客时三分之一的失败是它造成的）。
- 规划智能体和失败分类：deepseek-v4-flash。
- 指标：数据库检查的成功率，每个任务 8 次。
- 任务划分沿用已有的：训练 30、留出 30、测试 40，其余 14 个不动。

### 4.2 图

- **基础图**：一个循环，每轮是一个技能节点，智能体看对话和规则、从 15 个业务接口里自己选择调用或回复顾客，直到对话结束。
- **可以长出的东西**：
  - 工具节点：在某个时机由程序直接调用只读接口或计算器，把结果放进上下文（例如确认身份后取出全部订单）。程序不会自行调用会改数据库的接口。
  - 技能节点：新的一次模型调用，例如写操作前对照规则检查、梳理顾客提过的所有请求。
  - 检查节点和分支：例如“这次要调用的是退货或换货接口吗”，是就走一条多一步核对的路。
  - 参数：某个阶段智能体能看到哪些接口、一个检查最多要求修改几次、动作是否多次采样取多数。
- **三类改动方面在这里的含义**：A 增加或改变程序调用的接口、改变各阶段可见的接口；B 检查和重试的次数、采样几次、何时转人工；C 新技能的提示词、检查的触发条件和顺序。
- **不能用的信息**：图里任何节点都不能看到任务的期望结果或评分依据。

### 4.3 初始症状类别

漏掉顾客的部分请求；没等顾客确认就执行；选错商品或规格；用错接口或对象；放弃或转人工；违反规则；其他。分类只用训练任务的对话记录和“成功/失败”标记，不看期望结果。

### 4.4 三个阶段

**阶段一：在一批任务上生长（R2a、跨题目的 R2b、R2c、R3）**

1. 当前的图在 30 个训练任务上各跑 8 次。
2. 失败的对话归入症状类别；任务按成功率加权，类别按 2.3 的规则加权（这里的“出现比例”按任务权重加权统计）。
3. 规划智能体看到当前的图、权重最高的症状及各 3 段实例对话、15 个接口的说明、业务规则、playbook 的匹配记录，派生 3 个候选。
4. 每个候选在 30 个训练任务上各跑 8 次，随机种子与当前的图相同。
5. 选加权成功率提高最多的候选。它在训练任务上要高于当前的图，并且在 30 个留出任务（各 8 次）上平均不低于当前的图，才接受。
6. 写入 playbook，进入下一轮。最多 6 轮。

**阶段二：单题突破（R4、单题内的 R2b）**

1. 取阶段一最终的图仍然做得最差的 6 个训练任务。
2. 对每个任务单独生长：规划智能体只看这一个任务的失败对话；症状权重在这一个任务内统计；每个候选和对照各跑 16 次；最多 3 轮。
3. 结束后用 16 个新的随机种子，比较该任务上生长前后的成功率。

**阶段三：迁移（R4、R3）**

1. 阶段一最终的图原样拿到 40 个测试任务上，各 8 次，和基础图、手写的 H4 比。
2. 换一个领域（航空）：用零售领域得到的 playbook 在航空任务上跑一轮，比较 playbook 候选和新派生候选谁被接受。

### 4.5 和正在重跑的搜索的关系

目前正在重跑的那次搜索，候选来自固定清单，没有规划智能体、单题权重和 playbook。它不是本文档定义的方法，让它跑完，结果作为“固定清单版”的参考。

## 5. Frontier-Eng（工程和科学优化题）上怎么做

Frontier-Eng 上一道题要做很多步，所以这里的主要做法是在解一道题的过程中边跑边长图（单题突破），再带着 playbook 去解别的题（迁移）。之前的设置里模型没有任何工具、看不到失败原因，这一版先把它改成真正的智能体任务。

### 5.1 固定的环境

- 模型：本地 gpt-oss-120b，智能体和规划智能体都用它。
- 题目：已选出的可用题及其训练、留出、测试划分，沿用。
- 分数：评测器给的原始分；跨题比较时用“(最好分 − 起始分) / (该题已知最好分 − 起始分)”。
- 一“步”指产生并正式评测一个候选程序。

### 5.2 工具

| 工具 | 作用 |
| --- | --- |
| 列出和读取任务文件 | 查题目说明、约束、参考数据，按需读，不再每步全部塞进提示词 |
| 本地试跑 | 在短时限内运行候选程序，返回是否跑完、耗时、输出和报错；不返回分数 |
| 正式评测 | 返回是否可行、分数、评测器的完整输出（超时、违反哪条约束、报错内容）、耗时 |
| 查看历史 | 之前若干次尝试的改动摘要、结果和失败原因 |
| 记笔记 | 写入和读取一段跨步骤保留的笔记（试过的思路、得到的结论） |

每一步的评测器完整输出都要存进日志，这是逐步记录和症状统计的来源。

### 5.3 图

- **基础图**：循环执行三个节点：技能节点“在当前最好的程序上改进”（能看到题目、当前最好的程序和分数、最近 3 次尝试及其失败原因，可以读任务文件）→ 工具节点“正式评测”→ 检查节点“更好就替换”。
- **可以长出的东西**举例：提交前先本地试跑并计时；提交前对照约束自查；连续多步没有改进时走一条“总结已试思路、换一种做法”的分支；先做小规模试验再写完整程序；失败后先分析原因再改。这些只是例子，实际候选由规划智能体按症状派生。
- **三类改动方面在这里的含义**：A 用哪些工具、按什么顺序串成链；B 每步允许几次工具调用、试跑的时限、停滞几步算停滞；C 技能的提示词、新增的检查、采样设置。

### 5.4 初始症状类别

超时；违反约束（按评测器输出细分）；程序崩溃；可行但比当前最好的差；停滞（连续 10 步没有改进）；重复（和之前的候选几乎相同）。

### 5.5 两个阶段

**阶段一：单题突破（R2a、单题内的 R2b、R2c、R3、R4）**

在 4 道训练题上依次进行，每道来自不同类别：全息多焦点、四足步态、PID 调参、车间调度 abz。选它们是因为已有不带工具的结果可作参考，而且各自的难点不同。

1. 用基础图先跑 10 步。
2. 诊断：统计这 10 步里各类症状的比例，按 2.3 计算权重。
3. 规划智能体派生 3 个候选；playbook 有匹配记录时加第 4 个。
4. 每个候选和“不改”的对照，从同一个状态（当前最好的程序、历史、笔记）出发，各跑 10 步。
5. 取舍：先比这 10 步里最好分的提高；如果谁都没有提高，就比加权的症状比例谁降得多。最好的候选必须好于对照才接受。
6. 下一轮从所有分支里找到的最好程序继续（好的答案不丢），图用接受后的版本。
7. 写入 playbook。最多 6 轮。

做完一道题再做下一道，后面的题可以用前面的题留下的 playbook。所以 playbook 从第二道题起就在用。

**阶段二：迁移（R4、R3）**

在 4 道留出题上，每道跑两遍：一遍从空的 playbook 开始，一遍带着阶段一得到的 playbook；流程和阶段一相同，每遍最多 5 轮。比较前 30 步的症状比例、第一次改进出现在第几步、第 30 步和第 60 步时的最好分，以及 playbook 候选被接受的比例。

### 5.6 已知的测量问题

同一方法两次完整运行的最终分平均相差 0.32，所以这里的取舍主要靠逐步记录（10 步里的症状比例和改进情况），不靠比较两次完整运行。10 步的窗口仍然有运气成分，报告里要给出每次取舍时各分支的原始数字，便于判断哪些接受是稳的。

## 6. 核对表

每条要求都对应到了具体的做法和报告里要出现的内容。执行者的报告必须包含最后一列，否则无法确认该要求被落实。

| 要求 | 在哪里落实 | 报告里必须出现 |
| --- | --- | --- |
| R1 图由工具、技能、检查节点组成 | 2.1；τ² 见 4.2；Frontier-Eng 见 5.2、5.3 | 每张最终的图的完整文本，标出每个节点的类型和它能用的工具 |
| R2a 串行生长，已接受的部分不动 | 2.2 第 6 步；2.4 最后两条 | 每一轮接受了什么；一项自动检查，确认已冻结的节点没有被后续轮次改动 |
| R2b 跨题目的权重 | 2.3；τ² 阶段一 | 每一轮各任务的权重，以及加权和不加权的结果 |
| R2b 单题内的难点权重 | 2.3；Frontier-Eng 阶段一；τ² 阶段二 | 每一轮各症状的出现比例、未解决轮数和权重 |
| R2c 规划智能体按场景派生 | 2.4 | 每一轮规划智能体的输入摘要和它输出的 3 个候选原文 |
| R2c 候选改动的方面不同 | 2.4 | 每个候选标注 A、B 或 C；同一轮里三类的分布 |
| R2c 候选可以不是原子改动 | 2.4 | 每个候选改了几处；一次改多处或换整条工具链的候选占多少 |
| R2c 多步生长 | 2.2 第 7 步 | 每道题或每个阶段实际进行了几轮 |
| R3 playbook 记录、合并、排序 | 3.1、3.2 | playbook 全文；合并了哪些记录及理由；每个症状下的排名 |
| R3 playbook 被使用 | 3.3；Frontier-Eng 从第二道题起；τ² 阶段二、三 | playbook 候选参加了几次试跑、被接受几次，对比新派生候选 |
| R4 单题突破 | Frontier-Eng 阶段一；τ² 阶段二 | 每道题逐轮的最好分或成功率，对比生长之前 |
| R4 迁移性 | Frontier-Eng 阶段二；τ² 阶段三 | 带和不带 playbook 的对比；最终的图在没见过的任务上的结果 |
| R5 不设预算、只记录 | 2.5 | 每一轮每个候选的 token、调用次数、耗时；没有因预算而停止的情况 |
| R6 工具型任务、含科学问题 | τ² 的 15 个业务接口；Frontier-Eng 的工程和科学优化题 | 每一步实际调用了哪些工具的统计 |

两处是我在要求之外加的，目的是让取舍有依据，不是预算限制：每一轮带一个“不改”的对照；τ² 阶段一要求候选在留出任务上不低于当前的图。如果负责人认为不需要，可以去掉。

## 7. 给 coding agent 的指令：τ²-bench

这份指令在第 8 节的核心代码写好、并且正在重跑的固定清单搜索结束之后发。它复用同一套回合、权重、规划智能体和 playbook。

```text
tau2 retail with the new method. The fixed-library search that is running now
is not this method: let it finish and keep its result as the "fixed library"
reference. Then do the following with the shared package (round loop, weights,
planner, playbook) built for Frontier-Eng. The definitions of a round, of
candidates, of the playbook and of usage recording are exactly the same as in
the Frontier-Eng instructions; only the points below are specific to tau2.

FIXED ENVIRONMENT
- Agent: local Qwen3-14B, thinking on, earlier settings.
- User simulator: deepseek-v4-flash. Planner and failure classifier:
  deepseek-v4-flash. The key is read from the environment only, never printed,
  logged or written to a file, and used for nothing else.
- Metric: DB-check success rate. Splits as before: train 30, heldout 30,
  test 40; the remaining 14 tasks are never run.
- No node of any graph, and neither the planner nor the classifier, may see a
  task's expected end state or evaluation criteria. On train tasks they may
  see the conversation and the success/failure flag. Keep the leak test and
  extend it to planner and classifier inputs.

GRAPH
Base graph: a loop of one skill node in which the agent sees the conversation
and the policy and chooses among the 15 domain tools or replies to the user,
until the conversation ends.
What a candidate may add: tool nodes (the program itself calls read-only tools
or calculate at some point and puts the result in context; the program never
calls a tool that changes the database on its own); skill nodes (an extra
model call, for example checking a write against the policy, or listing
everything the user asked for); check nodes and branches (for example a
different path when the proposed call is a return or an exchange); parameters
(which tools the agent can see in which phase, how many revisions a check may
demand, whether an action is sampled several times and voted).
Aspects here: A = program-called tools and which tools are visible when;
B = number of checks, retries, samples, when to transfer to a human;
C = prompts of new skills, trigger conditions and order of checks.

Initial symptom categories: missed part of the request; acted without
confirmation; wrong item or variant; wrong tool or target; gave up or
transferred; policy violation; other. The classifier reads failed train
conversations only.

STAGE 1: growth over a set of tasks
1. Run the current graph on the 30 train tasks, 8 trials each.
2. Task weight = 1 / (0.1 + success rate of the task), capped at 5 times the
   mean. Symptom shares are computed with these task weights; symptom weights
   follow f * 2^m as defined.
3. The planner gets the current graph, the top symptoms with 3 example
   conversations each, the tool descriptions, the policy and matching playbook
   entries, and derives 3 candidates (plus the playbook candidate if any).
4. Each candidate runs on the 30 train tasks, 8 trials, same trial seeds as
   the current graph (the current graph is the control).
5. Take the candidate with the largest gain in weighted success. Accept it if
   its weighted train success is above the control and its mean success on the
   30 heldout tasks (8 trials) is not below the current graph's.
6. Write the playbook. At most 6 rounds; stop after 2 rounds in a row with no
   acceptance.

STAGE 2: single-task breakthrough
1. Take the 6 train tasks on which the final stage-1 graph does worst (ties by
   task id).
2. For each task separately, starting from the final stage-1 graph: the
   planner sees only this task's failed conversations; symptom weights are
   computed within this task; each candidate and the control run 16 trials on
   this task; at most 3 rounds. The playbook from stage 1 and from earlier
   tasks is in use.
3. Afterwards compare the task's success rate before and after growth on 16
   fresh trial seeds.

STAGE 3: transfer
1. The final stage-1 graph, unchanged, on the 40 test tasks, 8 trials, next to
   the base graph and the hand-written H4 on the same trial seeds and the same
   simulator (rerun those two if their test runs used the old simulator).
2. Airline domain: set it up, run the base graph on 20 airline tasks x 4
   trials, then one round in which the top playbook entries from retail and 3
   freshly derived candidates are all tried against the control. Report which
   are accepted. If the airline domain cannot be set up without a new service
   or key, stop and tell me.

REPORT after each stage
- Stage 1, per round: task weights; symptom shares, unresolved counts and
  weights; the planner's candidates verbatim with aspect A/B/C and number of
  changes; per candidate: weighted and unweighted train success, heldout
  success, tokens and calls per conversation; the decision.
- The final graph as text with node types and allowed tools; which tools the
  program and the agent actually called and how often.
- Stage 2, per task: the rounds as above; success before and after on fresh
  seeds (out of 16).
- Stage 3: test success with paired per-task differences against the base
  graph and H4 (two-sided 90% interval, win/tie/loss); the airline round.
- The whole playbook, merges and reasons, ranking per symptom, how often a
  playbook candidate was tried and accepted compared with fresh candidates.
- A check that no frozen node was changed by a later round.
- The R1..R6 table as in the Frontier-Eng report.
- Simulator and planner calls and tokens; GPU-hours. Every number marked run
  or inferred.

RULES
No budget limit and no matching of cost against baselines; record usage only.
At most 6 jobs and 6 GPUs in total for my account at any moment; check squeue
before every submission. Do not change tau2's evaluation, simulator prompt or
step limit. Record deviations in docs/IMPLEMENTATION_NOTES_tau.md. No
credentials other than the one key I set. If something in these instructions
cannot be done as written, tell me what and why instead of substituting
something else.
```

## 8. 给 coding agent 的指令：Frontier-Eng

这份指令先发。它包含两个数据集共用的核心代码，以及 Frontier-Eng 的两个阶段。

```text
New direction for the single-agent line. Stop comparing hand-written baselines.
Implement our method and run it. Report once at the end of each stage.

WHAT WE ARE BUILDING
We search over a graph that describes how one agent works on a task.
- Nodes: tool node (the program calls a tool and puts the result in context),
  skill node (one model call with a specific prompt; inside it the model may
  call the tools that node allows), check node (a rule or one model call that
  decides a condition, used for branching).
- Edges: sequence, conditional branch, loop. Nodes carry parameters (allowed
  tools, max tool calls, sampling settings, trigger condition).
- A graph is saved as a readable structured file together with every prompt it
  uses, and can be run unchanged on another task.

ONE ROUND (the same on every dataset)
1. Observe: run the current graph and collect per-step records.
2. Diagnose: assign failures to symptom categories and update weights.
   Weight of category c = f * 2^m, where f is the share of the latest window
   showing c, and m is the number of earlier rounds in which a branch aimed at
   c was tried and f did not fall by at least 30% (m capped at 3).
3. Derive: a planner agent (a model call) receives the current graph, the
   symptoms sorted by weight with examples, the tool list, and matching
   playbook entries. It returns 3 candidates. Rules for candidates:
   - decided by the planner for this situation, never drawn from a fixed list;
   - each has a main aspect: A = which tools or which tool chain; B = tool-call
     budget and allocation (calls per step, trial time limits, when to stop);
     C = other details (skill prompts, added checks, order, sampling). The
     three candidates take A, B and C, one each; the planner may replace one
     aspect with another if it explains why, but never three of the same;
   - a candidate need not be a single atomic edit: it may change several
     things at once or swap in a whole different tool chain;
   - at least 2 of the 3 target one of the two highest-weight symptoms;
   - each states: target symptom, aspect, why it might help, the exact graph
     change, and the full text of any new prompt;
   - it may only add around accepted parts (insert nodes, add a conditional
     branch, add a loop, set parameters of new nodes). It may not delete or
     rewrite frozen nodes; to bypass one it adds a branch for a symptom.
   If a candidate is not a legal graph, ask the planner to fix it once, then
   drop it and log that.
   If the playbook has a matching entry, its top-ranked entry is a 4th
   candidate.
4. Trial: every candidate and a no-change control start from the same state
   and run on the same data for the same length.
5. Select: take the best candidate; accept it only if it beats the control.
6. Freeze the accepted branch. Write every candidate tried, winner or loser,
   to the playbook.
7. Repeat. At most 6 rounds; stop after 2 rounds in a row with no acceptance.

PLAYBOOK
Entry: symptom (category, one-line description, how to detect it from
records); branch (graph change in a form that can be applied directly, new
prompt text, aspect A/B/C); evidence (one row per trial: task, round,
candidate result, control result, win or loss); counts (tries, wins, mean
effect, number of distinct tasks); status (unverified or general).
- Merge entries with the same symptom category and the same branch structure.
  After each task, ask the planner to group entries that are the same idea in
  different wording; save the grouping and its reasons.
- Rank within a symptom by (wins + 1) / (tries + 2) * mean effect.
- General = won on at least 2 different tasks with win rate at least 0.5.
- A playbook branch is never installed without a trial: it enters as the 4th
  candidate and must beat the control like any other. The planner sees
  matching entries, including failed ones, when it derives new candidates.

USAGE
Record tokens, model calls, tool calls and wall time per candidate, per round
and per task. No budget limit and no matching against baselines. The only
hard limit is 30 tool calls inside one step, to stop runaway loops.

Put the round loop, weights, planner interface, candidate validation,
playbook store and reporting in one shared package used by both Frontier-Eng
and tau2. Unit-test it with a fake model: frozen nodes are never modified by
later rounds; a rejected round leaves the graph unchanged; the weight formula;
playbook merge and ranking; a graph file runs unchanged on a second task.

FRONTIER-ENG SETUP
Model: local gpt-oss-120b for the agent and the planner, same sampling as
before. Tasks and splits as already fixed. One step = one candidate program
produced and formally evaluated.

Tools for the agent:
- list_task_files, read_task_file: task statement, constraints, reference
  data, read on demand (the English version only; do not paste both languages
  into every prompt);
- try_run(candidate, time_limit): run the candidate locally for a short time;
  returns finished or not, wall time, stdout and stderr tail; no score;
- evaluate(candidate): the formal evaluation; returns feasible or not, score,
  the evaluator's full output (timeout, which constraint was violated, error
  text) and wall time;
- history(n): summaries of earlier attempts, their results and failure reasons;
- notes_read, notes_write: a small notebook kept across steps.
Save the evaluator's full output for every step in the logs.

Base graph: loop of [skill "improve the current best": sees the task, the
current best program and score, the last 3 attempts with their failure
reasons; may read task files; returns a full candidate] -> [tool evaluate]
-> [check: replace the best if better].

Initial symptom categories: timeout; constraint violation (sub-typed by the
evaluator output); crash; feasible but worse than the best; stagnation (10
steps in a row without improvement); duplicate (nearly identical to an
earlier candidate). The planner may add a category if it gives a rule or a
classification prompt that detects it from the records.

STAGE 1: single-task breakthrough, 4 train tasks, one after another, in this
order: holographic_multifocus, QuadrupedGait, PIDTuning, abz.
Per task:
1. 10 steps with the base graph.
2. Diagnose from the latest 10 steps of the main line.
3. Planner derives 3 candidates (+ the playbook candidate if any).
4. Each candidate and the no-change control start from the same snapshot
   (best program, history, notes) and run 10 steps. Run the arms in parallel.
5. Select by the gain in best score within the 10 steps. If no arm improved
   the best score, select by the weighted symptom rate (sum over categories of
   weight * share), lower is better. Accept only if better than the control
   on the deciding measure.
6. The main line continues from the best program found in ANY arm (a good
   answer is never thrown away) with the accepted graph.
7. Write the playbook. At most 6 rounds.
The playbook carries over from task to task, so from the second task on it is
in use.

STAGE 2: transfer, 4 heldout tasks from different categories. Each is run
twice: once starting with an empty playbook, once with the playbook from
stage 1. Same procedure as stage 1, at most 5 rounds (10 base steps + 5 rounds of 10 = 60 main-line steps).

REPORT after stage 1, and again after stage 2
- Per task and round: symptom shares, unresolved counts and weights; the
  planner's 3 candidates verbatim with aspect A/B/C and the number of changes
  in each; raw numbers of every arm (best score before and after, symptom
  shares, steps, tokens, tool calls, wall time); the decision.
- Per task: best score after each round next to the starting score, with the
  earlier no-tool chain results (both seeds, 100 evaluations) as a reference
  only; the final graph as text with node types and allowed tools; which tools
  were actually called and how often.
- The whole playbook; merges and their reasons; ranking per symptom; how many
  times a playbook candidate was tried and accepted compared with freshly
  derived candidates.
- Stage 2: with and without playbook, per task: symptom shares in the first 30
  steps, the step of the first improvement, best score at 30 and 60 steps.
- A check that no frozen node was changed by a later round.
- A table R1..R6 (graph of tool/skill/check nodes; serial growth with frozen
  parts; weights across tasks and within a task; planner-derived candidates
  with different aspects, non-atomic allowed, several rounds; playbook written,
  merged, ranked and used; single-task breakthrough and transfer; usage
  recorded without limits; real tool use on science tasks) saying where in
  this run each one was exercised, or that it was not.
- GPU-hours. Every number marked run or inferred.

RULES
At most 6 jobs and 6 GPUs in total for my account at any moment, counting
jobs already there; check squeue before every submission. Do not modify any
evaluator. Test tasks are not run. Push the branch and copy results off
scratch after every stage. Record deviations in
docs/IMPLEMENTATION_NOTES_feng.md. Do not look for, read, or reuse any
credentials or keys; if anything needs one, stop and ask me. If something in
these instructions cannot be done as written, tell me what and why instead of
substituting something else.
```
