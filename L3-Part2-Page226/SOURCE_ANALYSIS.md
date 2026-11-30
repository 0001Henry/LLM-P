# GRPO 从题目到梯度：三个开源实现的代码对照

本说明对应 L3 Part 2 第 226 页。本文追踪的是公开训练框架，不是厂商未公开的完整训练工程。链接固定到具体提交，避免后续分支更新改变行号。

| 框架 | 版本与提交 | 在本作业中的用途 |
| --- | --- | --- |
| ms-swift | `v3.12.6` / `8773ecd08ef075a3c9b889ca967cd94e9c308fbd` | 实跑入口；完整追踪；与实际日志核对 |
| TRL | `v0.24.0` / `04fd1203af4fc1e629f58e0ac0d0c5bb95f82a45` | 单机训练结构与组内归一化对照；不单独跑分 |
| verl | `v0.6.1` / `d62da4950573d7a4b7ef2362337952e7ab59e78d` | Ray 调度、rollout worker 与 actor 更新对照；不单独跑分 |

## 1. ms-swift：实际训练走的路径

1. **输入。** [SwiftRLHF](https://github.com/modelscope/ms-swift/blob/8773ecd08ef075a3c9b889ca967cd94e9c308fbd/swift/llm/train/rlhf.py#L22) 复用 SFT 入口的公共模型、模板和数据处理工作，但按 `rlhf_type` 构建不同的训练器。我们的 RL 行只给 `system`、`user` 和单独的 `solution`。答案没有拼进生成提示，`solution` 留给验证器；SFT 则明确包含 `assistant` 参考解法。
2. **采样。** [`_get_train_sampler` 与 `_prepare_inputs`](https://github.com/modelscope/ms-swift/blob/8773ecd08ef075a3c9b889ca967cd94e9c308fbd/swift/trainers/rlhf_trainer/grpo_trainer.py#L161-L223) 重复每道题并在生成周期准备批量；[`_generate_and_score_completions`](https://github.com/modelscope/ms-swift/blob/8773ecd08ef075a3c9b889ca967cd94e9c308fbd/swift/trainers/rlhf_trainer/grpo_trainer.py#L224-L256) 连接生成、编码、打分和优势计算。本实验不开 vLLM，同一 GPU 上轮流生成与更新，新回答由当前训练策略采样。
3. **奖励。** [`_compute_rewards_per_func`](https://github.com/modelscope/ms-swift/blob/8773ecd08ef075a3c9b889ca967cd94e9c308fbd/swift/trainers/rlhf_trainer/grpo_trainer.py#L328-L366) 提取回答文本，把题目原字段打包传给奖励插件。我们的 [`reward.py`](reward.py) 使用 `Decimal` 对比 `####` 后的最终数值；只有唯一合法答案行、数值正确且其后没有其他正文才得 1。推导是否正确不直接参与奖励，没有单独的格式奖金或奖励模型。
4. **优势。** [`_compute_advantages`](https://github.com/modelscope/ms-swift/blob/8773ecd08ef075a3c9b889ca967cd94e9c308fbd/swift/trainers/rlhf_trainer/grpo_trainer.py#L397-L557) 把奖励按同题四份回答分组。`scale_rewards=group` 使用 `Aᵢ=(rᵢ−组均值)/(组样本标准差+0.0001)`。若同题恰有一条正确，以 `[1,0,0,0]` 为例，均值 0.25、样本标准差 0.5，优势约为 `[1.4997,−0.4999,−0.4999,−0.4999]`；四条全对或全错时，四个优势均为零。增加采样不一定增加学习信号，应看有分歧的组，而不只看全局平均奖励。
5. **更新。** [`_compute_loss_and_metrics`](https://github.com/modelscope/ms-swift/blob/8773ecd08ef075a3c9b889ca967cd94e9c308fbd/swift/trainers/rlhf_trainer/grpo_trainer.py#L1073-L1245) 对回答 token 计算 log probability，概率比进入 clipped surrogate，按回答掩码去掉提示及 padding。`loss_type=grpo` 按每条回答的有效 token 数归一后再平均。实验设 `beta=0`，不使用参考模型的 KL 项；组均值替代 critic，不等于所有 GRPO 实现都不需要参考策略。训练器再交给 Transformers 的 `training_step` 和优化器完成反传和更新，只有 LoRA 权重可学习。
6. **回查。** [`GRPOTrainer.log`](https://github.com/modelscope/ms-swift/blob/8773ecd08ef075a3c9b889ca967cd94e9c308fbd/swift/trainers/rlhf_trainer/grpo_trainer.py#L1879-L1926) 会在开启 `log_completions` 时写出回答、奖励与优势。日志文本含 Qwen 的停止标记，实际奖励输入不含；`summarize.py` 删去末尾标记再评分，并按每四条重算优势。日志最后一次重复的记录不算第二批采样。独立评测则统一用贪心生成，不拿在线采样奖励代替测试结果。

## 2. TRL：相同算法，但训练参数不能靠名称猜

在 [GRPOTrainer._prepare_inputs](https://github.com/huggingface/trl/blob/04fd1203af4fc1e629f58e0ac0d0c5bb95f82a45/trl/trainer/grpo_trainer.py#L983) 中，训练端按设置周期获取并缓存生成批次，再取对应部分执行损失。[_generate_and_score_completions](https://github.com/huggingface/trl/blob/04fd1203af4fc1e629f58e0ac0d0c5bb95f82a45/trl/trainer/grpo_trainer.py#L1350) 将结构化提示编码为序列，生成回答后调用奖励函数；它同样会把除提示和回答之外的 dataset 字段传给评分函数。

在[优势计算](https://github.com/huggingface/trl/blob/04fd1203af4fc1e629f58e0ac0d0c5bb95f82a45/trl/trainer/grpo_trainer.py#L1484-L1521)处，先汇集奖励并按题目还原 `[题数, 每题回答数]`，用组均值中心化；按配置才做组级或批级标准差缩放。最后切回本进程的样本。[_compute_loss](https://github.com/huggingface/trl/blob/04fd1203af4fc1e629f58e0ac0d0c5bb95f82a45/trl/trainer/grpo_trainer.py#L1652-L1764) 用当前与旧策略 log probability 的差得到概率比，计算截断目标后掩掉无效 token，然后根据 `loss_type` 选择分母。是否加 KL 由 `beta` 决定。对比两框架时，除了模型和数据，还应逐项核对采样复用次数、优势缩放和损失分母；只写“都用 GRPO”不足以复现。

## 3. verl：把调度、生成和更新拆到不同组件

[RayPPOTrainer.fit](https://github.com/verl-project/verl/blob/d62da4950573d7a4b7ef2362337952e7ab59e78d/verl/trainer/ppo/ray_trainer.py#L956) 是调度主循环。它把输入批次送到 rollout worker 调用 `generate_sequences`，把生成结果并回批次，再调用 `compute_reward`；配置 `GRPO` 后，[`compute_advantage`](https://github.com/verl-project/verl/blob/d62da4950573d7a4b7ef2362337952e7ab59e78d/verl/trainer/ppo/ray_trainer.py#L181) 转给 [`compute_grpo_outcome_advantage`](https://github.com/verl-project/verl/blob/d62da4950573d7a4b7ef2362337952e7ab59e78d/verl/trainer/ppo/core_algos.py#L265-L327)。

verl 的该函数先把逐 token 奖励求和为回答总分，再按样本 `index` 分组。这与 ms-swift 的固定四条 reshape 是同一个统计思想，但分组键不同；对于多 worker 或返回顺序变化的系统，题目 ID 是必须保留的数据。它可关闭按组标准差除法；得到回答级优势后再乘回答 mask，变成可供 actor 使用的 token 级张量。调度器最后发起 [`update_actor`](https://github.com/verl-project/verl/blob/d62da4950573d7a4b7ef2362337952e7ab59e78d/verl/trainer/ppo/ray_trainer.py#L1205-L1218)，可用 [`compute_policy_loss_vanilla`](https://github.com/verl-project/verl/blob/d62da4950573d7a4b7ef2362337952e7ab59e78d/verl/trainer/ppo/core_algos.py#L888) 阅读常见的裁剪损失。这里看到的是开源框架的分布式组织方式，不代表本实验验证了它的吞吐，也不代表某个商业模型按这些文件训练。

## 4. 跨实现核对清单

- **先看数据没有错位：** 题目、参考答案、补全、奖励和优势必须一一对应；不能把四个不同题目的答案放在一组进行比较。
- **再看目标细节：** clipping、方差项、KL、结束与截断掩码，以及按样本还是按 token 归一。这些改动可能改变长短回答的相对权重。[Dr. GRPO 分析](https://arxiv.org/abs/2503.20783v2)
- **最后看测到了什么：** 训练奖励提高可能只是格式更规范或更符合验证器，不等于推导更好。独立题目、逐题转换和成本，是把这些解释分开的依据。[奖励过度优化的研究](https://arxiv.org/abs/2210.10760v1)
