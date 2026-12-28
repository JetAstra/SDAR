<div align="center">

# <picture><source media="(prefers-reduced-motion: reduce)" srcset="./assets/sdar-family.svg"><source media="(prefers-color-scheme: dark)" srcset="./assets/sdar-family-dark.gif"><img src="./assets/sdar-family.gif" alt="SDAR Family" width="860"></picture>

**面向推理、编程与长程智能体的分块扩散语言模型**

[🤗&#8239;模型库](#模型库)&thinsp; [🧩&#8239;技术概览](#技术概览)&thinsp; [🛠️&#8239;训练](#训练)&thinsp; [📊&#8239;评测](#评测)&thinsp; [🔬&#8239;应用案例](#应用案例)
<br>
**SDAR2**&#8239;[主页](https://jetastra.github.io/SDAR2/)·[技术报告]() **SDAR**&#8239;[主页](https://jetastra.github.io/SDAR/)·[技术报告](https://arxiv.org/abs/2510.06303)

[English](./README.md) | **简体中文**

</div>

<a name="最新动态"></a>

## 最新消息

- `2026/12/28` 🔥 我们推出了 **SDAR2-35B-A3B**，一款面向长程智能体任务的分块扩散语言模型。
- `2025/10/29` 🎉 我们开源了基于 [LLaMA-Factory 的 SDAR 微调代码](./sdar/training/README.md)，提供 4B 和 8B 对话模型的训练示例。
- `2025/10/10` ⚡ [LMDeploy](./sdar/README.md#lmdeploy) 已支持 SDAR 的批量推理与部署。
- `2025/09/09` 🚀 我们发布了块大小为 8、16、32 和 64 的 [SDAR 模型权重](https://huggingface.co/collections/JetLM/sdar)。
- `2025/08/18` 🧪 我们发布了面向科学推理的 [SDAR-30B-A3B-Sci](https://huggingface.co/JetLM/SDAR-30B-A3B-Sci)。

## SDAR2

**SDAR2** 将 [SDAR](./sdar/README.md) 的分块扩散方法应用于**长程智能体任务**。我们基于 Qwen3.6-35B-A3B 的文本主干开发了 **SDAR2-35B-A3B**。该模型采用混合专家（MoE）架构，共有 **35B** 参数，处理每个 token 时仅激活其中的 **3B**。模型支持 **256K 上下文窗口**，以 **32 个 token** 为一块，在块内并行预测。

<!--
### 核心亮点

- 🏆 **[出色的智能体能力](#模型性能)。** SDAR2-35B-A3B 在六项智能体基准上均超过五个对比模型，平均得分达到 **72.3%**，较 Qwen3.6-35B-A3B 高出 **7.1 个百分点**。
- 🚀 **[高效的并行解码](#解码效率)。** 在单张 NVIDIA H200 上，SDAR2-35B-A3B 的 Fast 模式在 BFCL-v4 上达到 **490.6 tokens/s**，在 MATH-500 上达到 **697.3 tokens/s**，分别为同一模型顺序解码吞吐量的 **1.91 倍**和 **1.55 倍**。
- 🧩 **[SDAR2 Attention](#sdar2-attention)。** 我们扩展了 Gated DeltaNet，使其支持块内双向去噪，同时保留预训练模型的投影参数、门控机制与块间因果依赖。
- ⚡ **[无需额外验证的并行采样](#verifier-free-parallel-sampling)。** 轻量级因果采样器捕捉并行预测的 token 之间的依赖关系，让模型通过一次主干前向计算生成多个 token。
- 🛠️ **[面向智能体的后训练](#agentic-post-training)。** 我们结合逐轮纠错、领域专家训练与多教师在线策略蒸馏，提升模型的长程推理与执行错误恢复能力。
- 🔬 **[科学发现](#科学发现)与[具身智能](#具身智能)。** SDAR2 结合文献检索与量子化学计算，追踪了不对称羟醛反应的路径。SDAR2-VLA 则控制真实机器人完成了印制电路板（PCB）装配。
-->

<p align="center">
  <a href="./assets/sdar2/benchmarks.png"><img src="./assets/sdar2/benchmarks.png" width="100%" alt="SDAR2-35B-A3B 与五个对比模型在 SWE-bench Verified、GAIA、BFCL-v4、QwenClaw、ChemBench、LiveCodeBench v6、IFBench 和 AIME 2026 上的表现"></a>
</p>

<a name="模型列表"></a>

## 模型库

### SDAR2 系列

| 模型名称 | 基座 | 架构 | 总参数量 | 激活参数量 | Hugging Face |
| --- | --- | :---: | :---: | :---: | :---: |
| **[SDAR2-35B-A3B](#sdar2)** | Qwen3.6-35B-A3B | MoE | 35B | 3B | [🤗 下载](https://huggingface.co/JetLM/SDAR2-35B-A3B) |

<a name="sdar"></a>
<a name="sdar-系列"></a>

<details>
<summary><strong>SDAR 系列</strong></summary>

[模型介绍](./sdar/README.md) · [训练](./sdar/training/README.md) · [推理](./sdar/README.md#inference) · [评测](./sdar/evaluation/README.md)

| 模型名称 | 基座 | 架构 | 总参数量 | 激活参数量 | Hugging Face |
| --- | --- | :---: | :---: | :---: | :---: |
| SDAR-1.7B-Chat | Qwen3-1.7B | 稠密 | 1.7B | 1.7B | [🤗 下载](https://huggingface.co/JetLM/SDAR-1.7B-Chat) |
| SDAR-4B-Chat | Qwen3-4B | 稠密 | 4B | 4B | [🤗 下载](https://huggingface.co/JetLM/SDAR-4B-Chat) |
| SDAR-8B-Chat | Qwen3-8B | 稠密 | 8B | 8B | [🤗 下载](https://huggingface.co/JetLM/SDAR-8B-Chat) |
| SDAR-30B-A3B-Chat | Qwen3-30B-A3B | MoE | 30B | 3B | [🤗 下载](https://huggingface.co/JetLM/SDAR-30B-A3B-Chat) |
| SDAR-30B-A3B-Sci | Qwen3-30B-A3B | MoE | 30B | 3B | [🤗 下载](https://huggingface.co/JetLM/SDAR-30B-A3B-Sci) |

**SDAR** 的四款对话模型和一款科学推理模型默认块大小为 4。其他块大小的权重见[模型合集](https://huggingface.co/collections/JetLM/sdar)。

</details>

## 技术概览

<a name="sdar2-模型架构"></a>
<a name="模型架构"></a>

### SDAR2 Attention

SDAR2 对 Qwen3.6 的混合架构进行了改造，使其支持分块扩散。**SDAR2 Attention** 将 Gated DeltaNet 的因果递推改写为门控衰减核，复用预训练主干模型的投影和门控参数，使信息**在块内双向流动，在块间保持因果性**。

[![混合主干架构、Gated DeltaNet 的改造方式与分块扩散注意力掩码](./assets/sdar2/architecture.png)](./assets/sdar2/architecture.png)

<a name="高效采样"></a>
<a name="verifier-free-parallel-sampling"></a>

### Causal Residual Decoding (CRD)

**因果残差解码（CRD）** 将并行预测与因果采样分开。主干模型并行预测块内全部 32 个位置的 token 概率分布，轻量级因果采样器则根据已采样的 token 逐步修正下一位置的预测。

风险感知解码策略决定每轮接受多少个 token，以及何时再次运行主干模型。借助这一策略，SDAR2 **每次主干前向计算最多可生成 32 个 token，无需自回归验证**。

[![示例中，因果采样器将生成四个 token 所需的主干前向计算从三次减少到一次](./assets/sdar2/causal-sampler.png)](./assets/sdar2/causal-sampler.png)

<a name="智能体后训练"></a>

### Agentic Post-Training

SDAR2 采用六阶段训练流程，让自回归模型逐步适应分块扩散，将块大小从 **4 个 token 扩展到 32 个**，并将上下文窗口从 **64K 扩展到 256K**。

我们提出了**轨迹修复微调**（Trajectory Repair Fine-Tuning，TRFT）。教师模型回顾成功和失败轨迹中的错误，示范如何避免这些错误，或在出错后根据反馈调整行动。我们用经过验证的示范训练智能体。与此同时，我们通过强化学习分别训练数学和代码专家模型，再通过**多教师在线策略蒸馏**（Multi-Teacher On-Policy Distillation，MOPD）将两者的能力迁移到共享模型中。

[![六阶段训练流程涵盖分块适配、上下文扩展、领域专家训练与多教师蒸馏](./assets/sdar2/post-training.png)](./assets/sdar2/post-training.png)

## 训练

🚧 即将开放

## 评测

🚧 即将开放

<a name="sdar2-实验结果"></a>

## 实验结果

### 模型性能

我们在 7 项通用基准和 6 项智能体基准上对比了 **SDAR2-35B-A3B**、3 款扩散模型和 2 款自回归模型。我们还在自建的 ChemBench 基准上评测了 SDAR2 提出反应机理假设和预测过渡态的能力。

[![六款模型在七项通用基准、六项智能体基准及 ChemBench 上的得分](./assets/sdar2/table1-benchmarks.png)](./assets/sdar2/table1-benchmarks.png)

<!--
### 解码效率

我们在单张 NVIDIA H200 上测量**单请求纯解码吞吐量**（BF16，TP=1，批大小为 1），不计入提示词处理和工具执行时间。

[![四项基准上的单请求解码吞吐量、每轮解码生成的 token 数和每轮预估耗时](./assets/sdar2/decoding-efficiency.png)](./assets/sdar2/decoding-efficiency.png)

[![四个对比系统与 SDAR2 三种解码策略在 SWE-bench Verified、BFCL-v4、GPQA Diamond 和 MATH-500 上的单请求解码吞吐量](./assets/sdar2/table3-throughput.png)](./assets/sdar2/table3-throughput.png)

*表中列出每秒生成的 token 数。括号内的数值表示主干模型每次前向计算或每轮草拟与验证平均生成多少个 token。浅绿色底纹标出 SDAR2 的默认解码策略 Balanced。*
-->

## 应用案例

<a name="科学发现"></a>

### 计算化学

在不对称羟醛加成反应中，碳碳键的形成和质子转移是否发生在同一步？为回答这个问题，SDAR2 从反应物和产物的几何结构出发，利用密度泛函理论计算定位了候选过渡态。

[![化学智能体分析分子结构、检索文献、提出假设，通过计算检验假设并复核证据](./assets/sdar2/chemistry.png)](./assets/sdar2/chemistry.png)

反向计算提前终止后，SDAR2 改用另一种数值方法，从过渡态出发追踪到反应物和产物两端。计算结果显示，在过渡态，碳碳键的形成比质子转移更为充分，支持**协同但不同步的反应机理**。

![SDAR2 依次演示热重排、开环反应、不对称羟醛加成和镍催化偶联位点选择性四个计算化学案例。](./assets/sdar2/chemistry-demo.webp)

<a name="视觉-语言-动作模型"></a>
<a name="具身智能"></a>

### 机器人应用

我们将 SDAR2 用于印制电路板（PCB）装配。**SDAR2-VLA** 根据两帧 RGB 图像、任务指令和机器人当前状态，预测接下来 50 毫秒内机械臂末端执行器的位移、旋转量和夹爪的目标闭合程度。

[![SDAR2-VLA 根据两帧 RGB 图像、任务指令和机器人状态，生成电路板装配所需的平移、旋转和夹爪控制指令](./assets/sdar2/vla-actions.png)](./assets/sdar2/vla-actions.png)

我们对 SDAR2 和 Qwen3.6-35B-A3B 均进行了 LoRA 微调。在真实机器人装配实验中，**SDAR2 的装配成功率为 37.5%**，**Qwen3.6-35B-A3B 为 25.0%**。使用 SDAR2 后，每次试验的平均耗时从 8 分 43 秒缩短至 4 分 22 秒，减少了 **49.9%**。下方以 8 倍速同步回放两个模型各自的一次装配试验。

![电路板装配对比，左侧由 SDAR2 控制，右侧由自回归模型控制。](./assets/sdar2/pcb-assembly-demo.webp)

## 许可证

除非另有说明，本仓库代码采用 [MIT 许可证](./LICENSE)。第三方组件遵循各自的开源许可证。

模型权重的许可条款请参阅各模型仓库中的许可证说明。

## 引用

如果我们的工作对你的研究有所帮助，欢迎引用相应的技术报告。

<!-- SDAR2 的正式 BibTeX 条目发布后，放在下方代码块中的 SDAR-VL 条目之前。 -->

```bibtex
@article{cheng2025sdarvl,
  title   = {{SDAR-VL}: Stable and Efficient Block-wise Diffusion for Vision-Language Understanding},
  author  = {Cheng, Shuang and Jiang, Yuhua and Zhou, Zineng and Liu, Dawei and
             Wang, Tao and Zhang, Linfeng and Qi, Biqing and Zhou, Bowen},
  journal = {arXiv preprint arXiv:2512.14068},
  year    = {2025},
  url     = {https://arxiv.org/abs/2512.14068}
}

@article{cheng2025sdar,
  title   = {{SDAR}: A Synergistic Diffusion-AutoRegression Paradigm for Scalable Sequence Generation},
  author  = {Cheng, Shuang and Bian, Yihan and Liu, Dawei and Zhang, Linfeng and
             Yao, Qian and Tian, Zhongbo and Wang, Wenhai and Guo, Qipeng and
             Chen, Kai and Qi, Biqing and Zhou, Bowen},
  journal = {arXiv preprint arXiv:2510.06303},
  year    = {2025},
  url     = {https://arxiv.org/abs/2510.06303}
}
```

## 致谢

感谢 [Qwen](https://github.com/QwenLM) 团队及 SDAR 系列的所有贡献者。也感谢 [Megatron-Core](https://github.com/NVIDIA/Megatron-LM)、[ms-swift](https://github.com/modelscope/ms-swift)、[MCore-Bridge](https://github.com/modelscope/mcore-bridge)、[SGLang](https://github.com/sgl-project/sglang)、[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 和 [OpenCompass](https://github.com/open-compass/opencompass) 团队开源项目代码。

## 联系我们

技术问题请通过 [GitHub Issues](https://github.com/JetAstra/SDAR/issues) 反馈。

学术交流与合作请联系 [Shuang Cheng](mailto:chengshuang@pjlab.org.cn) 或 [Biqing Qi](mailto:qibiqing@pjlab.org.cn)。
