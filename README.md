<div align="center">

# <picture><source media="(prefers-reduced-motion: reduce)" srcset="./assets/sdar-family.svg"><source media="(prefers-color-scheme: dark)" srcset="./assets/sdar-family-dark.gif"><img src="./assets/sdar-family.gif" alt="SDAR Family" width="860"></picture>

**Open Block Diffusion Language Models for Reasoning, Coding, and Long-Horizon Agents**

[🤗&#8239;Model&nbsp;Zoo](#model-zoo)&nbsp; [🧩&#8239;Technical&nbsp;Overview](#technical-overview)&nbsp; [🛠️&#8239;Training](#training)&nbsp; [📊&#8239;Evaluation](#evaluation)&nbsp; [🔬&#8239;Application&nbsp;Cases](#application-cases)
<br>
**SDAR2**&nbsp;&nbsp;[Website](https://jetastra.github.io/SDAR2/)&nbsp;·&nbsp;[Technical&nbsp;Report]()　 **SDAR**&nbsp;&nbsp;[Website](https://jetastra.github.io/SDAR/)&nbsp;·&nbsp;[Technical&nbsp;Report](https://arxiv.org/abs/2510.06303)

**English** | [简体中文](./README_zh.md)

</div>

<a name="-news"></a>

## News

- `2026/12/28` 🔥 We introduce **SDAR2-35B-A3B**, a block diffusion language model for long-horizon agents.
- `2025/10/29` 🎉 We released the [LLaMA-Factory fine-tuning code](./sdar/training/README.md) for SDAR, with examples for the 4B and 8B chat models.
- `2025/10/10` ⚡ [LMDeploy](./sdar/README.md#lmdeploy) now supports batch inference and deployment for SDAR.
- `2025/09/09` 🚀 We released [SDAR checkpoints](https://huggingface.co/collections/JetLM/sdar) with block sizes of 8, 16, 32 and 64.
- `2025/08/18` 🧪 We introduced [SDAR-30B-A3B-Sci](https://huggingface.co/JetLM/SDAR-30B-A3B-Sci) for scientific reasoning.

## SDAR2

**SDAR2** extends [SDAR](./sdar/README.md)’s block diffusion approach to **long-horizon agents**. We built **SDAR2-35B-A3B** by adapting the text backbone of Qwen3.6-35B-A3B. This mixture-of-experts (MoE) model activates **3B of its 35B parameters** per token. It supports a **256K context window** and predicts tokens in parallel within **32-token blocks**.

<!--
### Highlights

- 🏆 **[Strong Agentic Performance](#model-performance).** SDAR2-35B-A3B outperforms all five baselines on each of six agent benchmarks. Its average score of **72.3%** is **7.1 percentage points** above Qwen3.6-35B-A3B.
- 🚀 **[High-Speed Decoding](#decoding-efficiency).** On a single NVIDIA H200, SDAR2-35B-A3B in Fast mode reaches **490.6 tokens/s** on BFCL-v4 and **697.3 tokens/s** on MATH-500. That is **1.91×** and **1.55×** the throughput of the same model’s sequential decoding baseline, respectively.
- 🧩 **[SDAR2 Attention](#sdar2-attention).** We extend Gated DeltaNet to support bidirectional denoising within each block while preserving pretrained projections, gates, and causal dependencies across blocks.
- ⚡ **[Verifier-Free Parallel Sampling](#verifier-free-parallel-sampling).** A lightweight causal sampler captures dependencies among tokens predicted in parallel, enabling the model to generate multiple tokens in one backbone pass without additional verification.
- 🛠️ **[Agentic Post-Training](#agentic-post-training).** We combine turn-level correction, domain-specialized training, and multi-teacher on-policy distillation to improve long-horizon reasoning and recovery from execution errors.
- 🔬 **[Scientific Discovery](#scientific-discovery) and [Embodied AI](#embodied-ai).** SDAR2 combined literature search and quantum chemistry calculations to trace the pathway of an asymmetric aldol reaction. SDAR2-VLA guided a robot in assembling a printed circuit board (PCB).
-->

<p align="center">
  <a href="./assets/sdar2/benchmarks.png"><img src="./assets/sdar2/benchmarks.png" width="100%" alt="SDAR2-35B-A3B and five baselines on SWE-bench Verified, GAIA, BFCL-v4, QwenClaw, ChemBench, LiveCodeBench v6, IFBench, and AIME 2026"></a>
</p>

<a name="-model-zoo"></a>

## Model Zoo

### SDAR2 Models

| Model | Backbone | Type | Total params | Active params | Hugging Face |
| --- | --- | :---: | :---: | :---: | :---: |
| **[SDAR2-35B-A3B](#sdar2)** | Qwen3.6-35B-A3B | MoE | 35B | 3B | [🤗 Download](https://huggingface.co/JetLM/SDAR2-35B-A3B) |

<a name="sdar"></a>
<a name="sdar-models"></a>

<details>
<summary><strong>SDAR Models</strong></summary>

[Introduction](./sdar/README.md) · [Training](./sdar/training/README.md) · [Inference](./sdar/README.md#inference) · [Evaluation](./sdar/evaluation/README.md)

| Model | Backbone | Type | Total params | Active params | Hugging Face |
| --- | --- | :---: | :---: | :---: | :---: |
| SDAR-1.7B-Chat | Qwen3-1.7B | Dense | 1.7B | 1.7B | [🤗 Download](https://huggingface.co/JetLM/SDAR-1.7B-Chat) |
| SDAR-4B-Chat | Qwen3-4B | Dense | 4B | 4B | [🤗 Download](https://huggingface.co/JetLM/SDAR-4B-Chat) |
| SDAR-8B-Chat | Qwen3-8B | Dense | 8B | 8B | [🤗 Download](https://huggingface.co/JetLM/SDAR-8B-Chat) |
| SDAR-30B-A3B-Chat | Qwen3-30B-A3B | MoE | 30B | 3B | [🤗 Download](https://huggingface.co/JetLM/SDAR-30B-A3B-Chat) |
| SDAR-30B-A3B-Sci | Qwen3-30B-A3B | MoE | 30B | 3B | [🤗 Download](https://huggingface.co/JetLM/SDAR-30B-A3B-Sci) |

**SDAR** uses a default block size of 4 for its four chat models and one scientific reasoning model. See the [SDAR collection](https://huggingface.co/collections/JetLM/sdar) for other block sizes.

</details>

## Technical Overview

<a name="sdar2-architecture"></a>
<a name="model-architecture"></a>

### SDAR2 Attention

SDAR2 adapts the hybrid architecture of Qwen3.6 to block diffusion. **SDAR2 Attention** reformulates the causal recurrence of Gated DeltaNet as a gated decay kernel, enabling **bidirectional attention within each block while preserving causality across blocks**. It reuses the pretrained projections and gates of the original backbone.

[![The hybrid backbone, Gated DeltaNet conversion, and block diffusion attention mask](./assets/sdar2/architecture.png)](./assets/sdar2/architecture.png)

<a name="efficient-sampling"></a>
<a name="verifier-free-parallel-sampling"></a>

### Causal Residual Decoding (CRD)

**Causal Residual Decoding (CRD)** separates parallel prediction from causal sampling. The backbone predicts distributions for all 32 positions in parallel, while a lightweight causal sampler refines each subsequent prediction based on previously sampled tokens.

A risk-aware decoding policy determines how many tokens to commit before refreshing the backbone, enabling SDAR2 to generate **up to 32 tokens per backbone pass without autoregressive verification**.

[![An example in which the causal sampler generates four tokens in one backbone pass instead of three passes](./assets/sdar2/causal-sampler.png)](./assets/sdar2/causal-sampler.png)

### Agentic Post-Training

SDAR2 follows a six-stage training recipe that progressively adapts an autoregressive model to block diffusion, scales the block size from **4 to 32 tokens**, and extends the context window from **64K to 256K**.

We introduce **Trajectory Repair Fine-Tuning (TRFT)** to teach agents how to avoid and recover from mistakes through verified teacher demonstrations from both successful and failed trajectories. In parallel, we train math and code specialists with reinforcement learning and transfer their capabilities to the shared model through **Multi-Teacher On-Policy Distillation (MOPD)**.

[![Six training stages from block adaptation and context extension to domain specialization and multi-teacher distillation](./assets/sdar2/post-training.png)](./assets/sdar2/post-training.png)

## Training

🚧 Coming Soon

## Evaluation

🚧 Coming Soon

<a name="sdar2-experimental-results"></a>

## Experimental Results

### Model Performance

We compare **SDAR2-35B-A3B** with three diffusion models and two autoregressive models on seven general and six agent benchmarks. We also evaluate SDAR2 on ChemBench, a benchmark we developed to test how well agents propose reaction mechanisms and predict transition states.

[![Scores for six models on seven general benchmarks, six agent benchmarks, and ChemBench](./assets/sdar2/table1-benchmarks.png)](./assets/sdar2/table1-benchmarks.png)

<!--
### Decoding Efficiency

We measured **single-stream decoding throughput** on one NVIDIA H200 (BF16, TP=1, batch size 1), excluding prompt processing and tool execution.

[![Single-stream decoding throughput, tokens per cycle, and estimated cycle time across four benchmarks](./assets/sdar2/decoding-efficiency.png)](./assets/sdar2/decoding-efficiency.png)

[![Single-stream throughput for four baseline systems and three SDAR2 decoding policies on SWE-bench Verified, BFCL-v4, GPQA Diamond, and MATH-500](./assets/sdar2/table3-throughput.png)](./assets/sdar2/table3-throughput.png)

*The table reports tokens per second. Values in parentheses show tokens per backbone pass or draft-and-verify cycle. The shaded row marks SDAR2’s default policy, Balanced.*
-->

<a name="applications"></a>

## Application Cases

<a name="scientific-discovery"></a>

### Computational Chemistry

SDAR2 tested whether C–C bond formation and proton transfer occur in a single step during an asymmetric aldol addition. Starting from the reactant and product geometries, it used density functional theory to locate a candidate transition state.

[![The chemistry agent analyzes structures, searches the literature, tests hypotheses through calculations, and reviews the evidence](./assets/sdar2/chemistry.png)](./assets/sdar2/chemistry.png)

When the reverse calculation stopped early, SDAR2 switched numerical methods and traced the reaction path to both endpoints. At the transition state, C–C bond formation was further along than proton transfer, supporting a **concerted but asynchronous mechanism**.

![SDAR2 investigates thermal rearrangement, ring opening, asymmetric aldol addition, and site selectivity in nickel-catalyzed coupling.](./assets/sdar2/chemistry-demo.webp)

<a name="vision-language-action"></a>
<a name="embodied-ai"></a>

### Application in Robotics

We adapted SDAR2 for printed circuit board (PCB) assembly. Given two RGB frames, a task instruction, and the robot’s current state, **SDAR2-VLA** predicts how to move and rotate the end effector and adjust the gripper over the next 50 milliseconds.

[![SDAR2-VLA uses two RGB frames, a task instruction, and the robot state to generate translation, rotation, and gripper commands for PCB assembly](./assets/sdar2/vla-actions.png)](./assets/sdar2/vla-actions.png)

We fine-tuned both SDAR2 and Qwen3.6-35B-A3B with LoRA. In real-robot trials, the assembly success rate was **37.5% with SDAR2** and **25.0% with Qwen3.6-35B-A3B**. SDAR2 reduced the mean time per trial by **49.9%**, from 8 min 43 s to 4 min 22 s. The replay below shows one trial per model at 8× speed.

![Side-by-side PCB assembly trials with SDAR2 on the left and the autoregressive model on the right.](./assets/sdar2/pcb-assembly-demo.webp)

## License

The code in this repository is released under the [MIT License](./LICENSE), unless otherwise specified. Third-party components retain their respective licenses.

For model weights, please refer to the license specified in each model repository.

<a name="-citation"></a>

## Citation

If you find our work useful in your research, please consider citing the corresponding technical reports.

<!-- SDAR2: Add the official BibTeX entry before SDAR-VL in the block below. -->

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

<a name="-acknowledge"></a>

## Acknowledgements

We thank the [Qwen](https://github.com/QwenLM) team and all contributors to the SDAR family. We also thank the teams behind [Megatron-Core](https://github.com/NVIDIA/Megatron-LM), [ms-swift](https://github.com/modelscope/ms-swift), [MCore-Bridge](https://github.com/modelscope/mcore-bridge), [SGLang](https://github.com/sgl-project/sglang), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), and [OpenCompass](https://github.com/open-compass/opencompass) for open-sourcing their code.

<a name="-contact"></a>

## Contact

For technical questions, please open an issue on [GitHub](https://github.com/JetAstra/SDAR/issues).

For research inquiries and collaborations, please contact [Shuang Cheng](mailto:chengshuang@pjlab.org.cn) or [Biqing Qi](mailto:qibiqing@pjlab.org.cn).
