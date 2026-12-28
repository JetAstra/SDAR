[← SDAR Family](../README.md)

<a name="sdar"></a>

<p align="center">
  <img src="../assets/SDAR_doc_head.png" width="620" alt="SDAR — Synergy of Diffusion and AutoRegression">
</p>

**SDAR** brings block diffusion to the Qwen3 family. It generates text from left to right, one block at a time. Within each block, the model predicts several tokens in parallel and refines uncertain positions over successive steps. It caches completed blocks for reuse.

**Highlights**

- 🚀 **Adapting Qwen3.** We converted [four Qwen3 models](#general-benchmarks), from 1.7B to 30B-A3B, to block diffusion through continued pretraining and supervised fine-tuning.
- ⚡ **Parallel decoding.** In our [speed tests](#efficiency), dynamic decoding more than doubled the speed of static decoding with little change in accuracy.
- 🧠 **Scientific reasoning.** [SDAR-30B-A3B-Sci](#matched-comparisons) outperformed its autoregressive counterpart on GPQA Diamond and ChemBench.

## ⚙️ Usage

### Training

The [fine-tuning guide](./training/README.md) covers the 4B and 8B models, local weights, block-aligned data packing and distributed training with LLaMA-Factory.

### Inference

[Reference script](#reference-script) for one prompt · [JetEngine](#jetengine) for tensor parallelism · [LMDeploy](#lmdeploy) for batch inference

#### Reference script

Run the example from the **repository root** with CUDA-enabled PyTorch. The package versions match the [evaluation environment](./evaluation/environment.yml). Review the [checkpoint code](https://huggingface.co/JetLM/SDAR-1.7B-Chat/blob/main/modeling_sdar.py) before enabling `--trust_remote_code`.

```bash
python -m pip install "transformers==4.52.4" "accelerate==1.10.1"
python -m pip install "flash-attn==2.8.3" --no-build-isolation
python sdar/generate.py \
  --model_dir JetLM/SDAR-1.7B-Chat \
  --trust_remote_code \
  --gen_length 256
```

The [script](./generate.py) runs a built-in math prompt. To ask your own question, edit `origin_prompt`. From inside `sdar/`, run `python generate.py` with the same arguments.

| Option | CLI default | Purpose |
| --- | --- | --- |
| `--block_length` | 4 | Number of tokens per block. Match the checkpoint. |
| `--denoising_steps` | 4 | Number of refinement steps per block. |
| `--remasking_strategy` | `low_confidence_dynamic` | Accept multiple tokens when confidence permits. |
| `--confidence_threshold` | 0.85 | Confidence cutoff for dynamic decoding. |

#### JetEngine

[JetEngine](https://github.com/Labman42/JetEngine) supports Dense and MoE models, batched inference and tensor parallelism. It builds on [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm).

From the root of a Git clone, initialize the submodule and install the engine.

```bash
python -m pip install flash-attn --no-build-isolation
git submodule update --init --recursive
python -m pip install ./thirdparty/JetEngine
```

For a source archive without Git metadata, obtain [JetEngine](https://github.com/Labman42/JetEngine) separately. In the example below, set `model_path` to a local SDAR checkpoint.

<details>
<summary>JetEngine generation example</summary>

```python
import os
from jetengine import LLM, SamplingParams
from transformers import AutoTokenizer

model_path = os.path.expanduser("/path/to/your/model")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
# Initialize the LLM
llm = LLM(
    model_path,
    enforce_eager=True,
    tensor_parallel_size=1,
    mask_token_id=151669,   # Optional: only needed for masked/diffusion models
    block_length=4
)

# Set sampling/generation parameters
sampling_params = SamplingParams(
    temperature=1.0,
    topk=0,
    topp=1.0,
    max_tokens=256,
    remasking_strategy="low_confidence_dynamic",
    block_length=4,
    denoising_steps=4,
    dynamic_threshold=0.9
)

# Prepare a simple chat-style prompt
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Explain what reinforcement learning is in simple terms."}],
    tokenize=False,
    add_generation_prompt=True
)

# Generate text
outputs = llm.generate_streaming([prompt], sampling_params)
```

</details>

With SDAR-4B, a block size of 4 and a batch size of 128, the original JetEngine benchmark measured over 1,800 tokens/s on an NVIDIA A800 and over 3,700 tokens/s on an NVIDIA H200 using FlashAttention-2 and Triton.

#### LMDeploy

[LMDeploy](https://github.com/InternLM/lmdeploy) provides a batch inference pipeline. The example uses the PyTorch engine, greedy decoding, a block size of 4 and a confidence threshold of 0.9.

<details>
<summary>LMDeploy batch inference example</summary>

```python
from lmdeploy import pipeline, PytorchEngineConfig, GenerationConfig


if __name__ == '__main__':
    model_path = 'JetLM/SDAR-8B-Chat'

    prompts = [
        [dict(role="user", content="Given the function $f(x) = \\frac{4x^2 - 4x + 4}{x^2 + 2x + 4}$, where $x \\in \\mathbb{R}$, determine its minimum value.\nPlease reason step by step, and put your final answer within \\boxed{}.\n")],
        [dict(role="user", content="If the domain of the function $\\log x^2$ is $x < a$ or $x > b$, for some $a$ and $b$, find $a + b$.\nPlease reason step by step, and put your final answer within \\boxed{}.\n")],
        [dict(role="user", content="Find the sum of all integer bases $b>9$ for which $17_{b}$ is a divisor of $97_{b}$.\nRemember to put your final answer within \\boxed{}.\n")],
        [dict(role="user", content="Find the number of ordered pairs $(x,y)$, where both $x$ and $y$ are integers between $-100$ and $100$, inclusive, such that $12x^{2}-xy-6y^{2}=0$.\nRemember to put your final answer within \\boxed{}.\n")],
    ]

    backend_config = PytorchEngineConfig(
            tp=1,
            dtype="float16",
            max_prefill_token_num=4096,
            cache_max_entry_count=0.8,
            dllm_block_length=4,
            dllm_denoising_steps=4,
            dllm_unmasking_strategy="low_confidence_dynamic",
            dllm_confidence_threshold=0.9,
        )
    pipe = pipeline(model_path, backend_config=backend_config)

    gen_config = GenerationConfig(
        top_p=0.95,
        top_k=50,
        temperature=1.0,
        do_sample=False, # greedy decoding
        max_new_tokens=4096,
    )

    outputs = pipe(prompts, gen_config=gen_config)
    print(outputs.text)
```

</details>

### Evaluation

The [OpenCompass guide](./evaluation/README.md) explains how to configure the Hugging Face and LMDeploy backends and run the evaluation scripts.

## Preliminary experiments

### General benchmarks

We started from Qwen3-1.7B-Base, Qwen3-4B-Base, Qwen3-8B-Base and Qwen3-30B-A3B-Base. Each model underwent continued pretraining on 50B tokens of open-source data (roughly 0.14% of the original pretraining volume), followed by supervised fine-tuning on 4B tokens.

The default block size was 4 throughout training. For experiments with larger blocks, we kept a block size of 4 during continued pretraining and switched to 8, 16, 32 or 64 during fine-tuning.

- **SDAR models** — SDAR-1.7B-Chat, SDAR-4B-Chat, SDAR-8B-Chat and SDAR-30B-A3B-Chat.
- **Autoregressive baselines** — Qwen3-1.7B-AR-SFT and Qwen3-30B-AR-SFT.
- **Evaluation** — Both families used greedy decoding. SDAR used `block_length=4` and `denoising_steps=4`. The base model scores come from the [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).

*Table 1. General benchmark results.*

![General benchmark scores for Qwen3 and SDAR models](../assets/table1.png)

The 1.7B and 30B-A3B SDAR chat models performed comparably to their autoregressive SFT counterparts on most benchmarks.

### Efficiency

We compared SDAR-30B-A3B-Chat with Qwen3-30B-A3B-AR-SFT under two decoding strategies.

- **Static decoding** accepts a fixed number of tokens at each step.
- **Dynamic decoding** can accept multiple tokens in the same block when their confidence exceeds a threshold.

![Accuracy and speed at different confidence thresholds](../assets/Performace_and_speed.svg)

*Figure 1. Dynamic decoding at different confidence thresholds relative to static decoding.*

In these experiments, dynamic decoding achieved more than twice the speed of static decoding with little loss of accuracy. Static decoding ran at a speed comparable to the autoregressive baseline. Larger models showed greater speedups.

### Reasoning benchmarks

We used Qwen3-30B-A3B-Base to build two science-oriented models.

1. Continue pretraining for 500B tokens and anneal for 500B tokens to obtain **AR-30B-A3B-Sci-Base**.
2. Sample 50B tokens from the annealing corpus and continue training with SDAR to obtain **SDAR-30B-A3B-Sci-Base**.
3. Apply reasoning SFT to both bases to obtain **AR-30B-A3B-Sci** and **SDAR-30B-A3B-Sci**.

#### Evaluation settings

- **AR** — Sampling with `temperature=0.6`, `top_p=0.95` and `top_k=20`.
- **SDAR** — `block_length=4` and `denoising_steps=4`. We report greedy decoding (G) and sampling (S) with `temperature=1.0`, `top_p=1.0` and `top_k=0`.
- **Averaging** — 8 runs for GPQA and 32 runs for AIME 2024, AIME 2025 and LMB-hard. LMB denotes LiveMathBench and LCB denotes LiveCodeBench.

#### Matched comparisons

*Table 2. General reasoning, mathematics and code generation.*

![AR and SDAR scores on reasoning, math and coding tasks](../assets/table2.png)

*Table 3. Scientific reasoning.*

![AR and SDAR scores on GPQA Diamond, ChemBench, PHYSICS and ProteinLMBench](../assets/table2_1.png)

SDAR-30B-A3B-Sci improved on the AR baseline on GPQA Diamond and ChemBench under both decoding strategies. The AR baseline scored higher on PHYSICS.

#### Comparison with other models

*Table 4. Scientific reasoning results for open and closed models. External scores come from [InternLM/Intern-S1](https://github.com/InternLM/Intern-S1).*

![SDAR compared with other open and closed models](../assets/table3.png)

<a name="model-zoo"></a>

## Choose a checkpoint

| Goal | Checkpoint | Guide |
| --- | --- | --- |
| Run your first prompt | [SDAR-1.7B-Chat](https://huggingface.co/JetLM/SDAR-1.7B-Chat) | [Reference script](#reference-script) |
| Fine-tune on your data | [SDAR-4B-Chat](https://huggingface.co/JetLM/SDAR-4B-Chat) · [SDAR-8B-Chat](https://huggingface.co/JetLM/SDAR-8B-Chat) | [LLaMA-Factory](./training/README.md) |
| Run a mixture-of-experts chat model | [SDAR-30B-A3B-Chat](https://huggingface.co/JetLM/SDAR-30B-A3B-Chat) | [JetEngine](#jetengine) |
| Explore scientific reasoning | [SDAR-30B-A3B-Sci](https://huggingface.co/JetLM/SDAR-30B-A3B-Sci) | [Reasoning benchmarks](#reasoning-benchmarks) |

The default block size is 4. For [other block sizes](https://huggingface.co/collections/JetLM/sdar), match `--block_length` to the checkpoint.
