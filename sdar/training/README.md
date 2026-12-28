[← SDAR](../README.md) · [Evaluation](../evaluation/README.md) · [SDAR Family](../../README.md)

# Fine-tuning SDAR with LLaMA-Factory

These examples fine-tune the first-generation SDAR chat models using the [local LLaMA-Factory implementation](./llama_factory_sdar/). For the Qwen3.5-based family, see [SDAR2 training](../../README.md#training).

## 1. Set up the environment

Start at the repository root. The [Conda environment](./llamafactory_full_env.yml) targets Linux with CUDA and includes PyTorch, Transformers and DeepSpeed.

```bash
conda env create -f sdar/training/llamafactory_full_env.yml
conda activate llamafactory_sdar
```

## 2. Add the weights

Choose a row and copy the matching `model-*.safetensors` shards into the local model directory. Keep the bundled `config.json`, `modeling_sdar.py`, tokenizer and weight index. They define the training architecture and Flex Attention behavior.

| Weights | Local directory | Full fine-tuning configuration |
| --- | --- | --- |
| [SDAR-4B-Chat](https://huggingface.co/JetLM/SDAR-4B-Chat/tree/main) | [model/SDAR-4B-Chat](./model/SDAR-4B-Chat/) | [4B YAML](./llama_factory_sdar/examples/train_full_sdar/sdar_4b/sdar_4b_math_cot_full.yaml) |
| [SDAR-8B-Chat](https://huggingface.co/JetLM/SDAR-8B-Chat/tree/main) | [model/SDAR-8B-Chat](./model/SDAR-8B-Chat/) | [8B YAML](./llama_factory_sdar/examples/train_full_sdar/sdar_4b/sdar_8b_math_cot_full.yaml) |

## 3. Configure the dataset

The example uses `open_r1_math` from the [dataset registry](./llama_factory_sdar/data/dataset_info.json). For your own data, follow the [dataset format guide](./llama_factory_sdar/data/README.md), register a dataset and set `dataset` to its name.

The launcher resolves relative paths from `sdar/training/llama_factory_sdar/`. These are the key settings for the 4B example.

```yaml
model_name_or_path: ../model/SDAR-4B-Chat
train_from_scratch: false
trust_remote_code: true
dataset: open_r1_math
template: qwen3
block_length: 4
cutoff_len: 20480
truncate_mode: drop
neat_packing: true
tokenized_path: ./cache/sdar_4b_math_r1_cot
```

- Keep `neat_packing: true` for fixed-length packed inputs. Match `block_length` to `block_size` in the model configuration.
- Use `truncate_mode: drop` to discard overlong examples or `cut` to truncate them to `cutoff_len`.
- Use a fresh `tokenized_path` after changing the data or tokenizer. Check the worker counts, batch size and output directory before launching. Both example configurations enable `overwrite_output_dir`.

## 4. Launch training

Run one of the following commands from the repository root with the training environment active. The [launcher](./llama_factory_sdar/run_local.sh) defaults to one node with eight GPUs and uses the local `src/` tree.

**SDAR-4B-Chat**

```bash
bash sdar/training/llama_factory_sdar/run_local.sh \
  examples/train_full_sdar/sdar_4b/sdar_4b_math_cot_full.yaml
```

**SDAR-8B-Chat**

```bash
bash sdar/training/llama_factory_sdar/run_local.sh \
  examples/train_full_sdar/sdar_4b/sdar_8b_math_cot_full.yaml
```

Set `PROC_PER_NODE` to change the GPU count. For multi-node training, configure `NODE_COUNT`, `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` on each node.
