[← SDAR](../README.md) · [Fine-tuning](../training/README.md) · [SDAR Family](../../README.md)

# Evaluating SDAR with OpenCompass

Use the bundled [OpenCompass implementation](./opencompass/) to evaluate first-generation SDAR models. The two configurations use separate inference backends and model lists.

## 1. Set up the environment

Start at the repository root. The [environment file](./environment.yml) targets Linux with CUDA.

```bash
conda env create -f sdar/evaluation/environment.yml
conda activate opencompass
cd sdar/evaluation/opencompass
```

## 2. Choose a configuration

| Backend | Configuration | Default workload |
| --- | --- | --- |
| Hugging Face | [eval_sdar_hf.py](./opencompass/configs/eval_sdar_hf.py) | SDAR-1.7B-Chat on GSM8K, batch size 1 |
| LMDeploy | [eval_sdar_lmdeploy.py](./opencompass/configs/eval_sdar_lmdeploy.py) | Multiple model sizes and confidence thresholds across seven benchmark groups, batch size 128 |

Before running, edit `model_configs` to keep the checkpoints you want to evaluate and replace the example paths with your local model directories. Match the block size to each checkpoint. Set `GPUS` to the number of available workers and select the datasets in `datasets`.

Use the [dataset guide](./opencompass/docs/en/user_guides/datasets.md) to prepare the required data. Set a different `work_dir` for each experiment if you want to keep runs separate.

## 3. Run evaluation

From `sdar/evaluation/opencompass/`, run the command for your chosen backend.

**Hugging Face**

```bash
python run.py configs/eval_sdar_hf.py
```

**LMDeploy**

```bash
python run.py configs/eval_sdar_lmdeploy.py
```

Both configurations default to `./outputs/eval-chat-sdar`. See the [SDAR experiments](../README.md#preliminary-experiments) for the original evaluation settings and results.
