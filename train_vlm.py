from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from handwriting_assessment.inference import TASK_SPECS, get_task_spec

DEFAULT_TASK = "task1"
DEFAULT_MODEL_PATH = None
DEFAULT_OUTPUT_DIR = "./saved_lora"
DEFAULT_SAEM_CACHE_ROOT = "./artifacts/saem"
DEFAULT_CUDA_VISIBLE_DEVICES = "0"
DEFAULT_EPOCHS = 20
DEFAULT_TRAIN_BATCH_SIZE = 4
DEFAULT_EVAL_BATCH_SIZE = 4
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 2
DEFAULT_LR = 1.8e-5
DEFAULT_EVAL_STEP = 10
DEFAULT_ATTN_IMPLEMENTATION = "sdpa"


def build_arg_parser(defaults=None) -> argparse.ArgumentParser:
    def default(name: str, fallback):
        return getattr(defaults, name, fallback) if defaults is not None else fallback

    parser = argparse.ArgumentParser(description="Train Qwen2.5-VL with SAEM preprocessing.")
    parser.add_argument("--task", choices=sorted(TASK_SPECS), default=default("task", DEFAULT_TASK))
    model_default = default("model_path", DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--model-path",
        default=model_default,
        required=model_default is None,
        help="Path to the local base Qwen2.5-VL model directory.",
    )
    parser.add_argument("--output-dir", default=default("output_dir", DEFAULT_OUTPUT_DIR))
    parser.add_argument("--saem-cache-root", default=default("saem_cache_root", DEFAULT_SAEM_CACHE_ROOT))
    parser.add_argument(
        "--cuda-visible-devices",
        default=default("cuda_visible_devices", DEFAULT_CUDA_VISIBLE_DEVICES),
    )
    parser.add_argument("--online", action="store_true", help="Allow Hugging Face online model loading.")
    parser.add_argument("--epochs", type=int, default=default("epoch", DEFAULT_EPOCHS))
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=default("train_batch_size", DEFAULT_TRAIN_BATCH_SIZE),
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=default("eval_batch_size", DEFAULT_EVAL_BATCH_SIZE),
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=default("gradient_accumulation_steps", DEFAULT_GRADIENT_ACCUMULATION_STEPS),
    )
    parser.add_argument("--lr", type=float, default=default("lr", DEFAULT_LR))
    parser.add_argument("--eval-step", type=int, default=default("eval_step", DEFAULT_EVAL_STEP))
    parser.add_argument(
        "--attn-implementation",
        default=default("attn_implementation", DEFAULT_ATTN_IMPLEMENTATION),
        choices=("sdpa", "eager", "flash_attention_2"),
        help="Attention backend used when loading the Qwen2.5-VL model.",
    )
    parser.add_argument("--no-save-log", action="store_true")
    parser.add_argument(
        "--no-liger-kernel",
        action="store_true",
        help="Disable optional Liger kernels even when liger-kernel is installed.",
    )
    return parser


if __name__ == "__main__" and any(arg in {"-h", "--help"} for arg in sys.argv[1:]):
    build_arg_parser().parse_args()
    sys.exit(0)

sys.setrecursionlimit(8000)

from accelerate import Accelerator

from datasets import load_dataset
from transformers import GenerationConfig, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
from tqdm.auto import tqdm
import torch
from handwriting_assessment.preprocessing.saem import ensure_saem_artifacts



@dataclass
class HyperParameters:
    epoch: int = field(default=20)
    train_batch_size: int = field(default=4)
    eval_batch_size: int = field(default=4)
    gradient_accumulation_steps: int = field(default=2)
    lr: float = field(default=1.8e-5)
    weight_decay: float = field(default=1e-2)
    gradient_checkpointing: bool = field(default=True)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=512)
    max_grad_norm: float = field(default=0.5)
    output_dir: str = field(default=DEFAULT_OUTPUT_DIR)
    log_step: int = field(default=5)
    eval_step: int = field(default=DEFAULT_EVAL_STEP)
    nef_tune: bool = field(default=False)
    noise_alpha: int = field(default=5)
    bf16: bool = field(default=True)
    save_log: bool = field(default=True)
    unsloth: bool = field(default=False)
    max_pixels: int = field(default=1024 * 28 * 28)
    saem_cache_root: str = field(default=DEFAULT_SAEM_CACHE_ROOT)
    model_path: str | None = field(default=DEFAULT_MODEL_PATH)
    cuda_visible_devices: str = field(default=DEFAULT_CUDA_VISIBLE_DEVICES)
    hf_hub_offline: bool = field(default=True)
    attn_implementation: str = field(default=DEFAULT_ATTN_IMPLEMENTATION)
    use_liger_kernel: bool = field(default=True)
    task: str = field(default=DEFAULT_TASK)


config = HyperParameters()
# from unsloth import FastVisionModel

if config.unsloth:
    config.gradient_checkpointing = False

processor = None
# Vision processor settings are applied in ``main`` after lazy loading.


def configure_training_kernels() -> None:
    """Apply safe Liger kernels lazily when training starts."""

    if not config.use_liger_kernel:
        return

    try:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen2_5_vl
    except ImportError:
        warnings.warn(
            "liger-kernel is not installed; training will continue without Liger kernels.",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    apply_liger_kernel_to_qwen2_5_vl(
        rope=True,
        swiglu=True,
        cross_entropy=False,
        fused_linear_cross_entropy=False,
        rms_norm=True,
    )


def get_model(lora_r: int, lora_alpha: int):
    """Load the base VLM and attach trainable LoRA adapters."""

    if config.model_path is None:
        raise ValueError("--model-path is required")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation=config.attn_implementation,
        # load_in_4bit=True,
        # torch_dtype="auto",
        device_map="auto",
    )

    model.enable_input_require_grads()
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.08,
        # use_rslora=True,
        # modules_to_save=['merger'],
        # inference_mode=False,
        bias="none",
        # target_modules="all-linear",
        target_modules=["down_proj", "gate_proj", "o_proj", "up_proj", "q_proj", "k_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config, autocast_adapter_dtype=True)

    # for name,param  in model.named_parameters():
    #     if 'visual' in name:
    #         param.requires_grad = False

    return model


# cache_1 = torch.empty((1024 * 1024 * 2500,), device=1)


class CustomCollateFn:
    """Build training, validation, and test batches for Qwen2.5-VL."""

    def __init__(self, mode):
        self.mode = mode
        self.processor = processor
        self.tokenizer = self.processor.tokenizer
        self.task_spec = get_task_spec(config.task)
        self.image_base_path = self.task_spec.train_image_base
        self.test_image_base_path = self.task_spec.image_base
        split = "test" if mode == "test" else "train"
        self.saem_cache_dir = os.path.join(config.saem_cache_root, config.task, split)

        if self.mode == "train":
            self._caller = self._collate_train
        elif self.mode == "eval":
            self._caller = self._collate_eval
        elif self.mode == "test":
            self._caller = self._collate_test
        else:
            raise ValueError(f"unsupported collate mode: {mode}")

    def __call__(self, examples):
        return self._caller(examples)

    def _collate_train(self, examples):
        """Collate supervised fine-tuning examples and mask prompt tokens."""
        texts = []
        images = []
        batch_size = len(examples)

        def find_last_match_indices(row, target):
            """Find the final assistant-header marker in a token row."""
            row_len = row.size(0)
            target_len = target.size(0)
            for i in range(row_len - target_len, -1, -1):
                if torch.equal(row[i:i + target_len], target):
                    return i
            return -1

        for example in examples:
            instruction = self.replace_placeholder(example["instruction"])
            messages = [
                {"role": "system", "content": example["system"]},
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": example["output"]},
            ]
        
            message = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            ).rstrip("\n")
        
            image = self.get_image_info(example["image"])
            texts.append(message)
            images.append(image)
            if image is None:
                images = None
        self.processor.tokenizer.padding_side = "right"
        batch = self.processor(
            text=texts, images=images, return_tensors="pt", padding=True
        )

        labels = batch["input_ids"].clone()
        target = self._assistant_header_token_ids().to(labels.device)

        start_indices = []
        for i in range(batch_size):
            label = labels[i]
            start_idx = find_last_match_indices(label, target)
            start_indices.append(start_idx)

        mask = torch.zeros_like(labels, dtype=torch.bool)
        for i in range(batch_size):
            start_idx = start_indices[i]
            if start_idx >= 0:
                end_idx = start_idx + len(target)
                mask[i, :end_idx] = True

        labels[mask] = -100
        labels[labels == self.tokenizer.pad_token_id] = -100
        batch["labels"] = labels

        if len(batch["labels"][0]) != len(batch["input_ids"][0]):
            raise ValueError("labels and input_ids must have the same sequence length")
        return batch

    def _collate_eval(self, examples):
        texts = []
        images = []

        for example in examples:
            instruction = self.replace_placeholder(example["instruction"])
            messages = [
                {
                    "role": "system",
                    "content": example["system"],
                },
                {
                    "role": "user",
                    "content": instruction,
                }
            ]
            self.processor.tokenizer.padding_side = "left"
            message = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            image = self.get_image_info(example["image"])
            texts.append(message)
            images.append(image)
            if image is None:
                images = None

        batch = self.processor(
            text=texts, images=images, return_tensors="pt", padding=True
        )
        labels = [example["output"] for example in examples]
        batch["labels"] = self.tokenizer(labels, padding=True, return_tensors="pt",
                                         return_attention_mask=False).input_ids
        return batch

    def _collate_test(self, examples):
        texts = []
        images = []
        self.processor.tokenizer.padding_side = "left"
        ids = []
        for example in examples:
            instruction = self.replace_placeholder(example["instruction"])
            ids.append(example["image"][0])
            messages = [
                {
                    "role": "system",
                    "content": example["system"],
                },
                {
                    "role": "user",
                    "content": instruction,
                },
            ]
            message = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            image = self.get_image_info(example["image"], infer=True)
            texts.append(message)
            images.append(image)
            if image is None:
                images = None

        batch = self.processor(
            text=texts, images=images, return_tensors="pt", padding=True
        )
        batch["ids"] = ids
        return batch

    def get_image_info(
        self,
        image_list,
        min_pixel=256 * 28 * 28,
        max_pixel=config.max_pixels,
        infer=False,
        image_base_path=None,
    ):
        target_pixels = max_pixel
        if len(image_list) < 1:
            raise ValueError("each sample must contain at least one image")

        image_base = image_base_path or (self.image_base_path if not infer else self.test_image_base_path)
        enhanced_path = ensure_saem_artifacts(
            os.path.join(image_base, image_list[0]), self.saem_cache_dir
        )

        content = [
            {
                "type": "image", 
                "image": os.path.join(image_base, image_list[0]),
                "max_pixels": target_pixels,
                "min_pixels": min_pixel,
            },
            {
                "type": "image", 
                "image": str(enhanced_path),
                "max_pixels": target_pixels,
                "min_pixels": min_pixel,
            }
        ]

        missing = [item["image"] for item in content if not os.path.isfile(item["image"])]
        if missing:
            raise FileNotFoundError(f"missing image inputs: {missing}")

        messages = [
            {"role": "user",
             "content": content
             }
        ]
        images, _ = process_vision_info(messages)
        return images

    def replace_placeholder(self, prompt):
        """Replace the dataset image placeholder with original and SAEM images."""
        return prompt.replace(
            "<image>",
            "请参考原图和SAEM结构增强图对汉字书写质量进行评价。原图如下：<|vision_start|><|image_pad|><|vision_end|>SAEM结构增强图如下：<|vision_start|><|image_pad|><|vision_end|>"
        )

    def _assistant_header_token_ids(self) -> torch.Tensor:
        """Return tokenizer-specific assistant header ids used for label masking."""

        token_ids = self.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        if not token_ids:
            raise ValueError("unable to derive assistant header token ids from tokenizer")
        return torch.tensor(token_ids, dtype=torch.long)


def get_data_loaders(train_batch_size, eval_batch_size):
    task_spec = get_task_spec(config.task)
    data = load_dataset("json", data_files=task_spec.train_json, keep_in_memory=True)
    data_image_split = data["train"].train_test_split(
        test_size=task_spec.eval_size,
        seed=task_spec.split_seed,
        keep_in_memory=True,
    )

    train_data = data_image_split["train"]
    val_data = data_image_split["test"]

    train_collate_fn = CustomCollateFn(mode="train")
    val_collate_fn = CustomCollateFn(mode="eval")
    # val_data=val_data[:100]

    train_loader = torch.utils.data.DataLoader(dataset=train_data,
                                               batch_size=train_batch_size,
                                               collate_fn=train_collate_fn,
                                               shuffle=True,
                                               pin_memory=True,
                                               num_workers=4,
                                               drop_last=False)
    eval_loader = torch.utils.data.DataLoader(dataset=val_data,
                                              batch_size=eval_batch_size,
                                              collate_fn=val_collate_fn,
                                              shuffle=False,
                                              num_workers=4,
                                              pin_memory=True,
                                              drop_last=False)
    return train_loader, eval_loader


from torch.utils.tensorboard import SummaryWriter
from torch.autograd import grad_mode
from handwriting_assessment.metrics import compute_f1 as compute_task1_f1
from handwriting_assessment.metrics import compute_rouge_score as compute_task2_rouge
from handwriting_assessment.metrics import decode_label_ids


class CCLTrainer:
    def __init__(self, model, optimizer, tokenizer, dataloader, config,**kwargs):
        self.model = model

        self.optimizer, self.scheduler = optimizer
        self.train_loader, self.eval_loader = dataloader
        self.tokenizer = tokenizer
        self.config = config
        self.best_metric = 0.0
        self.eval_times = 0
        if self.config.save_log:
            self.writer = SummaryWriter("artifacts/tensorboard")
        if self.config.task=="task1":
            self.eval_metric_func=self.compute_f1
        else:
            self.eval_metric_func=self.compute_rouge

    @staticmethod
    def compute_f1(predictions: list[str], true_labels: list[str]):
        return compute_task1_f1(predictions, true_labels)

    @staticmethod
    def compute_rouge(predictions, references):
        return compute_task2_rouge(predictions, references)

    @staticmethod
    def _metric_value(metrics: dict, dotted_path: str) -> float:
        value = metrics
        for key in dotted_path.split("."):
            value = value[key]
        return float(value)

    def get_original_text(self, inputs) -> list[str]:
        # Tensor objects are not safely hashable; caching here raises at runtime.
        # Clone so evaluation does not mutate the batch in place.
        inputs = inputs.clone()
        inputs[inputs == -100] = self.tokenizer.pad_token_id
        return self.tokenizer.batch_decode(inputs, skip_special_tokens=True)

    def evaluation(self, model, eval_loader)-> dict:

        torch.cuda.empty_cache()
        model.eval()
        #model.config.pad_token_id = self.tokenizer.pad_token_id
        #model.config.eos_token_id = self.tokenizer.eos_token_id
        model.config.use_cache = True
        generation_config = GenerationConfig(
            # temperature=0.5,
            # top_p = 0.85,
            # num_beams=3,
            do_sample=False,
            # repetition_penalty=2.0,
            max_new_tokens=get_task_spec(self.config.task).max_new_tokens,
            eos_token_id=[self.tokenizer.eos_token_id],
        )
        eval_bar = tqdm(colour="yellow", desc=f"Evaluation(eval_batch_size={config.eval_batch_size})",
                        total=len(eval_loader), dynamic_ncols=True)
        predictions = []
        true_labels = []
        start_time = time.time()
        for step, batch in enumerate(eval_loader):
            model.eval()

            labels = decode_label_ids(self.tokenizer, batch.pop("labels"))
            true_labels.extend(labels)

            with grad_mode.inference_mode():
                generate_ids = model.generate(**batch, generation_config=generation_config, )
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(batch.input_ids, generate_ids)
            ]
            output = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            predictions.extend(output)
            eval_bar.update(1)
        end_time = time.time()
        elapsed_time = end_time - start_time
        tqdm.write(f"evaluation_time={elapsed_time}s average_batch_time={elapsed_time / len(eval_loader)}s")

        model.config.use_cache = False

        eval_bar.close()
        metrics = self.eval_metric_func(predictions, true_labels)
        self.eval_times += 1
        if self.config.save_log:
            pass
        return metrics

    def _save(self, model, eval_result: dict, epoch: int = None, step: int = None):
        current_time = datetime.now()
        formatted_time = current_time.strftime("%m-%d-%H-%M")
    
        file_name = formatted_time + "_" + self.config.task
        if epoch is not None and step is not None:
            file_name += f"_epoch{epoch}_step{step}"
        file_name += "_eval_" + str(eval_result)
    
        output_dir = os.path.join(self.config.output_dir, file_name)
        os.makedirs(output_dir, exist_ok=True)
        model.save_pretrained(output_dir, safe_serialization=False)
        tqdm.write(f"metric threshold improved; LoRA checkpoint saved to {output_dir}")


    def infer(self, model, batch_size=1, write_path=None):
        task_spec = get_task_spec(self.config.task)
        write_path = write_path or task_spec.output_json
        write_path = Path(write_path)
        write_path.parent.mkdir(parents=True, exist_ok=True)

        data_test = load_dataset("json", data_files=task_spec.input_json, keep_in_memory=True)["train"]

        accelerator = Accelerator()
        test_collate_fn = CustomCollateFn(mode="test")
        test_loader = torch.utils.data.DataLoader(dataset=data_test,
                                                  batch_size=batch_size,
                                                  collate_fn=test_collate_fn,
                                                  num_workers=4,
                                                  shuffle=False,
                                                  pin_memory=True,
                                                  drop_last=False)
        model, test_loader, eval_loader = accelerator.prepare(
            model, test_loader, self.eval_loader
        )
        eval_result = self.evaluation(model, eval_loader)
        tqdm.write(str(eval_result))

        torch.cuda.empty_cache()
        accelerator = Accelerator()
        model, test_loader = accelerator.prepare(
            model, test_loader
        )
        model.eval()
        model.config.use_cache = True
        generation_config = GenerationConfig(
            # temperature=0.5,
            # top_p = 0.85,
            # num_beams=3,
            do_sample=False,
            # repetition_penalty=2.0,
            max_new_tokens=task_spec.max_new_tokens,
            eos_token_id=[self.tokenizer.eos_token_id],
        )
        eval_bar = tqdm(colour="yellow", desc="Evaluation",
                        total=len(test_loader), dynamic_ncols=True)
        output_json = {}
        for step, batch in enumerate(test_loader):
            eval_bar.update(1)
            ids = batch.pop("ids")

            with grad_mode.inference_mode():
                generate_ids = model.generate(**batch, generation_config=generation_config, )

            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(batch.input_ids, generate_ids)
            ]
            output = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            tqdm.write(str(output))
            for out, id_ in zip(output, ids):
                output_json[id_] = out
        with write_path.open(mode="w", newline="", encoding="utf-8") as file:
            json.dump(output_json, file, ensure_ascii=False, indent=2)
        eval_bar.close()

    @staticmethod
    def get_batch_samples(epoch_iterator, num_batches):
        batch_samples = []
        num_items_in_batch = None
        for _ in range(num_batches):
            try:
                batch_samples += [next(epoch_iterator)]
            except StopIteration:
                break

        if len(batch_samples) > 0 and "labels" in batch_samples[0]:
            try:
                num_items_in_batch = sum([(batch["labels"].ne(-100)).sum() for batch in batch_samples])
            except (TypeError, AttributeError):
                pass

        return batch_samples, num_items_in_batch

    def train(self):
        torch.cuda.empty_cache()

        accelerator = Accelerator()
        model, self.optimizer, train_loader, eval_loader = accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.eval_loader
        )

        if self.config.gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

        if self.config.nef_tune:
            orig_embed = model.get_input_embeddings()
        total_batched_samples = 0
        total_length = len(train_loader) * self.config.epoch // self.config.gradient_accumulation_steps
        progress_bar = tqdm(colour="blue", desc=f"Training", total=total_length, dynamic_ncols=True)
        for epoch in range(self.config.epoch):
            total_loss = 0.0
            model.config.use_cache = False
            epoch_dataloader = train_loader
            epoch_iterator = iter(epoch_dataloader)
            remainder = len(train_loader) % self.config.gradient_accumulation_steps
            if remainder == 0:
                remainder = self.config.gradient_accumulation_steps
            update_step = -1
            total_updates = math.ceil(len(train_loader) / self.config.gradient_accumulation_steps)
            mini_step = 0
            for _ in range(total_updates):
                update_step += 1
                num_batches = self.config.gradient_accumulation_steps if update_step != (
                            total_updates - 1) else remainder
                batch_samples, num_items_in_batch = self.get_batch_samples(epoch_iterator, num_batches)
                if not batch_samples:
                    continue
                for step, batch in enumerate(batch_samples):
                    mini_step += 1
                    total_batched_samples += 1
                    model.train()
                    # if self.config.nef_tune:
                    #     embed_init = orig_embed(batch.input_ids)
                    #     dims = torch.tensor(embed_init.size(1) * embed_init.size(2))
                    #     mag_norm = self.config.noise_alpha / torch.sqrt(dims)
                    #     batch['inputs_embeds'] = embed_init + torch.zeros_like(embed_init).uniform_(-mag_norm, mag_norm)
                    #     batch.pop('input_ids')

                    loss_kwargs = {}
                    if num_items_in_batch is not None:
                        loss_kwargs = {"num_items_in_batch": num_items_in_batch.item()}
                    batch = {**batch, **loss_kwargs}
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.config.bf16):
                        loss = model(**batch).loss
                        total_loss += loss.detach().item()
                        if self.config.save_log:
                            if total_batched_samples % 2 == 0:
                                self.writer.add_scalar('Loss/train', loss.detach().item(),
                                                       math.ceil(total_batched_samples / 2))
                    accelerator.backward(loss)
                    del batch
                    if total_batched_samples % self.config.gradient_accumulation_steps == 0:
                        accelerator.clip_grad_norm_(model.parameters(), self.config.max_grad_norm)
                        self.optimizer.step()
                        self.scheduler.step()
                        model.zero_grad()
                        progress_bar.update(1)

                    if total_batched_samples % (self.config.log_step * self.config.gradient_accumulation_steps) == 0:
                        log_loss = total_loss / self.config.log_step
                        total_loss -= total_loss
                        device_label = os.environ.get("CUDA_VISIBLE_DEVICES", "auto")
                        tqdm.write(
                            "%s loss=%f lr=%s epoch=%f step=%d"
                            % (
                                device_label,
                                log_loss,
                                format(self.scheduler.get_last_lr()[0], "e"),
                                round(epoch + mini_step / len(epoch_dataloader), 2),
                                total_batched_samples // self.config.gradient_accumulation_steps,
                            )
                        )
                    if total_batched_samples % (
                            self.config.eval_step * self.config.gradient_accumulation_steps) == 0 and total_batched_samples > 50:
                        eval_result = self.evaluation(model, eval_loader)
                        tqdm.write("%s epoch: %f" % (
                            str(eval_result), round(epoch + mini_step / len(epoch_dataloader),2))
                                   )
                        torch.cuda.empty_cache()
                        task_spec = get_task_spec(self.config.task)
                        score = self._metric_value(eval_result, task_spec.save_metric)
                        if score >= task_spec.save_threshold and score > self.best_metric:
                            self.best_metric = score
                            unwrap_model = accelerator.unwrap_model(model)
                            self._save(unwrap_model, eval_result, epoch=epoch+1, step=total_batched_samples)


def parse_args() -> argparse.Namespace:
    return build_arg_parser(config).parse_args()


def apply_cli_args(args: argparse.Namespace) -> None:
    config.task = args.task
    config.model_path = args.model_path
    config.output_dir = args.output_dir
    config.saem_cache_root = args.saem_cache_root
    config.cuda_visible_devices = args.cuda_visible_devices
    config.hf_hub_offline = not args.online
    config.epoch = args.epochs
    config.train_batch_size = args.train_batch_size
    config.eval_batch_size = args.eval_batch_size
    config.gradient_accumulation_steps = args.gradient_accumulation_steps
    config.lr = args.lr
    config.eval_step = args.eval_step
    config.attn_implementation = args.attn_implementation
    config.use_liger_kernel = not args.no_liger_kernel
    if args.no_save_log:
        config.save_log = False


def configure_environment() -> None:
    if config.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = config.cuda_visible_devices
    if config.hf_hub_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)


def main() -> None:
    """Train the skeleton-aware model with the selected task configuration."""
    global processor
    args = parse_args()
    apply_cli_args(args)
    configure_environment()
    configure_training_kernels()

    from bitsandbytes.optim import AdamW8bit

    processor = AutoProcessor.from_pretrained(config.model_path, use_fast=True)
    processor.image_processor.min_pixels = 512 * 28 * 28
    processor.image_processor.max_pixels = 2048 * 28 * 28
    model = get_model(config.lora_r, config.lora_alpha)
    optimizer = AdamW8bit(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 800, eta_min=1e-6, last_epoch=-1
    )
    trainer = CCLTrainer(
        model=model,
        optimizer=(optimizer, scheduler),
        dataloader=get_data_loaders(config.train_batch_size, config.eval_batch_size),
        tokenizer=processor.tokenizer,
        config=config,
    )
    trainer.train()


if __name__ == "__main__":
    main()

