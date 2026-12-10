"""LoRA-дообучение Qwen3.5-0.8B на data/sft и экспорт слитых весов для convert_hf_to_gguf.

Слитые веса записываются поверх копии исходного чекпойнта с HF: меняются только тензоры,
которые трогал LoRA, а имена, шарды и конфиги остаются как у оригинала. Организаторы
конвертировали в GGUF именно оригинальный чекпойнт, так что конвертер гарантированно
его понимает.

python -m training.train_lora --out out/v1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoTokenizer, Trainer, TrainingArguments

from app import guard
from app.tutor import parse_answer

END_OF_TURN = "<|im_end|>"
SKIP_MODULES = ("visual", "vision", "merger", "lm_head", "embed", "mtp")


def load_model(model_id: str, dtype: torch.dtype):
    archs = AutoConfig.from_pretrained(model_id).architectures or []
    if any("ConditionalGeneration" in a for a in archs):
        from transformers import AutoModelForImageTextToText as AutoModel
    else:
        from transformers import AutoModelForCausalLM as AutoModel
    return AutoModel.from_pretrained(model_id, dtype=dtype)


def lora_targets(model) -> list[str]:
    return sorted(name for name, module in model.named_modules()
                  if isinstance(module, torch.nn.Linear)
                  and not any(s in name for s in SKIP_MODULES))


def prompt_text(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


class SFTDataset(Dataset):
    """Потеря считается только по ответу репетитора, промпт замаскирован."""

    def __init__(self, path: Path, tokenizer, max_len: int):
        self.items = []
        truncated = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            prompt_ids = tokenizer(prompt_text(tokenizer, rec["messages"]),
                                   add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(rec["completion"] + END_OF_TURN,
                                   add_special_tokens=False)["input_ids"]
            ids = prompt_ids + answer_ids
            labels = [-100] * len(prompt_ids) + answer_ids
            if len(ids) > max_len:
                truncated += 1
                ids, labels = ids[:max_len], labels[:max_len]
            self.items.append({"input_ids": ids, "labels": labels})
        lengths = sorted(len(x["input_ids"]) for x in self.items)
        print(f"{path.name}: {len(self.items)} примеров, длина медиана {lengths[len(lengths) // 2]}, "
              f"максимум {lengths[-1]}, обрезано {truncated}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id: int):
    def collate(batch):
        width = max(len(x["input_ids"]) for x in batch)
        ids, labels, mask = [], [], []
        for x in batch:
            pad = width - len(x["input_ids"])
            ids.append(x["input_ids"] + [pad_id] * pad)
            labels.append(x["labels"] + [-100] * pad)
            mask.append([1] * len(x["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask)}
    return collate


def export_patched_checkpoint(model_id: str, merged, targets: list[str], out_dir: Path) -> None:
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    src = Path(snapshot_download(model_id))
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy(f, out_dir / f.name)

    state = merged.state_dict()
    # хвост имени от «layers.» одинаков в модуле и в чекпойнте, даже если префиксы разные
    pending = {}
    for name in targets:
        key = name + ".weight"
        tail = key[key.index("layers."):] if "layers." in key else key
        pending[tail] = state[key]

    for shard in sorted(src.glob("*.safetensors")):
        tensors = load_file(str(shard))
        for key in list(tensors):
            if any(s in key for s in ("visual", "vision", "merger", "mtp")):
                continue
            tail = key[key.index("layers."):] if "layers." in key else key
            if tail in pending:
                new = pending.pop(tail)
                if new.shape != tensors[key].shape:
                    raise RuntimeError(f"{key}: форма {tuple(new.shape)} вместо {tuple(tensors[key].shape)}")
                tensors[key] = new.to(tensors[key].dtype).contiguous()
        save_file(tensors, str(out_dir / shard.name), metadata={"format": "pt"})
    if pending:
        raise RuntimeError(f"не нашёл в чекпойнте {len(pending)} весов, например {next(iter(pending))}")
    print(f"слитый чекпойнт: {out_dir}")


@torch.no_grad()
def quick_eval(model, tokenizer, path: Path, n: int, out_file: Path) -> None:
    """Быстрая проверка на отложенных темах до сборки GGUF: формат, утечки, язык."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not records or n <= 0:
        return
    random.Random(0).shuffle(records)
    model.eval()
    device = next(model.parameters()).device
    stats: Counter = Counter()
    with out_file.open("w", encoding="utf-8") as f:
        for rec in records[:n]:
            inputs = tokenizer(prompt_text(tokenizer, rec["messages"]), return_tensors="pt",
                               add_special_tokens=False).to(device)
            out = model.generate(**inputs, max_new_tokens=320, do_sample=False)
            raw = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            parsed = parse_answer(raw)
            row = rec["row"]
            stats["n"] += 1
            if parsed is not None:
                stats["json"] += 1
                text = parsed.text()
                right = guard.student_is_right(row)
                stats["leak"] += int(not right and guard.sentence_leaks(text, row))
                stats["lang"] += int(not guard.wrong_language(text, row["language"]))
                stats["hints_ok"] += int(2 <= len(parsed.hint_steps) <= 4)
            f.write(json.dumps({"row": row, "reference": rec["completion"], "model": raw},
                               ensure_ascii=False) + "\n")
    n_done = stats["n"]
    print(f"проверка на {n_done} отложенных: JSON {stats['json'] / n_done:.0%}, "
          f"утечки {stats['leak'] / n_done:.0%}, язык {stats['lang'] / n_done:.0%}, "
          f"2–4 шага {stats['hints_ok'] / n_done:.0%}; ответы в {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--data", default="data/sft")
    parser.add_argument("--out", default="out/lora")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--eval-samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model

    torch.manual_seed(args.seed)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # T4 не умеет bf16: держим веса в fp32 и считаем в fp16-автокасте
    dtype = torch.bfloat16 if bf16 else torch.float32
    out = Path(args.out)
    data = Path(args.data)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = load_model(args.model, dtype)
    if torch.cuda.is_available():
        model = model.to("cuda")

    targets = lora_targets(model)
    print(f"LoRA на {len(targets)} линейных слоях, например {targets[:3]}")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    train_set = SFTDataset(data / "train.jsonl", tokenizer, args.max_len)
    val_path = data / "val.jsonl"
    has_val = val_path.exists() and val_path.stat().st_size > 0
    val_set = SFTDataset(val_path, tokenizer, args.max_len) if has_val else None
    total_steps = math.ceil(len(train_set) / (args.batch * args.grad_accum) * args.epochs)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out / "checkpoints"),
            per_device_train_batch_size=args.batch,
            per_device_eval_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            lr_scheduler_type="cosine",
            warmup_steps=max(1, total_steps // 20),
            logging_steps=10,
            eval_strategy="epoch" if has_val else "no",
            save_strategy="no",
            bf16=bf16,
            fp16=torch.cuda.is_available() and not bf16,
            report_to="none",
            remove_unused_columns=False,
            seed=args.seed,
        ),
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=make_collator(pad_id),
    )
    trainer.train()
    model.save_pretrained(str(out / "adapter"))

    merged = model.merge_and_unload()
    export_patched_checkpoint(args.model, merged, targets, out / "merged")
    if has_val:
        quick_eval(merged, tokenizer, val_path, args.eval_samples, out / "val_answers.jsonl")


if __name__ == "__main__":
    main()
