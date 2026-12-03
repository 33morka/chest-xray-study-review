"""Fine-tune a pretrained T5 model to generate English impressions from findings."""

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path
from time import monotonic


ROOT = Path(__file__).resolve().parents[1] / "outputs" / "report_model"
PREFIX = "summarize: "
SOURCE_LENGTH = 256
TARGET_LENGTH = 128


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fields = ("uid", "findings_target", "impression_target")
    if not rows or any(not (row.get(key) or "").strip() for row in rows for key in fields):
        raise ValueError(f"{path} requires nonempty uid, findings_target and impression_target.")
    if len({row["uid"] for row in rows}) != len(rows):
        raise ValueError(f"{path} has a repeated study ID.")
    return rows


def encode_inputs(tokenizer, findings):
    return tokenizer(
        [PREFIX + item for item in findings],
        max_length=SOURCE_LENGTH,
        truncation=True,
        return_attention_mask=False,
    ).input_ids


def encode_studies(tokenizer, rows):
    inputs = encode_inputs(tokenizer, [r["findings_target"] for r in rows])
    targets = tokenizer(
        text_target=[r["impression_target"] for r in rows],
        max_length=TARGET_LENGTH,
        truncation=True,
        return_attention_mask=False,
    ).input_ids
    return list(zip(inputs, targets, strict=True))


def padded(tokenizer, ids, device):
    return tokenizer.pad({"input_ids": list(ids)}, return_attention_mask=True,
                         return_tensors="pt").to(device)


def loss_batch(model, tokenizer, encoded, device):
    source_ids, target_ids = zip(*encoded)
    inputs = padded(tokenizer, source_ids, device)
    targets = padded(tokenizer, target_ids, device)
    labels = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
    return model(**inputs, labels=labels, use_cache=False).loss, sum(map(len, target_ids))


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def training_batches(encoded, size, randomizer):
    # Length-local batches avoid paying for a rare long report on every CPU step.
    shuffled = list(encoded)
    randomizer.shuffle(shuffled)
    groups = []
    for pool in batches(shuffled, size * 20):
        pool.sort(key=lambda pair: len(pair[0]) + len(pair[1]))
        groups.extend(batches(pool, size))
    randomizer.shuffle(groups)
    return groups


def log_step(phase, step, total, start, args, details=""):
    if step == 1 or step == total or step % args.log_every == 0:
        elapsed = monotonic() - start
        clock = f", {elapsed:.1f}s elapsed, {(total - step) * elapsed / step:.0f}s left" if args.timing else ""
        print(f"{phase} {step}/{total}{details}{clock}", flush=True)


def generate(model, tokenizer, ids, device):
    import torch

    with torch.inference_mode():
        inputs = padded(tokenizer, ids, device)
        output = model.generate(**inputs)
    return tokenizer.batch_decode(output, skip_special_tokens=True)


def save_predictions(model, tokenizer, rows, ids, path, args, device):
    temporary = path.with_suffix(".csv.tmp")
    start = monotonic()
    total = math.ceil(len(rows) / args.batch_size)
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["uid", "findings_target", "impression_target", "prediction"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for step, group in enumerate(batches(rows, args.batch_size), start=1):
            offset = (step - 1) * args.batch_size
            predictions = generate(model, tokenizer, ids[offset:offset + len(group)], device)
            for row, prediction in zip(group, predictions, strict=True):
                writer.writerow({**row, "prediction": prediction})
            log_step(f"Decode {path.stem}", step, total, start, args)
    temporary.replace(path)


def train(args, torch, tokenizer_class, model_class, device):
    if args.epochs < 1 or not 0 < args.learning_rate < 1:
        raise ValueError("Provide a positive epoch count and a learning rate between 0 and 1.")
    train_rows = read_rows(args.data / "train.csv")
    validation = read_rows(args.data / "val.csv")
    if {r["uid"] for r in train_rows} & {r["uid"] for r in validation}:
        raise ValueError("Training and validation share study IDs.")
    randomizer = random.Random(args.seed)
    torch.manual_seed(args.seed)
    cache = args.output / "cache"
    tokenizer = tokenizer_class.from_pretrained(args.base_model, cache_dir=cache)
    model = model_class.from_pretrained(args.base_model, cache_dir=cache).to(device)
    model.generation_config.num_beams = args.num_beams or 2
    model.generation_config.max_new_tokens = args.max_new_tokens or TARGET_LENGTH
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.output.mkdir(exist_ok=True, parents=True)
    checkpoint = args.output / "checkpoint"
    train_encoded = encode_studies(tokenizer, train_rows)
    val_encoded = encode_studies(tokenizer, validation)
    print(f"Prepared {len(train_rows)} training and {len(validation)} validation studies; "
          f"device={device}, CPU threads={torch.get_num_threads()}, batch={args.batch_size}", flush=True)
    history = []
    best_loss = math.inf
    best_epoch = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = monotonic()
        groups = training_batches(train_encoded, args.batch_size, randomizer)
        for step, group in enumerate(groups, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = loss_batch(model, tokenizer, group, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % args.log_every == 0 or step == len(groups):
                log_step(f"Epoch {epoch}/{args.epochs}, train", step, len(groups), start, args,
                         f", batch loss={loss.item():.4f}")
        model.eval()
        total_loss, total_tokens = 0.0, 0
        start = monotonic()
        total = math.ceil(len(validation) / args.batch_size)
        with torch.inference_mode():
            for step, group in enumerate(batches(val_encoded, args.batch_size), start=1):
                loss, token_count = loss_batch(model, tokenizer, group, device)
                total_loss += loss.item() * token_count
                total_tokens += token_count
                log_step(f"Epoch {epoch}/{args.epochs}, validation", step, total, start, args)
        val_loss = total_loss / total_tokens
        if not math.isfinite(val_loss):
            raise ValueError("Validation loss is non-finite.")
        history.append({"epoch": epoch, "val_loss_per_token": val_loss})
        print(f"Epoch {epoch}: validation loss per token {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            print(f"Saved epoch {epoch} checkpoint to {checkpoint}", flush=True)
    metadata = {
        "base_model": args.base_model, "seed": args.seed, "batch_size": args.batch_size,
        "train_studies": len(train_rows), "validation_studies": len(validation),
        "learning_rate": args.learning_rate, "best_epoch": best_epoch, "history": history,
        "cpu_threads": torch.get_num_threads(), "device": device,
        "num_beams": model.generation_config.num_beams,
        "max_new_tokens": model.generation_config.max_new_tokens,
    }
    (args.output / "training.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    del optimizer, model
    model = model_class.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
    save_predictions(model, tokenizer, validation, [ids for ids, _ in val_encoded],
                     args.output / "val_predictions.csv", args, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "seq2seq")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 4),
                        help="CPU intra-operation threads (default: at most 4)")
    parser.add_argument("--log-every", type=int, default=25, help="Steps between progress lines")
    parser.add_argument("--timing", action="store_true", help="Include elapsed time and estimated time left")
    parser.add_argument("--num-beams", type=int, help="Generation beams; train defaults to 2, predict uses the checkpoint")
    parser.add_argument("--max-new-tokens", type=int, help="Generation limit; train defaults to 128, predict uses the checkpoint")
    commands = parser.add_subparsers(dest="action", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--base-model", default="google-t5/t5-small", help="Hub ID or local model path")
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--learning-rate", type=float, default=0.0001)
    fit.add_argument("--seed", type=int, default=42)
    predict = commands.add_parser("predict")
    predict.add_argument("--findings", required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--split", choices=["val", "test"], required=True)
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.log_every) < 1:
        parser.error("--batch-size, --threads and --log-every must be positive")
    if any(value is not None and value < 1 for value in (args.num_beams, args.max_new_tokens)):
        parser.error("--num-beams and --max-new-tokens must be positive")
    if args.action == "predict" and not args.findings.strip():
        parser.error("--findings must contain a description")
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as error:
        parser.exit(1, f"The T5 workflow requires PyTorch and Transformers: {error}\n")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.action == "train":
        train(args, torch, AutoTokenizer, AutoModelForSeq2SeqLM, device)
        return
    checkpoint = args.output / "checkpoint"
    if not (checkpoint / "config.json").is_file():
        parser.error(f"No trained T5 checkpoint in {checkpoint}. Run train first.")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
    if args.num_beams is not None:
        model.generation_config.num_beams = args.num_beams
    if args.max_new_tokens is not None:
        model.generation_config.max_new_tokens = args.max_new_tokens
    if args.action == "predict":
        print(generate(model, tokenizer, encode_inputs(tokenizer, [args.findings]), device)[0])
    else:
        rows = read_rows(args.data / f"{args.split}.csv")
        ids = encode_inputs(tokenizer, [r["findings_target"] for r in rows])
        save_predictions(model, tokenizer, rows, ids, args.output / f"{args.split}_predictions.csv", args, device)


if __name__ == "__main__":
    main()
