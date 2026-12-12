import argparse
import os
from datasets import load_dataset, concatenate_datasets
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTTrainer, SFTConfig

SYSTEM_PROMPTS = {
    "code": (
        "You are Huff Code, a lightweight, practical coding assistant. "
        "Give clean, working code first, add brief plain-English notes only when helpful, "
        "avoid conversational filler, and never use unsafe functions like eval()."
    ),
    "text": (
        "You are Huff Text, a lightweight, practical writing and organization assistant. "
        "Be clear, helpful, and direct without unnecessary filler or preambles."
    ),
}


def build_dataset(preset: str, max_samples: int, seed: int = 3407):
    """Blends domain mastery (~75%) with general instruction flexibility (~25%)."""
    if preset == "code":
        domain_ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train")
        domain_ds = domain_ds.map(
            lambda x: {
                "conversations": [
                    {"role": "user", "content": x["instruction"]},
                    {"role": "assistant", "content": x["response"]},
                ]
            },
            remove_columns=domain_ds.column_names,
        )
    elif preset == "text":
        domain_ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
        domain_ds = domain_ds.map(
            lambda x: {"conversations": x["messages"]},
            remove_columns=domain_ds.column_names,
        )
    else:
        raise ValueError(f"Unknown preset: {preset}")

    general_ds = load_dataset("mlabonne/FineTome-100k", split="train")
    general_ds = general_ds.map(
        lambda x: {
            "conversations": [
                {
                    "role": "user" if m["from"] in ("human", "user") else "assistant",
                    "content": m["value"],
                }
                for m in x["conversations"]
                if m["from"] in ("human", "user", "gpt", "assistant")
            ]
        },
        remove_columns=general_ds.column_names,
    )

    n_domain = int(max_samples * 0.75)
    n_general = max_samples - n_domain
    mixed = concatenate_datasets([
        domain_ds.shuffle(seed=seed).select(range(min(n_domain, len(domain_ds)))),
        general_ds.shuffle(seed=seed).select(range(min(n_general, len(general_ds)))),
    ]).shuffle(seed=seed)
    return mixed


def write_modelfile(output_dir: str, gguf_filename: str, system_prompt: str, context_len: int):
    modelfile_content = f'''FROM ./{gguf_filename}

PARAMETER num_ctx {context_len}
PARAMETER temperature 0.35
PARAMETER repeat_penalty 1.15
PARAMETER repeat_last_n 256
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"

SYSTEM """{system_prompt}"""
'''
    with open(os.path.join(output_dir, "Modelfile"), "w", encoding="utf-8") as f:
        f.write(modelfile_content)


def main():
    parser = argparse.ArgumentParser(description="Train and export a Huff model.")
    parser.add_argument("--base-model", required=True, help="e.g. unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit")
    parser.add_argument("--output-name", required=True, help="e.g. huff-code-1.5b")
    parser.add_argument("--preset", choices=["code", "text"], default="code")
    parser.add_argument("--output-root", default="/content/drive/MyDrive/huff-labs/models")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--quant", default="q4_k_m")
    args = parser.parse_args()

    out_dir = os.path.join(args.output_root, args.output_name)
    os.makedirs(out_dir, exist_ok=True)
    system_prompt = SYSTEM_PROMPTS[args.preset]

    # 1. Load 4-bit base model & attach LoRA
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    # 2. Format dataset with Huff system prompt
    raw_ds = build_dataset(args.preset, args.max_samples)

    def format_chat(example):
        msgs = [{"role": "system", "content": system_prompt}] + example["conversations"]
        return {"text": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)}

    train_ds = raw_ds.map(format_chat, remove_columns=raw_ds.column_names)

    # 3. Train on assistant responses only (saves compute & prevents prompt echoing)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=2,
        args=SFTConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=20,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            logging_steps=25,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=os.path.join(out_dir, "checkpoints"),
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    trainer.train()

    # 4. Save LoRA adapter + export quantized GGUF
    lora_dir = os.path.join(out_dir, "lora")
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)

    gguf_dir = os.path.join(out_dir, "gguf")
    model.save_pretrained_gguf(gguf_dir, tokenizer, quantization_method=args.quant)

    # Rename generated GGUF to match Huff naming convention
    final_gguf = f"{args.output_name}-{args.quant.upper()}.gguf"
    for fname in os.listdir(gguf_dir):
        if fname.endswith(".gguf"):
            os.replace(os.path.join(gguf_dir, fname), os.path.join(out_dir, final_gguf))
            break

    write_modelfile(out_dir, final_gguf, system_prompt, args.max_seq_length)
    print(f"Done! Saved {final_gguf} and Modelfile in {out_dir}")


if __name__ == "__main__":
    main()
