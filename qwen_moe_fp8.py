import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

import modelopt.torch.quantization as mtq
import modelopt.torch.utils.dataset_utils as dataset_utils


MODEL_ID = ""   
CALIB_JSONL = "fp8_data.jsonl"
OUTPUT_DIR = ""
MAX_CALIB_LEN = 2048
BATCH_SIZE = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -------------------
# DATASET from messages
# -------------------
class MessagesDataset(Dataset):
    """
    Each line: {"messages":[{"role": "...", "content": "..."}, ...]}
    We build a prompt from system + user messages.
    """
    def __init__(self, path, tokenizer, max_len=2048):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_len = max_len

        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                msgs = obj.get("messages", [])
                if not msgs:
                    continue

                parts = []
                for m in msgs:
                    role = m.get("role")
                    content = (m.get("content") or "").strip()
                    if not content:
                        continue
                    if role in ("system", "user"):
                        parts.append(content)

                if not parts:
                    continue

                prompt = "\n\n".join(parts)
                self.samples.append(prompt)

        if not self.samples:
            raise ValueError(f"No usable messages found in {path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text = self.samples[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        return enc["input_ids"][0]


def collate_fn(batch):
    batch = [b for b in batch if b.numel() > 0]
    if not batch:
        raise RuntimeError("Empty batch in collate_fn")

    max_len = max(t.size(0) for t in batch)
    input_ids = torch.full(
        (len(batch), max_len),
        fill_value=tokenizer.pad_token_id,
        dtype=torch.long,
    )
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)

    for i, t in enumerate(batch):
        L = t.size(0)
        input_ids[i, :L] = t
        attention_mask[i, :L] = 1

    return {"input_ids": input_ids, "attention_mask": attention_mask}

print(f"Loading model {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)
model.to(DEVICE)
model.eval()

print(f"Building calibration dataloader from {CALIB_JSONL}...")
calib_dataset = MessagesDataset(CALIB_JSONL, tokenizer, max_len=MAX_CALIB_LEN)
calib_dataloader = DataLoader(
    calib_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
)


# 1) Select FP8 config
config = mtq.FP8_DEFAULT_CFG

# 2) Build forward loop using ModelOpt helper
#    IMPORTANT: signature is create_forward_loop(..., dataloader=calib_dataloader)
#calibrate_loop = dataset_utils.create_forward_loop(
#    dataloader=calib_dataloader,
#    model=model,
#    device=DEVICE
#)

# 3) PTQ with in-place replacement to quantized modules
#print("Starting FP8 quantization...")
#with torch.no_grad():
#    mtq.quantize(model, config, forward_loop=calibrate_loop)

#print("Quantization complete. Saving quantized model...")
#os.makedirs(OUTPUT_DIR, exist_ok=True)
#model.save_pretrained(OUTPUT_DIR)
#tokenizer.save_pretrained(OUTPUT_DIR)
#print(f"✔ FP8 quantized model saved to: {OUTPUT_DIR}")
def forward_loop(m):
    m.eval()
    for batch in calib_dataloader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.no_grad():
            _ = m(**batch)

print("Starting FP8 quantization...")
with torch.no_grad():
    mtq.quantize(model, config, forward_loop=forward_loop)

print("Quantization complete. Saving quantized model...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✔ FP8 quantized model saved to: {OUTPUT_DIR}")
