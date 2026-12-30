"""Turn the fine-tuned model into the small ONNX file the website runs.

    python training/export_onnx.py SAVED_MODEL_DIR OUTPUT.onnx

Needs torch, transformers, onnx and onnxscript. Quantizing stores each weight in 8 bits
instead of 32, which makes the file about four times smaller.
"""
import sys
import tempfile
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel


class LastHiddenState(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).last_hidden_state


saved, output = sys.argv[1], sys.argv[2]
model = LastHiddenState(AutoModel.from_pretrained(saved, attn_implementation="eager")).eval()
names = ["input_ids", "attention_mask", "token_type_ids"]
example = tuple(torch.ones(2, 16, dtype=torch.long) for _ in names)
with tempfile.TemporaryDirectory() as folder:
    full = str(Path(folder) / "model.onnx")
    torch.onnx.export(model, example, full, input_names=names, output_names=["last_hidden_state"],
                      dynamic_axes={n: {0: "batch", 1: "length"} for n in names}, opset_version=17, dynamo=False)
    quantize_dynamic(full, output, weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
print(f"Saved {output}: {Path(output).stat().st_size / 1e6:.0f} MB")
