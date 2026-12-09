#!/usr/bin/env python3
"""Run the upstream Unlimited-SVG model on one image (the reference of plan 5.14).

  reference_run.py --snapshot DIR --image FILE --out DIR [--capture | --capture-extended]
                   [--vision bf16|fp32] [--decoder bf16|fp32] [--record-steps]
                   [--no-prepare] [--max-new-tokens N] [--allow-other-torch]
  reference_run.py --snapshot DIR --dry-run [--allow-other-torch]

DIR is a full local snapshot of baidu/Unlimited-SVG at revision
b639846504cd82058351bd2db65da17c4a848b6c. Run it with the reference interpreter
(the bench's refpy.py: torch 2.13.0+rocm10.1.0, transformers 4.46.3, tokenizers
0.20.3) inside runtime-test with the GPU allowed; --dry-run needs no GPU.

How the model is loaded. The five upstream Python files are read once, checked
against the SHA-256 values below (plan appendix A.2), and executed from those
verified bytes as the modules of one private package; nothing else can be
imported from it. The model class is then constructed directly with
local_files_only=True: no remote-code loading (trust_remote_code is never set),
no download, and safetensors only (no pickle). The configuration and the model
are loaded the way transformers' AutoModel does for this checkpoint (config
first, then the model with that config); the tokenizer is the checkpoint's
PreTrainedTokenizerFast.

Generation is the model card's, with the bench's overrides (bench/harness/ref_run.py):
infer(prompt="<image> SVG:", base_size=2048, image_size=2048, crop_mode=False,
eval_mode=True), with generate() forced to max_new_tokens=30000,
no_repeat_ngram_size=0, do_sample=False, repetition_penalty=1.

Precision (plan 10, N1 and N2). The default, --vision bf16 --decoder bf16, is
the model card's run: BF16 weights, the upstream torch.autocast(bfloat16), and
it is bit-identical to the bench capture (T5). The switches change only the
arithmetic, never the generation settings:
  --decoder fp32 --vision fp32   the reference of `--svg-precision fp32`: every
      weight widened exactly from BF16 to FP32 (model.float()) and autocast
      disabled around generate() and inside the vision tower; the pixel values
      are the card's BF16-rounded values widened exactly. This is scout C's
      `f32` variant (x1/c/xc_ref_run.py --vision fp32 --decoder fp32).
  --decoder fp32 --vision bf16   scout C's `d32`: the vision tower (SAM, CLIP,
      projector) exactly as the card (BF16 weights under BF16 autocast); the
      projector's BF16 output is widened exactly before it is scattered into
      the FP32 embeddings; the decoder and the logits in FP32.
  --decoder bf16 --vision fp32   scout C's `v32`: FP32 vision tower whose
      projector output is rounded once to BF16 (what the BF16 decoder receives
      in the card's run too); decoder as the card.
TF32 is disabled when either part is FP32. --record-steps writes steps.npz: for every
generated position the argmax id, its log-probability and the top-1 minus
top-2 margin of the scores generate() selects from (the logits, widened to
FP32 by transformers), so a divergence can be judged by its margin.

Output, as the bench's: prepared.png, token_ids.json, raw.txt, output.svg (when
an <svg> is found), meta.json and, with a capture, tensors/<name>.npy (values
widened to float32). --capture saves the bench's set: pixel_values_global,
input_ids, images_seq_mask, sam_out, clip_out, projected, input_embeds,
layer_NN_out, layer_NN_router_topk_idx/_weight, final_norm_out,
logits_step0..7. --capture-extended adds, each from the first (prefill) call:
  sam.patch_embed [1,128,128,768]   sam.pos_embed_resized [1,128,128,768]
  sam.block.N [1,128,128,768]       sam.block.2.rel_pos_h, sam.block.2.rel_pos_w [255,64]
  sam.neck [1,256,128,128] (NCHW)   sam.net_2 [1,512,64,64] (NCHW)
  clip.pos_resized [1,1025,1024]    clip.layer.N [1,1025,1024]
  layer.0.attn_out, layer.0.mlp_out, layer.1.attn_out, layer.1.mlp_out [1,1060,1280]
  layer.1.router_logits [1060,64]   rope.inv_freq [64]
Layouts are those of the PyTorch modules; meta.json lists every shape.
The relative-position tables are recovered exactly from the gathered table
get_rel_pos returns (entry q - k + 127); the router logits are recomputed in
the gate's own forward pre-hook with the gate's own expression.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"
TORCH_GIT_VERSION = "a8ec1f47c5b233927bf23f5cd8f68db3475af226"
SHARD = "model-00001-of-000001.safetensors"
SHARD_BYTES = 6672547088
SHARD_SHA256 = "50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc"
UPSTREAM_SHA256 = {
    "modeling_unlimitedsvg.py": "70441ac5ab818a2f0f20b310f82b928939e26dc32d0d2c3a4d1a7c1b8b3f2911",
    "modeling_deepseekv2.py": "fb290a754c1d7723114597a1b8f3401f5c10e07e0d8cfe590a91b707dd576597",
    "deepencoder.py": "0ae2fb6d1e5ae8cf100fc32f854830acd08c821a0a1f23a94a76588c222ddcf2",
    "conversation.py": "ec7b6ce89bcda643de1f43269ffa66a7b2e65dc3ed30e427958f776546b4ba03",
    "configuration_deepseek_v2.py": "6ab21f29a4722e26fa28c8e0d4277591689a598df17cf6c712330e8f62b3fc7c",
}
PACKAGE = "unlimited_svg_upstream"
PROMPT = "<image> SVG:"
SIZE = 2048
GRAY = (127, 127, 127)


class VerifiedPackage(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves PACKAGE and PACKAGE.<stem> from source bytes whose hashes were checked."""

    def __init__(self, sources: dict[str, tuple[Path, bytes]]):
        self.sources = sources

    def find_spec(self, fullname, path=None, target=None):
        if fullname == PACKAGE:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        prefix = PACKAGE + "."
        if fullname.startswith(prefix) and fullname[len(prefix):] in self.sources:
            origin = str(self.sources[fullname[len(prefix):]][0])
            spec = importlib.machinery.ModuleSpec(fullname, self, origin=origin)
            spec.has_location = True
            return spec
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if module.__name__ == PACKAGE:
            module.__path__ = []  # no file system search inside the package
            return
        path, source = self.sources[module.__name__[len(PACKAGE) + 1:]]
        exec(compile(source, str(path), "exec"), module.__dict__)


def load_upstream(snapshot: Path):
    """Hash-check the five upstream files and import them; returns the modeling module."""
    sources, hashes = {}, {}
    for name, expected in UPSTREAM_SHA256.items():
        path = snapshot / name
        source = path.read_bytes()
        actual = hashlib.sha256(source).hexdigest()
        hashes[name] = actual
        if actual != expected:
            raise SystemExit(f"{path}: SHA-256 {actual}, expected {expected} (revision {REVISION})")
        sources[name[:-3]] = (path, source)
    if PACKAGE in sys.modules:
        raise SystemExit(f"module {PACKAGE} is already loaded")
    sys.meta_path.insert(0, VerifiedPackage(sources))
    modeling = importlib.import_module(f"{PACKAGE}.modeling_unlimitedsvg")
    return modeling, hashes


def check_torch(torch, allow_other: bool) -> dict:
    info = {"torch": torch.__version__, "torch_git_version": torch.version.git_version,
            "hip": torch.version.hip, "allow_other_torch": allow_other}
    print(f"torch {torch.__version__} git {torch.version.git_version} hip {torch.version.hip}", flush=True)
    if torch.version.git_version != TORCH_GIT_VERSION and not allow_other:
        raise SystemExit(f"torch git {torch.version.git_version} is not the reference's {TORCH_GIT_VERSION}; "
                         "pass --allow-other-torch to run anyway (recorded in meta.json)")
    return info


# The model card's preprocessing, as bench/harness/prepare.py (this project's own).
def flatten_alpha(image):
    from PIL import Image
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_file(source: Path, destination: Path) -> None:
    from PIL import Image, ImageOps
    with Image.open(source) as image:
        prepared = ImageOps.pad(flatten_alpha(ImageOps.exif_transpose(image)), (SIZE, SIZE),
                                method=Image.Resampling.BICUBIC, color=GRAY)
        prepared.save(destination)


def content_box(source: Path):
    """(left, top, right, bottom) of the content inside the padded square."""
    from PIL import Image, ImageOps
    with Image.open(source) as image:
        oriented = ImageOps.exif_transpose(image)
        mask = ImageOps.pad(Image.new("L", oriented.size, 255), (SIZE, SIZE),
                            method=Image.Resampling.NEAREST, color=0)
        return list(mask.getbbox())


def dry_run(args) -> int:
    import torch
    import tokenizers
    import transformers
    from transformers import PreTrainedTokenizerFast

    report = {"mode": "dry-run", "snapshot": str(args.snapshot), "revision": REVISION,
              **check_torch(torch, args.allow_other_torch)}
    modeling, hashes = load_upstream(args.snapshot)
    report["upstream_sha256_verified"] = hashes
    report["imported"] = sorted(name for name in sys.modules if name.startswith(PACKAGE))
    config = modeling.UnlimitedSVGConfig.from_pretrained(str(args.snapshot), local_files_only=True)
    report["config"] = {"class": type(config).__name__, "hidden_size": config.hidden_size,
                        "num_hidden_layers": config.num_hidden_layers, "vocab_size": config.vocab_size,
                        "use_mla": config.use_mla, "rms_norm_eps": config.rms_norm_eps,
                        "rope_theta": config.rope_theta, "scoring_func": config.scoring_func}
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(args.snapshot), local_files_only=True)
    report["tokenizer"] = {"class": type(tokenizer).__name__, "eos_token_id": tokenizer.eos_token_id,
                           "bos_token_id": tokenizer.bos_token_id,
                           "prompt_ids": tokenizer.encode(PROMPT, add_special_tokens=False)}
    shard = args.snapshot / SHARD
    report["shard_bytes"] = shard.stat().st_size
    if report["shard_bytes"] != SHARD_BYTES:
        raise SystemExit(f"{shard}: {report['shard_bytes']} bytes, expected {SHARD_BYTES}")
    report["model_class"] = modeling.UnlimitedSVGForCausalLM.__name__
    report["versions"] = {"python": platform.python_version(), "transformers": transformers.__version__,
                          "tokenizers": tokenizers.__version__}
    report["status"] = "pass"
    print(json.dumps(report, indent=1))
    return 0


def set_precision(torch, model, vision: str, decoder: str) -> dict:
    """Switch the loaded BF16 model to the requested arithmetic (see the module docstring)."""
    if "fp32" in (vision, decoder):  # the default BF16 path is left exactly as the card runs it
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    core = model.model
    tower = (core.sam_model, core.vision_model, core.projector)

    def wrap(module, dtype, cast_out=None):
        """Run module.forward with floating inputs cast to dtype, autocast on (bf16) or off (fp32)."""
        forward = module.forward

        def wrapped(*positional, **keywords):
            cast = (lambda x: x.to(dtype) if torch.is_tensor(x) and x.is_floating_point() else x)
            with torch.autocast("cuda", enabled=dtype == torch.bfloat16, dtype=torch.bfloat16):
                output = forward(*[cast(x) for x in positional], **{k: cast(x) for k, x in keywords.items()})
            return output.to(cast_out) if cast_out is not None else output
        module.forward = wrapped

    if decoder == "fp32":
        model.float()
        if vision == "bf16":
            for module in tower:
                module.to(torch.bfloat16)  # exact: the weights were BF16 before model.float()
            wrap(core.sam_model, torch.bfloat16)
            wrap(core.vision_model, torch.bfloat16)
            wrap(core.projector, torch.bfloat16, cast_out=torch.float32)
        else:
            for module in tower:
                wrap(module, torch.float32)
    elif vision == "fp32":
        for module in tower:
            module.float()
        wrap(core.sam_model, torch.float32)
        wrap(core.vision_model, torch.float32)
        wrap(core.projector, torch.float32, cast_out=torch.bfloat16)
    dtypes = {name: str(next(getattr(core, name).parameters()).dtype)
              for name in ("sam_model", "vision_model", "projector", "layers", "embed_tokens")}
    dtypes["lm_head"] = str(model.lm_head.weight.dtype)
    return {"vision": vision, "decoder": decoder, "param_dtypes": dtypes,
            "autocast_in_generate": decoder == "bf16",
            "allow_tf32": [torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32]}


def run(args) -> int:
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"refusing non-empty output directory {args.out}")
    import numpy as np
    import torch
    import torch.nn.functional as F
    import tokenizers
    import transformers
    import PIL
    from PIL import Image
    from safetensors.torch import load_file
    from transformers import (LogitsProcessor, LogitsProcessorList, PreTrainedTokenizerFast, StoppingCriteria,
                              StoppingCriteriaList)

    torch_info = check_torch(torch, args.allow_other_torch)
    if not torch.cuda.is_available():
        raise SystemExit("the upstream infer() hard-codes .cuda(); no ROCm device is visible "
                         "(run inside runtime-test --allow-gpu)")
    device = torch.cuda.get_device_name(0)
    print(f"device {device}", flush=True)
    modeling, hashes = load_upstream(args.snapshot)
    deepencoder = sys.modules[f"{PACKAGE}.deepencoder"]
    args.out.mkdir(parents=True, exist_ok=True)

    prepared = args.out / "prepared.png"
    if args.no_prepare:
        prepared.write_bytes(args.image.read_bytes())
    else:
        prepare_file(args.image, prepared)
    prepared_sha256 = hashlib.sha256(prepared.read_bytes()).hexdigest()

    started = time.time()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(args.snapshot), local_files_only=True)
    load_kwargs = dict(use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation="eager",
                       low_cpu_mem_usage=False, state_dict=load_file(args.snapshot / SHARD))
    # What AutoModel does with this checkpoint: the config with the unused
    # loading arguments returned, then the model class with that config.
    config, model_kwargs = modeling.UnlimitedSVGConfig.from_pretrained(
        str(args.snapshot), return_unused_kwargs=True, local_files_only=True, **load_kwargs)
    model = modeling.UnlimitedSVGForCausalLM.from_pretrained(
        str(args.snapshot), config=config, local_files_only=True, **model_kwargs).eval().cuda()
    load_seconds = time.time() - started
    precision = set_precision(torch, model, args.vision, args.decoder)
    print(f"precision {json.dumps(precision)}", flush=True)

    capture = "extended" if args.capture_extended else ("bench" if args.capture else "none")
    tensors_dir = args.out / "tensors"
    shapes: dict[str, list[int]] = {}
    calls: dict[str, int] = {}
    handles, restores, notes = [], [], []

    def save(name, tensor):
        tensors_dir.mkdir(exist_ok=True)
        tensor = tensor.detach()
        array = tensor.float().cpu().numpy() if tensor.is_floating_point() else tensor.cpu().numpy()
        np.save(tensors_dir / f"{name}.npy", array)
        shapes[name] = list(array.shape)

    def first(key):
        n = calls.get(key, 0)
        calls[key] = n + 1
        return n == 0

    core = model.model
    if capture != "none":
        # The bench's set, unchanged (bench/harness/ref_run.py).
        def pre_core(module, positional, keywords):
            if first("core"):
                save("pixel_values_global", keywords["images"][0][1])
                save("input_ids", keywords["input_ids"])
                save("images_seq_mask", keywords["images_seq_mask"])
        handles.append(core.register_forward_pre_hook(pre_core, with_kwargs=True))

        def output_hook(name, index=None):
            def hook(module, positional, output):
                if first(name):
                    save(name, output if index is None else output[index])
            return hook
        handles.append(core.sam_model.register_forward_hook(output_hook("sam_out")))
        handles.append(core.vision_model.register_forward_hook(output_hook("clip_out")))
        handles.append(core.projector.register_forward_hook(output_hook("projected")))

        def pre_layer0(module, positional, keywords):
            if first("embeds"):
                save("input_embeds", positional[0] if positional else keywords["hidden_states"])
        handles.append(core.layers[0].register_forward_pre_hook(pre_layer0, with_kwargs=True))
        for i, layer in enumerate(core.layers):
            def layer_hook(module, positional, output, i=i):
                if first(f"layer{i}"):
                    save(f"layer_{i:02d}_out", output[0] if isinstance(output, tuple) else output)
            handles.append(layer.register_forward_hook(layer_hook))
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if gate is not None:
                def gate_hook(module, positional, output, i=i):
                    if first(f"gate{i}"):
                        save(f"layer_{i:02d}_router_topk_idx", output[0])
                        save(f"layer_{i:02d}_router_topk_weight", output[1])
                handles.append(gate.register_forward_hook(gate_hook))
        handles.append(core.norm.register_forward_hook(output_hook("final_norm_out")))

        def head_hook(module, positional, output):
            n = calls.get("lm_head", 0)
            calls["lm_head"] = n + 1
            if n < 8:
                save(f"logits_step{n}", output[:, -1, :])
        handles.append(model.lm_head.register_forward_hook(head_hook))

    if capture == "extended":
        sam = core.sam_model
        handles.append(sam.patch_embed.register_forward_hook(output_hook("sam.patch_embed")))
        for i, block in enumerate(sam.blocks):
            handles.append(block.register_forward_hook(output_hook(f"sam.block.{i}")))
        handles.append(sam.neck.register_forward_hook(output_hook("sam.neck")))
        handles.append(sam.net_2.register_forward_hook(output_hook("sam.net_2")))
        for i, layer in enumerate(core.vision_model.transformer.layers):
            handles.append(layer.register_forward_hook(output_hook(f"clip.layer.{i}")))
        for i in (0, 1):
            handles.append(core.layers[i].self_attn.register_forward_hook(
                output_hook(f"layer.{i}.attn_out", 0)))
            handles.append(core.layers[i].mlp.register_forward_hook(output_hook(f"layer.{i}.mlp_out")))

        def router_logits(module, positional):
            if first("router_logits"):
                hidden = positional[0]
                hidden = hidden.view(-1, hidden.shape[-1])
                # MoEGate.forward's own expression, under the same autocast.
                save("layer.1.router_logits",
                     F.linear(hidden.type(torch.float32), module.weight.type(torch.float32), None))
        handles.append(core.layers[1].mlp.gate.register_forward_pre_hook(router_logits))

        # Module-level functions the encoders call by global name.
        current = {"sam_block": None, "rel": 0}

        def wrap(name, on_result):
            original = getattr(deepencoder, name)

            def wrapper(*positional, **keywords):
                result = original(*positional, **keywords)
                on_result(result)
                return result
            setattr(deepencoder, name, wrapper)
            restores.append(lambda: setattr(deepencoder, name, original))

        wrap("get_abs_pos_sam", lambda r: first("sam_pos") and save("sam.pos_embed_resized", r))
        wrap("get_abs_pos", lambda r: first("clip_pos") and save("clip.pos_resized", r))

        def on_rel(gathered):
            # Block 2 calls get_rel_pos for the height table, then the width table.
            if current["sam_block"] != 2 or current["rel"] >= 2:
                return
            q, k = gathered.shape[0], gathered.shape[1]
            if q != k:
                raise SystemExit(f"unexpected relative-position table shape {tuple(gathered.shape)}")
            table = torch.cat([gathered[0].flip(0), gathered[1:, 0]], dim=0)  # entry q - k + (k - 1)
            save("sam.block.2.rel_pos_h" if current["rel"] == 0 else "sam.block.2.rel_pos_w", table)
            current["rel"] += 1
        wrap("get_rel_pos", on_rel)
        for i, block in enumerate(sam.blocks):
            def enter(module, positional, i=i):
                current["sam_block"] = i
            handles.append(block.register_forward_pre_hook(enter))

        rotary = getattr(core.layers[0].self_attn, "rotary_emb", None)
        if rotary is not None and hasattr(rotary, "inv_freq"):
            save("rope.inv_freq", rotary.inv_freq)
        else:
            notes.append("rope.inv_freq not captured: layer 0 attention has no rotary_emb.inv_freq")

    class Clock(StoppingCriteria):
        """Never stops; records time to first token and a rate trace every 500 tokens."""

        def __init__(self):
            self.start = None
            self.prompt_tokens = 0
            self.trace = []

        def __call__(self, input_ids, scores, **keywords):
            n = input_ids.shape[1] - self.prompt_tokens
            if n == 1 or n % 500 == 0:
                self.trace.append((n, round(time.time() - self.start, 3)))
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    class Record(LogitsProcessor):
        """Records argmax, its log-probability and the top-1 minus top-2 margin; never changes the scores."""

        def __init__(self):
            self.rows = []

        def __call__(self, input_ids, scores):
            s = scores[0].float()
            top = torch.topk(s, 2)
            self.rows.append(torch.stack([top.indices[0].float(), torch.log_softmax(s, -1)[top.indices[0]],
                                          top.values[0] - top.values[1]]))
            return scores

    clock, generation = Clock(), {}
    record = Record() if args.record_steps else None
    original_generate = model.generate

    def generate(*positional, **keywords):
        keywords.pop("temperature", None)
        keywords.update(max_new_tokens=args.max_new_tokens, no_repeat_ngram_size=0, do_sample=False,
                        repetition_penalty=1)
        keywords["stopping_criteria"] = StoppingCriteriaList([clock])
        if record is not None:
            keywords["logits_processor"] = LogitsProcessorList([record])
        ids = positional[0] if positional else keywords["input_ids"]
        clock.prompt_tokens = generation["prompt_tokens"] = int(ids.shape[1])
        torch.cuda.synchronize()
        clock.start = time.time()
        if args.decoder == "fp32":
            # infer() wraps generate() in torch.autocast(bfloat16); the FP32 decoder runs with it off.
            with torch.autocast("cuda", enabled=False):
                output = original_generate(*positional, **keywords)
        else:
            output = original_generate(*positional, **keywords)
        torch.cuda.synchronize()
        generation["seconds"] = time.time() - clock.start
        generation["ids"] = output[0, ids.shape[1]:].tolist()
        return output
    model.generate = generate

    started = time.time()
    try:
        with torch.inference_mode():
            raw = model.infer(tokenizer, prompt=PROMPT, image_file=str(prepared),
                              output_path=str(args.out / "_infer"), base_size=SIZE, image_size=SIZE,
                              crop_mode=False, eval_mode=True)
    finally:
        for handle in handles:
            handle.remove()
        for restore in restores:
            restore()
    total_seconds = time.time() - started

    ids = generation["ids"]
    eos = tokenizer.eos_token_id
    ends_with_eos = bool(ids and ids[-1] == eos)
    (args.out / "token_ids.json").write_text(json.dumps(
        {"prompt_tokens": generation["prompt_tokens"], "eos_token_id": eos, "ends_with_eos": ends_with_eos,
         "ids": ids}))
    (args.out / "raw.txt").write_text(raw, encoding="utf-8")
    if record is not None and record.rows:
        steps = torch.stack(record.rows).cpu().numpy()
        np.savez_compressed(args.out / "steps.npz", argmax=steps[:, 0].astype(np.int64),
                            top1_logprob=steps[:, 1], margin=steps[:, 2])
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    xml_valid, xml_error = False, None
    if match:
        (args.out / "output.svg").write_text(match.group(), encoding="utf-8")
        try:
            ElementTree.fromstring(match.group())
            xml_valid = True
        except ElementTree.ParseError as error:
            xml_error = repr(error)
    n = len(ids)
    ttft = clock.trace[0][1] if clock.trace else None
    with Image.open(args.image) as image:
        input_size = list(image.size)
    meta = {
        "input": str(args.image), "input_size": input_size,
        "prepared_content_box": None if args.no_prepare else content_box(args.image),
        "prepared_png_sha256": prepared_sha256, "prompt": PROMPT, "model_revision": REVISION,
        "model_dir": str(args.snapshot), "safetensors_sha256_expected": SHARD_SHA256,
        "loader": "hash-checked explicit import of the upstream package; model class constructed directly",
        "upstream_sha256_verified": hashes, **torch_info,
        "new_tokens": n, "ends_with_eos": ends_with_eos, "hit_max_new_tokens": n >= args.max_new_tokens,
        "prompt_tokens": generation["prompt_tokens"], "generate_seconds": round(generation["seconds"], 3),
        "infer_total_seconds": round(total_seconds, 3), "model_load_seconds": round(load_seconds, 3),
        "ttft_seconds": ttft, "tokens_per_second": round(n / generation["seconds"], 3) if n else None,
        "decode_tokens_per_second_after_first":
            round((n - 1) / (generation["seconds"] - ttft), 3) if ttft and n > 1 else None,
        "rate_trace_tokens_seconds": clock.trace, "svg_found": bool(match), "xml_valid": xml_valid,
        "xml_error": xml_error, "raw_chars": len(raw), "capture": capture,
        "captured_tensors": sorted(f"{name}.npy" for name in shapes), "captured_shapes": shapes,
        "capture_notes": notes,
        "generation": dict(max_new_tokens=args.max_new_tokens, do_sample=False, repetition_penalty=1,
                           no_repeat_ngram_size=0, base_size=SIZE, image_size=SIZE, crop_mode=False,
                           eval_mode=True, attn_implementation="eager", dtype="bfloat16"),
        "precision": precision, "steps_recorded": bool(record is not None and record.rows),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "hip": torch.version.hip,
                     "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                     "pillow": PIL.__version__, "numpy": np.__version__,
                     "torchvision": __import__("torchvision").__version__,
                     "safetensors": __import__("safetensors").__version__,
                     "device": device, "host": platform.node()},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({key: meta[key] for key in
                      ("new_tokens", "ends_with_eos", "generate_seconds", "ttft_seconds",
                       "tokens_per_second", "xml_valid")}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", required=True, type=Path,
                        help="local snapshot of baidu/Unlimited-SVG at the pinned revision")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--capture", action="store_true", help="save the bench's stage tensors")
    group.add_argument("--capture-extended", action="store_true",
                       help="save the bench's stage tensors and the extended set")
    parser.add_argument("--vision", choices=("bf16", "fp32"), default="bf16",
                        help="vision tower arithmetic (default: the card's BF16)")
    parser.add_argument("--decoder", choices=("bf16", "fp32"), default="bf16",
                        help="decoder and logits arithmetic (default: the card's BF16)")
    parser.add_argument("--record-steps", action="store_true",
                        help="write steps.npz (argmax, log-probability, top-1 minus top-2 margin per step)")
    parser.add_argument("--no-prepare", action="store_true",
                        help="--image is already the padded 2048x2048 PNG; copy it unchanged")
    parser.add_argument("--max-new-tokens", type=int, default=30000)
    parser.add_argument("--allow-other-torch", action="store_true",
                        help="run with a torch other than the reference's (recorded in meta.json)")
    parser.add_argument("--dry-run", action="store_true",
                        help="hash checks, imports, config and tokenizer on the CPU; no weights, no GPU")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.dry_run:
        return dry_run(args)
    if args.image is None or args.out is None:
        parser.error("--image and --out are required unless --dry-run is given")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
