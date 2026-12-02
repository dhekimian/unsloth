#!/usr/bin/env python3
"""(gate 21: + lmga_auto, decg, decg_fm, otf_*, int8env / int8rec, afit*, ggufpk*, nf4gen*.) One tiny Unsloth training cell on gfx1151 (Linux or Windows). Observes only: JSON to --out, nothing parsed
from stdout. One cell per process (Unsloth patches leak across models); the JSON is rewritten at every stage, so a
native abort still leaves the last stage reached.

  python train5_cell.py --cell flm16 --out X.json [--steps 5]

Cells:
  env       versions, triton kernel, torch.compile, bitsandbytes NF4, `import unsloth`
  flm16     FastLanguageModel tiny Llama LoRA 16-bit, UnslothSFTTrainer, use_gradient_checkpointing="unsloth"
  flm4      the same, load_in_4bit (bitsandbytes NF4)
  vision    FastVisionModel tiny Qwen2.5-VL LoRA (vision + language layers), one image batch
  moe       FastLanguageModel tiny Qwen3-MoE LoRA, UNSLOTH_MOE_BACKEND=grouped_mm
  gemma4    FastModel tiny Gemma-4 LoRA (text batch); large-head attention patch decision
  qwen38    FastModel tiny Qwen4Exp (Qwen3.8-Flash-Next) LoRA, SFT with packing=True
  dsv4      FastLanguageModel tiny DeepSeek-V4 LoRA
  mllama    FastVisionModel tiny Mllama: patched vision encoder layer fwd + bwd on the GPU, then LoRA steps
  gen_*     greedy generate via Unsloth vs plain transformers, cache-use hook (unsloth #19420 / zoo #2757)
  plain_*   plain transformers model after `import unsloth` vs a fresh process (unsloth #19464 / zoo #2768)
  rl_decode generate -> optimizer step -> generate, decode CUDA graphs forced on (UNSLOTH_DECODE_CUDA_GRAPHS=1)
            vs eager after the step (graphs must see the updated weights)

Every training cell records: per-step losses, finite / decreasing, peak allocated memory (process-local, so a
co-tenant on the card does not move it), layer gradient-checkpointing calls, Dynamo counters, and profiler op
counts for one step (grouped_mm, checkpoint, flex / sdpa).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback

# flm16 / flm4 / rl_decode use a Llama built here (--model-dir, seeded, same bytes for every state): the trl tiny
# Llama 3.2 has head_dim 8 with hidden 8 / 4 heads, which FastLlama rebuilds as head_dim 2 (load MISMATCH).
LLAMA_TOKENIZER = "trl-internal-testing/tiny-MistralForCausalLM-0.1"
MODELS = {
    "fx32": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration (FastModel float32, head_dim 256, 600 s cap)",
    "fx16": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration (FastModel bfloat16, head_dim 256, 600 s cap)",
    "cg_forced8": "w20a 8-layer tiny Qwen3 (seed 0, B200 repro model; dpo_cg_repro.py 10 steps, UNSLOTH_BLOCK_CUDAGRAPHS=1)",
    "cg_auto8": "w20a 8-layer tiny Qwen3 (dpo_cg_repro.py 10 steps, block CUDA graphs auto)",
    "cg_forced": "trl-internal-testing/tiny-Qwen3ForCausalLM (w20a dpo_cg_repro.py, DPO ref adapter, UNSLOTH_BLOCK_CUDAGRAPHS=1)",
    "cg_auto": "trl-internal-testing/tiny-Qwen3ForCausalLM (w20a dpo_cg_repro.py, DPO ref adapter, block CUDA graphs auto)",
    "dora16": "built:llama (DoRA r16 all 7 projections, bf16, GA 2)",
    "dora16_off": "built:llama (as dora16, UNSLOTH_DORA_FACTORED_NORM=0)",
    "dora4": "built:llama (DoRA r16 all 7 projections, bitsandbytes NF4, GA 2)",
    "dora16_lr1": "built:llama (as dora16, lr 1e-3, 8 steps)",
    "dora4_lr1": "built:llama (as dora4, lr 1e-3, 8 steps)",
    "dora16_lr1_g64": "built:llama (gold of dora16_lr1)",
    "dora4_lr1_g64": "built:llama (gold of dora4_lr1)",
    "dora16_g64": "built:llama (as dora16, kill switch on, row norm in fp64 from the factors: gold trajectory)",
    "dora4_g64": "built:llama (as dora4, kill switch on, row norm in fp64 from the factors: gold trajectory)",
    "ls_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM (SFT label_smoothing_factor 0.1, GA 2)",
    "ls_qwen3_off": "trl-internal-testing/tiny-Qwen3ForCausalLM (as ls_qwen3, UNSLOTH_FUSED_LABEL_SMOOTHING=0)",
    "pk_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM (SFT packing=True, GA 4, loss-only eval steps)",
    "pk_qwen3_ef1": "trl-internal-testing/tiny-Qwen3ForCausalLM (as pk_qwen3, UNSLOTH_EVAL_EMPTY_CACHE=1)",
    "pf_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM (SFT padding_free=True, GA 4, loss-only eval steps)",
    "mgsa_llama": "built:llama (16384-token LoRA, GC unsloth: saved-attention auto routing + pinned GC offload state)",
    "mgsa_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM (16384-token LoRA, GC unsloth)",
    "mgsa_llama_sa0": "built:llama (as mgsa_llama, UNSLOTH_GC_SAVE_ATTENTION=0)",
    "mgpin_llama": "built:llama (16384-token LoRA, GC unsloth offload, 8 MiB slots)",
    "mgpin_llama_px0": "built:llama (as mgpin_llama, UNSLOTH_GC_PINNED_EXACT=0)",
    "flm16": "built:llama",
    "flm16_a8": "built:llama (optim adamw_8bit, UNSLOTH_FLAT_ADAMW8BIT unset)",
    "flm16_a8on": "built:llama (optim adamw_8bit, UNSLOTH_FLAT_ADAMW8BIT=1: unsloth #18977 fused step)",
    "studiotok": "built:llama (Studio online_tokenization + dataset_map_num_proc routing, 2-step LoRA SFT on the map rows)",
    "qvlmoe_aux": "hf-internal-testing/tiny-random-Qwen3VLMoeForConditionalGeneration (output_router_logits, aux loss, 2-step LoRA SFT)",
    "flm16_gcsave": "built:llama",
    "lpad": "built:llama",
    "lpadx": "built:llama",
    "lpadx_gemma2": "trl-internal-testing/tiny-Gemma2ForCausalLM (FastLanguageModel, left vs right pad, leak probe)",
    "lpadx_gemma2_nbc": "trl-internal-testing/tiny-Gemma2ForCausalLM (as lpadx_gemma2, UNSLOTH_BLOCK_COMPILE=0)",
    "fpskip_uns": "built:llama (4 layers, LoRA on top 2 via finetune_last_n_layers=2, GC 'unsloth')",
    "fpskip_true": "built:llama (4 layers, LoRA on top 2 via finetune_last_n_layers=2, GC True)",
    "dsv4g": "tiny-random/deepseek-v4-bf16 (step-0 logits / loss / every grad + saved-for-backward bytes, then 5 LoRA steps)",
    "rpack_bf16": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration (packed vs per-doc parity bf16 + block-varlen route counters)",
    "rpack_fp32": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration (packed vs per-doc parity fp32 + block-varlen route counters)",
    "fft16": "built:llama",
    "fft16_sroff": "built:llama",
    "flm4": "built:llama",
    "rl_decode": "built:llama",
    "gcmem": "built:llama",
    "ctnvfp4": "built:ct-nvfp4-qwen3moe",
    "ctmxfp8": "built:ct-mxfp8-qwen3moe",
    "mxfp4probe": None,
    "decode_diag": None,
    "gcnr_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "g2nr_flex": "trl-internal-testing/tiny-Gemma2ForCausalLM",
    "gcdef_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "gcnr_gemma3": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
    "gcdef_gemma3": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
    "lora_noac": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "st_minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "st_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "hd512_llama": "built:llama-hd512",
    "hd512_gemma4": "built:gemma4-global-hd512",
    "hd512_gemma4_nc": "built:gemma4-global-hd512 (UNSLOTH_COMPILE_DISABLE=1)",
    "seqcls": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "fsdp2_io": "random tiny untied Qwen3 (vocab 1024, hidden 32, 3 layers), native FSDP2 world 1 on the GPU",
    "fsdp2_gen": "random tiny untied Qwen3, native FSDP2 world 1 on the GPU, generate all / block",
    "pauto": "built:llama, torchrun 2 ranks on one GPU, UNSLOTH_PARALLEL=auto",
    "tphost": "random tiny untied Qwen3 + PEFT LoRA, tensor parallel tp=1 on the GPU, UNSLOTH_TP_EMBED_ON_CPU 1 vs 0",
    "atree": "trl-internal-testing/tiny-Qwen3ForCausalLM, TRL prefix-trie packed row vs unpacked log-probs (fast backbone)",
    "qwen38_long": "hf-tiny-v2/tiny-random-Qwen4ExpForCausalLM (2052-token packed rows)",
    "dec_mistral": "trl-internal-testing/tiny-MistralForCausalLM-0.1",
    "sft_eos": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "aol_qwen25vl": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
    "aol_gemma3_unsloth": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
    "aol_gemma3_trl": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
    "aol_qwen25vl_none": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration (no collator passed)",
    "aol_gemma3_none": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration (no collator passed)",
    "cp_ring_kernels": "(no model: unsloth.context_parallel._ring_sdpa_backends on the GPU)",
    "gkd_proc_qwen35": "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
    "gkd_proc_gemma3": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
    "mrope_pack": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
    "orpo_txt": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "orpo_txt_psoff": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "orpo_txt_unwrap": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "vision_gemma3": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
    "dpo_txt": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "dpo_txt_psforce": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "pfree_llama": "built:llama (FastLanguageModel, SFT padding_free=True)",
    "pfree_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "sftdef_steps": "built:llama (SFT, packing unset, max_steps)",
    "sftdef_epoch": "built:llama (SFT, packing unset, num_train_epochs=1)",
    "padmix_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "padmix_gemma4": "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
    "padmix_gemma3": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
    "padmix_gemma3_flex_ones": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration (flex, U = all-ones mask)",
    "padmix_gemma4_ones": "trl-internal-testing/tiny-Gemma4ForConditionalGeneration (U = all-ones mask)",
    "padmix_gemma3_flex": "trl-internal-testing/tiny-Gemma3ForConditionalGeneration (attn_implementation=flex_attention)",
    "grpo_txt": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "grpo_padeos": "trl-internal-testing/tiny-Qwen3ForCausalLM (GRPO with pad_token = eos_token, 16-token completions)",
    "grpo_padeos_ref": "trl-internal-testing/tiny-Qwen3ForCausalLM (GRPO pad_token = eos_token = <|im_end|>, chat prompts whose turn ends share the pad id, beta 0.04, num_iterations 2: old / ref scoring; unsloth #19516 + zoo #2782)",
    "grpo_padeos_refctl": "trl-internal-testing/tiny-Qwen3ForCausalLM (as grpo_padeos_ref with the distinct pad <|endoftext|>: the reference layout)",
    "grpo_zadv": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "grpo_zadv_zoff": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "grpo_pack": "trl-internal-testing/tiny-Qwen3ForCausalLM (GRPO, mixed-length prompts, packing verify state)",
    "warm": "built:llama, tiny compiled LoRA job twice on one TORCHINDUCTOR_CACHE_DIR",
    "fp32attn": "trl-internal-testing/tiny-Qwen3ForCausalLM in float32, no autocast, vs HF fp32 eager",
    "grpo_pg": "trl-internal-testing/tiny-Qwen3ForCausalLM (long shared prompt, 4 generations)",
    "grpo_pg_short": "tiny-Qwen3 GRPO, 8 short prompts x 4 gens, default GA (PrefixGrouper gate must decline)",
    "grpo_pg_long": "tiny-Qwen3 GRPO, 8 ~1.2K-token prompts x 4 gens, default GA (PrefixGrouper must engage at head)",
    "grpo_pg_long_kl": "as grpo_pg_long with beta 0.04 (reference log-probs through the no-grad PrefixGrouper path)",
    "plelens": "hf-tiny-v2/tiny-random-Qwen4ExpForCausalLM",
    "granite_gc": "built:granitemoehybrid (attention layers, from tests/test_granitemoehybrid_float16.py, widened)",
    "moeaux_nr": "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
    "moeaux_gc_qwen3moe": "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
    "moeaux_gc_gptoss": "trl-internal-testing/tiny-GptOssForCausalLM",
    "moesft_qwen3moe": "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
    "moesft_gptoss": "trl-internal-testing/tiny-GptOssForCausalLM",
    "moesft_qwen35moe": "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
    "gkd": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "dec_whisper": "hf-internal-testing/tiny-random-WhisperForConditionalGeneration",
    "dec_gemma3n": "built:gemma3n-shared-kv (config from tests/test_generic_decode_graphs_shared_kv.py)",
    "bclens": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "bswap": "trl-internal-testing/tiny-Qwen3ForCausalLM",
    "tok_save": "built:llama",
    "grpo_vl": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
    "qat_int4": "trl-internal-testing/small-Qwen3ForCausalLM (QAT int4)",
    "qat_int8": "trl-internal-testing/small-Qwen3ForCausalLM (QAT int8)",
    "qat_int4_ri0": "small-Qwen3 QAT int4, UNSLOTH_QAT_ROUND_INPLACE=0",
    "qat_int8_ri0": "small-Qwen3 QAT int8, UNSLOTH_QAT_ROUND_INPLACE=0",
    "grpo_txt_ts1": "trl-internal-testing/tiny-Qwen3ForCausalLM (UNSLOTH_GRPO_TRUNCATED_SUPPORT=1, top_p 0.9, min_p 0.05)",
    "grpo_txt_ts1_kr0": "tiny-Qwen3 GRPO ts1 + UNSLOTH_GRPO_KEPT_SET_RECOMPUTE=0",
    "keptset_scorer": "synthetic bf16 V=151936 H=896 4x512 kept-set scorer",
    "keptset_scorer_kr0": "kept-set scorer, UNSLOTH_GRPO_KEPT_SET_RECOMPUTE=0",
    "vlmpack_parity": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration (packed vs per-doc parity fp32)",
    "vlmpack_parity_bf16": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration (packed vs per-doc parity bf16)",
    "vlmpack_parity_k0": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration (parity, UNSLOTH_VLM_MROPE_PACKING=0)",
    "vlmpack_sft": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration (vision SFT padding_free=True)",
    "vlmpack_sft_k0": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration (vision SFT padding_free=True, UNSLOTH_VLM_MROPE_PACKING=0)",
    "vlmpack_pad": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration (vision SFT padded default)",
    "grpo_vl_dd0": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration (UNSLOTH_GRPO_IMAGE_DEDUP=0)",
    # The PR test's model: on TRL 0.24, Qwen2.5-VL DPO drops image_grid_thw (fails at any state).
    "dpo_vl": "trl-internal-testing/tiny-LlavaForConditionalGeneration",
    "vision": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
    "moe": "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
    "gemma4": "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
    "gemma4_gcrec": "trl-internal-testing/tiny-Gemma4ForConditionalGeneration (decoder MLP recompute count)",
    "qwen38": "hf-tiny-v2/tiny-random-Qwen4ExpForCausalLM",
    "dsv4": "tiny-random/deepseek-v4-bf16",
    "mllama": "hf-tiny-v2/tiny-random-MllamaForConditionalGeneration",
    "lpad_left_bf16": "unsloth/gemma-3-270m-it FastModel sdpa, left padded, bf16",
    "lpad_right_bf16": "unsloth/gemma-3-270m-it FastModel sdpa, right padded, bf16",
    "lpad_left_fp16": "unsloth/gemma-3-270m-it FastModel sdpa, left padded, fp16",
    "lpad_right_fp16": "unsloth/gemma-3-270m-it FastModel sdpa, right padded, fp16",
    "rlgen": "trl-internal-testing/tiny-Qwen3ForCausalLM GRPO bf16, 2 steps, 160-token rollouts: LoRA fold + ROCm skinny decode engagement, generated ids, greedy decode logits (#19175 / #19176)",
    "rlgen_fold": "as rlgen, UNSLOTH_LORA_FOLD_GENERATE=1 (bf16 fold opt-in)",
    "rlgen_fp16": "as rlgen in float16 (fp16 = True), where the fold is on by default",
    "lmhlora_llama": "trl-internal-testing/tiny-Qwen3ForCausalLM via FastModel + PEFT LoRA on q/k/v/o + lm_head (live head adapter), SFT bf16 (zoo #2717)",
    "f32bf_llama": "built:llama loaded float32 (FastLanguageModel), LoRA r16 all 7, SFT bf16=True autocast (unsloth #19079)",
    "f32na_llama": "built:llama loaded float32, LoRA r16, manual fp32 loop without autocast (unsloth #19079 control)",
    "gen_llama": "built:llama bf16 (FastLanguageModel for_inference, greedy 24 tokens bs 1 + 2, cache-use hook, plain-HF reference; unsloth #19420)",
    "gen_llama_f32": "built:llama float32 (as gen_llama)",
    "gen_llama_mlpbias": "built:llama bf16 with mlp_bias = True (random nonzero biases; as gen_llama): fast_swiglu_inference prefill bias, unsloth #19510",
    "gen_mistral": "trl-internal-testing/tiny-MistralForCausalLM-0.1 bf16 (as gen_llama)",
    "gen_gemma3": "hf-internal-testing/tiny-random-Gemma3ForCausalLM bf16 (FastLanguageModel -> FastModel; zoo #2757 Gemma 3 attention patch)",
    "plain_llama": "built:llama bf16 via plain AutoModelForCausalLM after `import unsloth`: logits with labels present, logits / loss / greedy tokens vs a fresh process (unsloth #19464 / zoo #2768)",
    "plain_qwen2": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5-Coder bf16 via plain AutoModelForCausalLM after `import unsloth` (as plain_llama)",
    "plain_after": "FastLanguageModel built:llama LoRA, 3 manual SFT steps (Unsloth logits must stay empty = fused), then plain Llama + Qwen2 as plain_* (unsloth #19464 / zoo #2768)",
    "rlaux_mixtral": "random tiny Mixtral (output_router_logits), Unsloth SFTTrainer GC True, fp32, router grad vs fp64 oracle (unsloth #19058)",
    "sa8k_q06": "Qwen/Qwen3-0.6B bf16 LoRA r16, 1 x 8192 random tokens, GC unsloth, UNSLOTH_GC_SAVE_ATTENTION unset (zoo #2778 + unsloth #19508 gfx1151 auto saved attention), s/step + peak + engagement",
    "sa8k_q06_r": "Qwen/Qwen3-0.6B (second run of sa8k_q06: a repeat at both arms)",
    "sa2k_q06": "Qwen/Qwen3-0.6B (as sa8k_q06 at 2048 tokens: below the 8192 threshold, must be unchanged)",
    "cmp_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM LoRA, Unsloth compile on (single GPU, no EP): is_big_gpu + dynamo counters (unsloth #19556 / #19548)",
    "vis_frozen": "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration LoRA language only (finetune_vision_layers False): vision tower backward count + bitwise loss (unsloth #19568)",
    "vis_frozen_ks": "vis_frozen with UNSLOTH_FROZEN_TOWER_INPUT_GRAD=1 (#19568 kill switch: tower backward back)",
    "vis_unfrozen": "vis_frozen with finetune_vision_layers True (tower keeps its backward at both arms)",
    "aot_q06": "Qwen/Qwen3-0.6B LoRA, Unsloth compile, cold then warm process on one fresh Inductor cache dir: AOTAutograd cache hit / miss / bypass + bitwise losses (zoo #2802)",
    "aot_q06_child": "one process of aot_q06",
    "cpp_qwen3": "trl-internal-testing/tiny-Qwen3ForCausalLM LoRA, block compile, UNSLOTH_BLOCK_CPP_WRAPPER unset (auto) with UNSLOTH_BLOCK_CPP_WRAPPER_AFTER=0: C++ wrapper regions must stay 0 on ROCm (unsloth #19623)",
    "oom_ce": "zoo fused CE (unsloth_fused_ce_loss, real Inductor on the GPU): one injected OOM in the compiled chunk, then the next call must take the compiled path (zoo #2808)",
    "qgal": "Q-GaLore 8-bit AdamW (unsloth #19700) on a 2-block MLP on the GPU, projection quant on / off x INT8 weight quant on / off: final weights bitwise base vs head, saved weight shares storage at AFTER",
    "cthreads": "zoo #2812: compile_threads from get_torch_compile_options in a child pinned to 6 CPUs and unpinned, plus a compiled fwd + bwd on the GPU in the pinned child",
    "cthreads_child": "one process of cthreads",
    "gcfit": "trl-internal-testing/tiny-Qwen3ForCausalLM LoRA, manual loop, UNSLOTH_GC_KEEP_LAYERS unset: unsloth #19766 plans checkpoint_skip_layers='auto' by default on one GPU (planner record, gc calls, losses)",
    "gcfit_gk0": "as gcfit, UNSLOTH_GC_KEEP_LAYERS=0 (unsloth #19766 opt-out): every layer checkpointed at both arms",
    "flm16_gk0": "as flm16, UNSLOTH_GC_KEEP_LAYERS=0 (unsloth #19766 opt-out)",
    "loraround": "unsloth #19764: matmul_lora on the GPU with a LoRA update below half a bf16 step: share of the update kept by the default (fused) order, by vllm_lora_rounding() (AFTER) and by the vLLM-style rollout",
    "cputhr": "zoo #2839: fit_cpu_threads as is, and with cpu_compute_cores faked to 32 at 32 torch threads (cap 16 at AFTER); CPU fwd + bwd at the fitted count",
    "moe_auto": "trl-internal-testing/tiny-Qwen3MoeForCausalLM LoRA, UNSLOTH_MOE_BACKEND unset: backend the zoo selects (zoo #2840 training-shaped grouped_mm probe) and losses",
    "moeimp": "zoo #2882: grouped_mm probe state right after `import unsloth` (before any model load) and the import time, then the moe_auto load + LoRA steps",
    "rocmgate": "zoo #2841: is_rocm_torch vs torch.version.hip, GRPO fp32 lm_head default, truncated-support auto, score-centering head projection mode, and chunked GRPO logprobs of a bf16 head vs fp64",
    "lmga": "unsloth #19808 / #19940 + zoo #2854 / #2893 / #2894: 8-layer tiny Qwen3 FastModel LoRA, get_peft_model(offload_layers = 2), transformers.Trainer GA 3, UNSLOTH_OFFLOAD_LAYER_MAJOR=1: layer-major windows, ineligibility, losses, LoRA sha",
    "lmga_off": "as lmga with UNSLOTH_OFFLOAD_LAYER_MAJOR=0 (standard accumulation: the bitwise reference)",
    "oomprobe": "unsloth #19931 / #19951 / #19900 + zoo #2889: one injected OOM into each capability probe's op (fp8 row-wise backend, fp32-out _scaled_mm, fp8_lora row-wise, ROCm Triton, zoo grouped_mm x2, remote MoE shim): latched or re-probed",
    "grpo_sc": "zoo #2898: grpo_accumulated_loss on the GPU with tiny Qwen3 LoRA, loss_type reinforce, UNSLOTH_GRPO_SCORE_CENTERING=8, sampler heads via record_rollout_topk: packed forwards + centering term engaged",
    "fp8rw": "unsloth #19900: fp8_lora.rowwise_supported on this device (real tensorwise + row-wise _scaled_mm probe on ROCm at AFTER), calls made, cached state",
}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DOCS = ["the river runs north past the old mill and the green house by the water.",
        "music from the city carried over the small lake all through the long night."]
PROFILE_KEYS = ("grouped_mm", "checkpoint", "Checkpoint", "flex_attention", "scaled_dot_product", "mm")
COUNTER_MODULES = (
    "unsloth_zoo.temporary_patches.moe_grouped_modulelist", "unsloth_zoo.temporary_patches.moe_utils_fp8",
    "unsloth_zoo.temporary_patches.moe_grouped_fp16", "unsloth_zoo.gradient_checkpointing",
    "unsloth_zoo.temporary_patches.fla_vendor", "unsloth_zoo.temporary_patches.qwen4_exp",
    "unsloth_zoo.temporary_patches.deepseek_v41", "unsloth.models._decode_graphs",
    "unsloth.models._block_compile", "unsloth.utils.hf_packed_attention", "unsloth.kernels.large_head_attention",
)

MODELS.update({
    "lmga_auto": "as lmga with UNSLOTH_OFFLOAD_LAYER_MAJOR unset (unsloth #20013: layer-major GA default auto)",
    "decg": "built:llama FastLanguageModel LoRA, 32 left-padded rows greedy generate, UNSLOTH_DECODE_CUDA_GRAPHS=1 vs 0, one optimizer step, again (unsloth #20017 / #20101; keep-for-training decisions)",
    "decg_fm": "trl-internal-testing/tiny-Qwen3ForCausalLM FastModel LoRA, 32 rows greedy generate default vs UNSLOTH_DECODE_GENERIC_GRAPHS=0, one step, again (unsloth #20017 64-row cap, #20101 release; generic graphs refuse on HIP)",
    "otf_nvfp4": "tiny 2-layer Qwen3 (tests/_onthefly_fp4_case.py build), FastLanguageModel load_in_4bit = 'nvfp4' (unsloth #19991), LoRA 3 steps, generate: trains or refuses cleanly",
    "otf_mxfp4": "as otf_nvfp4 with load_in_4bit = 'mxfp4'",
    "int8env": "built:llama FastLanguageModel 16-bit LoRA, UNSLOTH_LORA_BASE_INT8=1 (unsloth #19965 opt-in): ignored with a reason on ROCm, trains 3 steps",
    "int8rec": "built:llama FastModel float8_training = 'int8_lora' (unsloth #19965 explicit recipe): refusal message on ROCm, or trains",
    "afit": "built:llama full finetuning SFTTrainer GA 1, max_grad_norm 1.0, UNSLOTH_AUTO_FIT_OPTIMIZER=in_backward (unsloth #20007 / #20063 / #20102 forced tier): tier, losses vs afit_off",
    "afit_off": "as afit with UNSLOTH_AUTO_FIT_OPTIMIZER=0 (standard step: the reference)",
    "afit_auto": "as afit with UNSLOTH_AUTO_FIT_OPTIMIZER unset (default planner; a tiny model fits, so the standard step)",
    "ggufpk": "tiny llama GGUF (Q4_K / Q8_0 / Q6_K / IQ4_XS / Q5_0 / Q4_0 / Q5_K, tests/test_gguf_packed_lora.py writer) loaded packed (unsloth #20022 / #20091, zoo #2927 / #2937 / #2938 kernels, UNSLOTH_GGUF_KERNELS auto) on the GPU vs the dense load: LoRA loss / grads, 3 steps",
    "ggufpk_ref": "as ggufpk with UNSLOTH_GGUF_KERNELS=reference (pure torch decode)",
    "nf4gen": "built:llama FastLanguageModel load_in_4bit LoRA: GEMV row cap on this device, _gemv_rows (2-4 rows) vs dequantize, greedy generate 1 / 2 / 4 identical rows (unsloth #14623)",
    "nf4gen_r4": "as nf4gen with UNSLOTH_GEMV_MAX_ROWS=4 (forces the multi-row NF4 GEMV on ROCm)",
})

ap = argparse.ArgumentParser()
for _g22 in ['srlora', 'srlora_off', 'nf4shim', 'mgsa_offl', 'mgsa_aoff', 'ggufpk_fi', 'prec_fp8bw', 'prec_mxfp8g', 'nf4gen_r8']:  # gate 22 cells (descriptions set below)
    MODELS.setdefault(_g22, "gate 22")
for _g23 in ['grpo_eot', 'grpo_eot_off', 'sr_ao8', 'sr_ao8_off', 'shim_a8', 'shim_a8_ref', 'qatlm', 'ce_vocab', 'sr_ao8_direct', 'sr_ao8_direct_off']:  # gate 23 cells
    MODELS.setdefault(_g23, "gate 23")
for _g24 in ['srmt', 'srmt_off', 'osrng', 'osrng_off', 'osres', 'lorabf16', 'lorabf16_fp16',
             'decst', 'decst_off', 'decrc', 'decrc_off', 'opdf', 'opdf_off', 'qatf8', 'qatf8_off']:  # gate 24 groups A / B
    MODELS.setdefault(_g24, "gate 24")
for _g24c in ['lmmoe', 'lmmoe_off', 'lmdrop', 'lmdrop_off', 'moegc', 'moegc_aux', 'moeload', 'moeload_off', 'bshuf', 'bshuf_v1', 'flapr', 'flapr_off', 'mx4mse', 'mx4rtn', 'mimal', 'mimal_off']:  # gate 24 group C cells
    MODELS.setdefault(_g24c, "gate 24")
for _g25 in ['qatdef', 'qatdef_base', 'qatdist', 'qatmoe', 'qatmoe_base', 'shimrows', 'shimrows_off', 'l8int8', 'skinny', 'gkdfg', 'gkdfg_off', 'gcnr', 'bsauto', 'bsauto_off', 'bsvram', 'bsvram_off', 'cpusr', 'cpusr_off', 'cpuld', 'lcppui', 'qatfz', 'qatfz_off']:  # gate 25 cells D / E / F / G
    MODELS.setdefault(_g25, "gate 25")
for _g26 in ['dpofr', 'dpofr_k', 'dpofr_c0', 'bcpk', 'grpozc', 'pgwarm', 'pgwarm_off', 'grpo1row', 'cpusrn', 'cpusrn_eager']:  # gate 26 cells H / I
    MODELS.setdefault(_g26, "gate 26")
for _g27 in ['ktofr', 'ktofr_c0', 'grpokl0', 'grpokl0_c0', 'dposm', 'grpoent', 'rmbatch', 'rmbatch_off']:  # gate 27 group J1 register
    MODELS.setdefault(_g27, "gate 27")
for _g27 in ['rocmg', 'rmsso', 'gcplan', 'srcpu']:  # gate 27 group J2 register
    MODELS.setdefault(_g27, "gate 27")
for _g27 in ['zceign0', 'zgnorm', 'zroutes']:  # gate 27 group K register
    MODELS.setdefault(_g27, "gate 27")
for _g27 in ['l1mbs', 'l1mbs_off', 'l1jsdk', 'l1qdk', 'l1qdoff', 'l1cpus', 'l1cpus_off']:  # gate 28 group L1 register
    MODELS.setdefault(_g27, "gate 28")
for _g27 in ['l2sort', 'l2zc', 'l2hg', 'l2lm', 'l2frac']:  # gate 28 group L2 register
    MODELS.setdefault(_g27, "gate 28")
for _g27 in ['l3ckw', 'l3ckwm', 'l3sdpa', 'l3trim']:  # gate 28 group L3 register
    MODELS.setdefault(_g27, "gate 28")
for _g27 in ['m2pin', 'm2pg', 'm2lmr', 'm2lmr_off', 'm2bcs', 'm2ack', 'm2ack_off']:  # gate 29 group M2 register
    MODELS.setdefault(_g27, "gate 28")
for _g27 in ['m3sdpa', 'm3blas', 'm3blas_rb', 'm3dg', 'm3fp8', 'm3fce', 'm3srn']:  # gate 29 group M3 register
    MODELS.setdefault(_g27, "gate 28")
for _g27 in ['m1dora', 'm1dora_nc', 'm1refoff', 'm1refoff_off', 'm1gspo', 'm1pgpad', 'm1pgpad_off']:  # gate 29 group M1 register
    MODELS.setdefault(_g27, "gate 28")
for _g27 in ['n1srn']:  # gate 29 group N1 register
    MODELS.setdefault(_g27, "gate 28")
for _g27 in ['n2srd']:  # gate 29 group N2 register
    MODELS.setdefault(_g27, "gate 28")
ap.add_argument("--cell", required = True, choices = ["env", "build", "build_ct", "build_hd512", *MODELS])
ap.add_argument("--out", required = True)
ap.add_argument("--steps", type = int, default = 5)
ap.add_argument("--lr", type = float, default = 5e-3)
ap.add_argument("--model-dir", default = None, help = "where the built tiny Llama lives (built once if absent)")
args = ap.parse_args()
res: dict = {"cell": args.cell, "stage": "start", "model": MODELS.get(args.cell)}


def built_llama():
    """Tiny Llama with consistent shapes (hidden 256, 4 heads x 64, 2 kv heads), seeded on CPU, saved bf16."""
    d = os.path.abspath(args.model_dir or os.path.join(os.path.dirname(os.path.abspath(args.out)), "tiny_llama"))
    if not os.path.isfile(os.path.join(d, "config.json")):
        import torch
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(LLAMA_TOKENIZER)
        torch.manual_seed(0)
        cfg = transformers.LlamaConfig(vocab_size = len(tok), hidden_size = 256, intermediate_size = 512,
                                       num_hidden_layers = 4, num_attention_heads = 4, num_key_value_heads = 2,
                                       head_dim = 64, max_position_embeddings = 2048, bos_token_id = tok.bos_token_id,
                                       eos_token_id = tok.eos_token_id, tie_word_embeddings = False)
        model = transformers.LlamaForCausalLM(cfg).to(torch.bfloat16)
        tmp = f"{d}.tmp{os.getpid()}"
        model.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        try:
            os.rename(tmp, d)
        except OSError:
            pass  # another state built it first: same seed, same bytes
    res["model_dir"] = d
    return d


_BUILD_MLPBIAS = r"""
import os, sys, torch, transformers
d, tokp = sys.argv[1], sys.argv[2]
tok = transformers.AutoTokenizer.from_pretrained(tokp)
torch.manual_seed(0)
cfg = transformers.LlamaConfig(vocab_size = len(tok), hidden_size = 256, intermediate_size = 512, num_hidden_layers = 4,
                               num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, max_position_embeddings = 2048,
                               bos_token_id = tok.bos_token_id, eos_token_id = tok.eos_token_id, tie_word_embeddings = False,
                               mlp_bias = True)
model = transformers.LlamaForCausalLM(cfg)
g = torch.Generator().manual_seed(1)
with torch.no_grad():  # transformers initialises biases to zero; a zero bias cannot show a dropped bias
    for n, prm in model.named_parameters():
        if n.endswith("mlp.gate_proj.bias") or n.endswith("mlp.up_proj.bias") or n.endswith("mlp.down_proj.bias"):
            prm.copy_(torch.randn(prm.shape, generator = g) * 0.5)
model = model.to(torch.bfloat16)
tmp = f"{d}.tmp{os.getpid()}"
model.save_pretrained(tmp)
tok.save_pretrained(tmp)
try:
    os.rename(tmp, d)
except OSError:
    pass
"""


def built_llama_mlpbias():
    """unsloth #19510: tiny Llama (as built_llama) with mlp_bias = True and random nonzero MLP biases, built in a
    clean `python -I` subprocess (plain transformers classes, no Unsloth import)."""
    import subprocess
    d = os.path.join(os.path.dirname(os.path.abspath(args.out)), "tiny_llama_mlpbias")
    if not os.path.isfile(os.path.join(d, "config.json")):
        script = d + "_build.py"
        with open(script, "w", encoding = "utf-8") as fh:
            fh.write(_BUILD_MLPBIAS)
        env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH")}
        env["PYTHONPATH"] = ""
        p = subprocess.run([sys.executable, "-I", script, d, LLAMA_TOKENIZER], env = env, capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", timeout = 900)
        if p.returncode or not os.path.isfile(os.path.join(d, "config.json")):
            raise RuntimeError(f"mlp_bias build failed rc={p.returncode}: {(p.stderr or '')[-800:]}")
    res["model_dir"] = d
    return d


def _jsonable(x):
    """Stringify non-JSON dict keys (counters keyed by tuples) so one odd counter cannot lose the cell's record."""
    if isinstance(x, dict):
        return {(k if isinstance(k, (str, int, float, bool)) or k is None else str(k)): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def dump():
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(_jsonable(res), fh, indent = 1, default = str)


def stage(name):
    res["stage"] = name
    dump()


def safe(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return f"ERR {type(e).__name__}: {str(e)[:300]}"


def versions():
    import torch
    v = {"torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
         "python": sys.version.split()[0], "platform": sys.platform}
    for m in ("transformers", "trl", "peft", "accelerate", "bitsandbytes", "triton", "datasets"):
        try:
            v[m] = __import__(m).__version__
        except Exception as e:  # noqa: BLE001
            v[m] = f"ERR {type(e).__name__}: {str(e)[:160]}"
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        v.update(device = p.name, arch = getattr(p, "gcnArchName", None), total_gb = round(p.total_memory / 2**30, 1))
    for m in ("unsloth", "unsloth_zoo"):
        mod = sys.modules.get(m)
        if mod is not None:
            res[f"{m}_file"] = mod.__file__
            v[m] = getattr(mod, "__version__", None)
    res["versions"] = v


def module_counters():
    """Upper-case int / dict / bool module globals of the patch modules: engagement counters and states."""
    out = {}
    for name in COUNTER_MODULES:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        rec = {}
        for k, val in vars(mod).items():
            if not k.isupper() or k.startswith("__"):
                continue
            if isinstance(val, bool) or isinstance(val, int):
                rec[k] = val
            elif isinstance(val, dict) and len(val) <= 40 and all(isinstance(x, (int, float, bool, str, type(None)))
                                                                   for x in val.values()):
                rec[k] = dict(val)
            elif isinstance(val, list) and len(val) <= 4 and all(isinstance(x, (int, bool, str, type(None))) for x in val):
                rec[k] = list(val)
        if rec:
            out[name.split(".")[-1]] = rec
    return out


def dynamo_counters():
    try:
        from torch._dynamo.utils import counters
        gb = counters.get("graph_break", {})
        return {"unique_graphs": dict(counters.get("stats", {})).get("unique_graphs", 0),
                "graph_breaks": int(sum(gb.values())),
                "graph_break_reasons": [str(k)[:160] for k, _ in sorted(gb.items(), key = lambda t: -t[1])[:5]],
                "recompiles": int(sum(counters.get("recompiles", {}).values())) if "recompiles" in counters else None}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}


class GCCounter:
    """Counts layer gradient-checkpointing calls: transformers' per-layer `_gradient_checkpointing_func` (the
    function Unsloth's smart / offloaded checkpointing is bound into)."""

    def __init__(self, model):
        self.calls = 0
        self.layers = 0
        self.install(model)

    def install(self, model):
        """Idempotent; re-run after anything that re-binds the function (Trainer.train's
        gradient_checkpointing_enable does)."""
        for m in model.modules():
            f = m.__dict__.get("_gradient_checkpointing_func")
            if f is None or getattr(f, "_amd_ci_counted", False):
                continue
            self.layers += 1

            def wrapped(*a, _f = f, **k):
                self.calls += 1
                return _f(*a, **k)
            wrapped._amd_ci_counted = True
            m._gradient_checkpointing_func = wrapped


def gc_callback(gc, model):
    from transformers import TrainerCallback

    class _ReinstallGC(TrainerCallback):
        def on_step_begin(self, *a, **k):
            gc.install(model)
    return _ReinstallGC()


def profile_counts(fn):
    """Run fn once under the CPU profiler; count op names by substring (works inside compiled graphs too)."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    with profile(activities = [ProfilerActivity.CPU]) as prof:
        fn()
    counts = {k: 0 for k in PROFILE_KEYS}
    names = {}
    for e in prof.events():
        for k in PROFILE_KEYS:
            if k in e.name:
                counts[k] += 1
                if len(names) < 30:
                    names[e.name[:80]] = names.get(e.name[:80], 0) + 1
    torch.cuda.synchronize()
    return {"counts": counts, "names": names}


def finish_losses(losses):
    res["losses"] = losses
    res["finite"] = bool(losses) and all(math.isfinite(x) for x in losses)
    res["decreasing"] = bool(res["finite"] and len(losses) >= 2 and losses[-1] < losses[0])


def peak(tag = "peak_alloc_mb"):
    import torch
    torch.cuda.synchronize()
    res[tag] = round(torch.cuda.max_memory_allocated() / 2**20, 1)


def manual_loop(model, batch, steps, gc = None):
    """AdamW on one fixed batch: loss must fall. Step 1 is profiled."""
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    res["trainable_params"] = int(sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr = args.lr)
    model.train()
    losses = []

    def one():
        out = model(**batch)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        return float(out.loss.detach())
    for s in range(steps):
        if s == 1:
            box = {}
            res["profile_step1"] = profile_counts(lambda: box.__setitem__("l", one()))
            losses.append(box["l"])
        else:
            losses.append(one())
        if s == 0 and gc is not None:
            res["gc_calls_step0"] = gc.calls
        res["losses_so_far"] = losses
        dump()
    finish_losses(losses)


def text_batch(tok, device, seq = 64):
    import torch
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    enc = tt(DOCS, return_tensors = "pt", padding = "max_length", truncation = True, max_length = seq)
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100
    return {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device),
            "labels": labels.to(device)}


def lora_stats(model):
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    res["lora_tensors"] = len(names)
    res["lora_on_experts"] = sum(1 for n in names if "expert" in n)
    res["lora_on_vision"] = sum(1 for n in names if "visual" in n or "vision" in n)


def cell_env():
    import torch
    versions()
    res["cuda_available"] = torch.cuda.is_available()

    def triton_kernel():
        import triton
        import triton.language as tl

        @triton.jit
        def add(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = i < n
            tl.store(o_ptr + i, tl.load(x_ptr + i, mask = m) * 2, mask = m)
        x = torch.arange(1000, device = "cuda", dtype = torch.float32)
        o = torch.empty_like(x)
        add[(4,)](x, o, 1000, BLOCK = 256)
        torch.cuda.synchronize()
        return float((o - 2 * x).abs().max())
    res["triton_kernel"] = safe(triton_kernel)

    def compiled():
        f = torch.compile(lambda a: torch.nn.functional.gelu(a) * 2 + 1)
        a = torch.randn(256, device = "cuda")
        return float((f(a) - (torch.nn.functional.gelu(a) * 2 + 1)).abs().max())
    res["torch_compile"] = safe(compiled)

    def bnb():
        import bitsandbytes as b
        lin = b.nn.Linear4bit(64, 64, bias = False, compute_dtype = torch.bfloat16, quant_type = "nf4").to("cuda")
        y = lin(torch.randn(2, 64, device = "cuda", dtype = torch.bfloat16))
        torch.cuda.synchronize()
        return bool(torch.isfinite(y).all())
    res["bnb_nf4_finite"] = safe(bnb)
    t0 = time.time()
    import unsloth  # noqa: F401
    res["import_unsloth_s"] = round(time.time() - t0, 1)
    versions()
    try:
        from torch._inductor import config as ic
        res["inductor_use_block_ptr"] = ic.triton.use_block_ptr
    except Exception as e:  # noqa: BLE001
        res["inductor_use_block_ptr"] = repr(e)[:200]
    res["triton_has_block_ptr"] = safe(lambda: hasattr(__import__("triton.language", fromlist = ["x"]), "make_block_ptr"))
    try:
        from unsloth_zoo.temporary_patches.moe_utils import select_moe_backend
        res["moe_backend_default"] = select_moe_backend()
    except Exception as e:  # noqa: BLE001
        res["moe_backend_default"] = repr(e)[:200]
    res["counters"] = module_counters()


def cell_flm(four_bit):
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = four_bit)
    res["n_linear4bit"] = sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit")
    model = FastLanguageModel.get_peft_model(model, r = 32 if args.cell.startswith("flm16_a8") else 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    lora_stats(model)
    gc = GCCounter(model)
    res["gc_layers"] = gc.layers
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = args.steps,
                    learning_rate = args.lr, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False,
                    **({"optim": "adamw_8bit"} if args.cell.startswith("flm16_a8") else {}))
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
    trainer.add_callback(gc_callback(gc, model))
    res["trainer_class"] = type(trainer).__name__
    trainer.train()
    if args.cell.startswith("flm16_a8"):  # unsloth #18977: did the fused 8-bit AdamW step run (absent module at base)
        try:
            import importlib
            fa = importlib.import_module("unsloth.optimizers.flat_adamw8bit")
            res["flat_engaged"] = bool(getattr(fa, "_ANNOUNCED", False))
        except Exception as e:  # noqa: BLE001
            res["flat_engaged"] = False
            res["flat_module"] = f"absent ({type(e).__name__})"
        opt = trainer.optimizer
        inner = getattr(opt, "optimizer", opt)
        res["optimizer_class"] = f"{type(inner).__module__}.{type(inner).__name__}"
    peak()
    res["gc_calls"] = gc.calls
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])
    # One extra profiled step through the same model (eager loop): op-level engagement.
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    model.train()
    res["profile_step"] = profile_counts(lambda: model(**batch).loss.backward())
    try:  # zoo #2571 / unsloth #18113: UNSLOTH_GC_SAVE_ATTENTION engagement (absent at a base without the module)
        import importlib
        sa = importlib.import_module("unsloth_zoo.saved_attention")
        res["saved_attention_stats"] = dict(getattr(sa, "SAVED_ATTENTION_STATS", {}) or {})
    except Exception as e:  # noqa: BLE001
        res["saved_attention_stats"] = f"absent ({type(e).__name__})"
    res["gc_save_attention_env"] = os.environ.get("UNSLOTH_GC_SAVE_ATTENTION")


def cell_vision():
    import torch
    from PIL import Image
    from unsloth import FastVisionModel
    versions()
    stage("load")
    model, proc = FastVisionModel.from_pretrained(MODELS[args.cell], max_seq_length = 512, dtype = torch.bfloat16,
                                                  load_in_4bit = False)
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers = True, finetune_language_layers = True,
                                           finetune_attention_modules = True, finetune_mlp_modules = True, r = 16,
                                           lora_alpha = 32, lora_dropout = 0.0, bias = "none", random_state = 0,
                                           use_gradient_checkpointing = "unsloth")
    lora_stats(model)
    gc = GCCounter(model)
    res["gc_layers"] = gc.layers
    FastVisionModel.for_training(model)
    img = Image.new("RGB", (56, 56))
    img.putdata([((x * 37) % 256, (y * 53) % 256, ((x + y) * 11) % 256) for y in range(56) for x in range(56)])
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the picture."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "A small square of coloured stripes."}]}]
    text = proc.apply_chat_template(msgs, tokenize = False)
    enc = proc(text = [text], images = [img], return_tensors = "pt")
    dev = model.get_input_embeddings().weight.device
    batch = {k: v.to(dev) for k, v in enc.items()}
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    batch["labels"] = labels
    res["n_tokens"] = int(labels.shape[1])
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, args.steps, gc)
    peak()
    res["gc_calls"] = gc.calls


def cell_causal(loader, path, targets = TARGETS, language_only = None, **load_kw):
    import torch
    versions()
    stage("load")
    model, tok = loader.from_pretrained(path, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False,
                                        **load_kw)
    res["model_class"] = type(model).__name__
    # FastModel: language layers only (explicit names would also hit multimodal towers, e.g. Gemma-4's
    # Gemma4ClippableLinear, which PEFT refuses).
    which = (dict(finetune_vision_layers = False, finetune_language_layers = True, finetune_attention_modules = True,
                  finetune_mlp_modules = True) if (language_only if language_only is not None
                                                   else loader.__name__ == "FastModel") else dict(target_modules = targets))
    model = loader.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                  use_gradient_checkpointing = "unsloth", random_state = 0, **which)
    lora_stats(model)
    gc = GCCounter(model)
    res["gc_layers"] = gc.layers
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, args.steps, gc)
    peak()
    res["gc_calls"] = gc.calls
    return model, tok


def cell_moe():
    from unsloth import FastLanguageModel
    res["moe_backend_env"] = os.environ.get("UNSLOTH_MOE_BACKEND")
    cell_causal(FastLanguageModel, MODELS["moe"])
    from unsloth_zoo.temporary_patches.moe_utils import select_moe_backend
    res["moe_backend"] = select_moe_backend()


def cell_gemma4():
    from unsloth import FastModel
    model, _ = cell_causal(FastModel, MODELS["gemma4"])
    res["force_float32_env"] = os.environ.get("UNSLOTH_FORCE_FLOAT32")  # unsloth #18208 / zoo #2580: fp16-only path
    res["mixed_precision_env"] = os.environ.get("UNSLOTH_MIXED_PRECISION")
    import unsloth.kernels.large_head_attention as lh
    res["large_head_patch_returns"] = safe(lambda: lh.patch_large_head_attention(model))
    res["large_head_patched"] = safe(lambda: lh._PATCHED[0])
    res["head_dims"] = sorted({int(getattr(m, "head_dim")) for m in model.modules()
                               if isinstance(getattr(m, "head_dim", None), int)})


def lost_checkpointing_classes():
    """transformers >= 5.23 checkpoints inside a per-class `forward_with_checkpointing` wrapper (__init_subclass__), so
    every GradientCheckpointingLayer subclass's `forward` is that wrapper unless something replaced it afterwards.
    Lists the imported subclasses whose forward is no longer the wrapper (= checkpointing silently off)."""
    from transformers.modeling_layers import GradientCheckpointingLayer
    if "__init_subclass__" not in GradientCheckpointingLayer.__dict__:
        return {"checkpoints_in_forward": False, "lost": [], "n_classes": None}
    seen, stack = set(), list(GradientCheckpointingLayer.__subclasses__())
    while stack:
        c = stack.pop()
        if c in seen:
            continue
        seen.add(c)
        stack.extend(c.__subclasses__())
    lost = sorted(f"{c.__module__}.{c.__qualname__}:{getattr(getattr(c.__dict__.get('forward'), '__code__', None), 'co_name', '?')}"
                  for c in seen if "forward" in c.__dict__
                  and getattr(getattr(c.__dict__["forward"], "__code__", None), "co_name", "") != "forward_with_checkpointing")
    return {"checkpoints_in_forward": True, "lost": lost, "n_classes": len(seen)}


def cell_gemma4_gcrec():
    """zoo #2582: tiny Gemma-4 LoRA (bf16, use_gradient_checkpointing="unsloth"): are the decoder layers recomputed
    in the backward? Counts each decoder layer's `mlp` forward per step (forward hook: fires in the forward and again
    in a checkpoint recompute; layer __call__ hooks do not fire on a 5.23 recompute). Checkpointing works = forward L,
    total 2L per micro-batch. Control arm: the same model with every layer's gradient_checkpointing flag off must give
    total L (proves the counter sees the difference)."""
    import torch
    from unsloth import FastModel
    from transformers.modeling_layers import GradientCheckpointingLayer
    versions()
    stage("load")
    model, tok = FastModel.from_pretrained(MODELS["gemma4"], max_seq_length = 256, dtype = torch.bfloat16,
                                           load_in_4bit = False)
    res["model_class"] = type(model).__name__
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     use_gradient_checkpointing = "unsloth", random_state = 0,
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True)
    lora_stats(model)
    res["lost_checkpointing"] = safe(lost_checkpointing_classes)
    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)
              and "DecoderLayer" in type(m).__name__ and isinstance(getattr(m, "mlp", None), torch.nn.Module)]
    res["n_layers"] = L = len(layers)
    res["layer_classes"] = sorted({type(m).__name__ for m in layers})
    res["layer_forward_names"] = sorted({getattr(getattr(type(m).forward, "__code__", None), "co_name", "?") for m in layers})
    res["layer_gc_flags"] = sorted({str(m.__dict__.get("gradient_checkpointing")) for m in layers})
    cnt = [0]

    def hook(*a):
        cnt[0] += 1
    for m in layers:
        m.mlp.register_forward_hook(hook)
    gc = GCCounter(model)
    res["gc_layers"] = gc.layers
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    params = [p for p in model.parameters() if p.requires_grad]
    res["trainable_params"] = int(sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr = args.lr)
    model.train()

    def arm(steps, tag):
        fw, tot, gcs, losses = [], [], [], []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(steps):
            gc.install(model)
            cnt[0], g0 = 0, gc.calls
            out = model(**batch)
            fw.append(cnt[0])
            out.loss.backward()
            tot.append(cnt[0])
            gcs.append(gc.calls - g0)
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(float(out.loss.detach()))
        torch.cuda.synchronize()
        res[f"{tag}_mlp_fwd_per_step"], res[f"{tag}_mlp_total_per_step"] = fw, tot
        res[f"{tag}_gc_calls_per_step"] = gcs
        res[f"{tag}_peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        dump()
        return losses
    stage("train_gc_on")
    losses = arm(args.steps, "gcon")
    res["gc_calls"] = gc.calls
    res["peak_alloc_mb"] = res["gcon_peak_alloc_mb"]
    # recompute = backward-time MLP calls (total - forward); step 0 can carry a block-compile trial forward
    res["gcon_recompute_per_step"] = [t - f for f, t in zip(res["gcon_mlp_fwd_per_step"], res["gcon_mlp_total_per_step"])]
    res["recomputed"] = all(r == L for r in res["gcon_recompute_per_step"]) and L > 0
    res["recompute_summary"] = (f"L={L} fwd/step={res['gcon_mlp_fwd_per_step']} total/step={res['gcon_mlp_total_per_step']} "
                                f"recomputed/step={res['gcon_recompute_per_step']}")
    finish_losses(losses)
    stage("control_gc_off")
    for m in layers:
        m.gradient_checkpointing = False
    try:
        arm(2, "gcoff")
        res["control_ok"] = all(t == L for t in res["gcoff_mlp_total_per_step"])
    except Exception as e:  # noqa: BLE001
        res["control_error"] = repr(e)[:300]
    finally:
        for m in layers:
            m.gradient_checkpointing = True


def cell_qwen38():
    import torch
    from unsloth import FastModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    stage("load")
    model, tok = FastModel.from_pretrained(MODELS["qwen38"], max_seq_length = 256, dtype = torch.bfloat16,
                                           load_in_4bit = False)
    res["model_class"] = type(model).__name__
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    lora_stats(model)
    gc = GCCounter(model)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_qwen38"),
                    per_device_train_batch_size = 2, max_steps = args.steps, learning_rate = args.lr, logging_steps = 1,
                    bf16 = True, report_to = "none", seed = 0, dataset_text_field = "text", max_length = 128,
                    save_strategy = "no", dataset_num_proc = 1, warmup_steps = 0, lr_scheduler_type = "constant",
                    packing = True)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
    trainer.add_callback(gc_callback(gc, model))
    trainer.train()
    peak()
    res["gc_calls"] = gc.calls
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["varlen_hits"] = {k: sum(1 for m in model.modules() if m.__dict__.get(k)) for k in (
        "_unsloth_varlen_conv_hit", "_unsloth_varlen_embedding_hit", "_unsloth_varlen_fused_hit",
        "_unsloth_varlen_kwargs_hit")}


def cell_dsv4():
    from unsloth import FastLanguageModel
    cell_causal(FastLanguageModel, MODELS["dsv4"])


def cell_mllama():
    import torch
    from unsloth import FastVisionModel
    versions()
    stage("load")
    model, proc = FastVisionModel.from_pretrained(MODELS["mllama"], max_seq_length = 256, dtype = torch.bfloat16,
                                                  load_in_4bit = False)
    res["model_class"] = type(model).__name__
    # zoo #2523: the patched vision encoder layer, called the way transformers 5.x calls it, on the GPU.
    stage("vision_layer")
    layer = None
    for name, m in model.named_modules():
        if type(m).__name__ == "MllamaVisionEncoderLayer":
            layer = m
            res["vision_layer"] = name
            break
    if layer is not None:
        hid = int(getattr(layer, "hidden_size", 0) or model.config.vision_config.hidden_size)
        x = torch.randn(1, 5, hid, device = model.device, dtype = torch.bfloat16, requires_grad = True)
        rec = {}
        for kw in ("hidden_states", "hidden_state"):
            try:
                y = layer(**{kw: x})
                y = y[0] if isinstance(y, (tuple, list)) else y
                y.float().pow(2).mean().backward()
                rec[kw] = {"ok": bool(torch.isfinite(y).all()), "grad_finite": bool(torch.isfinite(x.grad).all())}
                x.grad = None
            except Exception as e:  # noqa: BLE001
                rec[kw] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        res["vision_layer_calls"] = rec
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers = True, finetune_language_layers = True,
                                           r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none", random_state = 0,
                                           use_gradient_checkpointing = "unsloth")
    lora_stats(model)
    gc = GCCounter(model)
    FastVisionModel.for_training(model)
    from PIL import Image
    img = Image.new("RGB", (64, 64), (200, 30, 30))
    tt = getattr(proc, "tokenizer", proc)
    text = "<|image|>Describe the picture. A red square."
    enc = proc(text = [text], images = [[img]], return_tensors = "pt")
    batch = {k: v.to(model.device) for k, v in enc.items()}
    labels = batch["input_ids"].clone()
    if tt.pad_token_id is not None:
        labels[labels == tt.pad_token_id] = -100
    batch["labels"] = labels
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, args.steps, gc)
    peak()
    res["gc_calls"] = gc.calls


def cell_rl_decode():
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    dev = model.get_input_embeddings().weight.device
    prompt = tt([DOCS[0][:30]], return_tensors = "pt").to(dev)

    def gen(graphs):
        os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = "1" if graphs else "0"
        FastLanguageModel.for_inference(model)
        with torch.no_grad():
            out = model.generate(**prompt, max_new_tokens = 12, do_sample = False, use_cache = True,
                                 return_dict_in_generate = True, output_scores = True)
        scores = torch.stack([s[0].float() for s in out.scores])
        return out.sequences[0, prompt["input_ids"].shape[1]:].tolist(), scores
    stage("generate_before")
    before_ids, before_scores = gen(True)
    res["counters_after_first_generate"] = module_counters()
    stage("train_step")
    FastLanguageModel.for_training(model)
    batch = text_batch(tok, dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 5e-2)
    losses = []
    for _ in range(2):
        out = model(**batch)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
    finish_losses(losses)
    stage("generate_after")
    g_ids, g_scores = gen(True)
    e_ids, e_scores = gen(False)
    res["counters_end"] = module_counters()
    res["ids_before"], res["ids_after_graphs"], res["ids_after_eager"] = before_ids, g_ids, e_ids
    res["weights_moved_output"] = bool(float((g_scores - before_scores).abs().max()) > 0)
    res["graphs_vs_eager_max_abs"] = float((g_scores - e_scores).abs().max())
    res["graphs_vs_eager_rel"] = float((g_scores - e_scores).norm() / e_scores.norm().clamp_min(1e-12))
    res["graphs_match_eager_after_step"] = bool(g_ids == e_ids and res["graphs_vs_eager_rel"] < 2e-2)
    peak()


def cell_gcmem():
    """Layer gradient checkpointing engaged? The same model, GC "unsloth" vs off, one fwd+bwd at 4 x 1024 tokens:
    peak allocated memory (process-local) must drop with GC on, and the layer checkpoint function must be called."""
    import gc as pygc
    import torch
    from unsloth import FastLanguageModel
    versions()
    out = {}
    for mode in ("unsloth", False):
        stage(f"gcmem_{mode}")
        model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 1024, dtype = torch.bfloat16,
                                                       load_in_4bit = False)
        model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                                 target_modules = TARGETS, use_gradient_checkpointing = mode,
                                                 random_state = 0)
        counter = GCCounter(model)
        model.train()
        vocab = model.get_input_embeddings().weight.shape[0]
        ids = torch.randint(10, vocab, (4, 1024), generator = torch.Generator().manual_seed(0)).to(model.device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        torch.cuda.synchronize()
        out[str(mode)] = {"peak_over_resident_mb": round((torch.cuda.max_memory_allocated() - base_alloc) / 2**20, 1),
                          "gc_calls": counter.calls, "gc_layers": counter.layers, "loss": float(loss.detach()),
                          "layer_flags": sum(1 for m in model.modules() if getattr(m, "gradient_checkpointing", False) is True)}
        del model, loss
        pygc.collect()
        torch.cuda.empty_cache()
    res["gcmem"] = out
    on, off = out["unsloth"]["peak_over_resident_mb"], out["False"]["peak_over_resident_mb"]
    res["gc_mem_ratio"] = round(on / off, 3) if off else None
    res["gc_engaged"] = bool(off and on / off < 0.85)
    res["gc_calls"] = out["unsloth"]["gc_calls"]
    finish_losses([out["unsloth"]["loss"]])
    res["finite"] = all(math.isfinite(v["loss"]) for v in out.values())
    res["decreasing"] = None

CT_E, CT_H, CT_I = 4, 64, 32


def ct_dir(fmt):
    return os.path.abspath(os.path.join(os.path.dirname(args.model_dir or args.out), f"ct_{fmt}_qwen3moe"))


def build_ct():
    """Tiny Qwen3-MoE with per-expert compressed-tensors NVFP4 / MXFP8 experts (the layout of #17848's test), quantized
    with unsloth_zoo.packed_experts from the PAIRED zoo head (the probe puts it on PYTHONPATH), so every state loads the
    same bytes. Needs compressed_tensors."""
    import torch
    import transformers
    from compressed_tensors.quantization import QuantizationConfig, preset_name_to_scheme
    from safetensors.torch import save_file
    import unsloth_zoo.packed_experts as pe
    res["builder_zoo"] = pe.__file__
    for fmt, (preset, ct_format) in {"nvfp4": ("NVFP4A16", "nvfp4-pack-quantized"),
                                     "mxfp8": ("MXFP8A16", "mxfp8-quantized")}.items():
        d = ct_dir(fmt)
        if os.path.isfile(os.path.join(d, "config.json")):
            continue
        tmp = f"{d}.tmp{os.getpid()}"
        os.makedirs(tmp, exist_ok = True)
        cfg = transformers.Qwen3MoeConfig(vocab_size = 32000, hidden_size = CT_H, intermediate_size = 128,
                                          moe_intermediate_size = CT_I, num_experts = CT_E, num_experts_per_tok = 2,
                                          num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 1,
                                          head_dim = 32, decoder_sparse_step = 1, mlp_only_layers = [],
                                          tie_word_embeddings = False)
        torch.manual_seed(0)
        model = transformers.Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
        state = {k: v.contiguous() for k, v in model.state_dict().items()
                 if ".mlp.experts.gate_up_proj" not in k and ".mlp.experts.down_proj" not in k}
        for layer in range(2):
            ex = model.model.layers[layer].mlp.experts
            for e in range(CT_E):
                for proj, w in (("gate_proj", ex.gate_up_proj.data[e, :CT_I]), ("up_proj", ex.gate_up_proj.data[e, CT_I:]),
                                ("down_proj", ex.down_proj.data[e])):
                    q = (pe.quantize_experts_nvfp4 if fmt == "nvfp4" else pe.quantize_experts_mxfp8)(w[None].float())
                    if fmt == "nvfp4":
                        packed = {"weight_packed": q.data[0], "weight_scale": q.packed_scales[0].view(torch.float8_e4m3fn),
                                  "weight_global_scale": q.packed_global[0].reshape(1).clone()}
                    else:
                        packed = {"weight": q.data[0].view(torch.float8_e4m3fn), "weight_scale": q.packed_scales[0]}
                    for suffix, t in packed.items():
                        state[f"model.layers.{layer}.mlp.experts.{e}.{proj}.{suffix}"] = t.contiguous()
        save_file(state, os.path.join(tmp, "model.safetensors"), metadata = {"format": "pt"})
        config = model.config.to_dict()
        scheme = preset_name_to_scheme(preset, [r"re:.*mlp\.experts\.\d+\.(gate|up|down)_proj$"])
        quant = QuantizationConfig(config_groups = {"group_0": scheme}, format = ct_format,
                                   quantization_status = "compressed", ignore = ["lm_head"])
        q = json.loads(json.dumps(quant.model_dump(exclude_none = False), default = str))
        q["quant_method"] = "compressed-tensors"
        config["quantization_config"] = q
        with open(os.path.join(tmp, "config.json"), "w", encoding = "utf-8") as fh:
            json.dump(config, fh)
        transformers.AutoTokenizer.from_pretrained(LLAMA_TOKENIZER).save_pretrained(tmp)
        try:
            os.rename(tmp, d)
        except OSError:
            pass
    res["ct_dirs"] = [ct_dir("nvfp4"), ct_dir("mxfp8")]


def cell_ct(fmt):
    """compressed-tensors NVFP4 / MXFP8 MoE through FastLanguageModel, LoRA on attention + experts, 5 steps.
    Engagement: packed expert parameters installed and the packed op called (zoo PACKED_EXPERT_STATS)."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    d = ct_dir(fmt)
    if not os.path.isfile(os.path.join(d, "config.json")):
        raise RuntimeError(f"tiny {fmt} checkpoint missing ({d}): build_ct failed")
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(d, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    res["expert_param_types"] = sorted({type(p).__name__ for n, p in model.named_parameters() if ".experts." in n})
    res["expert_param_dtypes"] = sorted({str(p.dtype) for n, p in model.named_parameters() if ".experts." in n})
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    lora_stats(model)
    gc = GCCounter(model)
    try:
        import unsloth_zoo.packed_experts as pe
        before = dict(pe.PACKED_EXPERT_STATS)
    except Exception as e:  # noqa: BLE001
        pe, before = None, {}
        res["packed_experts_module"] = f"absent: {type(e).__name__}"
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, args.steps, gc)
    peak()
    res["gc_calls"] = gc.calls
    if pe is not None:
        after = dict(pe.PACKED_EXPERT_STATS)
        res["packed_expert_stats_delta"] = {k: after.get(k, 0) - before.get(k, 0) for k in after
                                            if isinstance(after.get(k), (int, float))}


def cell_mxfp4probe():
    """zoo #2528: does the fused MXFP4 grouped GEMM still probe / engage here? Availability flags, then a direct
    fwd + bwd through mxfp4_expert_grouped_mm against dequantize + matmul."""
    import torch
    import triton
    versions()
    import unsloth_zoo.mxfp4_gemm as mg
    from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch
    res["triton_version"] = triton.__version__
    res["triton_too_old_gate"] = safe(lambda: mg._triton_too_old()) if hasattr(mg, "_triton_too_old") else "<absent>"
    res["grouped_available"] = safe(lambda: mg.mxfp4_grouped_mm_available())
    res["gemm_available"] = safe(lambda: mg.mxfp4_gemm_available())
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device = dev).manual_seed(0)
    E, R, G = 4, 128, 4
    blocks = torch.randint(0, 256, (E, R, G, 16), dtype = torch.uint8, device = dev, generator = gen)
    scales = torch.randint(118, 130, (E, R, G), dtype = torch.uint8, device = dev, generator = gen)
    counts = torch.tensor([7, 0, 20, 5], dtype = torch.int32, device = dev)
    x = torch.randn(32, G * 32, dtype = torch.bfloat16, device = dev, generator = gen).requires_grad_()
    dense = mxfp4_dequantize_torch(blocks, scales, dtype = torch.bfloat16).float()
    rows = torch.repeat_interleave(torch.arange(E, device = dev), counts.long())
    y = mg.mxfp4_expert_grouped_mm(x, blocks, scales, counts, transpose_b = True)
    gy = torch.randn_like(y)
    (y.float() * gy.float()).sum().backward()
    xr = x.detach().float().requires_grad_()
    yr = torch.bmm(xr.unsqueeze(1), dense[rows].transpose(1, 2)).squeeze(1)
    (yr * gy.float()).sum().backward()
    res["fwd_rel"] = float((y.float() - yr).norm() / yr.norm())
    res["bwd_rel"] = float((x.grad.float() - xr.grad).norm() / xr.grad.norm())
    res["finite"] = bool(torch.isfinite(y).all() and torch.isfinite(x.grad).all())
    res["engaged"] = bool(res["grouped_available"] is True and res["fwd_rel"] < 2e-2 and res["bwd_rel"] < 2e-2)
    res["losses"], res["decreasing"] = [res["fwd_rel"]], None


def _vl_dataset(kind):
    from datasets import Dataset
    from PIL import Image, ImageDraw
    rows = []
    for i in range(4):
        img = Image.new("RGB", (32, 32), (255, 255, 255))
        ImageDraw.Draw(img).rectangle([8, 8, 24, 24], fill = [(220, 40, 40), (40, 80, 220)][i % 2])
        prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Color {i}?"}]}]
        if kind == "dpo":
            rows.append({"images": [img], "prompt": prompt,
                         "chosen": [{"role": "assistant", "content": [{"type": "text", "text": "It is red, a warm color."}]}],
                         "rejected": [{"role": "assistant", "content": [{"type": "text", "text": "Blue" * (1 + i)}]}]})
        else:
            rows.append({"image": img, "prompt": prompt})
    return Dataset.from_list(rows)


def _cfg(cls, **kw):
    import inspect
    names = set(inspect.signature(cls.__init__).parameters)
    res["config_dropped"] = sorted(k for k in kw if k not in names)
    return cls(**{k: v for k, v in kw.items() if k in names})


def _vl_model(repo):
    import torch
    from unsloth import FastVisionModel
    model, proc = FastVisionModel.from_pretrained(repo, max_seq_length = 512, dtype = torch.bfloat16,
                                                  load_in_4bit = False)
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers = True, finetune_language_layers = True,
                                           r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none", random_state = 0,
                                           use_gradient_checkpointing = "unsloth")
    FastVisionModel.for_training(model)
    return model, proc


def cell_grpo_vl():
    """zoo #2530: a vision GRPO step through Unsloth's GRPO trainer; counts fused_linear_grpo_loss forward-gradient
    calls (UNSLOTH_GRPO_FUSED_WITHOUT_ENTROPY=1 so a frozen head without an entropy bonus may take the route)."""
    import torch
    from trl import GRPOConfig, GRPOTrainer
    versions()
    stage("load")
    model, proc = _vl_model(MODELS["grpo_vl"])
    import unsloth_zoo.fused_losses.fused_linear as fl
    before = dict(fl.CALLS)

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_grpo_vl"),
               per_device_train_batch_size = 2, num_generations = 2, max_completion_length = 8, max_prompt_length = None,
               max_steps = 2, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False, remove_unused_columns = False)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = _vl_dataset("grpo"),
                          processing_class = proc)
    res["trainer_class"] = type(trainer).__name__
    try:
        import unsloth_zoo.vision_dedup as _vd
        _dd_before = dict(_vd.DEDUP_STATS)
    except Exception as _e:  # noqa: BLE001  (absent at the base of zoo #2590)
        _vd, _dd_before = None, None
        res["vision_dedup_module"] = f"absent: {type(_e).__name__}"
    trainer.train()
    peak()
    if _vd is not None:
        res["vision_dedup_stats"] = {k: v - _dd_before.get(k, 0) if isinstance(v, (int, float)) else v
                                     for k, v in _vd.DEDUP_STATS.items()}
        res["vision_dedup_engaged"] = res["vision_dedup_stats"].get("deduped_calls", 0) > 0
        res["UNSLOTH_GRPO_IMAGE_DEDUP"] = os.environ.get("UNSLOTH_GRPO_IMAGE_DEDUP")
    after = dict(fl.CALLS)
    res["fused_calls_delta"] = {k: after.get(k, 0) - before.get(k, 0) for k in after if after.get(k, 0) != before.get(k, 0)}
    res["grpo_fused_engaged"] = res["fused_calls_delta"].get("grpo_fwd_grad", 0) > 0
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None  # 2 RL steps: finite and completed is the bar, not a falling loss
    res["rewards"] = [h.get("reward") for h in logs]


def cell_qat(scheme):
    """unsloth #18339: tiny Qwen3 LoRA + QAT (qat_scheme int4 / int8-int4) through SFTTrainer, 6 steps, then an eval
    forward. Records per-step losses, fake-quantized linear count, the in-place rounding / weight memo stats when the
    state has them. Cells ending _ri0 set UNSLOTH_QAT_ROUND_INPLACE=0 (the PR kill switch)."""
    import random
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    try:
        import torchao
        res["torchao"] = torchao.__version__
    except Exception as e:  # noqa: BLE001
        res["torchao"] = f"absent: {e!r}"[:200]
    stage("load")
    model, tok = FastLanguageModel.from_pretrained("trl-internal-testing/small-Qwen3ForCausalLM", max_seq_length = 128,
                                                   load_in_4bit = False, dtype = torch.bfloat16)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0, bias = "none",
                                             target_modules = TARGETS, qat_scheme = scheme,
                                             use_gradient_checkpointing = "unsloth", random_state = 3407)
    res["fake_quantized_linears"] = sum(1 for _, m in model.named_modules()
                                        if getattr(m, "weight_fake_quantizer", None) is not None)

    def stats():
        out = {}
        for modname, fn in (("unsloth.models._qat_weight_memo", "qat_weight_memo_stats"),
                            ("unsloth.models._qat_round", "qat_round_stats")):
            try:
                mod = __import__(modname, fromlist = ["x"])
            except Exception as e:  # noqa: BLE001
                out[modname] = f"absent: {type(e).__name__}"
                continue
            if fn:
                out[modname] = getattr(mod, fn)()
            else:
                out[modname] = {k: (v if isinstance(v, (int, float, bool, str, type(None))) else repr(v)[:200])
                                for k, v in vars(mod).items() if k.isupper() or "stat" in k.lower()
                                if not callable(v) and not k.startswith("__")}
        return out
    res["qat_stats_after_peft"] = stats()
    rng = random.Random(0)
    words = [w for d in DOCS for w in d.rstrip(".").split()]
    texts = [" ".join(rng.choice(words) for _ in range(rng.choice([10, 18, 26]))) + "." for _ in range(64)]
    cfg = _cfg(SFTConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
               max_steps = 6, per_device_train_batch_size = 2, gradient_accumulation_steps = 2, learning_rate = 2e-4,
               logging_steps = 1, seed = 3407, report_to = "none", max_length = 64, dataset_text_field = "text",
               optim = "adamw_torch", lr_scheduler_type = "linear", warmup_steps = 0, bf16 = True,
               save_strategy = "no", dataloader_num_workers = 0)
    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = Dataset.from_dict({"text": texts}),
                         args = cfg)
    res["trainer_class"] = type(trainer).__name__
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    res["qat_stats_after_train"] = stats()
    model.eval()
    batch = tok(["the river runs north past the old mill"], return_tensors = "pt").to(model.device)
    with torch.no_grad():
        logits = model(**batch).logits
    res["eval_logits_finite"] = bool(torch.isfinite(logits).all())
    res["UNSLOTH_QAT_ROUND_INPLACE"] = os.environ.get("UNSLOTH_QAT_ROUND_INPLACE")
    finish_losses([float(h["loss"]) for h in trainer.state.log_history if "loss" in h])
    res["finite"] = bool(res["finite"] and res["eval_logits_finite"])


def cell_keptset_scorer():
    """zoo #2595: grpo_chunked_hidden_states_logprobs with support_* kwargs (the kept-set scorer) on the GPU, bf16,
    Qwen-sized vocab. Per case: logps summary, grad norms, memory retained after the forward and the forward+backward
    peak above baseline. Base = old route, head = recompute route, *_kr0 = head with UNSLOTH_GRPO_KEPT_SET_RECOMPUTE=0."""
    import torch
    import unsloth_zoo.rl_replacements as rr
    versions()
    res["UNSLOTH_GRPO_KEPT_SET_RECOMPUTE"] = os.environ.get("UNSLOTH_GRPO_KEPT_SET_RECOMPUTE")
    res["has_grpo_kept_set_logprobs"] = hasattr(rr, "grpo_kept_set_logprobs")
    calls = {"kept_set": 0}
    if hasattr(rr, "grpo_kept_set_logprobs"):
        _orig = rr.grpo_kept_set_logprobs

        def _counted(*a, **k):
            calls["kept_set"] += 1
            return _orig(*a, **k)
        rr.grpo_kept_set_logprobs = _counted
    V, H, B, T = 151936, 896, 4, 512
    g = torch.Generator().manual_seed(0)
    head0 = (torch.randn(V, H, generator = g) * 0.05).to("cuda", torch.bfloat16)
    hidden0 = torch.randn(B, T, H, generator = g).to("cuda", torch.bfloat16)
    index = torch.randint(0, V, (B, T), generator = g).to("cuda")
    w = torch.rand(B, T, generator = g).to("cuda")
    cases = {"top_p0.9": (1.0, 0, 0.9, 0.0), "min_p0.05_t0.8": (0.8, 0, 1.0, 0.05), "k50_p0.9_m0.02_t0.9": (0.9, 50, 0.9, 0.02)}
    out = {}
    stage("score")
    for name, (temp, k, tp, mp) in cases.items():
        hidden = hidden0.clone().requires_grad_(True)
        head = head0.clone().requires_grad_(True)
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        before = calls["kept_set"]
        logp = rr.grpo_chunked_hidden_states_logprobs(hidden, head, index, 4, 0.0, 0.0, 0.0, temp,
                                                      support_top_k = k, support_top_p = tp, support_min_p = mp)
        torch.cuda.synchronize()
        retained = torch.cuda.memory_allocated() - base_mem
        (logp.float() * w).sum().backward()
        torch.cuda.synchronize()
        peak_b = torch.cuda.max_memory_allocated() - base_mem
        with torch.no_grad():
            nog = rr.grpo_chunked_hidden_states_logprobs(hidden0, head0, index, 4, 0.0, 0.0, 0.0, temp,
                                                         support_top_k = k, support_top_p = tp, support_min_p = mp)
        lf = logp.detach().float()
        out[name] = {"logp_sum": float(lf.sum()), "logp_mean": float(lf.mean()),
                     "logp_head": [round(float(x), 5) for x in lf.flatten()[:6]],
                     "finite": bool(torch.isfinite(lf).all()), "nograd_max_abs_diff": float((nog.float() - lf).abs().max()),
                     "grad_hidden_norm": float(hidden.grad.float().norm()), "grad_head_norm": float(head.grad.float().norm()),
                     "retained_mb": round(retained / 2**20, 1), "peak_fwd_bwd_mb": round(peak_b / 2**20, 1),
                     "kept_set_calls": calls["kept_set"] - before}
        del hidden, head, logp, nog
    res["scorer"] = out
    res["finite"] = all(v["finite"] for v in out.values())
    res["losses"] = []


def cell_vlmpack_parity():
    """unsloth #18388: probes/vlmpack_parity.py (packed vs per-document logits / CE / LoRA grads, leak check, negative
    control) on tiny Qwen2.5-VL, own process. Records its JSON (refused: True when padding_free is refused)."""
    import subprocess
    versions()
    dt = "bf16" if "_bf16" in args.cell else "fp32"
    outp = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"parity_{args.cell}.json")
    stage("parity")
    p = subprocess.run([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "vlmpack_parity.py"),
                        "--model", "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", "--dtype", dt, "--out", outp],
                       capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 1500,
                       cwd = os.path.dirname(os.path.abspath(args.out)))
    res["parity_rc"] = p.returncode
    res["parity_tail"] = (p.stdout or "")[-1500:] + "\n--- stderr ---\n" + (p.stderr or "")[-1500:]
    res["UNSLOTH_VLM_MROPE_PACKING"] = os.environ.get("UNSLOTH_VLM_MROPE_PACKING")
    r = None
    if os.path.isfile(outp):
        with open(outp, encoding = "utf-8") as fh:
            r = json.load(fh)
    res["parity"] = r
    res["refused"] = bool(r and r.get("refused"))
    if r is None or res["refused"]:
        raise RuntimeError(f"padding_free parity did not run (rc {p.returncode}, refused={res['refused']})")
    res["finite"] = True
    res["losses"] = []


def cell_vlmpack_sft():
    """unsloth #18388: tiny Qwen2.5-VL LoRA vision SFT through SFTTrainer + UnslothVisionDataCollator, 3 steps,
    batch 4 (image docs + a text-only doc), padding_free=True (vlmpack_sft*) or the padded default (vlmpack_pad)."""
    import tempfile
    import torch
    from PIL import Image
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    versions()
    stage("load")
    model, proc = FastVisionModel.from_pretrained("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
                                                  max_seq_length = 1024, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastVisionModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                           finetune_vision_layers = True, finetune_language_layers = True,
                                           random_state = 0, use_gradient_checkpointing = "unsloth")
    FastVisionModel.for_training(model)

    def img(w, h, seed):
        g = torch.Generator().manual_seed(seed)
        return Image.fromarray((torch.rand(h, w, 3, generator = g) * 255).to(torch.uint8).numpy())

    def ex(w, h, seed, q, ans):
        return {"messages": [
            {"role": "user", "content": [{"type": "image", "image": img(w, h, seed)}, {"type": "text", "text": q}]},
            {"role": "assistant", "content": [{"type": "text", "text": ans}]}]}
    rows = []
    for i in range(3):
        rows += [ex(56, 84, 1 + i, "Describe.", "A small picture with noise " * 3),
                 ex(112, 56, 10 + i, "What is it?", "Noise."),
                 {"messages": [{"role": "user", "content": [{"type": "text", "text": "Text only question here"}]},
                               {"role": "assistant", "content": [{"type": "text", "text": "text answer " * 5}]}]},
                 ex(84, 140, 20 + i, "Caption this image please.", "It is a random image " * 6)]
    pf = args.cell.startswith("vlmpack_sft")
    res["padding_free"] = pf
    res["UNSLOTH_VLM_MROPE_PACKING"] = os.environ.get("UNSLOTH_VLM_MROPE_PACKING")
    stage("collator")
    collator = UnslothVisionDataCollator(model, proc, **({"padding_free": True} if pf else {}))
    res["collator_padding_free"] = bool(getattr(collator, "padding_free", False))
    cfg = _cfg(SFTConfig, output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 4, max_steps = 3,
               learning_rate = 2e-4, logging_steps = 1, report_to = "none", seed = 0, save_strategy = "no", bf16 = True,
               remove_unused_columns = False, dataset_text_field = "", dataset_kwargs = {"skip_prepare_dataset": True},
               max_length = None, lr_scheduler_type = "constant", warmup_steps = 0, dataloader_num_workers = 0)
    trainer = SFTTrainer(model = model, processing_class = proc.tokenizer if hasattr(proc, "tokenizer") else proc,
                         data_collator = collator, train_dataset = Dataset.from_list(rows), args = cfg)
    res["trainer_class"] = type(trainer).__name__
    first = collator(rows[:4])
    res["batch_shapes"] = {k: list(v.shape) for k, v in first.items() if hasattr(v, "shape")}
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    finish_losses([float(h["loss"]) for h in trainer.state.log_history if "loss" in h])
    res["decreasing"] = None


def cell_dpo_vl():
    """unsloth #17850: a vision DPO run; counts the chunked DPO head (trainer._unsloth_dpo_chunked_calls). The chunked
    head rewrites concatenated_forward, which TRL >= 0.29 no longer has: there it cannot engage."""
    import torch
    import trl
    from trl import DPOConfig, DPOTrainer
    versions()
    res["trl_has_concatenated_forward"] = hasattr(DPOTrainer, "concatenated_forward")
    stage("load")
    model, proc = _vl_model(MODELS[args.cell])
    cfg = _cfg(DPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_dpo_vl"),
               per_device_train_batch_size = 2, max_steps = args.steps, learning_rate = 5e-4, logging_steps = 1,
               report_to = "none", bf16 = True, seed = 0, save_strategy = "no", max_length = None,
               max_prompt_length = None, remove_unused_columns = False, dataset_num_proc = None,
               lr_scheduler_type = "constant", warmup_steps = 0)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer = DPOTrainer(model = model, ref_model = None, args = cfg, train_dataset = _vl_dataset("dpo"),
                         processing_class = proc)
    res["trainer_class"] = type(trainer).__name__
    trainer.train()
    peak()
    res["dpo_chunked_calls"] = getattr(trainer, "_unsloth_dpo_chunked_calls", None)
    res["dpo_chunked_fallbacks"] = str(trainer.__dict__.get("_unsloth_dpo_chunked_fallbacks"))[:400]
    res["dpo_chunked_engaged"] = bool(res["dpo_chunked_calls"])
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])


def cell_decode_diag():
    """zoo #2529 fp16 byte decoders on this GPU: Triton fp16 output vs the CPU fp32->fp16 reference, mismatches
    classified; torch's own GPU cast of the Triton fp32 output; a candidate exact fp16 store (subnormals by hand)."""
    import torch
    import triton
    import triton.language as tl
    versions()
    import unsloth_zoo.packed_experts as pe
    res["zoo"] = pe.__file__
    E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    def rand_nvfp4(E, N, K, parts, seed = 0):
        g = torch.Generator().manual_seed(seed)
        codes = torch.randint(0, 256, (E, N, K // 2), dtype = torch.uint8, generator = g)
        sb = torch.randint(0, 0x7E, (E, N, K // 16), dtype = torch.uint8, generator = g)
        sb |= (torch.rand((E, N, K // 16), generator = g) < 0.1).to(torch.uint8) << 7
        return codes, sb.view(torch.float8_e4m3fn), torch.rand((E, parts), generator = g) * 3000 + 1.0

    def ref_nvfp4_f32(codes, scales, glob, multiply):
        E, N, half = codes.shape
        lut = torch.tensor(E2M1 + [-v for v in E2M1])
        vals = torch.empty(E, N, half * 2)
        vals[..., 0::2] = lut[(codes & 15).long()]
        vals[..., 1::2] = lut[(codes >> 4).long()]
        s_ = scales.to(torch.float32).repeat_interleave(16, dim = -1)
        parts = glob.reshape(E, -1).shape[1]
        gg = glob.reshape(E, parts).repeat_interleave(N // parts, dim = 1)[:, :, None]
        return vals * (s_ * gg if multiply else s_ / gg)

    def classify(out16, ref16, ref32):
        o, r = out16.view(torch.int16).to(torch.int32), ref16.view(torch.int16).to(torch.int32)
        bad = o != r
        tiny = 2.0 ** -14
        sub = (ref16.float().abs() < tiny) & (ref16.float() != 0)
        rec = {"n": int(bad.numel()), "mismatch": int(bad.sum()), "ref_subnormal": int(sub.sum()),
               "flushed_subnormal": int((bad & sub & (out16.float() == 0)).sum()),
               "subnormal_other": int((bad & sub & (out16.float() != 0)).sum()),
               "ref_inf_out_finite": int((bad & torch.isinf(ref16) & torch.isfinite(out16)).sum()),
               "out_inf_ref_finite": int((bad & torch.isinf(out16) & torch.isfinite(ref16)).sum())}
        normal = bad & ~sub & torch.isfinite(ref16) & torch.isfinite(out16) & (ref16.float().abs() >= tiny)
        rec["signed_zero_only"] = int((bad & (ref16 == 0) & (out16 == 0)).sum())
        nz = ref16 != 0
        rec["equal_up_to_zero_sign"] = bool(torch.equal(out16 == 0, ~nz) and torch.equal(o[nz], r[nz]))
        rec["normal_1ulp"] = int((normal & ((o - r).abs() == 1)).sum())
        rec["normal_more"] = int((normal & ((o - r).abs() > 1)).sum())
        if rec["normal_more"]:
            i = torch.nonzero(normal & ((o - r).abs() > 1))[0].tolist()
            rec["example_more"] = {"ref32": float(ref32[tuple(i)]), "ref16": float(ref16[tuple(i)]), "out16": float(out16[tuple(i)])}
        if rec["flushed_subnormal"]:
            rec["max_abs_flushed"] = float(ref16.float()[bad & sub].abs().max())
        return rec

    @triton.jit
    def _cast_kernel(x_ptr, d_ptr, e_ptr, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        x = tl.load(x_ptr + i, mask = m, other = 0.0)
        tl.store(d_ptr + i, x.to(tl.float16), mask = m)
        # Candidate: |x| < 2^-14 -> fp16 subnormal bits round-to-nearest-even(|x| * 2^24), exact in fp32.
        a = tl.abs(x)
        q = a * 16777216.0
        r = tl.floor(q)
        frac = q - r
        r = tl.where((frac > 0.5) | ((frac == 0.5) & ((r.to(tl.int32) & 1) == 1)), r + 1.0, r)
        sign = (x.to(tl.int32, bitcast = True) >> 16) & 0x8000
        subbits = (sign | r.to(tl.int32)).to(tl.int16)
        sub16 = subbits.to(tl.float16, bitcast = True)
        tl.store(e_ptr + i, tl.where(a < 6.103515625e-05, sub16, x.to(tl.float16)), mask = m)

    out = {}
    for parts in (1, 2):
        for multiply in (False, True):
            codes, scales, glob = rand_nvfp4(3, 48, 64, parts)
            if multiply:
                glob = 1.0 / glob
            ref32 = ref_nvfp4_f32(codes, scales, glob, multiply)
            ref16 = ref32.to(torch.float16)
            cg, sg, gg = codes.cuda(), scales.cuda(), glob.cuda()
            t16 = pe.nvfp4_experts_dequantize(cg, sg, gg, torch.float16, multiply = multiply).cpu()
            t32 = pe.nvfp4_experts_dequantize(cg, sg, gg, torch.float32, multiply = multiply)
            rec = {"triton_fp16": classify(t16, ref16, ref32),
                   "triton_fp32_bitwise": bool(torch.equal(t32.cpu().view(torch.int32), ref32.view(torch.int32))),
                   "torch_gpu_cast": classify(t32.to(torch.float16).cpu(), ref16, ref32)}
            flat = t32.reshape(-1).contiguous()
            d16, e16 = torch.empty(flat.shape, dtype = torch.float16, device = "cuda"), torch.empty(flat.shape, dtype = torch.float16, device = "cuda")
            _cast_kernel[(triton.cdiv(flat.numel(), 1024),)](flat, d16, e16, flat.numel(), BLOCK = 1024)
            rec["triton_plain_cast"] = classify(d16.cpu().view_as(ref16), ref16, ref32)
            rec["triton_exact_cast"] = classify(e16.cpu().view_as(ref16), ref16, ref32)
            out[f"nvfp4_parts{parts}_mul{int(multiply)}"] = rec
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 256, (3, 40, 96), dtype = torch.uint8, generator = g)
    codes[(codes & 0x7F) == 0x7F] = 0
    scales = torch.randint(110, 135, (3, 40, 3), dtype = torch.uint8, generator = g)
    q = codes.view(torch.float8_e4m3fn).to(torch.float32)
    ref32 = q * (scales.to(torch.float32) - 127.0).exp2().repeat_interleave(32, dim = -1)
    ref16 = ref32.to(torch.float16)
    t16 = pe.mxfp8_experts_dequantize(codes.cuda(), scales.cuda(), torch.float16).cpu()
    t32 = pe.mxfp8_experts_dequantize(codes.cuda(), scales.cuda(), torch.float32)
    out["mxfp8"] = {"triton_fp16": classify(t16, ref16, ref32),
                    "triton_fp32_bitwise": bool(torch.equal(t32.cpu().view(torch.int32), ref32.view(torch.int32))),
                    "torch_gpu_cast": classify(t32.to(torch.float16).cpu(), ref16, ref32)}
    # Mutation proof on this GPU's real fp16 output: the fp16 check (bitwise on non-zeros, zero where the reference is
    # zero) must reject a 1-ulp nudge, a sign flip and a nibble-swapped decode.
    def same(o16, w16):
        nz = w16 != 0
        return bool(torch.equal(o16 == 0, ~nz) and torch.equal(o16[nz].view(torch.int16), w16[nz].view(torch.int16)))
    codes, scales, glob = rand_nvfp4(3, 48, 64, 1)
    ref16 = ref_nvfp4_f32(codes, scales, glob, False).to(torch.float16)
    real = pe.nvfp4_experts_dequantize(codes.cuda(), scales.cuda(), glob.cuda(), torch.float16).cpu()
    nudged = real.clone().view(torch.int16)
    idx = torch.nonzero(ref16.reshape(-1) != 0)[7].item()
    nudged.view(-1)[idx] += 1
    swapped = pe.nvfp4_experts_dequantize(((codes << 4) | (codes >> 4)).cuda(), scales.cuda(), glob.cuda(), torch.float16).cpu()
    res["mutation"] = {"accepts_real_output": same(real, ref16), "rejects_1ulp": not same(nudged.view(torch.float16), ref16),
                       "rejects_sign_flip": not same(-real, ref16), "rejects_nibble_swap": not same(swapped, ref16)}
    res["mutation_ok"] = all(res["mutation"].values())
    res["diag"] = out
    res["finite"], res["losses"], res["decreasing"] = True, [], None


def _block_modes(model):
    modes = {}
    for m in model.modules():
        v = m.__dict__.get("_unsloth_block_mode")
        if v is not None:
            modes[str(v)] = modes.get(str(v), 0) + 1
    return modes


def cell_gc(nonreentrant):
    """unsloth #17857: LoRA with gradient checkpointing, non-reentrant (use_reentrant = False) or Unsloth's default;
    block compile modes per decoder layer and every "block compile failed" message, 5 steps."""
    import contextlib
    import io
    import torch
    from unsloth import FastModel
    versions()
    stage("load")
    model, tok = FastModel.from_pretrained(MODELS[args.cell], max_seq_length = 256, dtype = torch.bfloat16,
                                           load_in_4bit = False)
    res["model_class"] = type(model).__name__
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = True if nonreentrant else "unsloth", random_state = 0)
    if nonreentrant:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    res["gc_mode"] = "use_reentrant=False" if nonreentrant else "unsloth"
    lora_stats(model)
    gc = GCCounter(model)
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, x):
            buf.write(x)
            return sys.__stdout__.write(x)
    with contextlib.redirect_stdout(Tee()):
        manual_loop(model, batch, args.steps, gc)
    peak()
    res["gc_calls"] = gc.calls
    res["block_modes"] = _block_modes(model)
    res["block_compile_failed_msgs"] = [ln[:300] for ln in buf.getvalue().splitlines() if "compile failed" in ln][:6]


def cell_g2nr_flex():
    """unsloth #18219: tiny Gemma-2 (softcap -> flex_attention) LoRA in float32, block compile off
    (UNSLOTH_BLOCK_COMPILE=0, set in main), non-reentrant gradient checkpointing (vision.vlm_gradient_checkpointing_reentrant
    -> False, the DDP route). LoRA grads with checkpointing vs the same model with layer checkpointing switched off
    (g2_grad_rel), flex create_fw_bw_graph calls total / while saved-tensor hooks were active, whether the PR wrapper
    is installed, layer function calls during the checkpointed forward; then AdamW steps with checkpointing."""
    import sys as _sys
    import torch
    import unsloth.models.vision as uv
    from unsloth import FastModel
    versions()
    uv.vlm_gradient_checkpointing_reentrant = lambda: False
    hop = _sys.modules.get("torch._higher_order_ops.flex_attention")
    if hop is None:
        import importlib
        hop = importlib.import_module("torch._higher_order_ops.flex_attention")
    inner = getattr(hop, "create_fw_bw_graph", None)
    res["fix_installed"] = bool(getattr(inner, "_unsloth_saved_hooks_free", False))
    eng = [0, 0]
    if inner is not None:
        def counting(*a, **k):
            eng[0] += 1
            eng[1] += torch._C._autograd._top_saved_tensors_default_hooks(False) is not None
            return inner(*a, **k)
        hop.create_fw_bw_graph = counting
    stage("load")
    model, tok = FastModel.from_pretrained(MODELS[args.cell], max_seq_length = 256, dtype = torch.float32,
                                           load_in_4bit = False)
    res["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                     target_modules = TARGETS, random_state = 0, use_gradient_checkpointing = "unsloth")
    res["nonre_flag"] = getattr(model, "_unsloth_vlm_gc_non_reentrant", None)
    lora_stats(model)
    gc = GCCounter(model)
    dev = model.get_input_embeddings().weight.device
    vocab = min(int(model.config.get_text_config().vocab_size), 32000)
    ids = torch.randint(3, vocab, (2, 64), generator = torch.Generator().manual_seed(0)).to(dev)
    layers = [m for m in model.modules() if "gradient_checkpointing" in m.__dict__ and "DecoderLayer" in type(m).__name__]
    res["n_layers"] = len(layers)
    fwd_calls = [0]
    for l in layers:
        l.register_forward_pre_hook(lambda *a: fwd_calls.__setitem__(0, fwd_calls[0] + 1))

    def grads(gc_on):
        for l in layers:
            l.gradient_checkpointing = gc_on
        model.train()
        model.zero_grad(set_to_none = True)
        fwd_calls[0], gc0, e0 = 0, gc.calls, list(eng)
        out = model(input_ids = ids, labels = ids)
        n_fwd = fwd_calls[0]
        out.loss.backward()
        g = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if "lora_" in n and p.grad is not None}
        model.zero_grad(set_to_none = True)
        return {"loss": float(out.loss.detach()), "layer_fwd_calls_in_forward": n_fwd,
                "layer_fwd_calls_total": fwd_calls[0], "gc_calls": gc.calls - gc0,
                "fw_bw_graph_calls": eng[0] - e0[0], "fw_bw_graph_calls_under_hooks": eng[1] - e0[1]}, g
    stage("ref_nogc")
    r_off, g_off = grads(False)
    stage("gc_nonreentrant")
    try:
        r_on, g_on = grads(True)
    finally:
        res["g2_ref"] = r_off
    res["g2_gc"] = r_on
    num = sum(float((g_on[n] - g_off[n]).pow(2).sum()) for n in g_off if n in g_on)
    den = sum(float(g_off[n].pow(2).sum()) for n in g_off)
    res["g2_grad_rel"] = (num ** 0.5) / max(den ** 0.5, 1e-30)
    res["g2_grad_tensors"] = [len(g_off), len(g_on)]
    res["g2_loss_eq"] = r_off["loss"] == r_on["loss"]
    res["fw_bw_graph_calls"], res["fw_bw_graph_calls_under_hooks"] = eng
    stage("train")
    for l in layers:
        l.gradient_checkpointing = True
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, {"input_ids": ids, "labels": ids}, args.steps, gc)
    peak()
    res["gc_calls"] = gc.calls
    res["block_modes"] = _block_modes(model)


def cell_lora_noac():
    """zoo #2535: FastModel 16-bit LoRA, custom loop WITHOUT autocast: LoRA module output dtype (must be the base
    dtype), every LoRA tensor gets a non-zero gradient, losses (near-equal base vs head)."""
    import torch
    from unsloth import FastModel
    versions()
    stage("load")
    model, tok = FastModel.from_pretrained(MODELS["lora_noac"], max_seq_length = 256, dtype = torch.bfloat16,
                                           load_in_4bit = False)
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     target_modules = TARGETS, use_gradient_checkpointing = "unsloth", random_state = 0)
    seen = {}

    def hook(mod, inp, out):
        if isinstance(out, torch.Tensor):
            seen[str(out.dtype)] = seen.get(str(out.dtype), 0) + 1
    hooks = [m.register_forward_hook(hook) for n, m in model.named_modules() if n.endswith(("q_proj", "down_proj"))
             and hasattr(m, "lora_A")]
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, args.steps)
    peak()
    # After the steps (lora_B is no longer zero, so lora_A gets a gradient too): one more fwd + bwd, no autocast.
    model.train()
    stage("grads")
    assert not torch.is_autocast_enabled()
    out = model(**batch)
    out.loss.backward()
    lora = {n: p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n}
    res["lora_tensors"] = len(lora)
    res["lora_param_dtypes"] = sorted({str(p.dtype) for p in lora.values()})
    res["lora_grads_nonzero"] = sum(1 for p in lora.values() if p.grad is not None and float(p.grad.float().abs().sum()) > 0)
    res["lora_B_grads_nonzero"] = sum(1 for n, p in lora.items() if "lora_B" in n and p.grad is not None
                                      and float(p.grad.float().abs().sum()) > 0)
    res["lora_out_dtypes"] = seen
    for h in hooks:
        h.remove()
    model.zero_grad(set_to_none = True)
    res["all_lora_grads_nonzero"] = res["lora_grads_nonzero"] == res["lora_tensors"] > 0


def cell_st(decoder):
    """unsloth #17859: FastSentenceTransformer LoRA, SentenceTransformerTrainer + MultipleNegativesRankingLoss, 5 steps;
    prefetching loader / lean LoRA / decoder packing engagement where the head has them."""
    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
    from unsloth import FastSentenceTransformer
    versions()
    stage("load")
    model = FastSentenceTransformer.from_pretrained(MODELS[args.cell], max_seq_length = 64)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"] if decoder else ["query", "key", "value", "dense"]
    model = FastSentenceTransformer.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = targets,
                                                   use_gradient_checkpointing = False, random_state = 0)
    tr = model[0]
    res["packing_installed"] = bool(getattr(tr, "_unsloth_packing_installed", False))
    res["lean_lora_layers"] = sum(1 for m in tr.auto_model.modules() if hasattr(m, "_unsloth_peft_forward"))
    words = "red green blue square circle cat dog river house music light water north south".split()
    anchors = [" ".join(words[(i + j) % len(words)] for j in range(2 + i % 5)) for i in range(32)]
    data = Dataset.from_dict({"anchor": anchors, "positive": [a.split()[0] + " " + a.split()[-1] for a in anchors]})
    cfg = SentenceTransformerTrainingArguments(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                                                         f"trainer_{args.cell}"),
                                               per_device_train_batch_size = 8, max_steps = args.steps,
                                               learning_rate = 1e-3, logging_steps = 1, report_to = "none", seed = 0,
                                               bf16 = True, save_strategy = "no", lr_scheduler_type = "constant",
                                               warmup_steps = 0)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer = SentenceTransformerTrainer(model = model, args = cfg, train_dataset = data,
                                         loss = losses.MultipleNegativesRankingLoss(model))
    try:
        from unsloth.models import _sentence_transformer_prefetch as pf
        res["prefetch_loader"] = isinstance(trainer.get_train_dataloader(), pf.PrefetchedDataLoader)
    except Exception as e:  # noqa: BLE001
        res["prefetch_loader"] = f"absent: {type(e).__name__}"
    trainer.train()
    peak()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])


def hd512_dir(kind):
    return os.path.abspath(os.path.join(os.path.dirname(args.model_dir or args.out), f"tiny_{kind}_hd512"))


def build_hd512():
    """Seeded random tiny models with head_dim 512 (no unsloth import): a Llama, and Gemma-4 whose global layers use
    global_head_dim 512 (the tiny repo's config, random weights). Same bytes for every state."""
    import shutil
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    d = hd512_dir("llama")
    if not os.path.isfile(os.path.join(d, "config.json")):
        tok = transformers.AutoTokenizer.from_pretrained(LLAMA_TOKENIZER)
        torch.manual_seed(0)
        cfg = transformers.LlamaConfig(vocab_size = len(tok), hidden_size = 256, intermediate_size = 512, num_hidden_layers = 2,
                                       num_attention_heads = 2, num_key_value_heads = 1, head_dim = 512,
                                       max_position_embeddings = 2048, bos_token_id = tok.bos_token_id,
                                       eos_token_id = tok.eos_token_id, tie_word_embeddings = False)
        tmp = f"{d}.tmp{os.getpid()}"
        transformers.LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(tmp)
        tok.save_pretrained(tmp)
        os.rename(tmp, d)
    d = hd512_dir("gemma4")
    if not os.path.isfile(os.path.join(d, "config.json")):
        src = snapshot_download(MODELS["gemma4"])
        tmp = f"{d}.tmp{os.getpid()}"
        os.makedirs(tmp)
        for f in os.listdir(src):
            if not f.endswith((".safetensors", ".bin")) and os.path.isfile(os.path.join(src, f)):
                shutil.copy(os.path.join(src, f), os.path.join(tmp, f))
        cp = os.path.join(tmp, "config.json")
        raw = json.load(open(cp, encoding = "utf-8"))
        raw["text_config"]["global_head_dim"] = 512
        json.dump(raw, open(cp, "w", encoding = "utf-8"))
        cfg = transformers.AutoConfig.from_pretrained(tmp)
        cls = getattr(transformers, (raw.get("architectures") or ["Gemma4ForConditionalGeneration"])[0])
        torch.manual_seed(0)
        cls(cfg).to(torch.bfloat16).save_pretrained(tmp)
        os.rename(tmp, d)
    res["hd512_dirs"] = [hd512_dir("llama"), hd512_dir("gemma4")]


def cell_hd512(kind):
    """unsloth #17860 (large-head attention tiles): a head_dim 512 LoRA step. The kernel refuses ROCm
    (patch_large_head_attention -> False), so this must train identically at base and head."""
    from unsloth import FastLanguageModel, FastModel
    d = hd512_dir(kind)
    if not os.path.isfile(os.path.join(d, "config.json")):
        raise RuntimeError(f"hd512 {kind} model missing ({d}): build_hd512 failed")
    model, _ = cell_causal(FastModel if kind == "gemma4" else FastLanguageModel, d, language_only = kind == "gemma4")
    import unsloth.kernels.large_head_attention as lh
    res["large_head_patch_returns"] = safe(lambda: lh.patch_large_head_attention(model))
    res["head_dims"] = sorted({int(getattr(m, "head_dim")) for m in model.modules()
                               if isinstance(getattr(m, "head_dim", None), int)})


def cell_bclens(key = "bclens", lens = (37, 64, 101, 72), dtype = "bfloat16"):
    """unsloth #17864: tiny Qwen3 LoRA with block compile, one step at each of 4 sequence lengths (aligned and not
    to 8): per-step losses and the Dynamo recompile count, which the dropped SDPA alignment guard should lower."""
    import logging
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    rec = []

    class H(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if "ecompil" in msg:
                rec.append(msg[:400])
    try:
        torch._logging.set_logs(recompiles = True)
    except Exception as e:  # noqa: BLE001
        res["set_logs_error"] = repr(e)[:120]
    logging.getLogger("torch").addHandler(H())
    from unsloth import FastModel
    torch.manual_seed(0)
    model, tok = FastModel.from_pretrained(MODELS[key], max_seq_length = 256, dtype = getattr(torch, dtype),
                                           load_in_4bit = False)
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    dev = model.get_input_embeddings().weight.device
    vocab = model.get_input_embeddings().weight.shape[0]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr = args.lr)
    model.train()
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    lens, losses, graphs = list(lens), [], []
    g = torch.Generator().manual_seed(0)
    for L in lens:
        ids = torch.randint(10, min(vocab, 1000), (2, L), generator = g).to(dev)
        out = model(input_ids = ids, attention_mask = torch.ones_like(ids), labels = ids)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
        graphs.append(dynamo_counters().get("unique_graphs"))
        res["losses_so_far"] = losses
        dump()
    res["seq_lens"] = lens
    res["block_modes"] = _block_modes(model)  # installed at the first forward
    res["unique_graphs_per_step"] = graphs
    res["recompile_logs"] = len(rec)
    res["recompile_reasons"] = [r[-200:] for r in rec[:6]]
    res["finite"] = all(math.isfinite(x) for x in losses)
    res["losses"] = losses
    res["decreasing"] = None  # different batch per step: equality base vs head is the check
    peak()


def cell_bswap():
    """unsloth-zoo #2536: zoo BlockSwap on a LoRA model (FastModel, block compile, Unsloth gradient checkpointing,
    transformers 5.23) built as an 8-layer seeded tiny Qwen3. For offload 2 and 6: one fwd + bwd equal to offload 0
    (loss and every LoRA grad) and whether the slot pool grew (the 'needs per-layer gradient checkpointing' message);
    then 5 training steps with offload 2 installed."""
    import contextlib
    import io
    import torch
    import transformers
    from unsloth import FastModel
    versions()
    stage("build")
    d = os.path.join(os.path.dirname(os.path.abspath(args.out)), "tiny_qwen3_8l")
    if not os.path.isfile(os.path.join(d, "config.json")):
        cfg = transformers.AutoConfig.from_pretrained(MODELS["bswap"])
        cfg.num_hidden_layers = 8
        if getattr(cfg, "layer_types", None):
            cfg.layer_types = [cfg.layer_types[0]] * 8
        torch.manual_seed(0)
        m = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype = torch.bfloat16)
        m.save_pretrained(d)
        transformers.AutoTokenizer.from_pretrained(MODELS["bswap"]).save_pretrained(d)
        del m
    stage("load")
    model, tok = FastModel.from_pretrained(d, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    try:
        from unsloth.models._utils import _check_block_swap
        _check_block_swap(model)
        res["unsloth_offload_refusal"] = "none"
    except Exception as e:  # noqa: BLE001
        res["unsloth_offload_refusal"] = f"{type(e).__name__}: {e}"[:160]
    from unsloth_zoo import block_swap as bsm
    layers = bsm.find_decoder_layers(model)
    res["n_layers"] = len(layers)
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    model.train()

    def fwd_bwd():
        model.zero_grad(set_to_none = True)
        out = model(**batch)
        out.loss.backward()
        torch.cuda.synchronize()
        return float(out.loss.detach()), {n: p.grad.detach().float().clone() for n, p in model.named_parameters()
                                          if p.requires_grad and p.grad is not None}
    stage("ref")
    l0, g0 = fwd_bwd()
    res["block_modes"] = _block_modes(model)
    fwd_names = sorted({getattr(getattr(type(m).__dict__.get("forward", None) if "forward" not in m.__dict__ else
                                        getattr(m.forward, "__func__", m.forward), "__code__", None), "co_name", "?")
                        for m in layers})
    res["layer_forward_names"] = fwd_names
    cif = getattr(bsm, "_checkpoints_in_forward", None)
    res["ckpt_in_forward"] = safe(lambda: sum(bool(cif(m)) for m in layers)) if cif else "n/a (base)"
    buf = io.StringIO()
    stage("swap")
    eq, grew = {}, {}
    with contextlib.redirect_stdout(buf):
        for n in (2, 6):
            sw = bsm.BlockSwap(layers, n, model = model)
            l1, g1 = fwd_bwd()
            grew[n] = bool(getattr(sw, "_grew", None))
            diffs = [float((g0[k] - g1[k]).abs().max()) for k in g0 if k in g1]
            eq[n] = {"loss": [l0, l1], "grads": f"{len(diffs)}/{len(g0)}", "maxdiff": max(diffs) if diffs else None,
                     "equal": bool(l0 == l1 and diffs and len(diffs) == len(g0) and max(diffs) == 0.0)}
            if n == 2:
                stage("train")
                torch.cuda.reset_peak_memory_stats()
                manual_loop(model, batch, args.steps)
                peak()
            sw.remove()
            if n == 2:
                l0, g0 = fwd_bwd()  # new reference after the training steps
    out = buf.getvalue()
    print(out)
    res["bswap_detail"] = eq
    res["bswap_equal"] = all(v["equal"] for v in eq.values())
    res["bswap_grad_maxdiff"] = max((v["maxdiff"] or 0.0) for v in eq.values())
    res["bswap_grew"] = grew
    res["slot_pool_message"] = "growing the slot pool" in out

def _decode_run(model, gen_kwargs):
    """Greedy generate through Unsloth's generate twice: default env and UNSLOTH_DECODE_CUDA_GRAPHS=1 forced.
    Tokens plus a scores digest per run; graph backend availability (False on HIP)."""
    import hashlib
    import types
    import torch
    from unsloth.models import vision
    model._old_generate = model.generate
    model.generate = types.MethodType(vision.unsloth_base_fast_generate, model)
    try:
        import unsloth.models._generic_decode_graphs as GG
        res["graph_backend_available"] = safe(lambda: GG._BACKEND.available())
    except Exception as e:  # noqa: BLE001
        res["graph_backend_available"] = f"absent: {type(e).__name__}"
    runs = {}
    for tag, env in (("default", None), ("forced", "1")):
        if env is None:
            os.environ.pop("UNSLOTH_DECODE_CUDA_GRAPHS", None)
        else:
            os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = env
        with torch.no_grad():
            out = model.generate(**gen_kwargs, do_sample = False, output_scores = True, return_dict_in_generate = True)
        sc = torch.stack(out.scores).float().cpu()
        runs[tag] = {"tokens": out.sequences[0].tolist(),
                     "scores_sha": hashlib.sha256(sc.numpy().tobytes()).hexdigest()[:16],
                     "scores_finite": bool(torch.isfinite(sc[sc > -1e30]).all())}
    os.environ.pop("UNSLOTH_DECODE_CUDA_GRAPHS", None)
    res["decode_runs"] = runs
    res["tokens"] = runs["default"]["tokens"]
    res["decode_forced_eq_default"] = runs["forced"]["tokens"] == runs["default"]["tokens"]
    res["finite"] = all(r["scores_finite"] for r in runs.values())
    res["losses"], res["decreasing"] = [], None


def cell_dec_whisper():
    """unsloth #17871: tiny Whisper greedy generate (12 tokens) through Unsloth's generate; decode graphs are off on
    ROCm, so tokens must match base."""
    import torch
    from transformers import WhisperForConditionalGeneration
    versions()
    stage("load")
    torch.manual_seed(0)
    model = WhisperForConditionalGeneration.from_pretrained(MODELS["dec_whisper"], dtype = torch.float32).cuda().eval()
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(1, model.config.num_mel_bins, 2 * model.config.max_source_positions, generator = g).cuda()
    stage("generate")
    _decode_run(model, {"input_features": feats, "max_new_tokens": 12})


def cell_dec_gemma3n():
    """unsloth #17871: Gemma 3n shared-KV tiny (the PR test's config, seeded) greedy generate 10 tokens on GPU."""
    import torch
    from transformers import Gemma3nForCausalLM, Gemma3nTextConfig
    versions()
    stage("load")
    config = Gemma3nTextConfig(vocab_size = 128, vocab_size_per_layer_input = 128, hidden_size = 32,
                               hidden_size_per_layer_input = 8, intermediate_size = 64, num_hidden_layers = 4,
                               num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16, laurel_rank = 4,
                               altup_num_inputs = 2, num_kv_shared_layers = 2, sliding_window = 16,
                               layer_types = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                               activation_sparsity_pattern = [0.0] * 4, max_position_embeddings = 64)
    torch.manual_seed(0)
    model = Gemma3nForCausalLM._from_config(config, dtype = torch.float32).cuda().eval()
    ids = torch.randint(3, 100, (1, 5), generator = torch.Generator().manual_seed(1)).cuda()
    stage("generate")
    _decode_run(model, {"input_ids": ids, "attention_mask": torch.ones_like(ids), "max_new_tokens": 10,
                        "min_new_tokens": 10, "pad_token_id": 0})


MOE_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _moe_aux_model(repo, gc, r = 8):
    import torch
    from unsloth import FastModel
    model, tok = FastModel.from_pretrained(repo, max_seq_length = 512, dtype = torch.bfloat16, load_in_4bit = False)
    model.config.get_text_config().router_aux_loss_coef = 0.9
    model = FastModel.get_peft_model(model, r = r, lora_alpha = 2 * r, target_modules = MOE_TARGETS, random_state = 0,
                                     use_gradient_checkpointing = gc)
    for m in model.modules():
        if hasattr(m, "router_aux_loss_coef"):
            m.router_aux_loss_coef = 0.9
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_((torch.randn(p.shape, generator = g) * 0.02).to(p.dtype))
    return model, tok


def cell_moeaux_nr():
    """unsloth #17872: tiny Qwen3-MoE LoRA, gradient checkpointing use_reentrant=False, router aux loss on
    (output_router_logits, coef 0.9), 5 steps; block modes and every "compile failed" message."""
    import contextlib
    import io
    import torch
    versions()
    stage("load")
    model, tok = _moe_aux_model(MODELS["moeaux_nr"], True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    gc = GCCounter(model)
    ids = torch.randint(10, 1000, (2, 48), generator = torch.Generator().manual_seed(2)).cuda()
    batch = {"input_ids": ids, "labels": ids, "output_router_logits": True}
    with torch.no_grad():
        model.eval()
        o = model(**batch)
        res["aux_loss_step0"] = None if getattr(o, "aux_loss", None) is None else float(o.aux_loss)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, x):
            buf.write(x)
            return sys.__stdout__.write(x)
    with contextlib.redirect_stdout(Tee()):
        manual_loop(model, batch, args.steps, gc)
    peak()
    res["gc_calls"] = gc.calls
    res["block_modes"] = _block_modes(model)
    res["block_compile_failed_msgs"] = [ln[:300] for ln in buf.getvalue().splitlines() if "compile failed" in ln][:6]


def cell_moeaux_gc(key):
    """unsloth #17873: LoRA grad norm with the router aux loss, no GC vs Unsloth GC (the PR's GPU test, recorded):
    rel diff must be < 2e-2 and the layer checkpoint function must run under GC."""
    import torch
    versions()
    out = {}
    for tag, gc in (("plain", False), ("unsloth", "unsloth")):
        stage(f"load_{tag}")
        model, tok = _moe_aux_model(MODELS[key], gc)
        calls = [0]
        for m in model.modules():
            f = m.__dict__.get("_gradient_checkpointing_func")
            if f is not None and getattr(m, "gradient_checkpointing", False):
                def counted(*a, _f = f, **k):
                    calls[0] += 1
                    return _f(*a, **k)
                m._gradient_checkpointing_func = counted
        model.train()
        ids = torch.randint(10, 1000, (2, 48), generator = torch.Generator().manual_seed(2)).cuda()
        stage(f"fwd_{tag}")
        o = model(input_ids = ids, labels = ids, output_router_logits = True)
        aux = None if getattr(o, "aux_loss", None) is None else float(o.aux_loss)
        o.loss.backward()
        norm = float(torch.sqrt(sum(p.grad.float().pow(2).sum() for n, p in model.named_parameters()
                                    if "lora_" in n and p.grad is not None)))
        out[tag] = {"loss": float(o.loss.detach()), "aux": aux, "lora_grad_norm": norm, "gc_calls": calls[0]}
        del model
        torch.cuda.empty_cache()
    res["moeaux"] = out
    pn, cn = out["plain"]["lora_grad_norm"], out["unsloth"]["lora_grad_norm"]
    res["aux_gc_rel"] = abs(cn - pn) / max(pn, 1e-12)
    res["aux_gc_ok"] = bool(res["aux_gc_rel"] < 2e-2 and out["unsloth"]["gc_calls"] > 0 and out["plain"]["gc_calls"] == 0)
    res["finite"] = all(math.isfinite(v["loss"]) and math.isfinite(v["lora_grad_norm"]) for v in out.values())
    res["losses"], res["decreasing"] = [out["plain"]["loss"], out["unsloth"]["loss"]], None


MOESFT_COEF = 0.9
MOESFT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
MOESFT_TEXT = "the river runs north past the old mill and the green house by the water, music carried over the lake."
# Stock TRL arm: its own process (no `import unsloth`), plain transformers + PEFT, same rows / config / lr 0.
MOESFT_STOCK = r'''
import json, sys, traceback
out = {"unsloth_imported": None}
try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    from datasets import Dataset
    import trl
    from trl import SFTConfig, SFTTrainer
    repo, path, steps, coef, text, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6]
    out["trl"] = trl.__version__
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    from transformers import AutoConfig
    qc = getattr(AutoConfig.from_pretrained(repo), "quantization_config", None)
    kw = {}
    if (qc.get("quant_method") if isinstance(qc, dict) else getattr(qc, "quant_method", None)) == "mxfp4":
        from transformers import Mxfp4Config
        kw["quantization_config"] = Mxfp4Config(dequantize = True)  # bf16 experts, as Unsloth trains them
    out["load_kw"] = sorted(kw)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype = torch.bfloat16, **kw).cuda()
    model.config.get_text_config().router_aux_loss_coef = coef
    for m in model.modules():
        if hasattr(m, "router_aux_loss_coef"):
            m.router_aux_loss_coef = coef
    model = get_peft_model(model, LoraConfig(r = 8, lora_alpha = 16, lora_dropout = 0.0, target_modules = %r))
    flags = []
    lm = [m for m in model.modules() if type(m).__name__.endswith("ForCausalLM")][0]
    lm.register_forward_pre_hook(lambda mod, a, k: flags.append(k.get("output_router_logits")), with_kwargs = True)
    cfg = SFTConfig(output_dir = outdir, per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = steps,
                    learning_rate = 0.0, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False)
    tr = SFTTrainer(model = model, train_dataset = Dataset.from_dict({"text": [text] * 16}), processing_class = tok, args = cfg)
    out["aux_loss_enabled"] = getattr(tr, "aux_loss_enabled", None)
    out["router_aux_loss_coef"] = getattr(tr, "router_aux_loss_coef", None)
    seen = []
    orig = tr.compute_loss
    def wrapped(model_, inputs, *a, **k):
        if not seen:
            seen.append([int(x) for x in inputs["input_ids"][0].tolist()])
        return orig(model_, inputs, *a, **k)
    tr.compute_loss = wrapped
    tr.train()
    logs = [h for h in tr.state.log_history if "loss" in h]
    out["losses"] = [float(h["loss"]) for h in logs]
    out["aux_logged"] = [h.get("aux_loss") for h in logs]
    out["grad_norms"] = [h.get("grad_norm") for h in logs]
    out["router_logits_kw"] = flags[:4]
    out["input_ids0"] = seen[0] if seen else None
    out["unsloth_imported"] = "unsloth" in sys.modules
    out["ok"] = True
except BaseException as e:
    out["ok"], out["error"], out["traceback"] = False, f"{type(e).__name__}: {e}"[:1500], traceback.format_exc()[-3000:]
with open(sys.argv[2], "w", encoding = "utf-8") as fh:
    json.dump(out, fh)
''' % (MOESFT_TARGETS,)


def cell_moesft(key):
    """unsloth #18230: SFT on a tiny MoE through Unsloth's SFTTrainer with router_aux_loss_coef 0.9 and lr 0 (the weights
    never move, so every logged loss is the step-1 loss). Oracle from the same captured batch after training: nll only
    (no router logits) and nll + coef * aux (output_router_logits=True). The step-1 loss must equal the stock TRL arm
    (separate process, no unsloth) and the nll + aux oracle; at a state that drops the aux loss it equals the nll."""
    import subprocess
    import torch
    from unsloth import FastModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    stage("load")
    repo = MODELS[key]
    model, tok = FastModel.from_pretrained(repo, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    model.config.get_text_config().router_aux_loss_coef = MOESFT_COEF
    for m in model.modules():
        if hasattr(m, "router_aux_loss_coef"):
            m.router_aux_loss_coef = MOESFT_COEF
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, target_modules = MOESFT_TARGETS,
                                     random_state = 0, use_gradient_checkpointing = "unsloth")
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    flags = []
    lm = [m for m in model.modules() if type(m).__name__.endswith("ForCausalLM")][0]
    lm.register_forward_pre_hook(lambda mod, a, k: flags.append(k.get("output_router_logits")), with_kwargs = True)
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 2,
                    learning_rate = 0.0, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False)
    trainer = SFTTrainer(model = model, train_dataset = Dataset.from_dict({"text": [MOESFT_TEXT] * 16}),
                         processing_class = tt, args = cfg)
    res["trainer_class"] = type(trainer).__name__
    res["aux_loss_enabled"] = getattr(trainer, "aux_loss_enabled", None)
    res["trainer_router_aux_loss_coef"] = getattr(trainer, "router_aux_loss_coef", None)
    seen = []
    orig = trainer.compute_loss

    def wrapped(model_, inputs, *a, **k):
        if not seen:
            seen.append({n: (v.detach().clone() if torch.is_tensor(v) else v) for n, v in inputs.items()})
        return orig(model_, inputs, *a, **k)
    trainer.compute_loss = wrapped
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None  # lr 0 by design
    res["router_logits_kw"] = flags[:4]
    res["router_logits_requested"] = bool(flags) and flags[0] is True
    stage("oracle")
    res["batch_keys"] = sorted(seen[0])
    b = {n: v for n, v in seen[0].items() if n in ("input_ids", "attention_mask", "labels", "position_ids")}
    res["input_ids0"] = [int(x) for x in b["input_ids"][0].tolist()]
    with torch.no_grad():
        o_nll = model(**b)
        o_aux = model(**b, output_router_logits = True)
    aux = getattr(o_aux, "aux_loss", None)
    res["oracle_nll"] = float(o_nll.loss)
    res["oracle_aux"] = None if aux is None else float(aux)
    res["oracle_nll_plus_aux"] = None if aux is None else float(o_nll.loss) + MOESFT_COEF * float(aux)
    res["oracle_model_loss_with_router_logits"] = float(o_aux.loss)
    stage("stock_trl")
    sdir = os.path.dirname(os.path.abspath(args.out))
    script, sout = os.path.join(sdir, f"{args.cell}_stock_trl.py"), os.path.join(sdir, f"{args.cell}_stock_trl.json")
    with open(script, "w", encoding = "utf-8") as fh:
        fh.write(MOESFT_STOCK)
    env = {k: v for k, v in os.environ.items()}
    p = subprocess.run([sys.executable, script, repo, sout, "2", str(MOESFT_COEF), MOESFT_TEXT,
                        os.path.join(sdir, f"trainer_{args.cell}_stock")], capture_output = True, text = True,
                       encoding = "utf-8", errors = "replace", env = env, timeout = 1800)
    try:
        with open(sout, encoding = "utf-8") as fh:
            stock = json.load(fh)
    except Exception as e:  # noqa: BLE001
        stock = {"ok": False, "error": f"no stock json ({type(e).__name__}); rc {p.returncode}: {p.stderr[-1500:]}"}
    res["stock_trl"] = {k: v for k, v in stock.items() if k != "input_ids0"}
    s_ids, u_ids = stock.get("input_ids0") or [], res["input_ids0"]
    # Unsloth may pad-free-pack the two identical rows into one: same tokens = the stock row repeated.
    res["stock_same_tokens"] = (bool(s_ids) and len(u_ids) % len(s_ids) == 0 and u_ids == s_ids * (len(u_ids) // len(s_ids))) \
        if s_ids else None
    l1 = res["losses"][0] if res.get("losses") else None
    s1 = (stock.get("losses") or [None])[0]
    rel = lambda a, c: None if a is None or c is None else abs(a - c) / max(1.0, abs(c))  # noqa: E731
    res["step1_loss"] = l1
    res["stock_step1_loss"] = s1
    res["rel_vs_stock"] = rel(l1, s1)
    res["rel_vs_nll_plus_aux"] = rel(l1, res["oracle_nll_plus_aux"])
    res["rel_vs_nll_only"] = rel(l1, res["oracle_nll"])
    res["aux_gap_rel"] = rel(res["oracle_nll_plus_aux"], res["oracle_nll"])
    tol = 1e-2
    res["moesft_matches_stock"] = bool(res["rel_vs_stock"] is not None and res["rel_vs_stock"] < tol)
    res["moesft_keeps_aux"] = bool(res["rel_vs_nll_plus_aux"] is not None and res["rel_vs_nll_plus_aux"] < tol
                                   and (res["aux_gap_rel"] or 0) > 5 * tol)
    res["moesft_drops_aux"] = bool(res["rel_vs_nll_only"] is not None and res["rel_vs_nll_only"] < tol
                                   and (res["aux_gap_rel"] or 0) > 5 * tol)


def cell_gkd():
    """unsloth #17876: single-GPU GKD step (TRL GKDTrainer through Unsloth), tiny Qwen3 student (LoRA) and a frozen
    tiny Qwen3 teacher, lmbda 0 (no on-policy generation), 3 steps; teacher device / trainable params recorded."""
    import tempfile
    import torch
    from unsloth import FastLanguageModel
    versions()
    try:
        from trl import GKDConfig, GKDTrainer
    except ImportError:
        from trl.experimental.gkd import GKDConfig, GKDTrainer
    import transformers
    from datasets import Dataset
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["gkd"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    torch.manual_seed(0)
    teacher = transformers.AutoModelForCausalLM.from_pretrained(MODELS["gkd"], dtype = torch.bfloat16)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():  # a teacher that differs from the student, so the distillation loss is not ~0
        for prm in teacher.parameters():
            prm.add_((torch.randn(prm.shape, generator = g) * 0.05).to(prm.dtype))
    ds = Dataset.from_list([{"messages": [{"role": "user", "content": d}, {"role": "assistant", "content": d}]}
                            for d in DOCS * 4])
    cfg = GKDConfig(output_dir = tempfile.mkdtemp(), max_steps = 3, per_device_train_batch_size = 2,
                    gradient_accumulation_steps = 1, learning_rate = 1e-3, logging_steps = 1, report_to = "none",
                    bf16 = True, lmbda = 0.0, beta = 0.5, max_new_tokens = 8, max_length = 128, seed = 0,
                    save_strategy = "no")
    tr = GKDTrainer(model = model, teacher_model = teacher, args = cfg, train_dataset = ds, processing_class = tok)
    tm = getattr(tr, "teacher_model", None)
    res["trainer_class"] = type(tr).__name__
    res["teacher_device"] = str(next(tm.parameters()).device) if tm is not None else None
    res["teacher_trainable"] = int(sum(p.numel() for p in tm.parameters() if p.requires_grad)) if tm is not None else None
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    tr.train()
    peak()
    finish_losses([float(h["loss"]) for h in tr.state.log_history if "loss" in h])
    res["decreasing"] = None  # 3 steps on changing batches


def cell_granite_gc():
    """unsloth-zoo #2538: Granite-4 (GraniteMoeHybrid) float16 patch vs transformers 5.23 layer GC. Tiny seeded
    attention-only granitehybrid, fp32, LoRA (peft), seq 512: GC off vs on (non-reentrant) -> layer checkpoint calls,
    activations kept after forward, loss / LoRA grad norm parity; then 5 steps with GC on."""
    import peft
    import torch
    import transformers.models.granitemoehybrid.modeling_granitemoehybrid as gm
    versions()
    try:
        from unsloth_zoo.temporary_patches import granitemoehybrid as gpatch
        res["float16_patch"] = safe(lambda: gpatch.patch_GraniteMoeHybridDecoderLayer_float16())
    except Exception as e:  # noqa: BLE001
        res["float16_patch"] = f"ERR {type(e).__name__}: {e}"[:160]
    fwd = gm.GraniteMoeHybridDecoderLayer.forward
    res["layer_forward_name"] = getattr(getattr(fwd, "__code__", None), "co_name", None)
    res["layer_forward_float16_mark"] = bool(getattr(fwd, "_unsloth_granite_float16", False))

    def build(gc):
        cfg = gm.GraniteMoeHybridConfig(vocab_size = 1000, hidden_size = 256, intermediate_size = 512,
                                        shared_intermediate_size = 512, num_hidden_layers = 4,
                                        layer_types = ["attention"] * 4, num_attention_heads = 4, num_key_value_heads = 2,
                                        num_local_experts = 0, num_experts_per_tok = 0, residual_multiplier = 0.25,
                                        embedding_multiplier = 12.0, logits_scaling = 4.0, mamba_n_heads = 16,
                                        mamba_d_head = 32, mamba_n_groups = 1)  # 16 x 32 = 2 x hidden
        torch.manual_seed(0)
        m = gm.GraniteMoeHybridForCausalLM(cfg).float().cuda()
        m = peft.get_peft_model(m, peft.LoraConfig(r = 8, lora_alpha = 16, target_modules = ["q_proj", "k_proj", "v_proj",
                                                                                            "o_proj"], init_lora_weights = False))
        if gc:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
            m.enable_input_require_grads()
        m.train()
        calls = [0]
        for layer in m.base_model.model.model.layers:
            f = layer.__dict__.get("_gradient_checkpointing_func")
            if f is not None:
                def counted(*a, _f = f, **k):
                    calls[0] += 1
                    return _f(*a, **k)
                layer._gradient_checkpointing_func = counted
        return m, calls
    ids = torch.randint(0, 1000, (2, 512), generator = torch.Generator().manual_seed(2)).cuda()
    out = {}
    for tag, gc in (("off", False), ("on", True)):
        stage(f"gc_{tag}")
        m, calls = build(gc)
        torch.cuda.synchronize()
        m0 = torch.cuda.memory_allocated()
        o = m(input_ids = ids, labels = ids, use_cache = False)
        torch.cuda.synchronize()
        kept = (torch.cuda.memory_allocated() - m0) / 2**20
        o.loss.backward()
        norm = float(torch.sqrt(sum(p.grad.float().pow(2).sum() for n, p in m.named_parameters()
                                    if "lora_" in n and p.grad is not None)))
        out[tag] = {"loss": float(o.loss.detach()), "kept_mib": round(kept, 2), "gc_calls": calls[0], "lora_grad_norm": norm}
        if gc:
            stage("train")
            torch.cuda.reset_peak_memory_stats()
            batch = {"input_ids": ids, "labels": ids, "use_cache": False}
            manual_loop(m, batch, args.steps)
            peak()
            res["gc_calls"] = calls[0]
        del m, o
        torch.cuda.empty_cache()
    res["granite"] = out
    res["granite_gc_calls_on"] = out["on"]["gc_calls"]
    res["granite_kept_mib"] = [out["off"]["kept_mib"], out["on"]["kept_mib"]]
    res["granite_loss_eq"] = out["off"]["loss"] == out["on"]["loss"]
    res["granite_grad_rel"] = abs(out["on"]["lora_grad_norm"] - out["off"]["lora_grad_norm"]) / max(out["off"]["lora_grad_norm"], 1e-12)


def cell_padmix(key, attn = None, u_mask = None):
    """unsloth #17880: block compile with a fixed P P U P U P micro-batch sequence (P = padded batch with an attention
    mask, U = no attention mask), same length; per step: loss, compiled-graph count, Dynamo guard failures."""
    import torch
    from unsloth import FastModel
    versions()
    stage("load")
    torch.manual_seed(0)
    extra = {"attn_implementation": attn} if attn else {}
    model, tok = FastModel.from_pretrained(MODELS[key], max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False,
                                           **extra)
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    cfgs = [model.config] + [getattr(model.config, k) for k in ("text_config",) if getattr(model.config, k, None) is not None]
    res["attn_implementation"] = sorted({str(getattr(c, "_attn_implementation", None)) for c in cfgs})
    mask_calls = [0]
    if attn == "flex_attention":
        import transformers.masking_utils as mu
        reg = getattr(mu, "ALL_MASK_ATTENTION_FUNCTIONS", None)
        live = reg["flex_attention"] if reg is not None and "flex_attention" in reg else getattr(mu, "flex_attention_mask")
        res["flex_mask_keeps_padding_marker"] = bool(getattr(live, "_unsloth_keeps_padding", False))

        def counted(*a, _f = live, **k):
            mask_calls[0] += 1
            return _f(*a, **k)
        counted._unsloth_keeps_padding = getattr(live, "_unsloth_keeps_padding", False)
        if reg is not None:
            reg.register("flex_attention", counted)
        mu.flex_attention_mask = counted
    dev = model.get_input_embeddings().weight.device
    vocab = model.get_input_embeddings().weight.shape[0]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr = args.lr)
    model.train()
    try:
        from torch._dynamo.utils import guard_failures
    except Exception:  # noqa: BLE001
        guard_failures = {}
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    g = torch.Generator().manual_seed(0)
    pattern, losses, graphs, gfails = "PPUPUP", [], [], []
    for kind in pattern:
        ids = torch.randint(10, min(vocab, 1000), (2, 48), generator = g).to(dev)
        labels = ids.clone()
        kw = {"input_ids": ids}
        if kind == "P":
            mask = torch.ones_like(ids)
            mask[1, -16:] = 0
            labels[1, -16:] = -100
            kw["attention_mask"] = mask
        elif u_mask == "ones":  # an unpadded batch as a collator feeds it: an all-ones attention mask
            kw["attention_mask"] = torch.ones_like(ids)
        out = model(**kw, labels = labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
        graphs.append(dynamo_counters().get("unique_graphs"))
        gfails.append(int(sum(len(v) for v in guard_failures.values())))
        res.setdefault("flex_mask_calls_per_step", []).append(mask_calls[0])
        res["losses_so_far"] = losses
        dump()
    res["pattern"] = pattern + (" (U = all-ones mask)" if u_mask == "ones" else " (U = no mask)")
    res["unique_graphs_per_step"] = graphs
    res["guard_failures_per_step"] = gfails
    res["guard_failure_reasons"] = [str(r)[:200] for v in list(guard_failures.values())[:3] for r in v[:2]]
    res["block_modes"] = _block_modes(model)
    res["losses"], res["finite"] = losses, all(math.isfinite(x) for x in losses)
    res["decreasing"] = None
    peak()


def _find_attr(model, name):
    seen, stack = set(), [model]
    while stack:
        m = stack.pop()
        if id(m) in seen or m is None:
            continue
        seen.add(id(m))
        if name in getattr(m, "__dict__", {}):
            return m.__dict__[name]
        for a in ("module", "base_model", "model"):
            stack.append(getattr(m, a, None) if hasattr(m, a) else None)
    return "unset"


def cell_grpo_txt(zadv = False):
    """unsloth #17875 + zoo #2540: single-GPU text GRPO (tiny Qwen3 LoRA, 2 steps, use_vllm False): losses, rewards,
    and whether sequence packing stayed on (_unsloth_seq_packing_grad_ok)."""
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["grpo_txt"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    padeos = args.cell in ("grpo_padeos", "grpo_padeos_ref")
    refkl = args.cell in ("grpo_padeos_ref", "grpo_padeos_refctl")  # unsloth #19516 + zoo #2782: old / ref logps exist
    res["pad_ids"] = [tok.pad_token_id, tok.eos_token_id]
    if padeos:  # unsloth #19334 + zoo #2748: pad == eos, so EOS rows must come from the completion mask, not pad ids
        tok.pad_token = tok.eos_token
        res["pad_eq_eos"] = [tok.pad_token_id, tok.eos_token_id, tok.pad_token_id == tok.eos_token_id]
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": d}]} for d in DOCS * 4])

    def reward(completions, prompts = None, **kw):
        if padeos:
            res.setdefault("completion_lens", []).extend(len(str(c)) for c in completions)
        if zadv:  # zoo #2577: a constant reward for prompts of even length gives whole zero-advantage groups
            return [1.0 if len(str(p)) % 2 == 0 else float(len(str(c))) / 10.0 for p, c in zip(prompts, completions)]
        return [float(len(str(c))) / 10.0 for c in completions]
    if zadv:
        res["zadv_prompt_parity"] = [len(str([{"role": "user", "content": d}])) % 2 for d in DOCS]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_grpo_txt"),
               per_device_train_batch_size = 4 if zadv else 2, num_generations = 2, max_completion_length = 16 if padeos else 8, max_prompt_length = None,
               max_steps = 3 if zadv else 2, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False,
               **({"top_p": 0.9, "min_p": 0.05} if args.cell.startswith("grpo_txt_ts1") else {}),
               **({"beta": 0.04, "num_iterations": 2} if refkl else {}))
    res["UNSLOTH_GRPO_TRUNCATED_SUPPORT"] = os.environ.get("UNSLOTH_GRPO_TRUNCATED_SUPPORT")
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    res["trainer_class"] = type(trainer).__name__
    res["sampling"] = {k: getattr(trainer.args, k, None) for k in ("top_p", "min_p", "top_k", "temperature")}
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    res["seq_packing_grad_ok"] = str(_find_attr(trainer.model, "_unsloth_seq_packing_grad_ok"))
    logs = [h for h in trainer.state.log_history if "loss" in h]
    if refkl:
        res["grpo_cfg"] = {k: getattr(trainer.args, k, None) for k in ("beta", "num_iterations", "steps_per_generation")}
        res["logps_prompt_from_mask"] = getattr(trainer, "_unsloth_grpo_logps_prompt_from_mask", None)
        res["logps_cover_eos"] = getattr(trainer, "_unsloth_grpo_logps_cover_eos", None)
        res["kl"] = [h.get("kl") for h in logs]
        res["grad_norms"] = [h.get("grad_norm") for h in logs]
        zr = sys.modules.get("unsloth_zoo.rl_replacements")
        res["zoo_has_real_token_mask"] = bool(zr is not None and hasattr(zr, "grpo_real_token_mask"))
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["rewards"] = [h.get("reward") for h in logs]
    res["zadv_rows_skipped"] = getattr(trainer, "_unsloth_zero_advantage_rows_skipped", None)  # zoo #2577
    res["zadv_policy_ok"] = str(getattr(trainer, "_unsloth_zero_advantage_policy_ok", None))[:80]
    res["zadv_metric"] = [h.get("unsloth/zero_advantage_rows_skipped") for h in logs]
    res["zadv_env"] = os.environ.get("UNSLOTH_GRPO_SKIP_ZERO_ADVANTAGE")
    res["untruncated_logprobs_flag"] = str(getattr(trainer, "_unsloth_vllm_untruncated_logprobs", "absent"))  # unsloth #19560: False at AFTER (no vLLM)


def _pack_stats():
    out = {}
    try:
        import importlib
        ad = importlib.import_module("unsloth.utils.attention_dispatch")  # unsloth.utils re-exports a same-named function
        stats = getattr(ad, "PACKED_BLOCK_STATS", None)
        out["packed_block"] = dict(stats) if stats is not None else "absent"
    except Exception as e:  # noqa: BLE001
        out["packed_block"] = f"ERR {type(e).__name__}"
    try:
        import importlib
        hp = importlib.import_module("unsloth.utils.hf_packed_attention")
        out["hf_packed_attention"] = dict(getattr(hp, "HF_PACKED_ATTENTION_STATS", {}) or {}) or "absent"
    except Exception as e:  # noqa: BLE001
        out["hf_packed_attention"] = f"ERR {type(e).__name__}"
    return out


def cell_sft_pack(kind, mode):
    """unsloth #17883 / #17884: SFTTrainer on varied-length rows. mode pfree = padding_free=True (max_steps);
    steps / epoch = packing and padding_free left unset (max_steps vs num_train_epochs=1). Records the resolved
    packing / padding_free, block modes, packed-block compiled vs eager counts, "uncompiled" log lines."""
    import contextlib
    import io
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    stage("load")
    if kind == "llama":
        from unsloth import FastLanguageModel as L
        model, tok = L.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
        model = L.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none", target_modules = TARGETS,
                                 use_gradient_checkpointing = "unsloth", random_state = 0)
    else:
        from unsloth import FastModel as L
        model, tok = L.from_pretrained(MODELS["pfree_qwen3"], max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
        model = L.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                 finetune_vision_layers = False, finetune_language_layers = True,
                                 finetune_attention_modules = True, finetune_mlp_modules = True,
                                 use_gradient_checkpointing = "unsloth", random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    texts = [" ".join(DOCS[: (k % len(DOCS)) + 1]) * (1 + k % 3) + (tt.eos_token or "") for k in range(12)]
    ds = Dataset.from_dict({"text": texts})
    kw = dict(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
              per_device_train_batch_size = 2, gradient_accumulation_steps = 1, learning_rate = args.lr, logging_steps = 1,
              bf16 = True, report_to = "none", seed = 0, dataset_text_field = "text", max_length = 128,
              save_strategy = "no", dataset_num_proc = 1, warmup_steps = 0, lr_scheduler_type = "constant")
    if mode == "pfree":
        kw.update(max_steps = args.steps, padding_free = True, packing = False)
    elif mode == "steps":
        kw.update(max_steps = args.steps)
    else:
        kw.update(num_train_epochs = 1)
    cfg = SFTConfig(**kw)
    before = _pack_stats()
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, x):
            buf.write(x)
            return sys.__stdout__.write(x)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    with contextlib.redirect_stdout(Tee()):
        trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
        res["trainer_class"] = type(trainer).__name__
        res["resolved_packing"] = getattr(trainer.args, "packing", None)
        res["resolved_padding_free"] = getattr(trainer.args, "padding_free", None)
        res["train_rows"] = len(trainer.train_dataset) if trainer.train_dataset is not None else None
        trainer.train()
    peak()
    res["pack_stats_before"], res["pack_stats_after"] = before, _pack_stats()
    res["block_modes"] = _block_modes(model)
    out = buf.getvalue()
    res["uncompiled_msgs"] = [ln[:200] for ln in out.splitlines() if "uncompiled" in ln.lower()][:4]
    res["packing_msgs"] = [ln[:200] for ln in out.splitlines() if "pack" in ln.lower()][:4]
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["global_steps"] = trainer.state.global_step
    res["packed_rows_verdict"] = str(getattr(trainer.model, "_unsloth_packed_rows_verdict", "unset"))
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None


def cell_fft16():
    """unsloth #18192: bf16 full finetuning (tiny built llama, full_finetuning=True, adamw_torch, lr 1e-5, 4 steps):
    fraction of trainable bf16 weights changed after step 1, stochastic-rounding engagement, losses / peak."""
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = True)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    res["trainable_dtypes"] = sorted({str(p.dtype) for _, p in params})
    res["trainable_numel"] = sum(p.numel() for _, p in params)
    snap = {n: p.detach().clone() for n, p in params}
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 4,
                    learning_rate = 1e-5, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False, optim = "adamw_torch")

    class _Step1(TrainerCallback):
        def on_step_end(self, a, state, control, **kw):
            if state.global_step == 1:
                changed = total = 0
                for n, p in params:
                    changed += int((p.detach() != snap[n]).sum())
                    total += p.numel()
                res["frac_changed_step1"] = changed / max(total, 1)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
    trainer.add_callback(_Step1())
    res["trainer_class"] = type(trainer).__name__
    trainer.train()
    peak()
    opt = trainer.optimizer
    inner = getattr(opt, "optimizer", opt)
    res["sr_weights"] = getattr(inner, "_unsloth_bf16_stochastic_rounding", None)
    res["sr_env"] = os.environ.get("UNSLOTH_BF16_STOCHASTIC_ROUNDING")
    res["optimizer_class"] = type(inner).__name__
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None



def cell_lpad():
    """unsloth #18202: tiny built llama + LoRA, training-mode forward/backward of the same 4 rows (lengths 12-36)
    padded left vs right by DataCollatorForSeq2Seq: loss, LoRA grad norm, max grad difference. The first real token's
    label is -100 in both layouts (left padding would otherwise predict it from a pad), so the targets are identical."""
    import torch
    from unsloth import FastLanguageModel
    from transformers import DataCollatorForSeq2Seq
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    rows = []
    for i, n in enumerate((12, 20, 28, 36)):
        ids = tt(DOCS[i % len(DOCS)] * 4, add_special_tokens = False)["input_ids"][:n]
        labels = list(ids)
        labels[0] = -100
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    lora = [p for n, p in model.named_parameters() if p.requires_grad]
    model.train()
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    out = {}
    for side in ("right", "left", "right2"):
        tt.padding_side = "left" if side == "left" else "right"
        batch = DataCollatorForSeq2Seq(tt, padding = True, return_tensors = "pt")([dict(r) for r in rows])
        batch = {k: v.to(model.get_input_embeddings().weight.device) for k, v in batch.items()}
        model.zero_grad(set_to_none = True)
        loss = model(**batch).loss
        loss.backward()
        grads = torch.cat([p.grad.detach().float().flatten() for p in lora])
        out[side] = (float(loss), grads.clone())
        res[f"loss_{side}"] = float(loss)
        res[f"gnorm_{side}"] = float(grads.norm())
    peak()
    res["max_grad_diff_left_vs_right"] = float((out["left"][1] - out["right"][1]).abs().max())
    res["max_grad_diff_right_vs_right2"] = float((out["right2"][1] - out["right"][1]).abs().max())
    res["gnorm_rel_diff_left_vs_right"] = abs(res["gnorm_left"] - res["gnorm_right"]) / max(res["gnorm_right"], 1e-12)
    res["loss_abs_diff_left_vs_right"] = abs(res["loss_left"] - res["loss_right"])
    finish_losses([res["loss_right"], res["loss_left"]])
    res["decreasing"] = None


def cell_lpadx():
    """unsloth #18272: tiny built llama + LoRA in training mode, the same 4 rows padded right and left by
    DataCollatorForSeq2Seq with the first real label KEPT (as the collator does). Per side: loss, LoRA grad norm, and
    the real-token logits (logsumexp over the vocab + the first 8 logits of every real position, no-label forward) for
    a base-vs-head comparison. Leak probe: the left-padded shortest row with every token after its second real token
    replaced; logits at the pad positions and the first real position must not move (the last pad position predicts
    the first real token). Then one AdamW step on the left-padded batch and the right-padded loss after it."""
    import torch
    from unsloth import FastLanguageModel
    from transformers import DataCollatorForSeq2Seq
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained((built_llama() if args.cell == "lpadx" else MODELS["lpadx_gemma2"].split(" ")[0]), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    rows = []
    for i, n in enumerate((12, 20, 28, 36)):
        ids = tt(DOCS[i % len(DOCS)] * 4, add_special_tokens = False)["input_ids"][:n]
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": list(ids)})
    dev = model.get_input_embeddings().weight.device
    lora = [p for n, p in model.named_parameters() if p.requires_grad]

    def collate(side, rws):
        tt.padding_side = side
        b = DataCollatorForSeq2Seq(tt, padding = True, return_tensors = "pt")([dict(r) for r in rws])
        return {k: v.to(dev) for k, v in b.items()}

    def real_logits(b):
        with torch.no_grad():
            lg = model(input_ids = b["input_ids"], attention_mask = b["attention_mask"]).logits.float()
        m = b["attention_mask"].bool()
        r = lg[m]
        return lg, [round(x, 5) for x in r.logsumexp(-1).tolist()], [[round(x, 4) for x in v] for v in r[:, :8].tolist()]

    model.train()
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    for side in ("right", "left"):
        b = collate(side, rows)
        model.zero_grad(set_to_none = True)
        loss = model(**b).loss
        loss.backward()
        grads = torch.cat([p.grad.detach().float().flatten() for p in lora])
        res[f"loss_{side}"] = float(loss)
        res[f"gnorm_{side}"] = float(grads.norm())
        res[f"pad_count_{side}"] = int((b["attention_mask"] == 0).sum())
        _, lse, l8 = real_logits(b)
        res[f"real_lse_{side}"] = lse
        res[f"real_logits8_{side}"] = l8
    stage("leak")
    b = collate("left", rows)
    lg0, _, _ = real_logits(b)
    row = 0  # shortest row: most left padding
    npad = int((b["attention_mask"][row] == 0).sum())
    b2 = {k: v.clone() for k, v in b.items()}
    vocab = model.get_input_embeddings().weight.shape[0]
    b2["input_ids"][row, npad + 2:] = (b2["input_ids"][row, npad + 2:] * 7 + 13) % vocab
    lg1, _, _ = real_logits(b2)
    res["leak_npad"] = npad
    res["leak_last_pad"] = float((lg0[row, npad - 1] - lg1[row, npad - 1]).abs().max())
    res["leak_upto_first_real"] = float((lg0[row, :npad + 1] - lg1[row, :npad + 1]).abs().max())
    res["leak"] = res["leak_upto_first_real"]
    stage("step")
    opt = torch.optim.AdamW(lora, lr = 1e-3)
    model.zero_grad(set_to_none = True)
    model(**collate("left", rows)).loss.backward()
    opt.step()
    model.zero_grad(set_to_none = True)
    with torch.no_grad():
        res["loss_right_after_left_step"] = float(model(**collate("right", rows)).loss)
    peak()
    finish_losses([res["loss_right"]])
    res["decreasing"] = None


def cell_moesft_vlm(key):
    """unsloth #18271: SFT on a tiny MoE VLM wrapper (Qwen3.5-MoE, text-only rows) through Unsloth's SFTTrainer at
    lr 0 with SFTConfig(router_aux_loss_coef 0.9) and the checkpoint's own text_config coefficient left as shipped.
    Oracles on the captured batch: nll (output_router_logits False) and aux; the step-1 loss must equal
    nll + 0.9 * aux (keeps the user coefficient), not nll + checkpoint_coef * aux. The text config must hold the
    checkpoint value again after training."""
    import dataclasses
    import torch
    from unsloth import FastModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    stage("load")
    repo = MODELS[key]
    model, tok = FastModel.from_pretrained(repo, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    tc = model.config.get_text_config()
    res["ckpt_coef"] = getattr(tc, "router_aux_loss_coef", None)
    res["ckpt_output_router_logits"] = getattr(tc, "output_router_logits", None)
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, target_modules = MOESFT_TARGETS,
                                     random_state = 0, use_gradient_checkpointing = "unsloth")
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    kw = dict(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
              per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 2,
              learning_rate = 0.0, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
              dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
              warmup_steps = 0, lr_scheduler_type = "constant", packing = False)
    has_field = "router_aux_loss_coef" in {f.name for f in dataclasses.fields(SFTConfig)}
    res["sftconfig_has_router_aux_loss_coef"] = has_field
    if has_field:
        kw["router_aux_loss_coef"] = MOESFT_COEF
    cfg = SFTConfig(**kw)
    trainer = SFTTrainer(model = model, train_dataset = Dataset.from_dict({"text": [MOESFT_TEXT] * 16}),
                         processing_class = tt, args = cfg)
    res["trainer_class"] = type(trainer).__name__
    res["aux_loss_enabled"] = getattr(trainer, "aux_loss_enabled", None)
    res["trainer_router_aux_loss_coef"] = getattr(trainer, "router_aux_loss_coef", None)
    seen = []
    orig = trainer.compute_loss

    def wrapped(model_, inputs, *a, **k):
        if not seen:
            seen.append({n: (v.detach().clone() if torch.is_tensor(v) else v) for n, v in inputs.items()})
        return orig(model_, inputs, *a, **k)
    trainer.compute_loss = wrapped
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None  # lr 0 by design
    res["coef_after_train"] = getattr(model.config.get_text_config(), "router_aux_loss_coef", None)
    stage("oracle")
    res["batch_keys"] = sorted(seen[0])
    b = {n: v for n, v in seen[0].items() if n in ("input_ids", "attention_mask", "labels", "position_ids")}
    with torch.no_grad():
        o_nll = model(**b, output_router_logits = False)
        o_aux = model(**b, output_router_logits = True)
    aux = getattr(o_aux, "aux_loss", None)
    res["oracle_nll"] = float(o_nll.loss)
    res["oracle_aux"] = None if aux is None else float(aux)
    ck = res["ckpt_coef"] or 0.0
    res["oracle_nll_plus_aux"] = None if aux is None else float(o_nll.loss) + MOESFT_COEF * float(aux)
    res["oracle_nll_plus_ckpt_aux"] = None if aux is None else float(o_nll.loss) + ck * float(aux)
    rel = lambda a, c: None if a is None or c is None else abs(a - c) / max(1.0, abs(c))  # noqa: E731
    l1 = res["losses"][0] if res.get("losses") else None
    res["step1_loss"] = l1
    res["rel_vs_nll_plus_aux"] = rel(l1, res["oracle_nll_plus_aux"])
    res["rel_vs_nll_plus_ckpt_aux"] = rel(l1, res["oracle_nll_plus_ckpt_aux"])
    res["aux_gap_rel"] = rel(res["oracle_nll_plus_aux"], res["oracle_nll_plus_ckpt_aux"])
    tol = 1e-2
    gap_ok = (res["aux_gap_rel"] or 0) > 5 * tol
    res["moesft_keeps_aux"] = bool(res["rel_vs_nll_plus_aux"] is not None and res["rel_vs_nll_plus_aux"] < tol and gap_ok)
    res["moesft_ckpt_coef"] = bool(res["rel_vs_nll_plus_ckpt_aux"] is not None and res["rel_vs_nll_plus_ckpt_aux"] < tol
                                   and gap_ok)
    res["config_restored"] = res["coef_after_train"] == res["ckpt_coef"]


def _dpo_prefix_share_stats():
    """unsloth #18169: shared-prompt preference forward counters (absent at the base)."""
    try:
        import unsloth.models.dpo_prefix_share as ps
    except Exception as e:
        res["prefix_share"] = f"absent ({type(e).__name__})"
        return
    res["prefix_share_engaged"] = getattr(ps, "ENGAGED_COUNT", None)
    res["prefix_share_declined"] = getattr(ps, "DECLINED_COUNT", None)
    res["prefix_share_verify"] = str(getattr(ps, "LAST_VERIFY", None))[:200]
    try:
        from unsloth.utils.prefix_grouper_kernel import compile_check_failed, TORCH_SUPPORTS_PREFIX_GROUPER
        res["prefix_share_torch_ok"] = bool(TORCH_SUPPORTS_PREFIX_GROUPER)
        res["prefix_share_compile_failed"] = str(compile_check_failed())[:300]
    except Exception as e:
        res["prefix_share_kernel"] = f"{type(e).__name__}: {e}"[:300]


def cell_dpo_txt():
    """unsloth #17886: single-GPU text DPO through Unsloth's DPO trainer (tiny Qwen3 LoRA, PEFT reference = adapter
    disabled, 3 steps): losses / rewards, chosen-rejected margins."""
    import tempfile
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["dpo_txt"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    rows = [{"prompt": d[:30], "chosen": d[30:], "rejected": d[30:][::-1]} for d in DOCS] * 4
    cfg = _cfg(DPOConfig, output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 2, gradient_accumulation_steps = 1,
               max_steps = 3, learning_rate = 1e-3, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", max_length = 128, beta = 0.1)
    trainer = DPOTrainer(model = model, ref_model = None, args = cfg, train_dataset = Dataset.from_list(rows),
                         processing_class = tt)
    res["trainer_class"] = type(trainer).__name__
    res["ref_model_is_none"] = getattr(trainer, "ref_model", None) is None
    res["hs_fallback_wrapped"] = bool(getattr(type(trainer).__init__, "_unsloth_grpo_hidden_states_init_wrapped", False))
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["reward_margins"] = [h.get("rewards/margins") for h in logs]
    _dpo_prefix_share_stats()


def cell_orpo_txt(unwrap = False):
    """unsloth #17906: single-GPU ORPO through Unsloth's ORPO trainer (tiny Qwen3 LoRA, 3 steps); whether the
    hidden-states fallback wrapper is installed on the trainer class."""
    import tempfile
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    try:
        from trl import ORPOConfig, ORPOTrainer
    except ImportError:
        from trl.experimental.orpo import ORPOConfig, ORPOTrainer
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["orpo_txt"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    rows = [{"prompt": d[:30], "chosen": d[30:], "rejected": d[30:][::-1]} for d in DOCS] * 4
    cfg = _cfg(ORPOConfig, output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 2, gradient_accumulation_steps = 1,
               max_steps = 3, learning_rate = 1e-3, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", max_length = 128, beta = 0.1)
    trainer = ORPOTrainer(model = model, args = cfg, train_dataset = Dataset.from_list(rows), processing_class = tt)
    res["trainer_class"] = type(trainer).__name__
    if unwrap:  # unsloth #18169 diagnostic: restore the methods the shared-prefix wrapper replaced
        undone = []
        for _n in ("_compute_loss", "compute_ref_log_probs", "concatenated_forward"):
            _f = type(trainer).__dict__.get(_n)
            if _f is not None and getattr(_f, "_unsloth_dpo_prefix_share", False):
                setattr(type(trainer), _n, _f.__wrapped__)
                undone.append(_n)
        res["prefix_share_unwrapped"] = undone
    res["prefix_share_env"] = os.environ.get("UNSLOTH_DPO_PREFIX_SHARE")
    res["hs_fallback_wrapped"] = bool(getattr(type(trainer).__init__, "_unsloth_grpo_hidden_states_init_wrapped", False))
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    _dpo_prefix_share_stats()


def cell_mrope_pack():
    """unsloth #17910: tiny Qwen2.5-VL, text-only LoRA, SFTTrainer padding_free=True (3 steps), then the packed-row
    leak check on the trained model (fp32): loss of document B packed after A vs after a different A' vs B alone,
    fed as the padding-free collator feeds it (2D position_ids + packed_seq_lengths). Records the cached packed-row
    verdict and the position_ids shape the model actually received."""
    import tempfile
    import torch
    import torch.nn.functional as F
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel as FastModel  # VL class on every backend
    versions()
    stage("load")
    model, proc = FastModel.from_pretrained(MODELS["mrope_pack"], max_seq_length = 256, dtype = torch.float32,
                                            load_in_4bit = False)
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    tok = getattr(proc, "tokenizer", proc)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    vocab = model.get_input_embeddings().weight.shape[0]
    g = torch.Generator().manual_seed(0)
    rows = [{"input_ids": torch.randint(10, min(vocab, 1000), (int(n),), generator = g).tolist()}
            for n in (12, 9, 20, 7, 15, 11, 18, 8)]
    cfg = _cfg(SFTConfig, output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 2, max_steps = 3,
               learning_rate = 1e-3, logging_steps = 1, report_to = "none", seed = 0, save_strategy = "no",
               padding_free = True, packing = False, max_length = 128, dataset_num_proc = 1)
    trainer = SFTTrainer(model = model, args = cfg, train_dataset = Dataset.from_list(rows), processing_class = tok)
    res["trainer_class"] = type(trainer).__name__
    res["resolved_padding_free"] = getattr(trainer.args, "padding_free", None)
    res["packed_rows_verdict"] = str(getattr(trainer.model, "_unsloth_packed_rows_verdict", "unset"))
    res["text_prepended_hook"] = bool(getattr(trainer.model, "_unsloth_text_prepended_position_ids", False))
    seen = []

    def spy(module, args_, kwargs):
        pid = kwargs.get("position_ids")
        if pid is not None and len(seen) < 64:
            seen.append(list(pid.shape))
    handle = trainer.model.register_forward_pre_hook(spy, with_kwargs = True)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["train_position_ids_shapes"] = sorted({str(x[:1] + ["B", "T"]) if len(x) == 3 else str(len(x)) + "D" for x in seen})
    stage("leak")
    m = trainer.model
    dev = m.get_input_embeddings().weight.device

    def packed(docs):
        ids = torch.cat(docs)[None].to(dev)
        pos = torch.cat([torch.arange(len(d)) for d in docs])[None].to(dev)
        lengths = torch.tensor([len(d) for d in docs], dtype = torch.int32, device = dev)
        logits = m(input_ids = ids, position_ids = pos, packed_seq_lengths = lengths, use_cache = False).logits[0]
        b = docs[-1].to(dev)
        rb = logits[-len(b):]
        return float(F.cross_entropy(rb[:-1].float(), b[1:], reduction = "sum"))

    def alone(d):
        d = d.to(dev)
        logits = m(input_ids = d[None], position_ids = torch.arange(len(d), device = dev)[None], use_cache = False).logits[0]
        return float(F.cross_entropy(logits[:-1].float(), d[1:], reduction = "sum"))
    g = torch.Generator().manual_seed(1)
    a, a2, b = (torch.randint(10, min(vocab, 1000), (n,), generator = g) for n in (12, 12, 9))
    seen.clear()
    m.eval()
    try:
        with torch.no_grad():
            pb, pab, ab = packed([a, b]), packed([a2, b]), alone(b)
        res["leak_losses_b_after_a_after_a2_alone"] = [pb, pab, ab]
        res["leak"] = max(abs(pb - pab), abs(pb - ab))
        res["leak_position_ids_shapes"] = [list(x) for x in seen[:3]]
    except Exception as e:  # noqa: BLE001
        res["leak"] = f"ERR {type(e).__name__}: {e}"[:200]
    handle.remove()


def cell_gkd_proc(key):
    """unsloth #17920: GKD with a multimodal checkpoint loaded through Unsloth (FastModel returns a processor), text-only
    LoRA student, frozen teacher of the same checkpoint, processing_class = the processor, lmbda 0, 3 steps."""
    import tempfile
    import torch
    import transformers
    from datasets import Dataset
    from unsloth import FastModel
    try:
        from trl.experimental.gkd import GKDConfig, GKDTrainer
    except ImportError:
        from trl import GKDConfig, GKDTrainer
    versions()
    stage("load")
    torch.manual_seed(0)
    model, proc = FastModel.from_pretrained(MODELS[key], max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    res["processing_class_type"] = type(proc).__name__
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    teacher = transformers.AutoModelForCausalLM.from_pretrained(MODELS[key], dtype = torch.bfloat16).cuda().eval()
    msgs = [[{"role": "user", "content": d[:30]}, {"role": "assistant", "content": d[30:]}] for d in DOCS] * 4
    cfg = GKDConfig(output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 2, max_steps = 3, max_length = 64,
                    lmbda = 0.0, beta = 0.5, learning_rate = 1e-3, logging_steps = 1, report_to = "none",
                    save_strategy = "no", bf16 = True, seed = 0)
    stage("trainer")
    trainer = GKDTrainer(model = model, teacher_model = teacher, args = cfg,
                         train_dataset = Dataset.from_list([{"messages": m} for m in msgs]), processing_class = proc)
    res["trainer_class"] = type(trainer).__name__
    res["trainer_processing_class"] = type(trainer.processing_class).__name__
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    finish_losses([float(h["loss"]) for h in trainer.state.log_history if "loss" in h])
    res["decreasing"] = None


def cell_cp_ring_kernels():
    """unsloth #17932: the SDPA kernels the context-parallel ring pins (per dtype at head: half = no efficient kernel,
    float32 = efficient allowed), and whether a causal fwd + bwd runs on this GPU under each pinned list and under
    each single kernel. A dtype that ran at base and is refused at head is a regression."""
    import inspect
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import sdpa_kernel
    import unsloth.context_parallel as cp
    versions()
    f = cp._ring_sdpa_backends
    takes_flag = "efficient" in inspect.signature(f).parameters
    lists = {}
    for dt in ("float16", "bfloat16", "float32"):
        lists[dt] = (f(dt == "float32") if takes_flag else f()) or []
    res["ring_backends"] = {k: [b.name for b in v] for k, v in lists.items()}

    def run(backends, dtype):
        g = torch.Generator(device = "cuda").manual_seed(0)
        q, k, v = (torch.randn(1, 4, 128, 64, device = "cuda", dtype = dtype, generator = g).requires_grad_() for _ in range(3))
        try:
            with sdpa_kernel(backends):
                o = F.scaled_dot_product_attention(q, k, v, is_causal = True)
                o.float().sum().backward()
            torch.cuda.synchronize()
            return "ok" if torch.isfinite(o).all() and torch.isfinite(q.grad).all() else "nonfinite"
        except Exception as e:  # noqa: BLE001
            return f"refused: {type(e).__name__}: {str(e).splitlines()[0][:90]}"
    pinned, single = {}, {}
    for dt, backends in lists.items():
        dtype = getattr(torch, dt)
        pinned[dt] = run(backends, dtype) if backends else "no list"
        for b in sorted({*backends, *[getattr(torch.nn.attention.SDPBackend, n) for n in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION")]}, key = lambda x: x.name):
            single[f"{dt}:{b.name}"] = run([b], dtype)
    res["ring_pinned_runs"] = pinned
    res["single_kernel_runs"] = single
    res["finite"], res["losses"], res["decreasing"] = True, [], None


def cell_aol(key, collator):
    """unsloth #17942 / zoo #2554: vision SFT with assistant_only_loss=True on a 2-turn image chat. collator = "unsloth"
    (UnslothVisionDataCollator, inline image) or "trl" (TRL's own collator, images column). Records the decoded kept
    labels, whether only assistant text is kept, image tokens among kept labels, then 3 training steps."""
    import tempfile
    import torch
    from PIL import Image
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    versions()
    stage("load")
    model, proc = FastVisionModel.from_pretrained(MODELS[key], max_seq_length = 512, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers = False, finetune_language_layers = True,
                                           finetune_attention_modules = True, finetune_mlp_modules = True, r = 8,
                                           lora_alpha = 16, lora_dropout = 0.0, bias = "none", random_state = 0,
                                           use_gradient_checkpointing = "unsloth")
    FastVisionModel.for_training(model)
    image = Image.new("RGB", (32, 32), (255, 0, 0))
    inline = collator == "unsloth"
    part = {"type": "image", "image": image} if inline else {"type": "image"}
    msgs = [{"role": "user", "content": [part, {"type": "text", "text": "What is in this picture?"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "A red square."}]},
            {"role": "user", "content": [{"type": "text", "text": "What color is it?"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "It is red."}]}]
    rows = [({"messages": msgs} if inline else {"messages": msgs, "images": [image]}) for _ in range(6)]
    kw = dict(output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 2, max_steps = 3, learning_rate = 1e-3,
              logging_steps = 1, report_to = "none", save_strategy = "no", bf16 = True, seed = 0, max_length = None,
              assistant_only_loss = True, remove_unused_columns = False)
    if inline:
        kw.update(dataset_text_field = "", dataset_kwargs = {"skip_prepare_dataset": True})
    from datasets import Dataset
    ds = rows if inline else Dataset.from_list(rows)
    extra = {}
    if inline:
        from unsloth.trainer import UnslothVisionDataCollator
        extra["data_collator"] = UnslothVisionDataCollator(model, proc)
    stage("trainer")
    trainer = SFTTrainer(model = model, processing_class = proc, args = SFTConfig(**kw), train_dataset = ds, **extra)
    res["trainer_class"] = type(trainer).__name__
    res["collator_class"] = type(trainer.data_collator).__name__
    res["args_assistant_only_loss"] = getattr(trainer.args, "assistant_only_loss", None)
    batch = next(iter(trainer.get_train_dataloader()))
    ids, labels = batch["input_ids"][0].cpu(), batch["labels"][0].cpu()
    tok = getattr(proc, "tokenizer", proc)
    kept = tok.decode(ids[labels != -100])
    res["kept_labels_text"] = kept[:400]
    res["kept_tokens"] = int((labels != -100).sum())
    res["total_tokens"] = int(ids.numel())
    img_ids = {i for i in (getattr(proc, "image_token_id", None), getattr(getattr(model, "config", None), "image_token_id", None),
                           getattr(getattr(model, "config", None), "image_token_index", None)) if isinstance(i, int)}
    res["kept_image_tokens"] = int(sum(int((ids[labels != -100] == i).sum()) for i in img_ids))
    res["assistant_only"] = ("A red square." in kept and "It is red." in kept and "What color is it?" not in kept
                             and "What is in this picture?" not in kept)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    finish_losses([float(h["loss"]) for h in trainer.state.log_history if "loss" in h])
    res["decreasing"] = None


def cell_sft_eos():
    """zoo #2558: SFT text rows (raw text / text + EOS_TOKEN / chat-template-formatted) through Unsloth's SFTTrainer
    (packing off): the tokenized tail of row 0 and how many EOS it ends with, then 2 training steps per mode."""
    import tempfile
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["sft_eos"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    eos = tt.eos_token
    chat = [tt.apply_chat_template([{"role": "user", "content": d[:30]}, {"role": "assistant", "content": d[30:]}],
                                   tokenize = False) for d in DOCS]
    modes = {"raw": list(DOCS), "raw_plus_eos": [d + eos for d in DOCS], "chat_template": chat}
    out, all_losses = {}, []
    for name, texts in modes.items():
        stage(f"mode_{name}")
        cfg = SFTConfig(output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 2, max_steps = 2, learning_rate = 1e-3,
                        logging_steps = 1, report_to = "none", save_strategy = "no", bf16 = True, seed = 0,
                        dataset_text_field = "text", max_length = 128, packing = False, dataset_num_proc = 1)
        tr = SFTTrainer(model = model, args = cfg, train_dataset = Dataset.from_dict({"text": texts * 4}), processing_class = tt)
        ids = list(tr.train_dataset[0]["input_ids"])
        n_eos = 0
        for t in reversed(ids):
            if t == tt.eos_token_id:
                n_eos += 1
            else:
                break
        tr.train()
        losses = [float(h["loss"]) for h in tr.state.log_history if "loss" in h]
        all_losses += losses
        out[name] = {"tail_ids": ids[-4:], "tail_text": tt.decode(ids[-4:]), "trailing_eos": n_eos, "len": len(ids),
                     "losses": losses}
    res["eos_modes"] = out
    res["eos_counts"] = {k: v["trailing_eos"] for k, v in out.items()}
    finish_losses(all_losses)
    res["decreasing"] = None


def cell_dec_mistral():
    """unsloth #17964: tiny Mistral through FastLanguageModel, for_inference, greedy generate 32 tokens at batch 1 and
    batch 2, default env and UNSLOTH_DECODE_CUDA_GRAPHS=1 forced; tokens must match base."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    torch.manual_seed(0)
    model, tok = FastLanguageModel.from_pretrained(MODELS["dec_mistral"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    FastLanguageModel.for_inference(model)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    tt.padding_side = "left"
    try:
        import unsloth.models._generic_decode_graphs as GG
        res["graph_backend_available"] = safe(lambda: GG._BACKEND.available())
    except Exception as e:  # noqa: BLE001
        res["graph_backend_available"] = f"absent: {type(e).__name__}"
    runs = {}
    stage("generate")
    for tag, env in (("default", None), ("forced", "1")):
        if env is None:
            os.environ.pop("UNSLOTH_DECODE_CUDA_GRAPHS", None)
        else:
            os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = env
        toks = []
        for bs in (1, 2):
            enc = tt(DOCS[:bs], return_tensors = "pt", padding = True).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens = 32, min_new_tokens = 32, do_sample = False,
                                     pad_token_id = tt.pad_token_id)
            toks.append(out[:, enc["input_ids"].shape[1]:].tolist())
        runs[tag] = {"tokens": toks}
    os.environ.pop("UNSLOTH_DECODE_CUDA_GRAPHS", None)
    res["decode_runs"] = runs
    res["tokens"] = [r[:8] for r in runs["default"]["tokens"][0]]
    res["decode_forced_eq_default"] = runs["forced"]["tokens"] == runs["default"]["tokens"]
    res["finite"], res["losses"], res["decreasing"] = True, [], None


def cell_qwen38_long():
    """zoo #2565: tiny Qwen3.8 (qwen4_exp) LoRA on packed rows of 2052 tokens (two documents per row, position_ids
    reset per document), so the QSA indexer path runs; records QWEN4_EXP_INDEXER_STATS / QWEN4_EXP_SPARSE_STATS deltas
    (sparse kernel vs dense indexer), 3 steps."""
    import torch
    from unsloth import FastModel
    versions()
    stage("load")
    torch.manual_seed(0)
    model, tok = FastModel.from_pretrained(MODELS["qwen38"], max_seq_length = 4096, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    import unsloth_zoo.temporary_patches.qwen4_exp as q
    stats = {k: dict(getattr(q, k)) for k in ("QWEN4_EXP_INDEXER_STATS", "QWEN4_EXP_SPARSE_STATS") if hasattr(q, k)}
    res["stats_before"] = stats
    dev = model.get_input_embeddings().weight.device
    vocab = model.get_input_embeddings().weight.shape[0]
    g = torch.Generator().manual_seed(0)
    lens = [1100, 952]
    ids = torch.randint(10, min(vocab, 1000), (1, sum(lens)), generator = g).to(dev)
    pos = torch.cat([torch.arange(n) for n in lens])[None].to(dev)
    batch = {"input_ids": ids, "position_ids": pos, "labels": ids.clone()}
    res["row_tokens"] = int(ids.shape[1])
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, 3)
    peak()
    after = {k: dict(getattr(q, k)) for k in ("QWEN4_EXP_INDEXER_STATS", "QWEN4_EXP_SPARSE_STATS") if hasattr(q, k)}
    res["stats_delta"] = {k: {kk: after[k].get(kk, 0) - stats.get(k, {}).get(kk, 0) for kk in after[k]} for k in after}
    res["indexer_vectorised"] = (res["stats_delta"].get("QWEN4_EXP_INDEXER_STATS") or {}).get("vectorised", "absent")
    res["decreasing"] = None


def cell_seqcls():
    """unsloth #17861: tiny Qwen3 sequence classifier LoRA, 5 steps, single process; the DDP find_unused default the
    head computes for it (absent at the base)."""
    import torch
    import transformers
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    from unsloth import FastModel
    torch.manual_seed(0)  # the new `score` head is randomly initialised: same weights at every state
    model, tok = FastModel.from_pretrained(MODELS["seqcls"], max_seq_length = 256, dtype = torch.bfloat16,
                                           load_in_4bit = False, num_labels = 2,
                                           auto_model = transformers.AutoModelForSequenceClassification)
    res["loader"] = "FastModel(AutoModelForSequenceClassification)"
    res["model_class"] = type(model).__name__
    if "SequenceClassification" not in res["model_class"]:
        raise RuntimeError(f"expected a sequence classifier, loaded {res['model_class']}")
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    model.config.pad_token_id = tt.pad_token_id
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    lora_stats(model)
    try:
        import tempfile
        import unsloth.models._ddp_defaults as ddd
        targs = transformers.TrainingArguments(output_dir = tempfile.mkdtemp(), gradient_checkpointing = True,
                                               ddp_find_unused_parameters = None, report_to = "none")
        orig = ddd._is_distributed
        ddd._is_distributed = lambda *a, **k: True  # decide as a world>1 run would; single process here
        try:
            ret = ddd.unsloth_default_ddp_find_unused_parameters(targs, model)
        finally:
            ddd._is_distributed = orig
        res["ddp_find_unused_default"] = f"{targs.ddp_find_unused_parameters}"
        res["ddp_default_ret"] = str(ret)[:80]
    except Exception as e:  # noqa: BLE001
        res["ddp_find_unused_default"] = f"ERR {type(e).__name__}: {e}"[:200]
    enc = tt(DOCS, return_tensors = "pt", padding = True)
    dev = model.get_input_embeddings().weight.device
    batch = {"input_ids": enc["input_ids"].to(dev), "attention_mask": enc["attention_mask"].to(dev),
             "labels": torch.tensor([0, 1], device = dev)}
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, args.steps)
    peak()


def cell_tok_save():
    """unsloth #17862: single-process LoRA save + reload (adapter and tokenizer), the path the DDP change sits on:
    reloaded model gives the same loss, tokenizer files round-trip."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    stage("train")
    manual_loop(model, batch, args.steps)
    model.eval()
    with torch.no_grad():
        before = float(model(**batch).loss)
    d = os.path.join(os.path.dirname(os.path.abspath(args.out)), "tok_save_adapter")
    stage("save")
    model.save_pretrained(d)
    tok.save_pretrained(d)
    res["saved_files"] = sorted(os.listdir(d))
    del model
    stage("reload")
    model2, tok2 = FastLanguageModel.from_pretrained(d, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    FastLanguageModel.for_training(model2)
    model2.eval()
    with torch.no_grad():
        after = float(model2(**batch).loss)
    res["loss_before_save"], res["loss_after_reload"] = before, after
    res["reload_loss_rel"] = abs(after - before) / max(abs(before), 1e-12)
    probe_text = DOCS[0]
    res["tokenizer_roundtrip"] = getattr(tok2, "tokenizer", tok2)(probe_text)["input_ids"] == \
        getattr(tok, "tokenizer", tok)(probe_text)["input_ids"]
    res["reload_ok"] = bool(res["reload_loss_rel"] < 1e-2 and res["tokenizer_roundtrip"])


def cell_fsdp2_io():
    """unsloth #18028: native FSDP2 on the GPU (one process, world 1) with a tiny untied Qwen3 whose embed / lm_head are
    frozen, UNSLOTH_FSDP2_REPLICATE_IO_TABLES=1. Records whether the CUDA-only branch engages on this device (embedding
    kept on CPU, FSDPModule._set_unshard_async_op(True) called), and 3 SGD steps of loss vs an unsharded reference."""
    import contextlib
    import datetime
    import io
    import socket
    import torch
    import torch.distributed as dist
    import transformers
    versions()
    stage("load")
    os.environ.update(UNSLOTH_FSDP2 = "1", UNSLOTH_FSDP2_REPLICATE_IO_TABLES = "1")
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = "0", WORLD_SIZE = "1", LOCAL_RANK = "0")
    backend = "cuda:nccl,cpu:gloo" if (dist.is_nccl_available() and os.name != "nt") else "gloo"
    res["backend"] = backend
    stage("pg_init")
    if os.name == "nt":  # TCPStore + gloo on this Windows host crashed in c10d (0xC0000005): a FileStore rendezvous
        import tempfile
        from pathlib import Path
        store_file = Path(tempfile.mkdtemp()) / "pg_store"
        res["init_method"] = "file"
        dist.init_process_group(backend, init_method = store_file.as_uri(), rank = 0, world_size = 1,
                                timeout = datetime.timedelta(seconds = 300))
    else:
        dist.init_process_group(backend, rank = 0, world_size = 1, timeout = datetime.timedelta(seconds = 300))
    stage("pg_ok")
    try:
        from unsloth.models import fsdp2_native as native
        from torch.distributed.fsdp import FSDPModule
        calls = []
        orig = getattr(FSDPModule, "_set_unshard_async_op", None)
        res["has_set_unshard_async_op"] = orig is not None
        if orig is not None:
            def spy(self, *a, **k):
                calls.append(a[0] if a else k)
                return orig(self, *a, **k)
            FSDPModule._set_unshard_async_op = spy

        def make():
            config = transformers.Qwen3Config(vocab_size = 1024, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 3,
                                              num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, tie_word_embeddings = False)
            torch.manual_seed(0)
            m = transformers.Qwen3ForCausalLM(config).float()
            for name, prm in m.named_parameters():
                prm.requires_grad_(".mlp." in name)
            return m
        dev = torch.device("cuda", torch.cuda.current_device())
        ref, model = make().to(dev), make().to(dev)
        stage("shard")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32, device = "cuda", fit_layout = False))
        res["shard_msg"] = [l for l in buf.getvalue().splitlines() if "embedding" in l][:2]
        from torch.distributed.tensor import DTensor
        embed, head = model.get_input_embeddings(), model.get_output_embeddings()
        res["embed_device"] = str(embed.weight.device)
        res["head_device"] = str(head.weight.device)
        res["embed_dtensor"] = isinstance(embed.weight, DTensor)
        res["head_dtensor"] = isinstance(head.weight, DTensor)
        res["unshard_async_calls"] = calls
        res["embed_on_cpu"] = embed.weight.device.type == "cpu"
        stage("train")
        opt = torch.optim.SGD([q for q in model.parameters() if q.requires_grad], lr = 0.5)
        ropt = torch.optim.SGD([q for q in ref.parameters() if q.requires_grad], lr = 0.5)
        losses, rlosses = [], []
        torch.manual_seed(1)
        for _ in range(3):
            ids = torch.randint(0, 1024, (2, 16), device = dev)
            loss = model(input_ids = ids, labels = ids, use_cache = False).loss
            loss.backward(); opt.step(); opt.zero_grad(set_to_none = True)
            rloss = ref(input_ids = ids, labels = ids, use_cache = False).loss
            rloss.backward(); ropt.step(); ropt.zero_grad(set_to_none = True)
            losses.append(float(loss)); rlosses.append(float(rloss))
        res["losses"], res["ref_losses"] = losses, rlosses
        res["max_loss_diff_vs_unsharded"] = max(abs(a - b) for a, b in zip(losses, rlosses))
        res["finite"] = all(math.isfinite(x) for x in losses)
        res["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    finally:
        dist.destroy_process_group()


def _pg_world1():
    """One-process torch.distributed group for GPU FSDP2 cells (RCCL on Linux; gloo + FileStore on Windows)."""
    import datetime
    import socket
    import torch.distributed as dist
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = "0", WORLD_SIZE = "1", LOCAL_RANK = "0")
    backend = "cuda:nccl,cpu:gloo" if (dist.is_nccl_available() and os.name != "nt") else "gloo"
    res["backend"] = backend
    stage("pg_init")
    if os.name == "nt":
        import tempfile
        from pathlib import Path
        res["init_method"] = "file"
        dist.init_process_group(backend, init_method = (Path(tempfile.mkdtemp()) / "pg_store").as_uri(), rank = 0,
                                world_size = 1, timeout = datetime.timedelta(seconds = 300))
    else:
        dist.init_process_group(backend, rank = 0, world_size = 1, timeout = datetime.timedelta(seconds = 300))
    stage("pg_ok")


def cell_fsdp2_gen():
    """unsloth #18038: native FSDP2 (one process, GPU) on a tiny untied Qwen3, then greedy generate under
    UNSLOTH_FSDP2_GENERATE_GATHER=all and =block vs the unsharded model. Records what _generate_streams_blocks decided
    per mode (absent at the base), so the block-streaming path is shown to run or not on this device."""
    import torch
    import torch.distributed as dist
    import transformers
    versions()
    stage("load")
    os.environ["UNSLOTH_FSDP2"] = "1"
    _pg_world1()
    try:
        from unsloth.models import fsdp2_native as native
        decided = []
        orig = getattr(native, "_generate_streams_blocks", None)
        res["has_generate_streams_blocks"] = orig is not None
        if orig is not None:
            def spy(*a, **k):
                out = orig(*a, **k)
                decided.append(bool(out))
                return out
            native._generate_streams_blocks = spy

        def make():
            config = transformers.Qwen3Config(vocab_size = 1024, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 3,
                                              num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, tie_word_embeddings = False)
            torch.manual_seed(0)
            m = transformers.Qwen3ForCausalLM(config).float()
            for name, prm in m.named_parameters():
                prm.requires_grad_(".mlp." in name)
            return m
        dev = torch.device("cuda", torch.cuda.current_device())
        ref, model = make().to(dev), make().to(dev)
        stage("shard")
        native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32, device = "cuda", fit_layout = False))
        stage("generate")
        torch.manual_seed(1)
        ids = torch.randint(0, 1024, (2, 8), device = dev)
        kw = dict(max_new_tokens = 12, do_sample = False, pad_token_id = 0, eos_token_id = None)
        with torch.no_grad():
            want = ref.generate(input_ids = ids, **kw)[:, 8:].tolist()
        res["ref_tokens"] = want
        per = {}
        for mode in ("all", "block"):
            os.environ["UNSLOTH_FSDP2_GENERATE_GATHER"] = mode
            n0 = len(decided)
            try:
                got = model.generate(input_ids = ids, **kw)[:, 8:].tolist()
                per[mode] = {"tokens_equal": got == want, "streamed": decided[n0:]}
            except Exception as e:  # noqa: BLE001
                per[mode] = {"error": f"{type(e).__name__}: {e}"[:400]}
        os.environ.pop("UNSLOTH_FSDP2_GENERATE_GATHER", None)
        res["gen_modes"] = per
        stage("train")  # the model still trains after generate (params resharded)
        opt = torch.optim.SGD([q for q in model.parameters() if q.requires_grad], lr = 0.5)
        losses = []
        for _ in range(3):
            x = torch.randint(0, 1024, (2, 16), device = dev)
            loss = model(input_ids = x, labels = x, use_cache = False).loss
            loss.backward(); opt.step(); opt.zero_grad(set_to_none = True)
            losses.append(float(loss))
        res["losses"] = losses
        res["finite"] = all(math.isfinite(v) for v in losses) and all("error" not in v for v in per.values())
        res["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    finally:
        dist.destroy_process_group()


_PAUTO_WORKER = r"""
import json, math, os, sys
import torch
import torch.distributed as dist
out_path, model_dir = sys.argv[1], sys.argv[2]
rank = int(os.environ["RANK"])
os.environ["LOCAL_RANK"] = "0"            # two ranks share the one card
torch.cuda.set_device(0)
dist.init_process_group("gloo")          # RCCL refuses two ranks on one GPU; Unsloth / accelerate reuse this group
rec = {"rank": rank, "world": dist.get_world_size()}
try:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    model, tok = FastLanguageModel.from_pretrained(model_dir, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    rec["env_after_load"] = {k: v for k, v in os.environ.items() if k.startswith(("UNSLOTH_PARALLEL", "UNSLOTH_FSDP2"))}
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                             target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"], random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    docs = ["the river runs north past the old mill and the green house by the water.",
            "a small cat sat on the warm stone wall and watched the birds fly over the field."]
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in docs] * 16})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(out_path), f"pauto_trainer_{rank}"), per_device_train_batch_size = 2,
                    max_steps = 5, learning_rate = 2e-4, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    lr_scheduler_type = "constant", packing = False, ddp_find_unused_parameters = False)
    trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
    trainer.train()
    rec["wrapped"] = type(trainer.model_wrapped).__name__
    rec["losses"] = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h]
    rec["ok"] = bool(rec["losses"]) and all(math.isfinite(x) for x in rec["losses"])
except Exception as e:
    import traceback
    rec["error"] = f"{type(e).__name__}: {e}"[:1500]
    rec["traceback"] = traceback.format_exc()[-3000:]
with open(f"{out_path}.rank{rank}.json", "w", encoding = "utf-8") as fh:
    json.dump(rec, fh, default = str)
dist.destroy_process_group()
"""


def cell_pauto():
    """unsloth #18061: torchrun 2 ranks on the one GPU (gloo group, both ranks on device 0) with UNSLOTH_PARALLEL=auto,
    tiny Llama LoRA SFT 5 steps. Records auto's decision line (rank 0 stdout), the resolved env, the Trainer wrapper and
    both ranks' losses. Base has no `auto` value."""
    import subprocess
    versions()
    stage("load")
    model_dir = built_llama()
    work = os.path.join(os.path.dirname(os.path.abspath(args.out)), "pauto")
    os.makedirs(work, exist_ok = True)
    worker = os.path.join(work, "pauto_worker.py")
    with open(worker, "w", encoding = "utf-8") as fh:
        fh.write(_PAUTO_WORKER)
    rec_base = os.path.join(work, "rec")
    env = dict(os.environ, UNSLOTH_PARALLEL = "auto", OMP_NUM_THREADS = "2")
    for k in ("UNSLOTH_FSDP2", "UNSLOTH_PARALLEL_AUTO_RESOLVED"):
        env.pop(k, None)
    stage("train")
    try:
        p = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", worker,
                            rec_base, model_dir], env = env, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", timeout = 1200)
        rc, out = p.returncode, (p.stdout or "") + "\n--- stderr ---\n" + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        rc, out = "timeout", str(e.stdout or "")[-4000:]
    with open(os.path.join(work, "torchrun.log"), "w", encoding = "utf-8") as fh:
        fh.write(out)
    res["torchrun_rc"] = rc
    res["decision_line"] = [ln.strip() for ln in out.splitlines() if "UNSLOTH_PARALLEL=auto picked" in ln][:2]
    ranks = []
    for r in (0, 1):
        f = f"{rec_base}.rank{r}.json"
        if os.path.exists(f):
            with open(f, encoding = "utf-8") as fh:
                ranks.append(json.load(fh))
    res["ranks"] = [{k: v for k, v in r.items() if k != "traceback"} for r in ranks]
    if ranks and ranks[0].get("losses"):
        finish_losses(ranks[0]["losses"])
    res["finite"] = rc == 0 and len(ranks) == 2 and all(r.get("ok") for r in ranks)
    if not res["finite"]:
        res["torchrun_tail"] = out[-2500:]
        res["rank_errors"] = [r.get("error") for r in ranks]
        res["rank_tracebacks"] = [r.get("traceback", "")[-1200:] for r in ranks]


def cell_tphost():
    """unsloth #18068: tensor parallel tp=1 on the GPU (one process) over a tiny untied Qwen3 + PEFT LoRA (frozen input
    embedding), apply_tensor_parallel with UNSLOTH_TP_EMBED_ON_CPU=1 vs =0: whether the host-embedding hooks engage on
    this device, and 2 SGD steps' losses / first-step grads on vs off (they should be equal)."""
    import contextlib
    import io
    import torch
    import torch.distributed as dist
    import transformers
    from peft import LoraConfig, get_peft_model
    versions()
    stage("load")
    _pg_world1()
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor
        from unsloth.models import tp_native as tpn
        res["has_host_input_embedding"] = hasattr(tpn, "_host_input_embedding")
        mesh = init_device_mesh("cuda", (1,), mesh_dim_names = ("tp",))
        dev = torch.device("cuda", torch.cuda.current_device())

        def make():
            config = transformers.Qwen3Config(vocab_size = 1024, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                                              num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, tie_word_embeddings = False)
            config._attn_implementation = "eager"
            torch.manual_seed(0)
            m = transformers.Qwen3ForCausalLM(config).float()
            torch.manual_seed(1)
            lora = LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False)
            return get_peft_model(m, lora).to(dev)

        arms = {}
        for flag in ("0", "1"):
            os.environ["UNSLOTH_TP_EMBED_ON_CPU"] = flag
            stage(f"apply_{flag}")
            model = make()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                tpn.apply_tensor_parallel(model, mesh["tp"])
            embed = model.get_input_embeddings()
            rec = {"embed_device": str(embed.weight.device),
                   "offload_hooks": bool(getattr(embed, "_unsloth_offload_hooks_installed", False)),
                   "cpu_lookup": bool(getattr(embed, "_unsloth_fsdp2_cpu_lookup", False)),
                   "msg": [ln for ln in buf.getvalue().splitlines() if "input embedding" in ln][:1]}
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.SGD(params, lr = 0.5)
            torch.manual_seed(2)
            ids = torch.randint(0, 1024, (2, 16), device = dev)
            losses, grads = [], {}
            for step in range(2):
                out = model(input_ids = ids, labels = ids, use_cache = False)
                out.loss.backward()
                if step == 0:
                    for n, p in model.named_parameters():
                        if p.grad is not None:
                            g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
                            grads[n] = g.detach().float().cpu()
                opt.step()
                opt.zero_grad(set_to_none = True)
                losses.append(float(out.loss))
            rec["losses"] = losses
            arms[flag] = (rec, grads)
        os.environ.pop("UNSLOTH_TP_EMBED_ON_CPU", None)
        res["arms"] = {k: v[0] for k, v in arms.items()}
        g0, g1 = arms["0"][1], arms["1"][1]
        res["grad_names_equal"] = sorted(g0) == sorted(g1)
        res["max_grad_diff_on_vs_off"] = max((float((g0[n] - g1[n]).abs().max()) for n in g0 if n in g1), default = None)
        res["max_loss_diff_on_vs_off"] = max(abs(a - b) for a, b in zip(arms["0"][0]["losses"], arms["1"][0]["losses"]))
        res["engaged_on"] = arms["1"][0]["embed_device"].startswith("cpu")
        finish_losses(arms["1"][0]["losses"])
    finally:
        dist.destroy_process_group()


def cell_atree():
    """unsloth #18070 (PR author's scripts/gpu_async_tree_check.py): a TRL >= 1.17 prefix-trie packed row through a real
    Unsloth fast backbone (tiny Qwen3 LoRA, fp32) + TRL's fused head on the GPU; packed log-probs vs each sample alone.
    PASS = this state's arm within 2e-3 of unpacked and the TRL-only arm visibly off. Expected FAIL at the base."""
    import subprocess
    import unsloth as _u
    versions()
    stage("train")
    tree = os.path.dirname(os.path.dirname(os.path.abspath(_u.__file__)))
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_async_tree_check.py")
    env = dict(os.environ, UNSLOTH_COMPILE_LOCATION = os.path.join(os.path.dirname(os.path.abspath(args.out)), "uc_atree"))
    try:
        p = subprocess.run([sys.executable, script, tree], env = env, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", timeout = 1200)
        rc, out = p.returncode, (p.stdout or "") + "\n--- stderr ---\n" + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        rc, out = "timeout", str(e.stdout or "")
    res["atree_rc"] = rc
    keep = ("trl ", "sentinel", "fast backbone", "unique tokens", "HEAD arm", "BASE arm", "VERDICT")
    res["atree_lines"] = [ln.strip() for ln in out.splitlines() if ln.startswith(keep)]
    res["atree_verdict"] = next((ln.split()[-1] for ln in res["atree_lines"] if ln.startswith("VERDICT")), None)
    if rc not in (0, 1):
        res["atree_tail"] = out[-2500:]
    res["finite"] = res["atree_verdict"] == "PASS"


def cell_grpo_pg():
    """unsloth #18095: single-GPU text GRPO without vLLM (tiny Qwen3 LoRA, 2 steps) on a long shared prompt with 4
    generations, so PrefixGrouper's token ratio clears its threshold. Counts build_group_layout calls / layouts built and
    reads the PrefixGrouper flags left on the model. The vLLM path the PR changes cannot run here (no vLLM on gfx1151)."""
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    import unsloth.utils.prefix_grouper as pg
    versions()
    stage("load")
    calls = {"n": 0, "layouts": 0}
    orig = pg.build_group_layout

    def spy(*a, **k):
        out = orig(*a, **k)
        calls["n"] += 1
        calls["layouts"] += int(out is not None)
        return out
    pg.build_group_layout = spy
    model, tok = FastLanguageModel.from_pretrained(MODELS["grpo_txt"], max_seq_length = 512, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    long_prompt = " ".join(DOCS * 6)
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": long_prompt + f" question {i}?"}]} for i in range(8)])

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_grpo_pg"),
               per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 8, max_prompt_length = None,
               max_steps = 2, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False)
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    res["trainer_class"] = type(trainer).__name__
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    res["pg_build_calls"], res["pg_layouts"] = calls["n"], calls["layouts"]
    res["pg_flags"] = {k: str(_find_attr(trainer.model, k)) for k in (
        "_unsloth_prefix_grouper_nograd_disabled", "_unsloth_prefix_grouper_nograd_verified",
        "_unsloth_prefix_grouper_nograd_unsafe")}
    res["pg_enabled"] = safe(lambda: bool(pg.prefix_grouper_enabled(trainer.model)))
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["rewards"] = [h.get("reward") for h in logs]



def cell_grpo_pg_len(long, beta = 0.0):
    """unsloth #18405 + zoo #2596: tiny Qwen3 LoRA GRPO without vLLM at Unsloth's default GA (TRL shuffles the
    generation batch across micro-batches), 8 distinct prompts x 4 generations, 2 steps. short = one-sentence prompts
    (the saved-token gate must decline: 0 layouts, same losses as base); long = ~1.2K-token prompts (head must build
    layouts; losses within bf16 noise of base). Counts build_group_layout calls / layouts and reads the verify flags."""
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    import unsloth.utils.prefix_grouper as pg
    versions()
    stage("load")
    calls = {"n": 0, "layouts": 0, "saved": []}
    orig = pg.build_group_layout

    def spy(*a, **k):
        out = orig(*a, **k)
        calls["n"] += 1
        calls["layouts"] += int(out is not None)
        if out is not None:
            calls["saved"].append([safe(lambda: int(out.flat_ids.shape[1])), safe(lambda: round(float(out.tok_r), 3)), str(getattr(out, "signature", ""))[:60]])
        return out
    pg.build_group_layout = spy
    model, tok = FastLanguageModel.from_pretrained(MODELS["grpo_txt"], max_seq_length = 2048, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    body = " ".join(DOCS * 38) if long else DOCS[0]
    prompts = [body + f" question {i}?" for i in range(8)]
    tt = getattr(tok, "tokenizer", tok)
    res["prompt_tokens"] = safe(lambda: [len(tt(tt.apply_chat_template([{"role": "user", "content": q}], tokenize = False,
                                                                     add_generation_prompt = True)).input_ids) for q in prompts[:2]])
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": q}]} for q in prompts])

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_grpo_pg_len"),
               per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 8, max_prompt_length = None,
               max_steps = 2, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False, beta = beta)
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    res["trainer_class"] = type(trainer).__name__
    res["beta"] = getattr(trainer.args, "beta", None)
    res["ga"] = getattr(trainer.args, "gradient_accumulation_steps", None)
    res["pg_min_saved"] = safe(lambda: pg.min_saved()) if hasattr(pg, "min_saved") else "absent"
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    res["pg_build_calls"], res["pg_layouts"] = calls["n"], calls["layouts"]
    res["pg_layout_T_sig"] = calls["saved"][:8]
    res["pg_flags"] = {k: str(_find_attr(trainer.model, k))[:160] for k in (
        "_unsloth_prefix_grouper_nograd_disabled", "_unsloth_prefix_grouper_nograd_verified",
        "_unsloth_prefix_grouper_nograd_unsafe", "_unsloth_prefix_grouper_grad_verified",
        "_unsloth_prefix_grouper_grad_unsafe")}
    res["pg_enabled"] = safe(lambda: bool(pg.prefix_grouper_enabled(trainer.model)))
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["rewards"] = [h.get("reward") for h in logs]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]

_FP32_REF = r"""
import json, sys
import torch, transformers
name, ids_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
ids = torch.tensor(json.load(open(ids_path)))[None].cuda()
m = transformers.AutoModelForCausalLM.from_pretrained(name, torch_dtype = torch.float32, attn_implementation = "eager").cuda().eval()
with torch.no_grad():
    lp = torch.log_softmax(m(input_ids = ids, use_cache = False).logits.float()[:, :-1], -1)
    tok = lp.gather(-1, ids[:, 1:, None])[0, :, 0]
json.dump(tok.tolist(), open(out_path, "w"))
"""


def cell_fp32attn():
    """unsloth #18099: tiny Qwen3 loaded with dtype=torch.float32, no autocast: per-token logprobs of one sequence vs
    plain transformers fp32 eager (separate process, no Unsloth patches), and which attention backend / SDPA operand
    dtype actually ran (spies on attention_dispatch._run_attention and F.scaled_dot_product_attention)."""
    import subprocess
    import torch
    from unsloth import FastLanguageModel
    import unsloth.utils.attention_dispatch as ad
    versions()
    stage("load")
    seen = {"run": [], "sdpa": []}
    orig_run = ad._run_attention

    def run_spy(*a, **k):
        cfg, q = k.get("config"), k.get("Q")
        seen["run"].append((str(getattr(cfg, "backend", None)), str(getattr(q, "dtype", None))))
        return orig_run(*a, **k)
    ad._run_attention = run_spy
    F = torch.nn.functional
    orig_sdpa = F.scaled_dot_product_attention

    def sdpa_spy(q, *a, **k):
        seen["sdpa"].append(str(q.dtype))
        return orig_sdpa(q, *a, **k)
    F.scaled_dot_product_attention = sdpa_spy
    res["has_flash"] = bool(getattr(ad, "HAS_FLASH_ATTENTION", False))
    res["has_xformers"] = bool(getattr(ad, "HAS_XFORMERS", False))
    res["has_keeps_fp32"] = hasattr(ad, "_keeps_fp32_attention")
    name = MODELS["grpo_txt"]
    model, tok = FastLanguageModel.from_pretrained(name, max_seq_length = 256, dtype = torch.float32, load_in_4bit = False)
    model.eval()
    res["param_dtype"] = str(next(model.parameters()).dtype)
    tt = getattr(tok, "tokenizer", tok)
    ids = tt(" ".join(DOCS), return_tensors = "pt").input_ids[:, :48].cuda()
    stage("forward")
    res["autocast_enabled"] = torch.is_autocast_enabled()
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids = ids, use_cache = False).logits.float()[:, :-1], -1)
        mine = lp.gather(-1, ids[:, 1:, None])[0, :, 0].cpu()
    work = os.path.join(os.path.dirname(os.path.abspath(args.out)), "fp32attn")
    os.makedirs(work, exist_ok = True)
    ids_p, out_p, scr = (os.path.join(work, x) for x in ("ids.json", "ref.json", "ref.py"))
    json.dump(ids[0].tolist(), open(ids_p, "w"))
    open(scr, "w").write(_FP32_REF)
    stage("reference")
    p = subprocess.run([sys.executable, scr, name, ids_p, out_p], capture_output = True, text = True, timeout = 900)
    if p.returncode != 0:
        res["ref_error"] = (p.stderr or "")[-1500:]
    else:
        ref = torch.tensor(json.load(open(out_p)))
        res["max_abs_logprob_diff_vs_hf_fp32_eager"] = float((mine - ref).abs().max())
        res["mean_abs_logprob_diff_vs_hf_fp32_eager"] = float((mine - ref).abs().mean())
    res["run_attention_calls"] = sorted({f"{b}/{d}" for b, d in seen["run"]})
    res["n_run_attention"] = len(seen["run"])
    res["sdpa_q_dtypes"] = sorted(set(seen["sdpa"]))
    res["n_sdpa"] = len(seen["sdpa"])
    res["losses"] = [float(-mine.mean())]
    res["finite"] = bool(torch.isfinite(mine).all()) and "ref_error" not in res


_WARM_WORKER = r"""
import json, os, sys
model_dir, out_path = sys.argv[1], sys.argv[2]
import unsloth  # noqa: F401
from unsloth import FastLanguageModel
import torch
from torch._inductor.runtime import triton_heuristics as th
calls = {"n": 0}
orig = th.CachingAutotuner.benchmark_all_configs
def spy(self, *a, **k):
    calls["n"] += 1
    return orig(self, *a, **k)
th.CachingAutotuner.benchmark_all_configs = spy
model, tok = FastLanguageModel.from_pretrained(model_dir, max_seq_length = 128, dtype = torch.bfloat16, load_in_4bit = False)
model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                         target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                                         use_gradient_checkpointing = "unsloth", random_state = 0)
model.train()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-4)
torch.manual_seed(0)
ids = torch.randint(5, 200, (2, 64), device = "cuda")
losses = []
for _ in range(3):
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward(); opt.step(); opt.zero_grad(set_to_none = True)
    losses.append(float(loss))
tag = None
try:
    tag = torch.compiler.config.cache_key_tag
except Exception:
    pass
json.dump({"benchmark_all_configs": calls["n"], "losses": losses, "cache_key_tag": tag,
           "env_tag": os.environ.get("TORCH_COMPILE_CACHE_KEY_TAG")}, open(out_path, "w"))
"""


def cell_warm():
    """unsloth #18111: the same tiny compiled LoRA job (built Llama, 3 steps) run twice in fresh processes sharing one
    TORCHINDUCTOR_CACHE_DIR (and UNSLOTH_COMPILE_LOCATION); counts CachingAutotuner.benchmark_all_configs calls per
    run and records torch.compiler.config.cache_key_tag / TORCH_COMPILE_CACHE_KEY_TAG as each run saw them."""
    import subprocess
    import tempfile
    versions()
    stage("load")
    model_dir = built_llama()
    work = os.path.join(os.path.dirname(os.path.abspath(args.out)), "warm")
    os.makedirs(work, exist_ok = True)
    worker = os.path.join(work, "warm_worker.py")
    open(worker, "w", encoding = "utf-8").write(_WARM_WORKER)
    cache = tempfile.mkdtemp(prefix = "amdci_inductor_")
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR = cache, UNSLOTH_COMPILE_LOCATION = os.path.join(cache, "uc"))
    env.pop("TORCH_COMPILE_CACHE_KEY_TAG", None)
    runs = []
    stage("train")
    for i in (1, 2):
        out = os.path.join(work, f"run{i}.json")
        p = subprocess.run([sys.executable, worker, model_dir, out], env = env, capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", timeout = 1500)
        rec = json.load(open(out)) if (p.returncode == 0 and os.path.exists(out)) else {"rc": p.returncode, "tail": (p.stderr or "")[-1500:]}
        runs.append(rec)
    res["warm_runs"] = runs
    res["autotune_calls"] = [r.get("benchmark_all_configs") for r in runs]
    if all("losses" in r for r in runs):
        finish_losses(runs[1]["losses"])
        res["warm_loss_eq"] = runs[0]["losses"] == runs[1]["losses"]
    else:
        res["finite"] = False


def cell_grpo_pack():
    """unsloth #18120: single-GPU text GRPO without vLLM (tiny Qwen3 LoRA, 3 steps, prompts of mixed length so
    batches hold several rows); records the padding-free packing self-verify state left on the model:
    _unsloth_seq_packing_{grad,nograd}_ok / _strikes, _verify_verdict, and any _nograd_verified_* / _unsafe_* keys."""
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["grpo_txt"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    prompts = [" ".join(DOCS[: 1 + (i % len(DOCS))]) for i in range(12)]
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": p}]} for p in prompts])

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_grpo_pack"),
               per_device_train_batch_size = 4, num_generations = 2, max_completion_length = 8, max_prompt_length = None,
               max_steps = 3, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False)
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    res["trainer_class"] = type(trainer).__name__
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    flags = {}
    for m in [trainer.model] + list(trainer.model.modules())[:4]:
        for k, v in vars(m).items():
            if k.startswith("_unsloth_seq_packing_") and k not in flags:
                flags[k] = v if isinstance(v, (bool, int, float, str, type(None))) else repr(v)[:120]
    for k in ("_unsloth_seq_packing_grad_ok", "_unsloth_seq_packing_nograd_ok", "_unsloth_seq_packing_grad_strikes",
              "_unsloth_seq_packing_nograd_strikes", "_unsloth_seq_packing_verify_verdict"):
        flags.setdefault(k, str(_find_attr(trainer.model, k)))
    res["seq_packing_flags"] = flags
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["rewards"] = [h.get("reward") for h in logs]


def _rows_sha(rows):
    import hashlib
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(list(map(int, r)), separators = (",", ":")).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()


def cell_studiotok():
    """unsloth #17701: Studio's tokenize routing and rows, then 2 LoRA SFT steps on those rows. Imports Studio's
    backend from this state's unsloth checkout. Routing = the trainer's expression
    dataset_map_num_proc(1 if veto else None, serial_as_none = False) with the real host-memory reading (no veto
    module at the base = no veto). Rows: eager Dataset.map at the routed num_proc (a forked pool on Linux), in process
    (num_proc None), and the online with_transform view; sha256 of input_ids per path."""
    import importlib
    import torch
    import unsloth
    from pathlib import Path as _P
    backend = _P(unsloth.__file__).resolve().parents[1] / "studio" / "backend"
    res["studio_backend"] = str(backend)
    sys.path.insert(0, str(backend))
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    stage("routing")
    ot = importlib.import_module("utils.datasets.online_tokenization")
    hwmod = importlib.import_module("utils.hardware")
    dmnp = hwmod.dataset_map_num_proc
    res["has_fork_veto"] = hasattr(ot, "host_memory_fork_veto")
    veto = None
    if res["has_fork_veto"]:
        snap = ot.host_memory_snapshot()
        res["host_memory_snapshot_gib"] = None if snap is None else [round(x / 2**30, 2) for x in snap]
        veto = ot.host_memory_fork_veto(0, snap)
        res["fork_veto_real"] = veto
        res["fork_veto_blockswap"] = ot.host_memory_fork_veto(28, snap)
        res["fork_veto_oversize"] = ot.host_memory_fork_veto(0, (40 << 30, 8 << 30))
        res["num_proc_if_vetoed"] = dmnp(1, serial_as_none = False)
    res["num_proc_unvetoed"] = dmnp(None, serial_as_none = False)
    routed = dmnp(1 if veto else None, serial_as_none = False)
    res["num_proc_routed"] = routed
    stage("tokenize")
    texts = [f"{d} row {i}." + (tt.eos_token or "") for i, d in enumerate(DOCS * 40)]
    ds = Dataset.from_dict({"text": texts})
    res["rows"] = len(ds)
    add_special = ot.resolve_add_special_tokens(tt, texts[0])
    res["add_special_tokens"] = add_special

    def _tok(b):
        return dict(tt(b["text"], truncation = True, max_length = 64, add_special_tokens = add_special))
    import multiprocessing as _mp
    n_children_before = len(_mp.active_children())
    eager = ds.map(_tok, batched = True, num_proc = routed, remove_columns = ["text"])
    res["map_children_seen_before"] = n_children_before
    inproc = ds.map(_tok, batched = True, num_proc = None, remove_columns = ["text"])
    view = ot.attach_online_tokenization(ds, tokenizer = tt, text_field = "text", max_length = 64,
                                         add_special_tokens = add_special)
    lazy = [view[i]["input_ids"] for i in range(len(ds))]
    res["rows_sha_eager_routed"] = _rows_sha(eager["input_ids"])
    res["rows_sha_in_process"] = _rows_sha(inproc["input_ids"])
    res["rows_sha_online_view"] = _rows_sha(lazy)
    res["rows_identical_all_paths"] = len({res["rows_sha_eager_routed"], res["rows_sha_in_process"],
                                           res["rows_sha_online_view"]}) == 1
    res["n_tokens"] = int(sum(len(r) for r in eager["input_ids"]))
    try:
        kw = dict(dataset = ds, processing_class = tt, model = model, text_field = "text", num_train_epochs = 1.0,
                  max_steps = 0, grad_accum = 1)
        if res["has_fork_veto"]:
            kw["host_memory"] = snap
        d = ot.decide_online_tokenization(**kw)
        res["online_decision"] = {"enabled": bool(d.enabled), "reason": str(d.reason)[:300], "workers": d.workers}
    except Exception as e:  # noqa: BLE001
        res["online_decision"] = f"ERR {type(e).__name__}: {str(e)[:300]}"
    stage("train")
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 2,
                    learning_rate = args.lr, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False)
    torch.cuda.reset_peak_memory_stats()
    trainer = SFTTrainer(model = model, train_dataset = eager, processing_class = tt, args = cfg)
    res["trainer_class"] = type(trainer).__name__
    trainer.train()
    peak()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])


def qvlmoe_local():
    """The tiny Qwen3-VL-MoE repo was saved by transformers 5 (rope_parameters, rope_scaling None); 4.57.x reads
    text_config.rope_scaling["mrope_section"] and dies on None. Below 5, a local copy whose text_config carries the
    4.57 keys (default rope, mrope_section summing to head_dim / 2); 5.x loads the repo as shipped."""
    import shutil
    import transformers
    from huggingface_hub import snapshot_download
    repo = MODELS["qvlmoe_aux"].split()[0]
    src = snapshot_download(repo)
    if int(transformers.__version__.split(".")[0]) >= 5:
        res["qvlmoe_config_patched"] = False
        return src
    dst = os.path.join(os.path.dirname(os.path.abspath(args.out)), "qvlmoe_tf4")
    shutil.copytree(src, dst, dirs_exist_ok = True)
    cp = os.path.join(dst, "config.json")
    with open(cp, encoding = "utf-8") as fh:
        cfg = json.load(fh)
    tc = cfg["text_config"]
    rp = tc.get("rope_parameters") or {}
    half = int(tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"]) // 2
    sec = [half - 2 * (half // 3), half // 3, half // 3]
    tc["rope_scaling"] = {"rope_type": rp.get("rope_type", "default"), "mrope_section": sec,
                          "mrope_interleaved": True}
    tc["rope_theta"] = tc.get("rope_theta") or rp.get("rope_theta", 5000000.0)
    with open(cp, "w", encoding = "utf-8") as fh:
        json.dump(cfg, fh, indent = 1)
    res["qvlmoe_config_patched"] = tc["rope_scaling"]
    return dst


def cell_qvlmoe_aux():
    """unsloth-zoo #2587: tiny Qwen3-VL-MoE loaded through Unsloth (compiled), LoRA; one forward with
    output_router_logits=True (aux_loss finite? router_logits attached?), then 2 SFT steps with the text config's
    output_router_logits on (TRL adds the aux loss), lr 0 so step losses equal nll + coef * aux on fixed weights."""
    import torch
    from unsloth import FastModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    stage("load")
    model, tok = FastModel.from_pretrained(qvlmoe_local(), max_seq_length = 256, dtype = torch.bfloat16,
                                           load_in_4bit = False)
    tc = model.config.get_text_config()
    res["num_experts"] = getattr(tc, "num_experts", None)
    res["ckpt_coef"] = getattr(tc, "router_aux_loss_coef", None)
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, target_modules = MOESFT_TARGETS,
                                     random_state = 0, use_gradient_checkpointing = "unsloth",
                                     finetune_vision_layers = False)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    stage("forward_router_logits")
    dev = model.get_input_embeddings().weight.device
    enc = tt([MOESFT_TEXT, MOESFT_TEXT[:60]], return_tensors = "pt", padding = True)
    b = {"input_ids": enc["input_ids"].to(dev), "attention_mask": enc["attention_mask"].to(dev)}
    b["labels"] = b["input_ids"].clone()
    try:
        with torch.no_grad():
            o = model(**b, output_router_logits = True)
        aux = getattr(o, "aux_loss", None)
        rl = getattr(o, "router_logits", None)
        res["fwd_aux_loss"] = None if aux is None else float(aux)
        res["fwd_aux_finite"] = aux is not None and bool(torch.isfinite(aux).all())
        res["fwd_router_logits_n"] = None if rl is None else len(rl)
        res["fwd_router_logits_shape0"] = None if not rl else list(rl[0].shape)
        res["fwd_loss"] = float(o.loss)
        res["fwd_error"] = None
    except Exception as e:  # noqa: BLE001
        res["fwd_error"] = f"{type(e).__name__}: {str(e)[:400]}"
        res["fwd_aux_finite"] = False
    stage("train")
    tc = model.config.get_text_config()
    tc.output_router_logits = True
    model.config.output_router_logits = True
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 2,
                    learning_rate = 0.0, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False)
    trainer = SFTTrainer(model = model, train_dataset = Dataset.from_dict({"text": [MOESFT_TEXT] * 16}),
                         processing_class = tt, args = cfg)
    res["trainer_class"] = type(trainer).__name__
    res["aux_loss_enabled"] = getattr(trainer, "aux_loss_enabled", None)
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None  # lr 0 by design


def cell_rpack():
    """unsloth #18435: probes/rpack_parity.py on tiny Qwen2.5-VL (padding_free packed vs per-document logits / CE / LoRA
    grads), with block_varlen_kwargs results (tuple = varlen in the compiled block, 'leave' = eager wrapper, None = dense
    mask) and eager-wrapper (_sdpa_packed_varlen_eager) calls counted during the packed forward + backward."""
    import subprocess
    versions()
    dt = "bf16" if args.cell.endswith("_bf16") else "fp32"
    outp = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"parity_{args.cell}.json")
    stage("parity")
    p = subprocess.run([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rpack_parity.py"),
                        "--model", "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", "--dtype", dt, "--out", outp],
                       capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 1500,
                       cwd = os.path.dirname(os.path.abspath(args.out)))
    res["parity_rc"] = p.returncode
    res["parity_tail"] = (p.stdout or "")[-2500:] + "\n--- stderr ---\n" + (p.stderr or "")[-2500:]
    r = None
    if os.path.isfile(outp):
        with open(outp, encoding = "utf-8") as fh:
            r = json.load(fh)
    res["parity"] = r
    if r is None or r.get("refused"):
        raise RuntimeError(f"packed parity did not run (rc {p.returncode})")
    for k in ("route", "eager_wrapper_calls", "max_logit_maxabs", "grad_max_rel", "ce_packed", "ce_docs",
              "leak_others_maxabs", "varlen_stats_delta", "attn_ops", "unsloth_file", "block_modes"):
        res[k] = r.get(k)
    res["finite"] = True
    res["losses"] = []


def cell_fpskip(gc_mode):
    """unsloth #18442: tiny built Llama (4 layers) LoRA on the top 2 layers only, gradient checkpointing gc_mode.
    Step 0: loss + every LoRA grad (norm, sum, first values) on a fixed batch; frozen layer 0 / trainable layer 3
    forward calls per step; FROZEN_PREFIX_STATS; then 4 AdamW steps (losses)."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    kw = dict(r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none", target_modules = TARGETS,
              use_gradient_checkpointing = gc_mode, random_state = 0)
    try:
        model = FastLanguageModel.get_peft_model(model, finetune_last_n_layers = 2, **kw)
        res["layer_select"] = "finetune_last_n_layers=2"
    except TypeError:
        model = FastLanguageModel.get_peft_model(model, layers_to_transform = [2, 3], **kw)
        res["layer_select"] = "layers_to_transform=[2,3]"
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    res["lora_tensors"] = len(named)
    res["lora_layers"] = sorted({int(x) for n, _ in named for x in n.split(".") if x.isdigit()})
    layers = None
    for m in model.modules():
        if isinstance(getattr(m, "layers", None), torch.nn.ModuleList) and len(m.layers) == 4:
            layers = m.layers
            break
    calls = {0: 0, 3: 0}
    for i in calls:
        layers[i].register_forward_pre_hook(lambda mod, a, _i = i: calls.__setitem__(_i, calls[_i] + 1))
    dev = model.get_input_embeddings().weight.device
    batch = text_batch(tok, dev)
    try:
        import unsloth.models._frozen_prefix as fp
        st = fp.FROZEN_PREFIX_STATS
    except Exception:  # noqa: BLE001
        st = None
    s0 = dict(st) if st else None
    model.train()
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW([p for _, p in named], lr = args.lr)
    losses = []
    for step in range(4):
        before = dict(calls)
        out = model(**batch)
        out.loss.backward()
        if step == 0:
            res["step0_loss"] = float(out.loss.detach())
            g = {}
            for n, p in named:
                t = p.grad.detach().float() if p.grad is not None else None
                g[n.split("base_model.model.")[-1]] = None if t is None else \
                    [float(t.norm()), float(t.sum()), [round(float(x), 6) for x in t.flatten()[:4]]]
            res["step0_grads"] = g
            res["step0_grads_none"] = sum(1 for v in g.values() if v is None)
            res["layer_calls_step0"] = {str(k): calls[k] - before[k] for k in calls}
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
        res["losses_so_far"] = losses
        dump()
    res["frozen_prefix_stats_delta"] = {k: st[k] - s0[k] for k in st} if st else "absent"
    peak()
    finish_losses(losses)


def cell_dsv4g():
    """unsloth #18443: tiny DeepSeek-V4.1 LoRA (FastLanguageModel, GC 'unsloth'). Step 0 on a fixed batch: logits
    summary, loss, every trainable grad (norm, sum, first values) and bytes / count of tensors saved for backward
    (saved_tensors_hooks around the forward); then the standard 5-step AdamW loop."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["dsv4g"].split(" ")[0], max_seq_length = 256,
                                                   dtype = torch.bfloat16, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    lora_stats(model)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    model.train()
    stage("step0")
    saved = {"n": 0, "bytes": 0, "fp32_bytes": 0}

    def pack(t):
        if isinstance(t, torch.Tensor):
            saved["n"] += 1
            b = t.numel() * t.element_size()
            saved["bytes"] += b
            if t.dtype == torch.float32:
                saved["fp32_bytes"] += b
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = model(**batch)
    lg = out.logits.detach().float() if getattr(out, "logits", None) is not None else None
    if lg is not None and lg.numel() > 0:
        res["step0_logits"] = [float(lg.sum()), float(lg.abs().sum()), [round(float(x), 6) for x in lg.flatten()[:6]]]
    res["step0_loss"] = float(out.loss.detach())
    out.loss.backward()
    g = {}
    for n, p in named:
        t = p.grad.detach().float() if p.grad is not None else None
        g[n.split("base_model.model.")[-1]] = None if t is None else \
            [float(t.norm()), float(t.sum()), [round(float(x), 6) for x in t.flatten()[:4]]]
    res["step0_grads"] = g
    res["step0_grads_none"] = sum(1 for v in g.values() if v is None)
    res["saved_for_backward"] = {k: (round(v / 2**20, 3) if "bytes" in k else v) for k, v in saved.items()}
    model.zero_grad(set_to_none = True)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, args.steps)
    peak()


MG_SEQ = 16384  # >= every saved-attention auto threshold (sm75/sm80 8192, sm89 16384); 8 MiB GC offload slots at hidden 256


def _mg_state():
    """Memory-gate PR state: zoo #2619 / unsloth #18488 saved-attention auto routing and zoo #2620 exact pinned knob."""
    import torch
    out = {"hip": getattr(torch.version, "hip", None),
           "env_UNSLOTH_GC_SAVE_ATTENTION": os.environ.get("UNSLOTH_GC_SAVE_ATTENTION"),
           "env_UNSLOTH_GC_PINNED_EXACT": os.environ.get("UNSLOTH_GC_PINNED_EXACT")}
    try:
        out["capability"] = list(torch.cuda.get_device_capability())
    except Exception as e:  # noqa: BLE001
        out["capability"] = repr(e)[:120]
    try:
        from unsloth.utils import attention_dispatch as ad
        out["attention_dispatch_file"] = ad.__file__
        out["dispatch_SAVE_ATTENTION"] = getattr(ad, "_SAVE_ATTENTION", "absent")
        out["dispatch_MIN_SEQ"] = getattr(ad, "_SAVE_ATTENTION_MIN_SEQ", "absent")
        out["dispatch_has_auto_fn"] = hasattr(ad, "_auto_saves_attention")
    except Exception as e:  # noqa: BLE001
        out["attention_dispatch"] = repr(e)[:200]
    try:
        import unsloth_zoo.saved_attention as sa
        out["saved_attention_file"] = sa.__file__
        out["sa_setting"] = sa._save_attention_setting()
        out["sa_enabled"] = sa.save_attention_enabled()
        f = getattr(sa, "save_attention_auto_min_seq", None)
        out["auto_min_seq"] = f() if f is not None else "absent"
        out["auto_active"] = getattr(sa, "_AUTO_ACTIVE", ["absent"])[0]
        out["auto_min_seq_map"] = str(getattr(sa, "_AUTO_MIN_SEQ", "absent"))
        out["saved_attention_stats"] = dict(sa.SAVED_ATTENTION_STATS)
        out["budgets"] = len(getattr(sa, "_BUDGETS", {}) or {})
    except Exception as e:  # noqa: BLE001
        out["saved_attention"] = repr(e)[:200]
    try:
        import unsloth_zoo.gradient_checkpointing as g
        out["gc_file"] = g.__file__
        out["gc_PINNED_EXACT"] = getattr(g, "_GC_PINNED_EXACT", "absent")
        out["gc_has_exact_fn"] = hasattr(g, "_maybe_enable_exact_pinned")
        out["gc_EXACT_OUTGROWN"] = getattr(g, "_EXACT_OUTGROWN", "absent")
        out["gc_PINNED_BYTES"] = getattr(g, "GC_PINNED_BYTES", "absent")
        hs = getattr(g, "_host_allocator_settings", None)
        out["zoo_host_allocator_settings"] = hs() if hs is not None else "absent"
    except Exception as e:  # noqa: BLE001
        out["gradient_checkpointing"] = repr(e)[:200]
    getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    try:
        out["accelerator_allocator_settings"] = getter() if getter is not None else "absent"
    except Exception as e:  # noqa: BLE001
        out["accelerator_allocator_settings"] = repr(e)[:200]
    s = str(out.get("accelerator_allocator_settings")) + str(out.get("zoo_host_allocator_settings"))
    out["pinned_round_knob_present"] = "pinned_max_round_threshold_mb" in s
    try:
        hm = torch.cuda.host_memory_stats()
        out["host_memory_stats"] = {k: v for k, v in hm.items() if k in (
            "allocated_bytes.current", "allocated_bytes.peak", "reserved_bytes.current", "reserved_bytes.peak",
            "num_host_alloc", "num_host_free")}
    except Exception as e:  # noqa: BLE001
        out["host_memory_stats"] = repr(e)[:120]
    return out


def cell_mg(key):
    """zoo #2619 + unsloth #18488 / zoo #2620: one long-sequence LoRA run with GC "unsloth" (offloaded), 1 x 16384
    random tokens, AdamW 5 steps; per-step loss and LoRA grad norm, routed saved-attention calls (engagement),
    the PRs' state (auto threshold, pinned exact knob, allocator settings) and pinned GC bytes per step."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    path = MODELS["gcdef_qwen3"] if "qwen3" in key else built_llama()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(path, max_seq_length = MG_SEQ, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    res["model_class"] = type(model).__name__
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    lora_stats(model)
    gc = GCCounter(model)
    res["gc_layers"] = gc.layers
    from unsloth.utils import attention_dispatch as ad
    routed = [0]
    if getattr(ad, "_saved_attention_call", None) is not None:
        orig = ad._saved_attention_call

        def counted(*a, **k):
            routed[0] += 1
            return orig(*a, **k)
        ad._saved_attention_call = counted
    res["mg_before"] = _mg_state()
    import unsloth_zoo.gradient_checkpointing as gmod
    device = model.get_input_embeddings().weight.device
    vocab = model.get_input_embeddings().weight.shape[0]
    ids = torch.randint(10, vocab, (1, MG_SEQ), generator = torch.Generator().manual_seed(0)).to(device)
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
    params = [p for p in model.parameters() if p.requires_grad]
    res["trainable_params"] = int(sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr = args.lr)
    model.train()
    losses, gnorms, pinned = [], [], []
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    for s in range(args.steps):
        out = model(**batch)
        out.loss.backward()
        gnorms.append(float(torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in params
                                                                  if p.grad is not None]))))
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
        pinned.append(getattr(gmod, "GC_PINNED_BYTES", None))
        if s == 0:
            res["gc_calls_step0"] = gc.calls
        res["losses_so_far"] = losses
        dump()
    peak()
    res["grad_norms"] = gnorms
    res["gc_calls"] = gc.calls
    res["routed_saved_attention_calls"] = routed[0]
    res["gc_pinned_bytes_per_step"] = pinned
    res["mg"] = _mg_state()
    finish_losses(losses)


def cell_pk(mode):
    """unsloth #18494: tiny Qwen3 LoRA SFT, GA 4, eval_strategy steps (loss-only eval). mode pack = packing=True,
    pfree = padding_free=True. Engagement: per packed micro-batch moved by accelerate's send_to_device, whether the moved
    packed_seq_lengths carries _unsloth_lengths_tuple (head) and whether packing._attached_host_lengths returned it
    (the .tolist() skip); torch.cuda.empty_cache calls inside trainer.evaluate() (eval_accumulation_steps flush)."""
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["gcdef_qwen3"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    texts = [" ".join(DOCS[: (k % len(DOCS)) + 1]) * (1 + k % 3) + (tt.eos_token or "") for k in range(160)]
    ds = Dataset.from_dict({"text": texts[:128]})
    eds = Dataset.from_dict({"text": texts[128:]})
    kw = dict(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
              per_device_train_batch_size = 2, per_device_eval_batch_size = 2, gradient_accumulation_steps = 4,
              learning_rate = args.lr, logging_steps = 1, max_steps = args.steps, eval_strategy = "steps",
              eval_steps = max(1, args.steps // 2), bf16 = True, report_to = "none", seed = 0, dataset_text_field = "text",
              max_length = 128, save_strategy = "no", dataset_num_proc = 1, warmup_steps = 0, lr_scheduler_type = "constant")
    if mode == "pack":
        kw.update(packing = True)
    else:
        kw.update(padding_free = True, packing = False)
    cfg = SFTConfig(**kw)
    import accelerate.data_loader as adl
    from unsloth.utils import packing as pk
    eng = {"moves_with_lengths": 0, "moves_with_host_tuple": 0, "host_tuple_matches_values": 0,
           "attached_calls": 0, "attached_hits": 0, "stage_calls": 0, "eval_empty_cache_calls": 0,
           "train_empty_cache_calls": 0}
    res["pk_engagement"] = eng
    res["pk_has_carry_fn"] = hasattr(pk, "_install_host_lengths_carry")
    try:
        from unsloth.models import rl as rlm
        res["pk_has_eval_patch_fn"] = hasattr(rlm, "_patch_loss_only_eval_flush")
    except Exception as e:  # noqa: BLE001
        res["pk_has_eval_patch_fn"] = repr(e)[:120]
    phase = ["init"]
    orig_ec = torch.cuda.empty_cache

    def counted_ec(*a, **k):
        if phase[0] == "eval":
            eng["eval_empty_cache_calls"] += 1
        elif phase[0] == "train":
            eng["train_empty_cache_calls"] += 1
        return orig_ec(*a, **k)
    torch.cuda.empty_cache = counted_ec
    if hasattr(pk, "_attached_host_lengths"):
        orig_att = pk._attached_host_lengths

        def counted_att(seq_lengths):
            out = orig_att(seq_lengths)
            eng["attached_calls"] += 1
            eng["attached_hits"] += out is not None
            return out
        pk._attached_host_lengths = counted_att
    if hasattr(pk, "_stage_packed_metadata"):
        orig_stage = pk._stage_packed_metadata

        def counted_stage(*a, **k):
            eng["stage_calls"] += 1
            return orig_stage(*a, **k)
        pk._stage_packed_metadata = counted_stage
    stage("trainer")
    trainer = SFTTrainer(model = model, train_dataset = ds, eval_dataset = eds, processing_class = tt, args = cfg)
    res["trainer_class"] = type(trainer).__name__
    res["resolved_packing"] = getattr(trainer.args, "packing", None)
    res["resolved_padding_free"] = getattr(trainer.args, "padding_free", None)
    res["eval_accumulation_steps"] = getattr(trainer.args, "eval_accumulation_steps", None)
    res["send_to_device_wrapped"] = bool(getattr(adl.send_to_device, "_unsloth_host_lengths_carry", False))
    res["evaluation_loop_patched"] = bool(getattr(type(trainer).evaluation_loop, "_unsloth_loss_only_no_flush", False))
    inner = adl.send_to_device  # head: Unsloth's carry wrapper; base: accelerate's own

    def observed(tensor, *a, **k):
        moved = inner(tensor, *a, **k)
        try:
            if isinstance(moved, dict) and isinstance(moved.get("packed_seq_lengths"), torch.Tensor):
                eng["moves_with_lengths"] += 1
                t = getattr(moved["packed_seq_lengths"], "_unsloth_lengths_tuple", None)
                if t is not None:
                    eng["moves_with_host_tuple"] += 1
                    src = tensor.get("packed_seq_lengths") if isinstance(tensor, dict) else None
                    if isinstance(src, torch.Tensor) and tuple(int(x) for x in src.reshape(-1).tolist()) == t:
                        eng["host_tuple_matches_values"] += 1
        except Exception as e:  # noqa: BLE001
            eng["observe_error"] = repr(e)[:200]
        return moved
    adl.send_to_device = observed
    orig_eval = trainer.evaluate

    def wrapped_eval(*a, **k):
        prev = phase[0]
        phase[0] = "eval"
        try:
            return orig_eval(*a, **k)
        finally:
            phase[0] = prev
    trainer.evaluate = wrapped_eval
    stage("train")
    phase[0] = "train"
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    phase[0] = "done"
    peak()
    res["pk_engagement"] = eng
    hist = trainer.state.log_history
    res["global_steps"] = trainer.state.global_step
    res["grad_norms"] = [float(h["grad_norm"]) for h in hist if "loss" in h and "grad_norm" in h]
    res["eval_losses"] = [float(h["eval_loss"]) for h in hist if "eval_loss" in h]
    res["eval_runs"] = len(res["eval_losses"])
    finish_losses([float(h["loss"]) for h in hist if "loss" in h])
    res["decreasing"] = None


def cell_ls():
    """unsloth #18495 + zoo #2624: tiny Qwen3 LoRA SFT, label_smoothing_factor 0.1, GA 2. Records per-step loss / grad
    norm, engagement (unsloth fused_label_smoothing.STATS, zoo _apply_label_smoothing_override applications) and, on one
    fixed first train batch before training, this arm's trainer.compute_loss vs an fp32 LabelSmoother oracle."""
    import torch
    import torch.nn.functional as F
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["gcdef_qwen3"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    texts = [" ".join(DOCS[: (k % len(DOCS)) + 1]) * (1 + k % 3) + (tt.eos_token or "") for k in range(64)]
    ds = Dataset.from_dict({"text": texts})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 2, learning_rate = args.lr,
                    logging_steps = 1, max_steps = min(args.steps, 4), label_smoothing_factor = 0.1, bf16 = True,
                    report_to = "none", seed = 0, dataset_text_field = "text", max_length = 128, save_strategy = "no",
                    dataset_num_proc = 1, warmup_steps = 0, lr_scheduler_type = "constant")
    zapp = [0]
    try:
        import unsloth_zoo.fused_losses.cross_entropy_loss as zce
        res["zoo_has_override"] = hasattr(zce, "unsloth_label_smoothing_override")
        if hasattr(zce, "_apply_label_smoothing_override"):
            orig_apply = zce._apply_label_smoothing_override

            def counted_apply(n_items, kwargs):
                out = orig_apply(n_items, kwargs)
                if out[1] is not kwargs:
                    zapp[0] += 1
                return out
            zce._apply_label_smoothing_override = counted_apply
    except Exception as e:  # noqa: BLE001
        res["zoo_has_override"] = repr(e)[:160]
    try:
        import unsloth.models.fused_label_smoothing as fls
        res["unsloth_fls_file"] = fls.__file__
    except Exception as e:  # noqa: BLE001
        fls = None
        res["unsloth_fls_file"] = f"absent ({type(e).__name__})"
    stage("trainer")
    trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
    res["trainer_class"] = type(trainer).__name__
    res["label_smoother"] = type(getattr(trainer, "label_smoother", None)).__name__
    # Fixed first batch: this arm's compute_loss vs the fp32 oracle (LabelSmoother math on fp32 logits).
    stage("oracle")
    try:
        batch = trainer._prepare_inputs(next(iter(trainer.get_train_dataloader())))
        model.train()
        fwd = {k: v for k, v in batch.items() if k in ("input_ids", "attention_mask", "position_ids")}
        with torch.no_grad():
            logits = model(**fwd).logits.float()
            labels = batch["labels"]
            lg, lb = logits[:, :-1, :].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
            res["oracle_fp32_loss"] = float(F.cross_entropy(lg, lb, ignore_index = -100, label_smoothing = 0.1))
            res["oracle_fp32_loss_bf16logits"] = float(F.cross_entropy(lg.bfloat16().float(), lb, ignore_index = -100, label_smoothing = 0.1))
            res["oracle_active_tokens"] = int((lb != -100).sum())
        f0 = dict(fls.STATS) if fls is not None else None
        z0 = zapp[0]
        with torch.enable_grad():
            l = trainer.compute_loss(model, batch)
        res["fixed_batch_loss"] = float(l.detach().float())
        res["fixed_batch_engaged_unsloth"] = (fls.STATS.get("fused", 0) - f0.get("fused", 0)) if fls is not None else 0
        res["fixed_batch_engaged_zoo"] = zapp[0] - z0
        del l
        model.zero_grad(set_to_none = True)
        o = res["oracle_fp32_loss"]
        res["fixed_batch_abs_diff_vs_fp32"] = abs(res["fixed_batch_loss"] - o)
        res["fixed_batch_rel_diff_vs_fp32"] = abs(res["fixed_batch_loss"] - o) / max(1e-6, abs(o))
    except Exception as e:  # noqa: BLE001
        res["oracle_error"] = f"{type(e).__name__}: {e}"[:400]
        res["oracle_tb"] = traceback.format_exc()[-1500:]
    stats0 = dict(fls.STATS) if fls is not None else None
    z0 = zapp[0]
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    if fls is not None:
        res["fls_stats_train"] = {k: v - (stats0 or {}).get(k, 0) for k, v in fls.STATS.items()}
    else:
        res["fls_stats_train"] = "absent"
    res["ls_engaged_unsloth"] = res["fls_stats_train"].get("fused", 0) if isinstance(res["fls_stats_train"], dict) else 0
    res["ls_fallback_unsloth"] = res["fls_stats_train"].get("fallback", 0) if isinstance(res["fls_stats_train"], dict) else 0
    res["ls_engaged_zoo"] = zapp[0] - z0
    hist = trainer.state.log_history
    res["global_steps"] = trainer.state.global_step
    res["micro_batches"] = trainer.state.global_step * 2
    res["grad_norms"] = [float(h["grad_norm"]) for h in hist if "loss" in h and "grad_norm" in h]
    finish_losses([float(h["loss"]) for h in hist if "loss" in h])
    res["decreasing"] = None


def cell_dora(four_bit):
    """unsloth #18515: tiny Llama DoRA (use_dora=True, r 16, all 7 projections) bf16 or bitsandbytes NF4, 5 SFT steps,
    UnslothSFTTrainer. Engagement: unsloth.kernels.dora.STATS delta (factored / fallback) and a counting wrapper on
    peft DoraLinearLayer.forward (calls, whether the class forward carries _unsloth_factored_norm). After training, per
    DoRA module: row norm of W + s * B @ A in fp64 vs PEFT's stock get_weight_norm and (head) the factored norm."""
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from peft.tuners.lora import dora as peft_dora
    versions()
    cls = peft_dora.DoraLinearLayer
    res["dora_env"] = os.environ.get("UNSLOTH_DORA_FACTORED_NORM")
    res["dora_forward_patched"] = bool(getattr(cls.forward, "_unsloth_factored_norm", False))
    try:
        import unsloth.kernels.dora as kd
        res["dora_kernel_file"] = kd.__file__
    except Exception as e:  # noqa: BLE001
        kd = None
        res["dora_kernel_file"] = f"absent ({type(e).__name__})"
    calls = [0]
    inner = cls.forward
    if args.cell.endswith("_g64"):
        # Gold arm (identical code at both states): PEFT's forward with the row norm of W + s * B @ A computed in fp64
        # from the factors, then cast to the activation dtype. The best any bf16 path can do; base and head trajectories
        # are both judged by their distance to it.
        import torch.nn.functional as F

        def gold(self, x, *, lora_A, lora_B, scaling, base_layer, base_result = None, **kw):
            weight = peft_dora.dequantize_module_weight(base_layer).to(x.dtype)
            W = peft_dora.transpose(weight, self.fan_in_fan_out)
            with torch.no_grad():
                wn = torch.linalg.vector_norm(W.double() + scaling * (lora_B.weight.double() @ lora_A.weight.double()),
                                              dim = 1).to(x.dtype)
            mag = (self.weight / wn).view(1, -1)
            lora_result = lora_B(lora_A(x))
            if base_result is not None:
                bias = base_layer.bias
                if bias is not None:
                    base_result = base_result - bias
            else:
                base_result = F.linear(x, W)
            return (mag - 1) * base_result + mag * lora_result * scaling
        inner = gold
        res["dora_gold_fp64"] = True

    def counted(self, *a, **k):
        calls[0] += 1
        return inner(self, *a, **k)
    cls.forward = counted
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = four_bit)
    res["n_linear4bit"] = sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit")
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0, use_dora = True)
    lora_stats(model)
    res["dora_modules"] = sum(1 for m in model.modules() if type(m) is cls)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 2,
                    max_steps = 8 if "_lr1" in args.cell else args.steps,
                    learning_rate = 1e-3 if "_lr1" in args.cell else args.lr, logging_steps = 1, bf16 = True,
                    report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False)
    res["dora_lr"], res["dora_steps"] = cfg.learning_rate, cfg.max_steps
    trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
    res["trainer_class"] = type(trainer).__name__
    # #18515 c2eb72b: cross term path. ROCm has no aten::mm.dtype route (_MM_OUT_DTYPE False) -> chunked fp32 upcast.
    xt = {"cross_calls": 0, "norm_calls": 0, "nonfinite_norms": 0, "norm_dtypes": []}
    if kd is not None:
        res["dora_mm_out_dtype"] = getattr(kd, "_MM_OUT_DTYPE", "absent")
        # unsloth #18610: the Triton cross kernel loads only when torch.version.cuda is set (absent at base).
        res["dora_triton_loaded"] = (getattr(kd, "triton", "absent") is not None) if hasattr(kd, "triton") else "absent"
        res["dora_triton_kernel_ok"] = getattr(kd, "_KERNEL_OK", "absent")
        if hasattr(kd, "_cuda_cross_term"):
            _cc = kd._cuda_cross_term

            def _cc_counted(*a, **k):
                xt["triton_cross_calls"] = xt.get("triton_cross_calls", 0) + 1
                return _cc(*a, **k)
            kd._cuda_cross_term = _cc_counted
        if hasattr(kd, "_cross_term_fp32"):
            _ct = kd._cross_term_fp32

            def _ct_counted(*a, **k):
                xt["cross_calls"] += 1
                return _ct(*a, **k)
            kd._cross_term_fp32 = _ct_counted
        _fn = kd.factored_dora_weight_norm

        def _fn_counted(*a, **k):
            out = _fn(*a, **k)
            xt["norm_calls"] += 1
            if not bool(torch.isfinite(out).all()):
                xt["nonfinite_norms"] += 1
            if len(xt["norm_dtypes"]) < 1:
                xt["norm_dtypes"].append(str(out.dtype))
            return out
        kd.factored_dora_weight_norm = _fn_counted
    s0 = dict(kd.STATS) if kd is not None else None
    c0 = calls[0]
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    res["dora_forward_calls"] = calls[0] - c0
    res["dora_cross_term"] = dict(xt)
    if kd is not None:
        res["dora_stats_train"] = {k: v - (s0 or {}).get(k, 0) for k, v in kd.STATS.items()}
    else:
        res["dora_stats_train"] = "absent"
    st = res["dora_stats_train"] if isinstance(res["dora_stats_train"], dict) else {}
    res["dora_factored"] = st.get("factored", 0)
    res["dora_fallback"] = st.get("fallback", 0)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])
    # Trained adapters (B != 0): row norm accuracy vs fp64 for every DoRA module.
    stage("norm_check")
    try:
        errs_peft, errs_fact, n = [], [], 0
        for m in model.modules():
            if not hasattr(m, "lora_magnitude_vector") or "default" not in getattr(m, "lora_magnitude_vector", {}):
                continue
            base_layer = m.get_base_layer()
            A, B, s = m.lora_A["default"].weight, m.lora_B["default"].weight, m.scaling["default"]
            dm = m.lora_magnitude_vector["default"]
            with torch.no_grad():
                W = peft_dora.transpose(peft_dora.dequantize_module_weight(base_layer), dm.fan_in_fan_out).to(torch.bfloat16)
                ref = torch.linalg.vector_norm(W.double() + s * (B.double() @ A.double()), dim = 1)
                lw = (B.to(torch.bfloat16) @ A.to(torch.bfloat16))
                pn = dm.get_weight_norm(W, lw, s).double()
                errs_peft.append(float(((pn - ref).abs() / ref.clamp_min(1e-12)).max()))
                if kd is not None:
                    fn = kd.factored_dora_weight_norm(W, A, B, s, torch.bfloat16).double()
                    errs_fact.append(float(((fn - ref).abs() / ref.clamp_min(1e-12)).max()))
                    fn32 = kd.factored_dora_weight_norm(W, A, B, s, torch.float32).double()
                    res.setdefault("_fact32", []).append(float(((fn32 - ref).abs() / ref.clamp_min(1e-12)).max()))
                res.setdefault("_bnorm", []).append(float(B.float().norm()))
            n += 1
        res["norm_modules"] = n
        res["norm_rel_err_peft_bf16"] = max(errs_peft) if errs_peft else None
        res["norm_rel_err_factored_bf16"] = max(errs_fact) if errs_fact else None
        res["norm_rel_err_factored_fp32"] = max(res.pop("_fact32")) if "_fact32" in res else None
        b = res.pop("_bnorm", [])
        res["lora_B_norm_min"] = min(b) if b else None
    except Exception as e:  # noqa: BLE001
        res["norm_error"] = f"{type(e).__name__}: {e}"[:400]
        res["norm_tb"] = traceback.format_exc()[-1500:]
    cls.forward = inner


W20A_8L_CONFIG = {"architectures": ["Qwen3ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 151643,
                  "eos_token_id": 151645, "head_dim": 64, "hidden_act": "silu", "hidden_size": 256, "initializer_range": 0.02,
                  "intermediate_size": 512, "max_position_embeddings": 40960, "max_window_layers": 8, "num_attention_heads": 4,
                  "num_hidden_layers": 8, "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_theta": 1000000,
                  "tie_word_embeddings": True, "use_cache": True, "use_sliding_window": False, "vocab_size": 151936}


def build_w20a_8l(d):
    """The W20A 8-layer tiny Qwen3 (B200 repro model): same config, seed-0 random bf16 weights, Qwen3-0.6B tokenizer."""
    import hashlib
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    if not os.path.exists(os.path.join(d, "model.safetensors")):
        torch.manual_seed(0)
        m = Qwen3ForCausalLM(Qwen3Config(**W20A_8L_CONFIG)).to(torch.bfloat16)
        m.save_pretrained(d)
        AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B").save_pretrained(d)
    with open(os.path.join(d, "model.safetensors"), "rb") as fh:
        res["w20a_8l_sha256"] = hashlib.sha256(fh.read()).hexdigest()
    return d


def cell_cg(forced, eight = False):
    """unsloth #18496: scripts/w20a/dpo_cg_repro.py (tiny Qwen3 DPO, PEFT ref adapter, 8 steps) in a child process with
    this state's unsloth / zoo checkouts; UNSLOTH_BLOCK_CUDAGRAPHS=1 (forced) or unset (auto)."""
    import subprocess
    import unsloth
    import unsloth_zoo
    versions()
    src_u = os.path.dirname(os.path.dirname(os.path.abspath(unsloth.__file__)))
    src_z = os.path.dirname(os.path.dirname(os.path.abspath(unsloth_zoo.__file__)))
    here = os.path.dirname(os.path.abspath(args.out))
    result = os.path.join(here, f"cg_result_{args.cell}_{os.getpid()}.json")
    env = dict(os.environ, W20A_OUT_DIR = os.path.join(here, f"w20a_{args.cell}"), W20A_RESULT = result)
    env.pop("UNSLOTH_BLOCK_CUDAGRAPHS", None)
    if forced:
        env["UNSLOTH_BLOCK_CUDAGRAPHS"] = "1"
    steps = "8"
    if eight:
        env["REPO"] = build_w20a_8l(os.path.join(here, "w20a_tiny_qwen3_8l"))
        steps = "10"
    res["cg_repo"], res["cg_steps"] = env.get("REPO", "default tiny-Qwen3"), steps
    res["cg_env"] = env.get("UNSLOTH_BLOCK_CUDAGRAPHS")
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dpo_cg_repro.py")
    stage("child")
    p = subprocess.run([sys.executable, script, src_u, src_z, "dpo", steps], env = env, capture_output = True, text = True,
                       encoding = "utf-8", errors = "replace", timeout = 1200)
    res["cg_rc"] = p.returncode
    res["cg_stderr_tail"] = (p.stderr or "")[-2500:]
    r = {}
    if os.path.exists(result):
        with open(result, encoding = "utf-8") as fh:
            r = json.load(fh)
    res["cg_result"] = r
    res["cg_ok"] = r.get("ok")
    res["cg_error"] = r.get("error")
    res["cg_hooks"] = r.get("hooks")
    res["cg_auto"] = r.get("auto")
    res["cg_graphs_off"] = r.get("graphs_off")
    res["cg_graph_ids"] = r.get("graph_ids")
    res["grad_norms"] = r.get("grad_norms")
    finish_losses([float(x) for x in (r.get("losses") or [])] if r.get("ok") else [])
    res["decreasing"] = None


def cell_fx(dtype):
    """unsloth w20c-fp32-flex: tiny Gemma3ForConditionalGeneration (head_dim 256) FastModel load in float32 / bf16 in a child
    capped at 600 s (base may sit compiling flex in float32): attn_implementation, load / forward / train times, loss."""
    import subprocess
    versions()
    here = os.path.dirname(os.path.abspath(args.out))
    result = os.path.join(here, f"fx_result_{args.cell}_{os.getpid()}.json")
    env = dict(os.environ, W20C_DTYPE = dtype)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fx_gemma3_child.py")
    stage("child")
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, script, result], env = env, capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", timeout = 600)
        res["fx_rc"], res["fx_timeout"] = p.returncode, False
        res["fx_stderr_tail"] = (p.stderr or "")[-2500:]
    except subprocess.TimeoutExpired as e:
        res["fx_rc"], res["fx_timeout"] = "timeout", True
        res["fx_stderr_tail"] = (e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else str(e.stderr or ""))[-2500:]
    res["fx_wall_s"] = round(time.time() - t0, 1)
    r = {}
    if os.path.exists(result):
        with open(result, encoding = "utf-8") as fh:
            r = json.load(fh)
    res["fx"] = r
    res["fx_attn"] = r.get("attn")
    res["fx_stage"] = r.get("stage")
    res["fx_load_s"] = r.get("load_s")
    res["fx_train_s"] = r.get("train_s")
    res["unsloth_file"] = r.get("unsloth_file", res.get("unsloth_file"))
    res["fx_loss"] = r.get("loss")
    finish_losses([float(r["loss"])] if r.get("stage") == "done" and r.get("loss") is not None else [])
    res["decreasing"] = None


LPAD_MODEL = "unsloth/gemma-3-270m-it"
LPAD_TEXT = ("The river runs north past the old mill and the green house by the water. Music from the city carried "
             "over the small lake all through the long night. A farmer counted seven geese in the cold morning field, "
             "then walked back along the stone wall to feed the horses. The library opened at nine, and the first "
             "visitor asked for a book about ships, maps and the stars that sailors used to find their way home. ")


def cell_lpadfm(side, dtype_name):
    """unsloth #18950: FastModel (masking_utils path) LoRA on unsloth/gemma-3-270m-it with attn_implementation="sdpa",
    batches padded `side` by DataCollatorForSeq2Seq with labels = input_ids (the first real label of a left padded row
    KEPT), 10 AdamW steps, fixed seed and data. Records: the live sdpa mask builder, step-0 per-token loss split into
    the first-real-token term of left padded rows and the rest, a future-token leak probe at the last pad position
    (left only), finite logits including pad rows, per-step losses and LoRA grad norms."""
    import torch
    import torch.nn.functional as F
    from unsloth import FastModel
    from transformers import DataCollatorForSeq2Seq
    import transformers.masking_utils as mu
    versions()
    stage("load")
    dtype = getattr(torch, dtype_name)
    torch.manual_seed(0)
    model, tok = FastModel.from_pretrained(LPAD_MODEL, max_seq_length = 256, dtype = dtype, load_in_4bit = False,
                                           attn_implementation = "sdpa")
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    cfgs = [model.config] + [getattr(model.config, k) for k in ("text_config",) if getattr(model.config, k, None) is not None]
    res["attn_implementation"] = sorted({str(getattr(c, "_attn_implementation", None)) for c in cfgs})
    reg = getattr(mu, "ALL_MASK_ATTENTION_FUNCTIONS", None)
    impl = res["attn_implementation"][0] if res["attn_implementation"] else "sdpa"
    name = lambda f: f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', repr(f))}"
    res["sdpa_mask_registry_fn"] = name(reg["sdpa"]) if reg is not None and "sdpa" in reg else None
    res["sdpa_mask_global_fn"] = name(getattr(mu, "sdpa_mask", None))
    res["sdpa_mask_global_patched"] = bool(getattr(getattr(mu, "sdpa_mask", None), "__wrapped__", None))
    res["mask_registry_impl"] = impl
    calls = {"n": 0, "fully_masked_rows": 0, "rows": 0, "real_to_pad_allowed": 0, "masks_4d": 0}
    cur = {"am": None}

    import functools

    def make_counter(live):
        @functools.wraps(live)
        def counted(*a, _f = live, **k):
            m = _f(*a, **k)
            calls["n"] += 1
            if isinstance(m, torch.Tensor) and m.dim() == 4:
                calls["masks_4d"] += 1
                allowed = m if m.dtype == torch.bool else (m == 0) if m.is_floating_point() else m.bool()
                calls["rows"] += int(allowed.shape[0] * allowed.shape[2])
                calls["fully_masked_rows"] += int((~allowed.any(-1)).sum())
                am_ = cur["am"]
                if am_ is not None and allowed.shape[0] == am_.shape[0] and allowed.shape[-1] == am_.shape[-1] \
                        and allowed.shape[-2] == am_.shape[-1]:
                    real_q = am_.bool()[:, None, :, None]
                    pad_k = ~am_.bool()[:, None, None, :]
                    calls["real_to_pad_allowed"] += int((allowed & real_q & pad_k).sum())
            return m
        return counted
    if reg is not None and impl in reg:
        counted = make_counter(reg[impl])
        reg.register(impl, counted) if hasattr(reg, "register") else reg.__setitem__(impl, counted)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    tt.padding_side = side
    res["padding_side"], res["dtype"] = side, dtype_name
    stream = tt(LPAD_TEXT * 6, add_special_tokens = False)["input_ids"]
    g = torch.Generator().manual_seed(1234)
    batches = []
    for s in range(10):
        rows = []
        for _ in range(4):
            n = int(torch.randint(12, 72, (1,), generator = g))
            off = int(torch.randint(0, len(stream) - n, (1,), generator = g))
            ids = [tt.bos_token_id] + stream[off:off + n - 1] if tt.bos_token_id is not None else stream[off:off + n]
            rows.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": list(ids)})
        batches.append(rows)
    dev = model.get_input_embeddings().weight.device
    collator = DataCollatorForSeq2Seq(tt, padding = True, return_tensors = "pt", label_pad_token_id = -100)

    def collate(rows):
        b = collator([dict(r) for r in rows])
        return {k: v.to(dev) for k, v in b.items()}
    lora = [p for p in model.parameters() if p.requires_grad]
    res["trainable_params"] = int(sum(p.numel() for p in lora))
    ac = lambda: torch.autocast(device_type = "cuda", dtype = dtype)
    model.train()
    stage("step0")
    b0 = collate(batches[0])
    cur["am"] = b0["attention_mask"]
    res["pad_counts_step0"] = (b0["attention_mask"] == 0).sum(-1).tolist()
    with torch.no_grad(), ac():
        lg = model(input_ids = b0["input_ids"], attention_mask = b0["attention_mask"]).logits.float()
    res["sdpa_mask_calls_step0"] = calls["n"]
    res["mask_real_to_pad_allowed_step0"] = calls["real_to_pad_allowed"]
    res["masks_4d_step0"] = calls["masks_4d"]
    cur["am"] = None
    res["fully_masked_rows_in_built_masks"] = calls["fully_masked_rows"]
    res["mask_rows_seen"] = calls["rows"]
    res["logits_finite_all_positions"] = bool(torch.isfinite(lg).all())
    am = b0["attention_mask"].bool()
    res["logits_finite_real_positions"] = bool(torch.isfinite(lg[am]).all())
    lab = b0["labels"][:, 1:]
    tok_loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), lab.reshape(-1), ignore_index = -100,
                               reduction = "none").view(lab.shape)
    valid = lab != -100
    npad = (b0["attention_mask"] == 0).sum(-1)
    first = torch.zeros_like(valid)
    for r in range(lab.shape[0]):
        p = int(npad[r])
        if side == "left" and p > 0:
            first[r, p - 1] = True  # logits at the last pad position predict the first real token
    rest = valid & ~first
    res["step0_first_real_terms"] = [float(x) for x in tok_loss[first].tolist()]
    res["step0_loss_rest_sum"] = float(tok_loss[rest].double().sum())
    res["step0_loss_rest_n"] = int(rest.sum())
    res["step0_rest_tokens_sha"] = __import__("hashlib").sha256(tok_loss[rest].detach().cpu().numpy().tobytes()).hexdigest()
    res["step0_loss_all_mean"] = float(tok_loss[valid].double().mean())
    res["step0_rest_per_row"] = [float((tok_loss[r] * rest[r]).double().sum()) for r in range(lab.shape[0])]
    res["step0_rest_per_row_sha"] = [__import__("hashlib").sha256(tok_loss[r][rest[r]].detach().cpu().numpy().tobytes()).hexdigest()[:12]
                                     for r in range(lab.shape[0])]
    # Coupling probe on every padded row at once: change only the PAD token ids (mask unchanged) and record, per
    # row, how far the real-position logits move. Nonzero = pad content reaches real outputs (numerically or not).
    vocab_ = model.get_input_embeddings().weight.shape[0]
    b5 = {k: v.clone() for k, v in b0.items()}
    padpos = b0["attention_mask"] == 0
    b5["input_ids"][padpos] = (b5["input_ids"][padpos] * 5 + 11) % vocab_
    with torch.no_grad(), ac():
        lg5 = model(input_ids = b5["input_ids"], attention_mask = b5["attention_mask"]).logits.float()
    res["pad_perturb_all_rows_real_maxabs"] = [float((lg[r][am[r]] - lg5[r][am[r]]).abs().max()) for r in range(lg.shape[0])]
    del lg5
    if side == "left":
        stage("leak")
        row = int(torch.argmax(npad))
        p = int(npad[row])
        b2 = {k: v.clone() for k, v in b0.items()}
        vocab = model.get_input_embeddings().weight.shape[0]
        b2["input_ids"][row, p + 2:] = (b2["input_ids"][row, p + 2:] * 7 + 13) % vocab
        with torch.no_grad(), ac():
            lg2 = model(input_ids = b2["input_ids"], attention_mask = b2["attention_mask"]).logits.float()
        res["leak_npad"] = p
        res["leak_last_pad"] = float((lg[row, p - 1] - lg2[row, p - 1]).abs().max())
        res["leak_pad_rows"] = float((lg[row, :p] - lg2[row, :p]).abs().max())
        res["leak_first_real"] = float((lg[row, p] - lg2[row, p]).abs().max())
        # Coupling probe: change only the PAD token ids of that row (mask unchanged). Real positions of the row
        # move only if a real query reads a pad key (or pad hidden states reach real ones some other way).
        b3 = {k: v.clone() for k, v in b0.items()}
        b3["input_ids"][row, :p] = (b3["input_ids"][row, :p] * 5 + 11) % vocab
        with torch.no_grad(), ac():
            lg3 = model(input_ids = b3["input_ids"], attention_mask = b3["attention_mask"]).logits.float()
        res["pad_perturb_real_same_row"] = float((lg[row, p:] - lg3[row, p:]).abs().max())
        others = [r for r in range(lg.shape[0]) if r != row]
        res["pad_perturb_other_rows"] = max(float((lg[r][am[r]] - lg3[r][am[r]]).abs().max()) for r in others)
        # Same row alone, unpadded (batch of 1): real-position logits vs the left padded batch.
        n_real = int(am[row].sum())
        with torch.no_grad(), ac():
            lg4 = model(input_ids = b0["input_ids"][row:row + 1, p:], attention_mask = b0["attention_mask"][row:row + 1, p:]).logits.float()
        res["unpadded_vs_left_real_maxabs"] = float((lg[row, p:] - lg4[0, :n_real]).abs().max())
        del lg2, lg3, lg4
    del lg
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(lora, lr = 1e-3)
    losses, gnorms = [], []
    for s, rows in enumerate(batches):
        b = collate(rows)
        with ac():
            out = model(**b)
        out.loss.backward()
        gn = torch.sqrt(sum((q.grad.detach().float() ** 2).sum() for q in lora if q.grad is not None))
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
        gnorms.append(float(gn))
        res["losses_so_far"] = losses
        dump()
    res["grad_norms"] = gnorms
    res["grad_norms_finite"] = all(math.isfinite(x) for x in gnorms)
    res["sdpa_mask_calls_total"] = calls["n"]
    peak()
    finish_losses(losses)
    res["finite"] = bool(res["finite"] and res["grad_norms_finite"] and res["logits_finite_real_positions"])
    res["decreasing"] = None


def cell_rlgen():
    """unsloth #19175 / #19176: tiny Qwen3 LoRA GRPO, 2 steps, 2 x 2 rollouts of 160 new tokens (min = max, over the
    128-token fold threshold). Records _lora_fold_generate.STATS (engaged / refused), rocm_skinny_linear.STATS calls
    during the rollouts, sha256 + last ids of every rollout, per-step losses, then one greedy 24-token generate on a
    fixed prompt with output_scores: sha256 of the decode logits (bitwise check) and the skinny calls it made."""
    import hashlib
    import importlib
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    versions()
    fp16 = args.cell.endswith("_fp16")
    dtype = torch.float16 if fp16 else torch.bfloat16
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["grpo_txt"], max_seq_length = 512, dtype = dtype,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    mods = {}
    for name in ("unsloth.models._lora_fold_generate", "unsloth.kernels.rocm_skinny_linear"):
        try:
            mods[name] = importlib.import_module(name)
        except Exception as e:  # noqa: BLE001
            mods[name] = None
            res[f"absent_{name.rsplit('.', 1)[-1]}"] = f"{type(e).__name__}"
    fold, skinny = mods["unsloth.models._lora_fold_generate"], mods["unsloth.kernels.rocm_skinny_linear"]
    res["skinny_triton_loaded"] = None if skinny is None else getattr(skinny, "triton", None) is not None
    gens = []
    inner = model.generate

    def gen(*a, **k):
        s0 = skinny.STATS["calls"] if skinny is not None else 0
        out = inner(*a, **k)
        ids = out if torch.is_tensor(out) else getattr(out, "sequences", out)
        gens.append({"shape": list(ids.shape), "sha": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()[:16],
                     "tail": ids[0, -6:].tolist(), "skinny_calls": (skinny.STATS["calls"] - s0) if skinny else None,
                     "fold_engaged": fold.STATS.get("engaged") if fold else None})
        return out
    model.generate = gen
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": d}]} for d in DOCS * 4])

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
               per_device_train_batch_size = 2, num_generations = 2, max_completion_length = 160, max_prompt_length = None,
               max_steps = 2, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = not fp16, fp16 = fp16,
               seed = 0, save_strategy = "no", temperature = 1.0, use_vllm = False,
               generation_kwargs = {"min_new_tokens": 160})
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    res["trainer_class"] = type(trainer).__name__
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["rollouts"] = gens[:6]
    res["rollout_shas"] = [g["sha"] for g in gens[:6]]
    res["fold_stats"] = (fold.stats() if hasattr(fold, "stats") else dict(fold.STATS)) if fold else "absent"
    res["skinny_calls_train"] = skinny.STATS["calls"] if skinny else "absent"
    stage("greedy")
    FastLanguageModel.for_inference(model)
    tt = getattr(tok, "tokenizer", tok)
    enc = tt(["the river runs north past the old mill"] * 2, return_tensors = "pt").to(model.get_input_embeddings().weight.device)
    s0 = skinny.STATS["calls"] if skinny else 0
    out = inner(**enc, max_new_tokens = 24, do_sample = False, output_scores = True, return_dict_in_generate = True)
    sc = torch.stack([s.float() for s in out.scores])
    res["greedy_logits_sha"] = hashlib.sha256(sc.cpu().numpy().tobytes()).hexdigest()[:16]
    res["greedy_ids"] = out.sequences[0, -24:].tolist()
    res["greedy_logprob_first"] = [round(float(x), 6) for x in torch.log_softmax(sc[:4, 0], -1).max(-1).values]
    res["skinny_calls_greedy"] = (skinny.STATS["calls"] - s0) if skinny else "absent"


def cell_lmhlora():
    """zoo #2717: tiny Qwen3 through FastModel (zoo-compiled forward, which hands lm_head_module to the fused CE),
    PEFT LoRA on q/k/v/o + lm_head (a live adapter on the head, not modules_to_save), SFT bf16. module_head_calls
    counts zoo's live-adapter head route at both arms; head_chunked_calls its chunked path (absent at base)."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    versions()
    stage("load")
    model, tok = FastModel.from_pretrained(MODELS["gcdef_qwen3"], max_seq_length = 256, dtype = torch.bfloat16,
                                           load_in_4bit = False)
    torch.manual_seed(0)
    model = get_peft_model(model, LoraConfig(r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "lm_head"]))
    lora_stats(model)
    res["lm_head_lora_tensors"] = sum(1 for n, p in model.named_parameters() if p.requires_grad and "lm_head" in n)
    res["lm_head_type"] = type(model.get_output_embeddings()).__name__
    # TRL 1.18's SFTTrainer refuses a PEFT adapter on lm_head, so a plain AdamW loop on one fixed batch: the
    # zoo-compiled forward with labels still runs the fused CE with lm_head_module (the path under test).
    import unsloth_zoo.fused_losses.cross_entropy_loss as zce
    mcalls = [0]
    if hasattr(zce, "_module_head_ce_loss"):
        _orig = zce._module_head_ce_loss

        def _counted(*a, **k):
            mcalls[0] += 1
            return _orig(*a, **k)
        zce._module_head_ce_loss = _counted
    c0 = getattr(zce, "_MODULE_HEAD_CHUNKED_CALLS", None)
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype = torch.bfloat16):
        manual_loop(model, batch, args.steps)
    peak()
    c1 = getattr(zce, "_MODULE_HEAD_CHUNKED_CALLS", None)
    res["module_head_calls"] = mcalls[0]
    res["head_chunked_calls"] = "absent" if c0 is None else c1 - c0
    lb = [p for n, p in model.named_parameters() if "lm_head" in n and "lora_B" in n]
    res["lm_head_lora_B_moved"] = bool(lb) and all(float(p.detach().float().abs().max()) > 0 for p in lb)


def _f32_lora_model():
    import torch
    from unsloth import FastLanguageModel
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.float32,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    lora_stats(model)
    W = model.get_input_embeddings().weight
    res["param_dtype"] = str(W.dtype)
    # unsloth #19079 engagement: the master-dtype decision (absent at base) and the modules flagged for it.
    cnt = {"calls": 0, "bf16": 0}
    try:
        import unsloth.kernels.fast_lora as fl
        orig = getattr(fl, "_autocast_master_dtype", None)
        if orig is None:
            res["fp32_fused_hook"] = "absent"
        else:
            def counted(*a, **k):
                r = orig(*a, **k)
                cnt["calls"] += 1
                if r is not None:
                    cnt["bf16"] += 1
                return r
            fl._autocast_master_dtype = counted
            res["fp32_fused_hook"] = "installed"
        flag = getattr(fl, "_BF16_AUTOCAST_ONLY", None)
        res["bf16_autocast_only_modules"] = 0 if flag is None else sum(1 for m in model.modules() if m.__dict__.get(flag))
        res["fused_qkv_layers"] = sum(1 for m in model.modules() if getattr(m, "apply_qkv", None) is getattr(fl, "apply_lora_qkv", object()))
    except Exception as e:  # noqa: BLE001
        res["fp32_fused_hook"] = f"ERR {type(e).__name__}: {e}"[:200]
    return model, tok, cnt


def cell_f32bf():
    """unsloth #19079: float32 master weights trained with bf16 = True (autocast): head fuses LoRA (cast X and the
    bases to bf16, one rounding), base used PEFT's forward. Engagement = calls of fast_lora._autocast_master_dtype
    that returned bfloat16. Losses must stay within tolerance of base."""
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    stage("load")
    model, tok, cnt = _f32_lora_model()
    gc = GCCounter(model)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = args.steps,
                    learning_rate = args.lr, logging_steps = 1, bf16 = True, fp16 = False, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
    trainer.add_callback(gc_callback(gc, model))
    res["trainer_class"] = type(trainer).__name__
    trainer.train()
    peak()
    res["gc_calls"] = gc.calls
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    res["fp32_fused_calls"] = cnt["calls"]
    res["fp32_fused_bf16"] = cnt["bf16"]
    res["param_dtype_after"] = str(model.get_input_embeddings().weight.dtype)
    finish_losses([float(h["loss"]) for h in logs])


def cell_f32na():
    """unsloth #19079 control: float32 model, plain fp32 loop with no autocast: the head must keep PEFT's forward
    (no bfloat16 decision) and train exactly as the base."""
    import torch
    versions()
    stage("load")
    model, tok, cnt = _f32_lora_model()
    gc = GCCounter(model)
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, args.steps, gc)
    peak()
    res["gc_calls"] = gc.calls
    res["fp32_fused_calls"] = cnt["calls"]
    res["fp32_fused_bf16"] = cnt["bf16"]


def cell_rlaux():
    """unsloth #19058 (GPU port of its CPU test): a plain from_pretrained-style MoE (random tiny Mixtral,
    output_router_logits) through Unsloth's SFTTrainer with gradient_checkpointing = True and the aux loss on.
    Unsloth's config pins use_reentrant = True; reentrant GC records router logits under no_grad, so the aux
    loss adds no gradient. Router-gate gradient of the one train step vs a float64 no-GC oracle on the same batch
    (rlaux_ok = every gate got a gradient and rel < 1e-3). Base expected to miss, head to match."""
    import copy
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from transformers import AutoTokenizer, MixtralConfig, MixtralForCausalLM
    versions()
    stage("load")
    tok = AutoTokenizer.from_pretrained(LLAMA_TOKENIZER)
    tok.pad_token = tok.pad_token or tok.eos_token
    config = MixtralConfig(vocab_size = len(tok), hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                           num_attention_heads = 4, num_key_value_heads = 2, num_local_experts = 4,
                           num_experts_per_tok = 2, output_router_logits = True)
    torch.manual_seed(0)
    model = MixtralForCausalLM(config)
    model._unsloth_forced_float32 = True
    oracle = copy.deepcopy(model).to(torch.float64)
    ds = Dataset.from_list([{"text": "The quick brown fox jumps over the lazy dog."}] * 8)
    coef = 0.5
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 1,
                    learning_rate = 0.0, report_to = "none", save_strategy = "no", max_length = None,
                    padding_free = False, dataset_text_field = "text", fp16 = False, bf16 = False,
                    gradient_checkpointing = True, router_aux_loss_coef = coef, logging_steps = 1,
                    dataset_num_proc = 1, seed = 0)
    res["pinned_in_config"] = getattr(cfg, "_unsloth_pinned_reentrant", "absent")
    res["use_reentrant_config"] = (getattr(cfg, "gradient_checkpointing_kwargs", None) or {}).get("use_reentrant")
    stage("trainer")
    trainer = SFTTrainer(model = model, processing_class = tok, args = cfg, train_dataset = ds)
    res["trainer_class"] = type(trainer).__name__
    res["aux_loss_enabled"] = getattr(trainer, "aux_loss_enabled", None)
    res["use_reentrant_after_init"] = (trainer.args.gradient_checkpointing_kwargs or {}).get("use_reentrant")
    gates = {n: p for n, p in model.named_parameters() if n.endswith((".block_sparse_moe.gate.weight", ".mlp.gate.weight"))}
    res["n_gates"] = len(gates)
    grads, batch = {}, {}
    def _keep_grad(name):
        def hook(g):  # must return None: a returned tensor would replace the gradient
            grads.setdefault(name, g.detach().double().clone())
        return hook
    for n, p in gates.items():
        p.register_hook(_keep_grad(n))

    def _keep_batch(_module, _args, kwargs):
        batch.setdefault("kwargs", {k: v for k, v in kwargs.items() if torch.is_tensor(v)})
    model.register_forward_pre_hook(_keep_batch, with_kwargs = True)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    res["train_device"] = str(next(model.parameters()).device)
    res["param_dtype"] = str(next(model.parameters()).dtype)
    res["gates_with_grad"] = len(grads)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    stage("oracle")
    kw = batch["kwargs"]
    dev = kw["input_ids"].device
    oracle = oracle.to(dev)
    oracle.train()
    oracle.router_aux_loss_coef = coef
    out = oracle(input_ids = kw["input_ids"], attention_mask = kw.get("attention_mask"), labels = kw["labels"],
                 num_items_in_batch = kw.get("num_items_in_batch"), output_router_logits = True, use_cache = False)
    out.loss.backward()
    og = dict(oracle.named_parameters())
    rels = {}
    for n in gates:
        want = og[n].grad
        got = grads.get(n)
        rels[n] = None if got is None or want is None else float((got.to(want.device) - want).norm() / want.norm())
    res["router_grad_rel"] = rels
    res["router_grad_rel_max"] = None if any(v is None for v in rels.values()) or not rels else max(rels.values())
    res["oracle_loss"] = float(out.loss.detach())
    # Second oracle without the aux loss: which one the train step's gate gradient is closer to (noise-robust).
    oracle.zero_grad(set_to_none = True)
    out2 = oracle(input_ids = kw["input_ids"], attention_mask = kw.get("attention_mask"), labels = kw["labels"],
                  num_items_in_batch = kw.get("num_items_in_batch"), output_router_logits = False, use_cache = False)
    out2.loss.backward()
    og2 = dict(oracle.named_parameters())
    rels2 = {}
    for n in gates:
        want = og2[n].grad
        got = grads.get(n)
        rels2[n] = None if got is None or want is None else float((got.to(want.device) - want).norm() / max(float(want.norm()), 1e-30))
    res["router_grad_rel_vs_nll_only"] = rels2
    r1, r2 = res["router_grad_rel_max"], (None if any(v is None for v in rels2.values()) or not rels2 else max(rels2.values()))
    res["router_grad_rel_vs_nll_only_max"] = r2
    res["rlaux_keeps_aux"] = r1 is not None and r2 is not None and r1 < r2
    res["rlaux_ok"] = bool(gates) and len(grads) == len(gates) and bool(res["rlaux_keeps_aux"]) and r1 < 5e-2
    finish_losses([float(h["loss"]) for h in logs] or [float("nan")])
    res["decreasing"] = None


_GEN_HF_REF = r"""
import json, sys
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
path, dtype, out = sys.argv[1], sys.argv[2], sys.argv[3]
docs = json.loads(sys.argv[4]); n_new = int(sys.argv[5])
rec = {"transformers": transformers.__version__}
try:
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, dtype = getattr(torch, dtype)).cuda().eval()
    lens = []
    def hook(mod, a, kw):
        x = kw.get("input_ids") if kw.get("input_ids") is not None else (a[0] if a else None)
        lens.append(int(x.shape[1]) if x is not None else -1)
    h = model.register_forward_pre_hook(hook, with_kwargs = True)
    toks, all_lens = [], []
    for bs in (1, 2):
        lens.clear()
        enc = tok(docs[:bs], return_tensors = "pt", padding = True).to("cuda")
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens = n_new, min_new_tokens = n_new, do_sample = False, pad_token_id = tok.pad_token_id)
        toks.append(o[:, enc["input_ids"].shape[1]:].tolist())
        all_lens.append(list(lens))
    h.remove()
    rec.update(tokens = toks, input_lens = all_lens, ok = True)
except Exception as e:
    import traceback
    rec.update(ok = False, error = f"{type(e).__name__}: {e}"[:1500], traceback = traceback.format_exc()[-3000:])
with open(out, "w", encoding = "utf-8") as fh:
    json.dump(rec, fh)
"""


def cell_gen(kind, dtype_name):
    """unsloth #19420 / zoo #2757: transformers 5.24 renamed past_key_values -> cache. Greedy generate through
    Unsloth (FastLanguageModel.for_inference) at batch 1 and 2 (left padded), 24 new tokens. Records the generated
    tokens, the input length the top-level model saw at every forward (cached decode = prompt, 1, 1, ...; a dropped
    cache = prompt, prompt+1, ...), which cache keyword reached the forward, and the same generation through plain
    transformers (no Unsloth import, separate process) as the reference."""
    import subprocess
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    n_new = 24
    path = built_llama_mlpbias() if kind == "llama_mlpbias" else built_llama() if kind == "llama" else MODELS[args.cell].split(" ")[0]
    dtype = getattr(torch, dtype_name)
    res["dtype"] = dtype_name
    torch.manual_seed(0)
    model, tok = FastLanguageModel.from_pretrained(path, max_seq_length = 256, dtype = dtype, load_in_4bit = False)
    FastLanguageModel.for_inference(model)
    res["model_class"] = type(model).__name__
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    tt.padding_side = "left"
    lens, keys = [], []
    def hook(mod, a, kw):
        x = kw.get("input_ids")
        if x is None and a:
            x = a[0]
        if x is None and kw.get("inputs_embeds") is not None:
            x = kw["inputs_embeds"]
        lens.append(int(x.shape[1]) if x is not None else -1)
        keys.append(",".join(k for k in ("cache", "past_key_values") if kw.get(k) is not None) or "none")
    h = model.register_forward_pre_hook(hook, with_kwargs = True)
    stage("generate")
    toks, all_lens, all_keys = [], [], []
    for bs in (1, 2):
        lens.clear()
        keys.clear()
        enc = tt(DOCS[:bs], return_tensors = "pt", padding = True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens = n_new, min_new_tokens = n_new, do_sample = False,
                                 pad_token_id = tt.pad_token_id)
        toks.append(out[:, enc["input_ids"].shape[1]:].tolist())
        all_lens.append(list(lens))
        all_keys.append(sorted(set(keys)))
    h.remove()
    res["tokens"] = toks
    res["input_lens"] = [l[:6] + (["..."] if len(l) > 6 else []) + l[-2:] for l in all_lens]
    res["n_forwards"] = [len(l) for l in all_lens]
    res["cache_used"] = all(len(l) > 1 and all(x == 1 for x in l[1:]) for l in all_lens)
    res["cache_keys_seen"] = all_keys
    try:
        from unsloth.models import _decode_graphs as DG
        res["decode_graph_stats"] = safe(lambda: DG.stats(model))
    except Exception as e:  # noqa: BLE001
        res["decode_graph_stats"] = f"absent: {type(e).__name__}"
    stage("hf_reference")
    work = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"genref_{args.cell}")
    os.makedirs(work, exist_ok = True)
    script, rout = os.path.join(work, "hf_ref.py"), os.path.join(work, "hf_ref.json")
    with open(script, "w", encoding = "utf-8") as fh:
        fh.write(_GEN_HF_REF)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH")}
    env["PYTHONPATH"] = ""
    try:
        p = subprocess.run([sys.executable, "-I", script, path, dtype_name, rout, json.dumps(DOCS[:2]), str(n_new)],
                           env = env, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 900)
        res["hf_ref_rc"] = p.returncode
        res["hf_ref_stderr_tail"] = (p.stderr or "")[-600:] if p.returncode else ""
        with open(rout, encoding = "utf-8") as fh:
            ref = json.load(fh)
    except Exception as e:  # noqa: BLE001
        ref = {"ok": False, "error": f"{type(e).__name__}: {e}"[:600]}
    res["hf_ref"] = {k: ref.get(k) for k in ("ok", "error", "transformers", "input_lens")}
    if ref.get("ok"):
        res["hf_ref_tokens"] = ref["tokens"]
        res["tokens_eq_hf"] = ref["tokens"] == toks
        first = None
        for b_i, (rr, uu) in enumerate(zip(ref["tokens"], toks)):
            for r_i, (ra, ua) in enumerate(zip(rr, uu)):
                for j, (x, y) in enumerate(zip(ra, ua)):
                    if x != y:
                        first = first or f"bs{b_i + 1} row{r_i} token{j}"
                        break
        res["first_diff_vs_hf"] = first
    res["finite"], res["losses"], res["decreasing"] = True, [], None


_PLAIN_REF = r"""
import json, sys
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
path, out_pt, out_js = sys.argv[1], sys.argv[2], sys.argv[3]
docs = json.loads(sys.argv[4]); n_tok = int(sys.argv[5]); dev = sys.argv[6]
rec = {"transformers": transformers.__version__, "cudnn_sdp": bool(torch.backends.cuda.cudnn_sdp_enabled())}
try:
    tok = AutoTokenizer.from_pretrained(path)
    ids = torch.tensor([tok(d)["input_ids"][:n_tok] for d in docs], device = dev)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(path, dtype = torch.bfloat16).to(dev).eval()
    with torch.no_grad():
        o1 = model(input_ids = ids, attention_mask = torch.ones_like(ids), labels = ids)
        o2 = model(input_ids = ids, attention_mask = torch.ones_like(ids))
        g = model.generate(input_ids = ids[:1], attention_mask = torch.ones_like(ids[:1]), max_new_tokens = 12,
                           min_new_tokens = 12, do_sample = False, pad_token_id = tok.eos_token_id)
    torch.save({"logits_labels": o1.logits.float().cpu(), "logits": o2.logits.float().cpu()}, out_pt)
    rec.update(ok = True, loss = float(o1.loss), labels_logits_numel = int(o1.logits.numel()),
               gen = g[0, ids.shape[1]:].tolist())
except Exception as e:
    import traceback
    rec.update(ok = False, error = f"{type(e).__name__}: {e}"[:1500], traceback = traceback.format_exc()[-3000:])
with open(out_js, "w", encoding = "utf-8") as fh:
    json.dump(rec, fh)
"""


def _numel(x):
    """numel of a logits object; Unsloth's EmptyLogits raises on any use (counts as 0 = empty, fused branch)."""
    if x is None:
        return None
    try:
        return int(x.numel())
    except NotImplementedError:
        return 0


def _plain_check(path, tag):
    """unsloth #19464 / zoo #2768: a model loaded with plain transformers after `import unsloth` (never through an
    Unsloth loader) keeps its logits when given labels, and its logits / loss / greedy tokens equal a fresh process
    (`python -I`, no Unsloth). Observes only; the criteria judge base vs head."""
    import subprocess
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_tok = 12
    r = {"path": path, "cudnn_sdp": bool(torch.backends.cuda.cudnn_sdp_enabled())}
    tok = AutoTokenizer.from_pretrained(path)
    ids = torch.tensor([tok(d)["input_ids"][:n_tok] for d in DOCS[:2]], device = dev)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(path, dtype = torch.bfloat16).to(dev).eval()
    r["model_class"] = type(model).__name__
    r["forward_module"] = getattr(type(model).forward, "__module__", None)
    mm = sys.modules.get("unsloth_zoo.model_marker")
    r["marker_required"] = safe(mm.model_marker_required) if mm else "no model_marker module"
    r["marked"] = safe(lambda: mm.is_unsloth_model(model)) if mm else None
    with torch.no_grad():
        o1 = model(input_ids = ids, attention_mask = torch.ones_like(ids), labels = ids)
        o2 = model(input_ids = ids, attention_mask = torch.ones_like(ids))
        g = model.generate(input_ids = ids[:1], attention_mask = torch.ones_like(ids[:1]), max_new_tokens = 12,
                           min_new_tokens = 12, do_sample = False, pad_token_id = tok.eos_token_id)
    l1 = getattr(o1, "logits", None)
    r["labels_logits_type"] = type(l1).__name__
    r["labels_logits_numel"] = _numel(l1)
    r["labels_logits_present"] = bool(r["labels_logits_numel"])
    r["loss"] = float(o1.loss) if getattr(o1, "loss", None) is not None else None
    r["gen"] = g[0, ids.shape[1]:].tolist()
    work = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"plainref_{args.cell}_{tag}")
    os.makedirs(work, exist_ok = True)
    script, rpt, rjs = (os.path.join(work, n) for n in ("ref.py", "ref.pt", "ref.json"))
    with open(script, "w", encoding = "utf-8") as fh:
        fh.write(_PLAIN_REF)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH")}
    env["PYTHONPATH"] = ""
    try:
        p = subprocess.run([sys.executable, "-I", script, path, rpt, rjs, json.dumps(DOCS[:2]), str(n_tok), dev],
                           env = env, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 900)
        r["ref_rc"] = p.returncode
        r["ref_stderr_tail"] = (p.stderr or "")[-600:] if p.returncode else ""
        with open(rjs, encoding = "utf-8") as fh:
            ref = json.load(fh)
    except Exception as e:  # noqa: BLE001
        ref = {"ok": False, "error": f"{type(e).__name__}: {e}"[:600]}
    r["ref"] = {k: ref.get(k) for k in ("ok", "error", "transformers", "cudnn_sdp", "loss", "labels_logits_numel", "gen")}
    if ref.get("ok"):
        t = torch.load(rpt)
        r["max_logit_diff"] = float((o2.logits.float().cpu() - t["logits"]).abs().max())
        r["max_logit_diff_labels"] = float((l1.float().cpu() - t["logits_labels"]).abs().max()) \
            if r["labels_logits_present"] and tuple(l1.shape) == tuple(t["logits_labels"].shape) else None
        r["loss_diff"] = abs(r["loss"] - ref["loss"]) if r["loss"] is not None else None
        r["gen_eq_ref"] = r["gen"] == ref["gen"]
    del model
    return r


def cell_plain(kind):
    versions()
    stage("plain")
    path = built_llama() if kind == "llama" else MODELS[args.cell].split(" ")[0]
    res["plain"] = {kind: _plain_check(path, kind)}
    res["finite"], res["losses"], res["decreasing"] = True, [], None


def cell_plain_after():
    """Unsloth load + LoRA + 3 manual SFT steps first (records that the Unsloth model's logits stay empty when
    given labels, i.e. the fused lm_head + CE branch still runs), then the plain_* checks in the same process."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    path = built_llama()
    torch.manual_seed(0)
    model, tok = FastLanguageModel.from_pretrained(path, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = TARGETS, random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    ids = torch.tensor([tt(d)["input_ids"][:16] for d in DOCS[:2]], device = model.device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = args.lr)
    model.train()
    stage("train")
    losses, numels = [], []
    for _ in range(3):
        o = model(input_ids = ids, attention_mask = torch.ones_like(ids), labels = ids)
        o.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(o.loss.detach()))
        lg = getattr(o, "logits", None)
        numels.append(_numel(lg))
    res["unsloth_logits_type"] = type(getattr(o, "logits", None)).__name__
    res["unsloth_logits_numels"] = numels
    res["unsloth_fused"] = all(not n for n in numels)
    res["cudnn_sdp_after_train"] = bool(torch.backends.cuda.cudnn_sdp_enabled())
    del model, opt
    stage("plain")
    res["plain"] = {"llama": _plain_check(path, "llama"),
                    "qwen2": _plain_check(MODELS["plain_qwen2"].split(" ")[0], "qwen2")}
    finish_losses(losses)
    res["decreasing"] = None



SA_MODEL = "Qwen/Qwen3-0.6B"


def _sa_state():
    out = {"env_UNSLOTH_GC_SAVE_ATTENTION": os.environ.get("UNSLOTH_GC_SAVE_ATTENTION")}
    try:
        from unsloth.utils import attention_dispatch as ad
        out["dispatch_SAVE_ATTENTION"] = getattr(ad, "_SAVE_ATTENTION", "absent")
        out["dispatch_MIN_SEQ"] = getattr(ad, "_SAVE_ATTENTION_MIN_SEQ", "absent")
    except Exception as e:  # noqa: BLE001
        out["attention_dispatch"] = repr(e)[:200]
    try:
        import unsloth_zoo.saved_attention as sa
        f = getattr(sa, "save_attention_auto_min_seq", None)
        out["auto_min_seq"] = f() if f is not None else "absent"
        out["auto_active"] = getattr(sa, "_AUTO_ACTIVE", ["absent"])[0]
        out["auto_min_seq_rocm"] = str(getattr(sa, "_AUTO_MIN_SEQ_ROCM", "absent"))
        out["rocm_selector"] = getattr(getattr(sa, "_ROCM_SDPA_SELECT", None), "__name__", None)
    except Exception as e:  # noqa: BLE001
        out["saved_attention"] = repr(e)[:200]
    return out


def cell_sa(seq):
    """zoo #2778 + unsloth #19508: Qwen3-0.6B LoRA, 1 x seq random tokens, GC "unsloth", UNSLOTH_GC_SAVE_ATTENTION
    unset. Per step: loss, LoRA grad norm, wall time (synchronised), saved-attention stats delta (stored / reused /
    declined_*). Engaged step = stored grew by >= the layer count. Peak allocated / reserved over the training loop."""
    import torch
    from unsloth import FastLanguageModel
    os.environ.pop("UNSLOTH_GC_SAVE_ATTENTION", None)
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(SA_MODEL, max_seq_length = seq, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    lora_stats(model)
    gc = GCCounter(model)
    res["gc_layers"] = gc.layers
    res["seq"] = seq
    res["sa_before"] = _sa_state()
    try:
        import unsloth_zoo.saved_attention as sa
        stats = sa.SAVED_ATTENTION_STATS
    except Exception:  # noqa: BLE001
        stats = {}
    device = model.get_input_embeddings().weight.device
    vocab = model.get_input_embeddings().weight.shape[0]
    ids = torch.randint(10, vocab, (1, seq), generator = torch.Generator().manual_seed(0)).to(device)
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
    params = [p for p in model.parameters() if p.requires_grad]
    res["trainable_params"] = int(sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr = 1e-4)
    model.train()
    losses, gnorms, times, deltas = [], [], [], []
    stage("train")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for s_ in range(args.steps):
        before = dict(stats)
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = model(**batch)
        out.loss.backward()
        gnorms.append(float(torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in params if p.grad is not None]))))
        opt.step()
        opt.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        times.append(round(time.perf_counter() - t, 4))
        losses.append(float(out.loss.detach()))
        deltas.append({k: int(v - before.get(k, 0)) for k, v in dict(stats).items() if isinstance(v, (int, float)) and v != before.get(k, 0)})
        if s_ == 0:
            res["gc_calls_step0"] = gc.calls
        res["losses_so_far"], res["step_s_so_far"] = losses, times
        dump()
    peak()
    res["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    res["grad_norms"] = gnorms
    res["gc_calls"] = gc.calls
    res["step_s"] = times
    timed = sorted(times[1:]) or times
    res["median_step_s"] = timed[len(timed) // 2] if len(timed) % 2 else round((timed[len(timed) // 2 - 1] + timed[len(timed) // 2]) / 2, 4)
    res["sa_stats_per_step"] = deltas
    res["sa_stats"] = {k: int(v) for k, v in dict(stats).items() if isinstance(v, (int, float))}
    nl = int(getattr(model.config, "num_hidden_layers", 0) or 0)
    res["n_layers"] = nl
    meas = deltas[1:]  # step 0 is the auto budget's measuring step (declined_unmeasured)
    res["sa_engaged_steps"] = sum(1 for d in meas if d.get("stored", 0) >= max(1, nl))
    res["sa_measured_steps"] = len(meas)
    res["sa_engagement"] = f"{res['sa_engaged_steps']}/{len(meas)}"
    res["sa_after"] = _sa_state()
    finish_losses(losses)


def cell_cmp():
    """unsloth #19556 / #19548 on one GPU, non-EP: tiny Qwen3 LoRA with Unsloth compile on (default); records
    torch._inductor.utils.is_big_gpu (Unsloth's replacement), the device's SM / CU count and the dynamo counters
    (added by main). Losses must be bitwise base = head."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["gcdef_qwen3"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    lora_stats(model)
    try:
        import torch._inductor.utils as iu
        res["is_big_gpu_fn"] = f"{getattr(iu.is_big_gpu, '__module__', '?')}.{getattr(iu.is_big_gpu, '__name__', '?')}"
        try:
            iu.is_big_gpu.cache_clear()
        except Exception:  # noqa: BLE001
            pass
        res["is_big_gpu_0"] = safe(lambda: bool(iu.is_big_gpu(0)))
    except Exception as e:  # noqa: BLE001
        res["is_big_gpu_0"] = repr(e)[:200]
    res["multi_processor_count"] = torch.cuda.get_device_properties(0).multi_processor_count
    res["compiled_modules"] = sum(1 for m in model.modules() if hasattr(m, "_orig_mod") or type(m).__name__.startswith("OptimizedModule"))
    try:
        from unsloth.models import ep_native as ep
        res["ep_experts_compile_disabled"] = bool(getattr(getattr(ep, "_ep_experts", None), "_torchdynamo_disable", False))
    except Exception as e:  # noqa: BLE001
        res["ep_experts_compile_disabled"] = repr(e)[:120]
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, args.steps)
    peak()

CELLS = {"lpad_left_bf16": lambda: cell_lpadfm("left", "bfloat16"), "lpad_right_bf16": lambda: cell_lpadfm("right", "bfloat16"), "lpad_left_fp16": lambda: cell_lpadfm("left", "float16"), "lpad_right_fp16": lambda: cell_lpadfm("right", "float16"), "dora16": lambda: cell_dora(False), "dora16_off": lambda: cell_dora(False), "dora4": lambda: cell_dora(True), "dora16_g64": lambda: cell_dora(False), "dora16_lr1": lambda: cell_dora(False), "dora4_lr1": lambda: cell_dora(True), "dora16_lr1_g64": lambda: cell_dora(False), "dora4_lr1_g64": lambda: cell_dora(True), "dora4_g64": lambda: cell_dora(True), "fx32": lambda: cell_fx("float32"), "fx16": lambda: cell_fx("bfloat16"), "cg_forced8": lambda: cell_cg(True, True), "cg_auto8": lambda: cell_cg(False, True), "cg_forced": lambda: cell_cg(True), "cg_auto": lambda: cell_cg(False), "ls_qwen3": cell_ls, "ls_qwen3_off": cell_ls, "pk_qwen3": lambda: cell_pk("pack"), "pk_qwen3_ef1": lambda: cell_pk("pack"), "pf_qwen3": lambda: cell_pk("pfree"), "mgsa_llama": lambda: cell_mg("mgsa_llama"), "mgsa_qwen3": lambda: cell_mg("mgsa_qwen3"), "mgsa_llama_sa0": lambda: cell_mg("mgsa_llama"), "mgpin_llama": lambda: cell_mg("mgpin_llama"), "mgpin_llama_px0": lambda: cell_mg("mgpin_llama"),
         "hd512_llama": lambda: cell_hd512("llama"), "hd512_gemma4": lambda: cell_hd512("gemma4"),
         "hd512_gemma4_nc": lambda: cell_hd512("gemma4"),
         "bclens": cell_bclens, "bswap": cell_bswap,
         "dec_whisper": cell_dec_whisper, "dec_gemma3n": cell_dec_gemma3n,
         "moeaux_nr": cell_moeaux_nr, "moeaux_gc_qwen3moe": lambda: cell_moeaux_gc("moeaux_gc_qwen3moe"),
         "moeaux_gc_gptoss": lambda: cell_moeaux_gc("moeaux_gc_gptoss"), "gkd": cell_gkd,
         "moesft_qwen3moe": lambda: cell_moesft("moesft_qwen3moe"), "moesft_gptoss": lambda: cell_moesft("moesft_gptoss"),
         "granite_gc": cell_granite_gc,
         "padmix_qwen3": lambda: cell_padmix("padmix_qwen3"), "padmix_gemma4": lambda: cell_padmix("padmix_gemma4"), "padmix_gemma3": lambda: cell_padmix("padmix_gemma3"),
         "padmix_gemma3_flex": lambda: cell_padmix("padmix_gemma3", "flex_attention"),
         "padmix_gemma3_flex_ones": lambda: cell_padmix("padmix_gemma3", "flex_attention", "ones"),
         "padmix_gemma4_ones": lambda: cell_padmix("padmix_gemma4", None, "ones"),
         "grpo_txt": cell_grpo_txt, "grpo_padeos": cell_grpo_txt, "grpo_padeos_ref": cell_grpo_txt, "grpo_padeos_refctl": cell_grpo_txt,
         "dpo_txt": cell_dpo_txt, "qwen38_long": cell_qwen38_long, "dec_mistral": cell_dec_mistral, "sft_eos": cell_sft_eos, "aol_qwen25vl": lambda: cell_aol("aol_qwen25vl", "unsloth"),
         "aol_gemma3_unsloth": lambda: cell_aol("aol_gemma3_unsloth", "unsloth"),
         "aol_gemma3_trl": lambda: cell_aol("aol_gemma3_trl", "trl"),
         "aol_qwen25vl_none": lambda: cell_aol("aol_qwen25vl", "trl"),
         "aol_gemma3_none": lambda: cell_aol("aol_gemma3_unsloth", "trl"), "cp_ring_kernels": cell_cp_ring_kernels, "gkd_proc_qwen35": lambda: cell_gkd_proc("gkd_proc_qwen35"),
         "gkd_proc_gemma3": lambda: cell_gkd_proc("gkd_proc_gemma3"), "mrope_pack": cell_mrope_pack, "orpo_txt": cell_orpo_txt, "lpad": cell_lpad, "lpadx": cell_lpadx, "lpadx_gemma2": cell_lpadx, "lpadx_gemma2_nbc": cell_lpadx, "rpack_bf16": cell_rpack, "dsv4g": cell_dsv4g, "fpskip_uns": lambda: cell_fpskip("unsloth"), "fpskip_true": lambda: cell_fpskip(True), "rpack_fp32": cell_rpack, "moesft_qwen35moe": lambda: cell_moesft_vlm("moesft_qwen35moe"), "dpo_txt_psforce": cell_dpo_txt, "fft16": cell_fft16, "fft16_sroff": cell_fft16, "grpo_zadv": lambda: cell_grpo_txt(True), "grpo_zadv_zoff": lambda: cell_grpo_txt(True), "orpo_txt_psoff": cell_orpo_txt, "orpo_txt_unwrap": lambda: cell_orpo_txt(True),
         "vision_gemma3": cell_vision,
         "pfree_llama": lambda: cell_sft_pack("llama", "pfree"), "pfree_qwen3": lambda: cell_sft_pack("qwen3", "pfree"),
         "sftdef_steps": lambda: cell_sft_pack("llama", "steps"), "sftdef_epoch": lambda: cell_sft_pack("llama", "epoch"),
         "plelens": lambda: cell_bclens("plelens", (37, 91, 150, 203, 64, 177, 119), "float32"),
         "seqcls": cell_seqcls, "tok_save": cell_tok_save, "fsdp2_io": cell_fsdp2_io, "fsdp2_gen": cell_fsdp2_gen, "pauto": cell_pauto, "tphost": cell_tphost, "atree": cell_atree, "grpo_pg": cell_grpo_pg, "grpo_pg_short": lambda: cell_grpo_pg_len(False), "grpo_pg_long": lambda: cell_grpo_pg_len(True), "grpo_pg_long_kl": lambda: cell_grpo_pg_len(True, 0.04), "fp32attn": cell_fp32attn, "warm": cell_warm, "grpo_pack": cell_grpo_pack,
         "g2nr_flex": cell_g2nr_flex, "gcnr_qwen3": lambda: cell_gc(True), "gcdef_qwen3": lambda: cell_gc(False),
         "gcnr_gemma3": lambda: cell_gc(True), "gcdef_gemma3": lambda: cell_gc(False), "lora_noac": cell_lora_noac,
         "st_minilm": lambda: cell_st(False), "st_qwen3": lambda: cell_st(True),
         "decode_diag": cell_decode_diag, "ctnvfp4": lambda: cell_ct("nvfp4"), "ctmxfp8": lambda: cell_ct("mxfp8"), "mxfp4probe": cell_mxfp4probe,
         "grpo_vl": cell_grpo_vl, "grpo_vl_dd0": cell_grpo_vl, "vlmpack_parity": cell_vlmpack_parity, "vlmpack_parity_bf16": cell_vlmpack_parity, "vlmpack_parity_k0": cell_vlmpack_parity, "vlmpack_sft": cell_vlmpack_sft, "vlmpack_sft_k0": cell_vlmpack_sft, "vlmpack_pad": cell_vlmpack_sft, "grpo_txt_ts1": cell_grpo_txt, "grpo_txt_ts1_kr0": cell_grpo_txt, "keptset_scorer": cell_keptset_scorer, "keptset_scorer_kr0": cell_keptset_scorer, "qat_int4": lambda: cell_qat("int4"), "qat_int8": lambda: cell_qat("int8"), "qat_int4_ri0": lambda: cell_qat("int4"), "qat_int8_ri0": lambda: cell_qat("int8"), "dpo_vl": cell_dpo_vl,
         "gcmem": cell_gcmem, "env": cell_env, "flm16": lambda: cell_flm(False), "flm16_a8": lambda: cell_flm(False), "flm16_a8on": lambda: cell_flm(False), "flm16_gcsave": lambda: cell_flm(False), "flm4": lambda: cell_flm(True), "vision": cell_vision,
         "moe": cell_moe, "gemma4": cell_gemma4, "gemma4_gcrec": cell_gemma4_gcrec, "qwen38": cell_qwen38, "dsv4": cell_dsv4, "mllama": cell_mllama,
         "rl_decode": cell_rl_decode, "studiotok": cell_studiotok, "qvlmoe_aux": cell_qvlmoe_aux,
         "lmhlora_llama": cell_lmhlora, "rlgen": cell_rlgen, "rlgen_fold": cell_rlgen, "rlgen_fp16": cell_rlgen, "f32bf_llama": cell_f32bf, "f32na_llama": cell_f32na, "rlaux_mixtral": cell_rlaux, "gen_llama": lambda: cell_gen("llama", "bfloat16"), "gen_llama_f32": lambda: cell_gen("llama", "float32"), "gen_llama_mlpbias": lambda: cell_gen("llama_mlpbias", "bfloat16"), "gen_mistral": lambda: cell_gen("mistral", "bfloat16"), "gen_gemma3": lambda: cell_gen("gemma3", "bfloat16"), "plain_llama": lambda: cell_plain("llama"), "plain_qwen2": lambda: cell_plain("qwen2"), "plain_after": cell_plain_after}


CELLS.update({"sa8k_q06": lambda: cell_sa(8192), "sa8k_q06_r": lambda: cell_sa(8192), "sa2k_q06": lambda: cell_sa(2048), "cmp_qwen3": cell_cmp})


def _vision_tower(model):
    for n, m in model.named_modules():
        if n.endswith("visual") and hasattr(m, "patch_embed"):
            return n, m
    return None, None


def cell_vis_frozen():
    """unsloth #19568: tiny Qwen2.5-VL, LoRA on the language layers only (finetune_vision_layers False), GC
    "unsloth", bf16, AdamW on one fixed image batch. Counts the vision tower backward: a grad hook on patch_embed's
    output (fires only when autograd walks the whole tower). BEFORE (transformers 5): >0, AFTER: 0, kill switch
    UNSLOTH_FROZEN_TOWER_INPUT_GRAD=1: >0 again. Losses and LoRA grad norms must be bitwise."""
    import torch
    from PIL import Image
    from unsloth import FastVisionModel
    versions()
    stage("load")
    unfrozen = args.cell == "vis_unfrozen"
    res["env_UNSLOTH_FROZEN_TOWER_INPUT_GRAD"] = os.environ.get("UNSLOTH_FROZEN_TOWER_INPUT_GRAD")
    model, proc = FastVisionModel.from_pretrained(MODELS["vision"], max_seq_length = 512, dtype = torch.bfloat16,
                                                  load_in_4bit = False)
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers = unfrozen, finetune_language_layers = True,
                                           finetune_attention_modules = True, finetune_mlp_modules = True, r = 16,
                                           lora_alpha = 32, lora_dropout = 0.0, bias = "none", random_state = 0,
                                           use_gradient_checkpointing = "unsloth")
    lora_stats(model)
    gc = GCCounter(model)
    res["gc_layers"] = gc.layers
    FastVisionModel.for_training(model)
    try:
        import unsloth.import_fixes as uif
        import inspect as _insp
        res["patched_has_sub_model_hook"] = "_sub_model_hook" in _insp.getsource(uif.patch_enable_input_require_grads)
    except Exception as e:  # noqa: BLE001
        res["patched_has_sub_model_hook"] = repr(e)[:120]
    hooks = getattr(model, "_require_grads_hooks", None)
    for m in model.modules():
        if getattr(m, "_require_grads_hooks", None):
            hooks = m._require_grads_hooks
            break
    res["require_grads_hooks"] = len(hooks or [])
    tname, tower = _vision_tower(model)
    res["tower"] = tname
    res["tower_trainable"] = int(sum(p.numel() for p in tower.parameters() if p.requires_grad)) if tower is not None else None
    cnt = {"fwd": 0, "fwd_rg": 0, "bwd": 0}

    def _fwd(mod, inp, out):
        o = out[0] if isinstance(out, (tuple, list)) else out
        cnt["fwd"] += 1
        if torch.is_tensor(o) and o.requires_grad:
            cnt["fwd_rg"] += 1

            def _g(g):
                cnt["bwd"] += 1
            o.register_hook(_g)
    if tower is not None:
        tower.patch_embed.register_forward_hook(_fwd)
    img = Image.new("RGB", (56, 56))
    img.putdata([((x * 37) % 256, (y * 53) % 256, ((x + y) * 11) % 256) for y in range(56) for x in range(56)])
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the picture."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "A small square of coloured stripes."}]}]
    text = proc.apply_chat_template(msgs, tokenize = False)
    enc = proc(text = [text], images = [img], return_tensors = "pt")
    dev = model.get_input_embeddings().weight.device
    batch = {k: v.to(dev) for k, v in enc.items()}
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    batch["labels"] = labels
    params = [p for p in model.parameters() if p.requires_grad]
    res["trainable_params"] = int(sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr = args.lr)
    model.train()
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    losses, gnorms, per_step = [], [], []
    for s_ in range(args.steps):
        before = dict(cnt)
        out = model(**batch)
        out.loss.backward()
        gnorms.append(float(torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in params if p.grad is not None]))))
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
        per_step.append({k: cnt[k] - before[k] for k in cnt})
        res["losses_so_far"] = losses
        dump()
    peak()
    res["grad_norms"] = gnorms
    res["tower_counts"] = dict(cnt)
    res["tower_per_step"] = per_step
    res["tower_bwd"] = cnt["bwd"]
    res["gc_calls"] = gc.calls
    finish_losses(losses)


def _aot_counters():
    from torch._dynamo.utils import counters
    out = {"aot_autograd": {k: int(v) for k, v in dict(counters.get("aot_autograd", {})).items()}}
    out["inductor_cache"] = {k: int(v) for k, v in dict(counters.get("inductor", {})).items() if "cache" in k}
    return out


def cell_aot_child():
    import torch
    from unsloth import FastLanguageModel
    versions()
    try:
        import torch._functorch.config as fc
        res["flag_before_load"] = getattr(fc, "autograd_cache_allow_custom_autograd_functions", "absent")
    except Exception as e:  # noqa: BLE001
        res["flag_before_load"] = repr(e)[:120]
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(SA_MODEL, max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    import torch._functorch.config as fc
    res["flag"] = getattr(fc, "autograd_cache_allow_custom_autograd_functions", "absent")
    res["env_autograd_cache"] = {k: os.environ.get(k) for k in ("TORCHINDUCTOR_AUTOGRAD_CACHE", "TORCHINDUCTOR_AUTOGRAD_CACHE_ALLOW_CUSTOM_AUTOGRAD", "TORCHINDUCTOR_CACHE_DIR")}
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr = 1e-4)
    model.train()
    stage("train")
    losses, gnorms, times = [], [], []
    for s_ in range(args.steps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = model(**batch)
        out.loss.backward()
        gnorms.append(float(torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in params if p.grad is not None]))))
        opt.step()
        opt.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        times.append(round(time.perf_counter() - t, 4))
        losses.append(float(out.loss.detach()))
        dump()
    res["grad_norms"] = gnorms
    res["step_s"] = times
    later = sorted(times[1:]) or times
    res["compile_s"] = round(times[0] - later[len(later) // 2], 3)
    res.update(_aot_counters())
    finish_losses(losses)


def cell_aot():
    """zoo #2802: two fresh processes (cold, then warm) on one new TORCHINDUCTOR_CACHE_DIR and one compiled-cache
    dir. AFTER sets torch._functorch.config.autograd_cache_allow_custom_autograd_functions, so the graph with the
    fused LoRA Function stops bypassing the AOTAutograd cache (bypass > 0 at BEFORE, hit at the warm AFTER run).
    Losses and grad norms: cold == warm bitwise within an arm, and base == head bitwise."""
    import subprocess
    import torch  # noqa: F401
    versions()
    here = os.path.abspath(__file__)
    root = os.path.join(os.path.dirname(os.path.abspath(args.out)), "aot_" + os.path.basename(args.out).replace(".json", ""))
    import shutil
    if os.path.isdir(root):
        shutil.rmtree(root)
    os.makedirs(root)
    env = dict(os.environ)
    env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(root, "inductor")
    env["UNSLOTH_COMPILE_LOCATION"] = os.path.join(root, "unsloth_compiled_cache")
    for k in ("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "TORCHINDUCTOR_AUTOGRAD_CACHE_ALLOW_CUSTOM_AUTOGRAD"):
        env.pop(k, None)
    runs = {}
    for name in ("cold", "warm", "warm2"):
        o = os.path.join(root, f"{name}.json")
        stage("child_" + name)
        p = subprocess.run([sys.executable, "-u", here, "--cell", "aot_q06_child", "--out", o, "--steps", str(args.steps)],
                           env = env, cwd = root, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           timeout = 1200)
        rec = {"rc": p.returncode}
        if os.path.isfile(o):
            with open(o, encoding = "utf-8") as fh:
                rec.update(json.load(fh))
        else:
            rec["log_tail"] = ((p.stdout or "") + (p.stderr or ""))[-2000:]
        rec.pop("versions", None)
        runs[name] = rec
        res["runs"] = runs
        dump()
    c, w = runs["cold"], runs["warm"]
    res["flag"] = [c.get("flag"), w.get("flag")]
    res["aot_cold"], res["aot_warm"] = c.get("aot_autograd"), w.get("aot_autograd")
    res["compile_s"] = [c.get("compile_s"), w.get("compile_s")]
    res["cold_eq_warm"] = bool(c.get("losses")) and c.get("losses") == w.get("losses") and c.get("grad_norms") == w.get("grad_norms")
    res["grad_norms"] = c.get("grad_norms")
    res["warm_bypass"] = (w.get("aot_autograd") or {}).get("autograd_cache_bypass", 0)
    res["warm_hit"] = (w.get("aot_autograd") or {}).get("autograd_cache_hit", 0)
    res["cold_bypass"] = (c.get("aot_autograd") or {}).get("autograd_cache_bypass", 0)
    w2 = runs.get("warm2") or {}
    res["aot_warm2"] = w2.get("aot_autograd")
    res["compile_s"].append(w2.get("compile_s"))
    res["warm2_hit"] = (w2.get("aot_autograd") or {}).get("autograd_cache_hit", 0)
    res["cold_eq_warm"] = res["cold_eq_warm"] and c.get("losses") == w2.get("losses") and c.get("grad_norms") == w2.get("grad_norms")
    if not (c.get("ok") and w.get("ok") and w2.get("ok")):
        res["error"] = f"child failed: cold {c.get('error') or c.get('rc')} / warm {w.get('error') or w.get('rc')}"[:600]
        finish_losses([])
        return
    finish_losses(c.get("losses") or [])


CELLS.update({"vis_frozen": cell_vis_frozen, "vis_frozen_ks": cell_vis_frozen, "vis_unfrozen": cell_vis_frozen,
              "aot_q06": cell_aot, "aot_q06_child": cell_aot_child})


def cell_cpp():
    """unsloth #19623: block compile with Inductor's C++ wrapper. Auto mode is L4-only and the ROCm path is gated
    off (`not an NVIDIA CUDA build`). UNSLOTH_BLOCK_CPP_WRAPPER_AFTER=0 removes the call-count deferral, so only
    the gate decides: CPP_WRAPPER_STATS regions must be 0 at AFTER (absent at BEFORE). Losses bitwise."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    res["env_cpp"] = {k: os.environ.get(k) for k in ("UNSLOTH_BLOCK_CPP_WRAPPER", "UNSLOTH_BLOCK_CPP_WRAPPER_AFTER")}
    model, tok = FastLanguageModel.from_pretrained(MODELS["gcdef_qwen3"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    lora_stats(model)
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, batch, args.steps)
    peak()
    import unsloth.models._block_compile as bc
    res["cpp_reason"] = getattr(bc, "_CPP_WRAPPER_REASON", "absent")
    res["cpp_after"] = getattr(bc, "_CPP_WRAPPER_AFTER", "absent")
    st = getattr(bc, "CPP_WRAPPER_STATS", None)
    res["cpp_stats"] = dict(st) if isinstance(st, dict) else "absent"
    res["cpp_regions"] = st.get("regions") if isinstance(st, dict) else None
    res["cpp_probed"] = len(getattr(bc, "_CPP_WRAPPER_PROBED", {}) or {})
    mark = getattr(bc, "_MARK", "_unsloth_block_compiled")
    res["block_marked_layers"] = sum(1 for m in model.modules() if getattr(getattr(m, "forward", None), mark, False) or getattr(getattr(type(m), "forward", None), mark, False))


def cell_oom_ce():
    """zoo #2808: fused CE chunk-0 probe on the GPU with real Inductor. torch.compile is wrapped so the first call of
    the compiled chunk raises one torch.OutOfMemoryError, then runs the real compiled function. BEFORE: the probe
    latches _FUSED_CE_COMPILE_SUPPORTED False and calls torch._dynamo.reset(), so the next call stays eager. AFTER:
    no latch, no reset, the next call runs the compiled chunk. Losses (eager reference, call 1, 2, 3) recorded;
    call 2 / 3 must match the eager reference within tolerance and be bitwise base vs head."""
    import hashlib
    import torch
    versions()
    import unsloth_zoo.fused_losses.cross_entropy_loss as ce
    stage("probe")
    dev = "cuda"
    real_compile = torch.compile
    cnt = {"compile_calls": 0, "raised": 0, "compiled_runs": 0}
    resets = []
    real_reset = torch._dynamo.reset

    def counting_reset():
        resets.append(1)
        return real_reset()

    def fake_compile(fn = None, *a, **k):
        if fn is None:
            return lambda f: fake_compile(f, *a, **k)
        # A fresh closure per call (accumulate_chunk closes over that call's buffers): compile each one, as the
        # zoo does; Dynamo's code cache makes the later ones cheap. Only the very first compiled run raises.
        cnt["compile_calls"] += 1
        compiled = real_compile(fn, *a, **k)

        def wrapper(*aa, **kk):
            if cnt["raised"] == 0:
                cnt["raised"] += 1
                raise torch.OutOfMemoryError("HIP out of memory. Tried to allocate 2.00 GiB (injected by the gate)")
            out = compiled(*aa, **kk)
            cnt["compiled_runs"] += 1
            return out
        return wrapper
    res["supported_initial"] = getattr(ce, "_FUSED_CE_COMPILE_SUPPORTED", "absent")
    ce._FUSED_CE_COMPILE_SUPPORTED = None
    g = torch.Generator(device = "cpu").manual_seed(0)
    hidden = (torch.randn(2, 37, 64, generator = g)).to(dev, torch.bfloat16)
    weight = (torch.randn(256, 64, generator = g) * 0.5).to(dev, torch.bfloat16)
    labels = torch.randint(0, 256, (2, 37), generator = g).to(dev)

    def one(compile_on):
        h = hidden.clone().requires_grad_(True)
        out = ce.unsloth_fused_ce_loss(None, h, weight, None, labels, torch_compile = compile_on, n_chunks = 3)
        out.backward()
        return float(out.detach().float()), hashlib.sha256(h.grad.float().cpu().numpy().tobytes()).hexdigest()[:16], h.grad.float()
    ref_loss, ref_sha, ref_grad = one(False)
    res["ref_loss"], res["ref_grad_sha"] = ref_loss, ref_sha
    torch.compile, torch._dynamo.reset = fake_compile, counting_reset
    calls = []
    try:
        for i in range(3):
            before = cnt["compiled_runs"]
            loss_i, sha_i, grad_i = one(True)
            calls.append({"loss": loss_i, "grad_sha": sha_i, "compiled_runs_delta": cnt["compiled_runs"] - before,
                          "supported_after": getattr(ce, "_FUSED_CE_COMPILE_SUPPORTED", "absent"),
                          "resets": len(resets), "grad_max_abs_vs_eager": float((grad_i - ref_grad).abs().max())})
            res["calls"] = calls
            dump()
    finally:
        torch.compile, torch._dynamo.reset = real_compile, real_reset
    res.update(cnt)
    res["resets"] = len(resets)
    res["latched_after_oom"] = calls[0]["supported_after"] is False
    res["next_call_compiled"] = calls[1]["compiled_runs_delta"] > 0
    res["call3_compiled"] = calls[2]["compiled_runs_delta"] > 0
    res["max_loss_rel_vs_eager"] = max(abs(c["loss"] - ref_loss) / max(1.0, abs(ref_loss)) for c in calls)
    res["grad_norms"] = [c["grad_sha"] for c in calls]
    finish_losses([c["loss"] for c in calls])


def cell_qgal():
    """unsloth #19700: QGaLoreAdamW8bit (bitsandbytes 8-bit state) on a 2-block MLP on the GPU, 4 steps, weight decay
    on, seeded grads. Configs: projection quant on / off x INT8 weight quant on / off. Final weight sha256 per config
    must be bitwise base vs head (and vs the A/A repeat). At AFTER the saved weight shares the weight's storage."""
    import hashlib
    import torch
    import torch.nn as nn
    versions()
    stage("import")
    from unsloth.optimizers import q_galore_adamw as qg
    configs = {}
    losses = []
    for quant in (True, False):
        for wq in (False, True):
            name = f"pq{int(quant)}_wq{int(wq)}"
            stage("cfg_" + name)
            rec = {}
            try:
                torch.manual_seed(0)
                model = nn.Sequential(nn.Linear(1024, 1024, bias = False), nn.SiLU(), nn.Linear(1024, 1024, bias = False)).cuda()
                ws = [model[0].weight, model[2].weight]
                group = {"params": ws, "rank": 32, "update_proj_gap": 2, "quant": quant, "queue_size": 2,
                         "cos_threshold": 0.0, "weight_decay": 0.1}
                if wq:
                    group.update(weight_quant = True, stochastic_round = False)
                opt = qg.QGaLoreAdamW8bit([group], lr = 1e-3)
                if wq:
                    opt.init_weight_quantization(model, opt.param_groups, stochastic = False)
                    qg.install_weight_quant_hooks(model)
                seen = []
                up = opt.update_step

                def spy(group_, p, gindex, pindex, _up = up):
                    if hasattr(p, "_saved_data"):
                        seen.append(p._saved_data.data_ptr() == getattr(p, "_amd_ptr", -1))
                    return _up(group_, p, gindex, pindex)
                opt.update_step = spy
                g = torch.Generator(device = "cpu").manual_seed(1)
                x = torch.randn(64, 1024, generator = g).cuda()
                ls = []
                for s_ in range(4):
                    for w in ws:
                        w._amd_ptr = w.data.data_ptr()
                    out = model(x)
                    loss = out.float().pow(2).mean()
                    loss.backward()
                    torch.manual_seed(100 + s_)
                    opt.step()
                    opt.zero_grad(set_to_none = True)
                    ls.append(float(loss.detach()))
                h = hashlib.sha256()
                for w in ws:
                    if wq:  # p.data is an uninitialised placeholder after the step: hash the INT8 copy
                        for a in ("_q_data", "_q_scales", "_q_zeros"):
                            t = getattr(w, a, None)
                            if torch.is_tensor(t):
                                h.update(t.detach().float().cpu().numpy().tobytes())
                    else:
                        h.update(w.detach().float().cpu().numpy().tobytes())
                rec.update(losses = ls, weight_sha = h.hexdigest()[:24], saved_shares_storage = seen,
                           finite = all(math.isfinite(v) for v in ls))
                losses.extend(ls)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {e}"[:600]
                rec["traceback"] = traceback.format_exc()[-1500:]
            configs[name] = rec
            res["configs"] = configs
            dump()
    res["grad_norms"] = [configs[k].get("weight_sha") for k in sorted(configs)]
    res["config_errors"] = {k: v["error"][:200] for k, v in configs.items() if v.get("error")}
    finish_losses(losses if not res["config_errors"] else [])


def cell_cthreads_child():
    import torch
    versions()
    res["affinity"] = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    res["cpu_count"] = os.cpu_count()
    from unsloth_zoo.temporary_patches.common import get_torch_compile_options
    opts = get_torch_compile_options()
    res["compile_threads"] = opts.get("compile_threads")
    import torch._inductor.config as ic
    res["inductor_compile_threads"] = getattr(ic, "compile_threads", None)
    stage("compile")
    g = torch.Generator(device = "cpu").manual_seed(0)
    w = (torch.randn(256, 256, generator = g) * 0.05).cuda().requires_grad_(True)
    x = torch.randn(32, 256, generator = g).cuda()

    def f(x, w):
        return torch.nn.functional.silu(x @ w).pow(2).mean()
    cf = torch.compile(f, options = opts, dynamic = False)
    l = cf(x, w)
    l.backward()
    res["loss"] = float(l.detach())
    res["grad_sum"] = float(w.grad.double().sum())
    w2 = w.detach().clone().requires_grad_(True)
    le = f(x, w2)
    le.backward()
    res["rel_vs_eager"] = abs(float(le) - res["loss"]) / max(1e-12, abs(float(le)))
    res["grad_norms"] = [res["grad_sum"]]
    finish_losses([res["loss"]])


def cell_cthreads():
    """zoo #2812: Inductor compile_threads follows the process CPU affinity. Child processes: unpinned, and pinned
    to the first 6 CPUs of this process's affinity (os.sched_setaffinity before exec; Linux). BEFORE: pinned
    child reads min(32, max(4, os.cpu_count())); AFTER: 6. Windows: 1 at both (no affinity call; recorded only).
    The pinned child also compiles and runs one fwd + bwd on the GPU with those options (bitwise base vs head)."""
    import subprocess
    versions()
    here = os.path.abspath(__file__)
    root = os.path.join(os.path.dirname(os.path.abspath(args.out)), "ct_" + os.path.basename(args.out).replace(".json", ""))
    os.makedirs(root, exist_ok = True)
    env = {k: v for k, v in os.environ.items() if k not in ("TORCHINDUCTOR_COMPILE_THREADS", "UNSLOTH_FORCE_SINGLE_COMPILE_WORKER")}
    env.setdefault("UNSLOTH_IS_PRESENT", "1")
    env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(root, "inductor")
    have_aff = hasattr(os, "sched_getaffinity")
    cpus = sorted(os.sched_getaffinity(0)) if have_aff else []
    res["parent_affinity"] = len(cpus) if have_aff else None
    res["parent_cpu_count"] = os.cpu_count()
    runs = {}
    for name in ("unpinned", "pinned6"):
        if name == "pinned6" and (not have_aff or len(cpus) < 6):
            runs[name] = {"_skipped": "no sched_setaffinity or < 6 CPUs"}
            continue
        o = os.path.join(root, name + ".json")
        pre = (lambda: os.sched_setaffinity(0, cpus[:6])) if name == "pinned6" else None
        stage("child_" + name)
        p = subprocess.run([sys.executable, "-u", here, "--cell", "cthreads_child", "--out", o], env = env, cwd = root,
                           capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 900,
                           preexec_fn = pre)
        rec = {"rc": p.returncode}
        if os.path.isfile(o):
            with open(o, encoding = "utf-8") as fh:
                rec.update(json.load(fh))
        else:
            rec["log_tail"] = ((p.stdout or "") + (p.stderr or ""))[-2000:]
        rec.pop("versions", None)
        runs[name] = rec
        res["runs"] = runs
        dump()
    res["threads"] = {k: v.get("compile_threads") for k, v in runs.items()}
    res["child_affinity"] = {k: v.get("affinity") for k, v in runs.items()}
    use = runs.get("pinned6") if not runs.get("pinned6", {}).get("_skipped") else runs.get("unpinned")
    if not all(v.get("ok") for v in runs.values() if not v.get("_skipped")):
        res["error"] = "child failed: " + "; ".join(f"{k}: {v.get('error') or v.get('rc')}" for k, v in runs.items())[:600]
        finish_losses([])
        return
    res["grad_norms"] = [v.get("grad_sum") for k, v in sorted(runs.items()) if not v.get("_skipped")]
    finish_losses([use.get("loss")] if use else [])


CELLS.update({"cpp_qwen3": cell_cpp, "oom_ce": cell_oom_ce, "qgal": cell_qgal, "cthreads": cell_cthreads,
              "cthreads_child": cell_cthreads_child})


_GCSKIP_LIVE = []


def _gcskip_final():
    """Planner state after the cell (unsloth #19766): why it planned or not."""
    out = []
    for pl in _GCSKIP_LIVE:
        d = {}
        for k in ("quiet", "started", "layer_bytes", "no_grad_forward", "measured", "kept", "applied", "planned", "dynamic",
                  "forwards", "sizing", "layer_rows", "layer_batch"):
            v = getattr(pl, k, "absent")
            if k == "started":
                v = v is not None
            elif k == "measured" and isinstance(v, set):
                v = sorted(v)
            elif k == "kept" and isinstance(v, list):
                v = len(v)
            d[k] = v
        d["handles"] = len(getattr(pl, "handles", []) or [])
        d["still_attached"] = getattr(getattr(pl, "model", None), "_unsloth_auto_skip", None) is pl
        out.append(d)
    if "gcskip" in res:
        res["gcskip"]["final"] = out


def _hook_gcskip():
    """unsloth #19766: record every checkpoint_skip_layers planner install / plan / re-size (absent at BEFORE's
    default, which never installs one without an explicit value)."""
    rec = {"env": os.environ.get("UNSLOTH_GC_KEEP_LAYERS"), "installs": [], "plans": [], "applies": []}
    res["gcskip"] = rec
    try:
        import unsloth.models._utils as uu
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[:200]
        return
    f = getattr(uu, "_default_checkpoint_skip_allowed", None)
    rec["default_allowed"] = safe(f) if f else "absent"
    cls = getattr(uu, "_AutoCheckpointSkip", None)
    if cls is None:
        rec["cls"] = "absent"
        return
    orig_install = cls.__dict__["install"].__func__

    def install(c, model, *a, **k):
        out = orig_install(c, model, *a, **k)
        rec["installs"].append({"quiet": k.get("quiet", a[0] if a else False), "installed": out is not None})
        if out is not None:
            _GCSKIP_LIVE.append(out)
        return out
    cls.install = classmethod(install)
    orig_remove = cls.remove

    def remove(self, *a, **k):
        try:
            if len(rec.setdefault("removes", [])) < 20:
                import traceback as _tb
                fr = [f"{f.name}:{f.lineno}" for f in _tb.extract_stack(limit = 4)[:-1]]
                rec["removes"].append({"started": getattr(self, "started", None) is not None, "layer_bytes": getattr(self, "layer_bytes", None),
                                       "no_grad_forward": getattr(self, "no_grad_forward", None), "from": fr})
        except Exception as e:  # noqa: BLE001
            rec["remove_record_error"] = repr(e)[:200]
        return orig_remove(self, *a, **k)
    cls.remove = remove
    orig_plan = cls.plan

    def plan(self, device):
        out = orig_plan(self, device)
        rec["plans"].append({"kept": len(getattr(self, "kept", None) or []), "layers": len(getattr(self, "layers", []) or []),
                             "quiet": getattr(self, "quiet", None)})
        return out
    cls.plan = plan
    if "_apply" in cls.__dict__:
        orig_apply = cls._apply

        def _apply(self, count, *a, **k):
            if len(rec["applies"]) < 40:
                rec["applies"].append(count)
            return orig_apply(self, count, *a, **k)
        cls._apply = _apply


def _gcskip_kept(c):
    g = (c or {}).get("gcskip") or {}
    return max([p.get("kept") or 0 for p in g.get("plans") or []] + [x or 0 for x in g.get("applies") or [] if isinstance(x, int)] + [0])


def cell_gcfit():
    """unsloth #19766 on gfx1151: tiny Qwen3 LoRA, manual AdamW loop, gradient checkpointing "unsloth". With
    UNSLOTH_GC_KEEP_LAYERS unset AFTER installs the quiet auto planner (one process, torch.cuda available on ROCm,
    no vLLM): kept layers recorded, gc calls drop by the kept count. _gk0 = opt-out, same as BEFORE."""
    from unsloth import FastLanguageModel
    cell_causal(FastLanguageModel, MODELS["gcdef_qwen3"])
    res["gc_kept_max"] = _gcskip_kept(res)


def cell_loraround():
    """unsloth #19764: one bf16 projection on the GPU, LoRA term well below half a bf16 step of the base output.
    kept = share of the exact fp64 LoRA delta that survives in the output. BEFORE: only the default order exists.
    AFTER: default order (outside RL, must equal BEFORE bitwise) and the vllm_lora_rounding() order (base then
    LoRA, as vLLM's rollout does); LORA_FUSED_PASSES restored after the context."""
    import hashlib
    import torch
    versions()
    from unsloth.kernels import utils as ku
    stage("run")
    dev = "cuda"
    g = torch.Generator(device = "cpu").manual_seed(3407)
    X = torch.randn(64, 256, generator = g).bfloat16()
    W = (torch.randn(384, 256, generator = g) * 0.03).bfloat16()
    A = (torch.randn(8, 256, generator = g) * 0.05).bfloat16()
    B = (torch.randn(384, 8, generator = g) * 5e-5).bfloat16()
    s_ = 2.0
    delta = X.double() @ (s_ * (B.double() @ A.double())).T
    Xd, Wd, Ad, Bd = (t.to(dev) for t in (X, W, A, B))
    base = (Xd @ Wd.T).cpu()

    def kept(y):
        got = y.double().cpu() - base.double()
        return float((got * delta).sum() / (delta * delta).sum())

    def sha(y):
        return hashlib.sha256(y.float().cpu().numpy().tobytes()).hexdigest()[:16]
    rollout = (Xd @ Wd.T).float() + (Xd.float() @ Ad.float().T) @ (Bd.float() * s_).T
    rollout = rollout.to(torch.bfloat16)
    res["lora_fused_passes_initial"] = getattr(ku, "LORA_FUSED_PASSES", "absent")
    res["lora_fused_passes_env"] = os.environ.get("UNSLOTH_LORA_FUSED_PASSES")
    y_def = ku.matmul_lora(Xd, Wd, None, Ad, Bd, s_)
    res["kept_default"], res["sha_default"] = kept(y_def), sha(y_def)
    res["kept_rollout"], res["sha_rollout"] = kept(rollout), sha(rollout)
    ctx = getattr(ku, "vllm_lora_rounding", None)
    res["has_vllm_lora_rounding"] = ctx is not None
    if ctx is not None:
        with ctx() as off:
            res["ctx_yield_off"] = off
            res["lora_fused_passes_inside"] = ku.LORA_FUSED_PASSES
            y_v = ku.matmul_lora(Xd, Wd, None, Ad, Bd, s_)
        res["lora_fused_passes_after"] = ku.LORA_FUSED_PASSES
        res["kept_vllm_order"], res["sha_vllm_order"] = kept(y_v), sha(y_v)
        res["vllm_order_eq_rollout"] = bool(torch.equal(y_v, rollout))
        res["vllm_order_gap_vs_rollout"] = abs(res["kept_vllm_order"] - res["kept_rollout"])
    try:  # the GRPO trainer wrap exists at AFTER only
        from unsloth.models import rl as _rl
        res["has_grpo_wrap"] = hasattr(_rl, "_wrap_grpo_vllm_lora_rounding")
    except Exception as e:  # noqa: BLE001
        res["has_grpo_wrap"] = repr(e)[:200]
    res["grad_norms"] = [res["sha_default"]]
    finish_losses([res["kept_default"]])


def cell_cputhr():
    """zoo #2839: fit_cpu_threads() in this process (env cleared of UNSLOTH_CPU_THREADS / OMP / MKL), then with
    cpu_compute_cores faked to 32 and torch at 32 threads: BEFORE keeps 32, AFTER caps at 16. The real call must
    agree base vs head when the host has <= 16 physical cores (the runner: 16). A CPU linear fwd + bwd at the
    fitted count gives the cell a finite number (not compared across thread counts)."""
    import torch
    versions()
    for k in ("UNSLOTH_CPU_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        res.setdefault("env_cleared", {})[k] = os.environ.pop(k, None)
    from unsloth_zoo.cpu import runtime as rt
    res["thread_cap"] = getattr(rt, "_DEFAULT_THREAD_CAP", "absent")
    res["cpu_count"] = os.cpu_count()
    res["cores"] = safe(rt.cpu_compute_cores)
    t0 = torch.get_num_threads()
    res["torch_threads_initial"] = t0
    stage("real")
    rt._THREADS_FITTED = None
    res["fit_real"] = list(rt.fit_cpu_threads())
    stage("fake32")
    real_cores = rt.cpu_compute_cores
    try:
        rt.cpu_compute_cores = lambda: 32
        torch.set_num_threads(32)
        rt._THREADS_FITTED = None
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.pop(k, None)  # _pin_omp_env of the real call
        res["fit_fake32"] = list(rt.fit_cpu_threads())
    finally:
        rt.cpu_compute_cores = real_cores
    res["fake32_threads"] = res["fit_fake32"][0]
    g = torch.Generator(device = "cpu").manual_seed(0)
    w = (torch.randn(512, 512, generator = g) * 0.05).requires_grad_(True)
    x = torch.randn(64, 512, generator = g)
    l = torch.nn.functional.silu(x @ w).pow(2).mean()
    l.backward()
    torch.set_num_threads(t0)
    finish_losses([float(l.detach())])


def cell_moe_auto():
    """zoo #2840: UNSLOTH_MOE_BACKEND unset; the zoo picks the backend (AFTER adds the training-shaped
    grouped_mm probe: fwd + dX + dW vs per-expert matmuls, Triton / loop fallback when torch refuses)."""
    from unsloth import FastLanguageModel
    res["moe_backend_env"] = os.environ.get("UNSLOTH_MOE_BACKEND")
    cell_causal(FastLanguageModel, MODELS["moe"])
    _moe_probe_state()


def _moe_probe_state():
    import torch
    from unsloth_zoo.temporary_patches import moe_utils as mu
    res["moe_backend"] = safe(mu.select_moe_backend)
    st = {}
    for k in ("_TORCH_GROUPED_MM_AVAILABLE", "_TORCH_GROUPED_MM_SUPPORTED", "_TRANSPOSED_VIEW_GROUPED_MM_SAFE",
              "_GROUPED_MM_TRAINING_PROBE_FAILURE", "_GROUPED_MM_TRITON_STANDIN", "_GROUPED_MM_RUNTIME_REFUSALS",
              "_GROUPED_MM_RUNTIME_LATCHED", "_GROUPED_MM_SURVIVES"):
        st[k] = getattr(mu, k, "absent")
    res["moe_probe_state"] = st
    # zoo #2840 diagnostic: torch._grouped_mm vs per-expert matmuls on this card, integer operands (exact in bf16),
    # forward / dX / dW max abs error per case: with an empty expert (the probe's counts), without, fp16 too.
    diag = {}
    dev = torch.device("cuda", torch.cuda.current_device())
    for name, counts, dt in (("probe_bf16", (8, 0, 5, 19), torch.bfloat16), ("noempty_bf16", (8, 1, 5, 18), torch.bfloat16),
                             ("probe_fp16", (8, 0, 5, 19), torch.float16), ("one_bf16", (32,), torch.bfloat16),
                             ("aligned_bf16", (16, 16, 16, 16), torch.bfloat16)):
        try:
            gen = torch.Generator(device = "cpu").manual_seed(0)
            E, M, K, N = len(counts), sum(counts), 32, 48
            x, w, dy = (torch.randint(-2, 3, sh, generator = gen).double() for sh in ((M, K), (E, K, N), (M, N)))
            ends = torch.tensor(counts).cumsum(0).tolist()
            xd = x.to(dev, dt).requires_grad_()
            wd = w.to(dev, dt).requires_grad_()
            offs = torch.tensor(ends, device = dev, dtype = torch.int32)
            y = torch._grouped_mm(xd, wd, offs = offs)
            dx, dw = torch.autograd.grad(y, (xd, wd), dy.to(dev, dt))
            spans = list(zip([0] + ends[:-1], ends))
            ry = torch.cat([x[a:b] @ w[g] for g, (a, b) in enumerate(spans)])
            rdx = torch.cat([dy[a:b] @ w[g].T for g, (a, b) in enumerate(spans)])
            rdw = torch.stack([x[a:b].T @ dy[a:b] for a, b in spans])
            e_y = (y.detach().double().cpu() - ry).abs()
            bad_rows = sorted({int(r) for r in (e_y.sum(-1) > 0).nonzero().flatten().tolist()})[:40]
            diag[name] = {"y": float(e_y.max()), "dX": float((dx.double().cpu() - rdx).abs().max()),
                          "dW": float((dw.double().cpu() - rdw).abs().max()), "bad_rows_y": bad_rows,
                          "dW_bad_experts": [g for g in range(E) if float((dw[g].double().cpu() - rdw[g]).abs().max()) > 0]}
        except Exception as e:  # noqa: BLE001
            diag[name] = f"ERR {type(e).__name__}: {e}"[:240]
    res["grouped_mm_diag"] = diag
    f = getattr(mu, "_grouped_mm_trains_on", None)
    res["grouped_mm_trains_on"] = ("ok" if (r := safe(lambda: f(torch.device("cuda", torch.cuda.current_device())))) is None else r) if f else "absent"


def cell_moe_g18():
    cell_moe()
    _moe_probe_state()


def cell_rocmgate():
    """zoo #2841: ROCm checks via is_rocm_torch. Records torch.version.hip, is_rocm_torch, the GRPO fp32 lm_head
    default (grpo_fp32_lm_head_default with a bf16 head), the truncated-support auto gate, the score-centering head
    projection mode (zoo #2815, AFTER only), the fp32_lm_head_cuda default of the chunked GRPO scorers, and the
    chunked GRPO logprobs of a bf16 head on the GPU (dtype, sha, max abs vs an fp64 reference)."""
    import hashlib
    import inspect
    import torch
    versions()
    from unsloth_zoo import rl_replacements as rr
    rb = safe(lambda: __import__("unsloth_zoo.rocm_build", fromlist = ["is_rocm_torch"]))
    res["torch_version_hip"] = torch.version.hip
    res["is_rocm_torch"] = safe(lambda: rb.is_rocm_torch(torch)) if not isinstance(rb, str) else rb
    dev = "cuda"
    g = torch.Generator(device = "cpu").manual_seed(0)
    head = (torch.randn(512, 64, generator = g) * 0.2).to(dev, torch.bfloat16)
    hid = torch.randn(2, 33, 64, generator = g).to(dev, torch.bfloat16)
    idx = torch.randint(0, 512, (2, 33), generator = g).to(dev)
    res["grpo_fp32_lm_head_default"] = safe(lambda: rr.grpo_fp32_lm_head_default(head))
    res["grpo_fp32_lm_head_default_none"] = safe(lambda: rr.grpo_fp32_lm_head_default())
    res["truncated_support_auto"] = safe(rr._grpo_truncated_support_auto_platform) if hasattr(rr, "_grpo_truncated_support_auto_platform") else "absent"
    for fn in ("chunked_hidden_states_selective_log_softmax", "chunked_hidden_states_selective_log_softmax_recompute"):
        f = getattr(rr, fn, None)
        try:
            res[f"{fn}.fp32_lm_head_cuda"] = inspect.signature(f).parameters["fp32_lm_head_cuda"].default if f else "absent"
        except Exception as e:  # noqa: BLE001
            res[f"{fn}.fp32_lm_head_cuda"] = repr(e)[:120]
    try:
        import unsloth_zoo.score_centering as sc
        mode, lh, _ = sc._head_projection(head, None)
        res["score_centering_mode"] = mode
        res["score_centering_head_dtype"] = str(lh.dtype)
    except ImportError:
        res["score_centering_mode"] = "absent"
    except Exception as e:  # noqa: BLE001
        res["score_centering_mode"] = f"ERR {type(e).__name__}: {e}"[:200]
    stage("logprobs")
    ref = torch.log_softmax(hid.double() @ head.double().T, -1).gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    out = rr.chunked_hidden_states_selective_log_softmax(hid, head, idx, chunks = 2)
    res["logprob_dtype"] = str(out.dtype)
    res["logprob_sha"] = hashlib.sha256(out.float().cpu().numpy().tobytes()).hexdigest()[:16]
    res["logprob_maxabs_vs_fp64"] = float((out.double() - ref).abs().max())
    res["grad_norms"] = [res["logprob_sha"]]
    finish_losses([float(out.double().sum())])


CELLS.update({"gcfit": cell_gcfit, "gcfit_gk0": cell_gcfit, "flm16_gk0": lambda: cell_flm(False),
              "loraround": cell_loraround, "cputhr": cell_cputhr, "moe": cell_moe_g18, "moe_auto": cell_moe_auto,
              "rocmgate": cell_rocmgate})


def _moe_globals():
    try:
        import sys as _s
        mu = _s.modules.get("unsloth_zoo.temporary_patches.moe_utils")
        if mu is None:
            return "moe_utils not imported"
        return {k: getattr(mu, k, "absent") for k in ("_TORCH_GROUPED_MM_SUPPORTED", "_GROUPED_MM_SURVIVES",
                "_GROUPED_MM_TRAINING_PROBE_FAILURE", "_SELECTED_MOE_BACKEND", "_TRANSPOSED_VIEW_GROUPED_MM_SAFE")}
    except Exception as e:  # noqa: BLE001
        return repr(e)[:200]


def cell_moeimp():
    t0 = time.time()
    cell_moe_auto()
    res["load_train_s"] = round(time.time() - t0, 1)
    res["probe_after_load"] = _moe_globals()


CELLS.update({"moeimp": cell_moeimp})


def _tiny_qwen3_8l():
    """The 8-layer seeded tiny Qwen3 of cell_bswap (built once next to --out)."""
    import torch
    import transformers
    d = os.path.join(os.path.dirname(os.path.abspath(args.out)), "tiny_qwen3_8l")
    if not os.path.isfile(os.path.join(d, "config.json")):
        cfg = transformers.AutoConfig.from_pretrained(MODELS["bswap"])
        cfg.num_hidden_layers = 8
        if getattr(cfg, "layer_types", None):
            cfg.layer_types = [cfg.layer_types[0]] * 8
        torch.manual_seed(0)
        m = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype = torch.bfloat16)
        tmp = f"{d}.tmp{os.getpid()}"
        m.save_pretrained(tmp)
        transformers.AutoTokenizer.from_pretrained(MODELS["bswap"]).save_pretrained(tmp)
        del m
        try:
            os.rename(tmp, d)
        except OSError:
            pass
    res["model_dir"] = d
    return d


def _params_sha(model):
    import hashlib
    h = hashlib.sha256()
    for n, p in sorted(model.named_parameters(), key = lambda t: t[0]):
        if p.requires_grad:
            h.update(n.encode())
            h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:24]


def cell_lmga():
    """unsloth #19808 / #19940 + zoo #2854 / #2893 / #2894: layer-major gradient accumulation under offload_layers.
    8-layer tiny Qwen3, FastModel LoRA (dropout 0), get_peft_model(offload_layers = 2) (the user path: a zoo
    BlockSwap on the decoder list), transformers.Trainer (patched by Unsloth at load) GA 3, 3 steps, lr 5e-3, seed 0.
    lmga: UNSLOTH_OFFLOAD_LAYER_MAJOR=1; lmga_off: "0". Records layer_major_stats (windows / micro_batches / aborts),
    layer_major_ineligible + the per-step blocker, Unsloth's printed offload_layers lines, losses, trained LoRA sha
    (grad_norms). Head: lmga windows > 0 and losses + sha bitwise equal to lmga_off."""
    import contextlib
    import io
    import torch
    import transformers
    from unsloth import FastModel
    versions()
    res["env_layer_major"] = os.environ.get("UNSLOTH_OFFLOAD_LAYER_MAJOR")
    stage("build")
    d = _tiny_qwen3_8l()
    stage("load")
    model, tok = FastModel.from_pretrained(d, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    buf = io.StringIO()
    kw = dict(r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none", finetune_vision_layers = False,
              finetune_language_layers = True, finetune_attention_modules = True, finetune_mlp_modules = True,
              use_gradient_checkpointing = "unsloth", random_state = 0)
    try:
        with contextlib.redirect_stdout(buf):
            model = FastModel.get_peft_model(model, offload_layers = 2, **kw)
        res["offload_via"] = "get_peft_model(offload_layers = 2)"
    except TypeError as e:
        res["offload_via"] = f"get_peft_model refused offload_layers ({e})"[:200]
        model = FastModel.get_peft_model(model, **kw)
    try:
        lm = __import__("unsloth.models._layer_major_ga", fromlist = ["x"])
    except Exception as e:  # noqa: BLE001
        lm = None
        res["layer_major_module"] = f"absent ({type(e).__name__})"
    try:
        eng = __import__("unsloth_zoo.block_swap_layer_major", fromlist = ["x"])
        eng.layer_major_stats(reset = True)
    except Exception as e:  # noqa: BLE001
        eng = None
        res["layer_major_engine"] = f"absent ({type(e).__name__})"
    sw = None
    for m in model.modules():
        if isinstance(m, torch.nn.ModuleList) and m.__dict__.get("_unsloth_block_swap") is not None:
            sw = m.__dict__["_unsloth_block_swap"]
    if sw is None:  # no user path at this arm: install the zoo BlockSwap directly (as cell_bswap)
        from unsloth_zoo import block_swap as bsm
        with contextlib.redirect_stdout(buf):
            sw = bsm.BlockSwap(bsm.find_decoder_layers(model), 2, model = model)
        res["offload_via"] = str(res.get("offload_via")) + " + direct zoo BlockSwap(2)"
    res["swap_indices"] = sorted(getattr(sw, "indices", []) or [])
    res["swap_total"] = getattr(sw, "total", None)
    res["swap_has_hold"] = hasattr(sw, "hold")
    res["trainer_patched"] = bool(getattr(transformers.Trainer.training_step, "_unsloth_layer_major", False))
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    words = (DOCS[0] + " " + DOCS[1]).split()
    rows = [" ".join(words[(i * 3) % len(words):] + words[: (i * 3) % len(words)]) for i in range(24)]
    enc = tt(rows, padding = "max_length", truncation = True, max_length = 48, return_tensors = "pt")

    class _Rows(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            ids, am = enc["input_ids"][i], enc["attention_mask"][i]
            lab = ids.clone()
            lab[am == 0] = -100
            return {"input_ids": ids, "attention_mask": am, "labels": lab}
    targs = _cfg(transformers.TrainingArguments, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_" + args.cell),
                 per_device_train_batch_size = 2, gradient_accumulation_steps = 3, max_steps = 3, learning_rate = 5e-3,
                 logging_steps = 1, report_to = "none", save_strategy = "no", seed = 0, data_seed = 0, dataloader_num_workers = 0,
                 optim = "adamw_torch", lr_scheduler_type = "constant", warmup_steps = 0, bf16 = True, disable_tqdm = True,
                 remove_unused_columns = False)
    trainer = transformers.Trainer(model = model, args = targs, train_dataset = _Rows())
    res["trainer_class"] = type(trainer).__name__
    if lm is not None:
        layers, swapper = lm._block_swap_layers(trainer.model)
        res["layer_major_ineligible"] = safe(lambda: lm.layer_major_ineligible(trainer, trainer.model, layers, swapper)) if swapper is not None else "no block swap found"
        res["window_blocker"] = safe(lambda: lm._window_blocker(trainer, trainer.model, layers)) if layers is not None else None
        res["layer_major_mode"] = safe(lm._mode)
    else:
        res["layer_major_ineligible"] = "absent"
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    with contextlib.redirect_stdout(buf):
        trainer.train()
    peak()
    out = buf.getvalue()
    print(out)
    res["offload_messages"] = [ln.strip()[:300] for ln in out.splitlines() if "offload_layers" in ln or "layer-major" in ln or "layer by layer" in ln][:12]
    res["layer_major_stats"] = dict(eng.layer_major_stats()) if eng is not None else "absent"
    st = res["layer_major_stats"]
    res["lm_windows"] = st.get("windows") if isinstance(st, dict) else "absent"
    res["lm_aborts"] = st.get("aborts") if isinstance(st, dict) else "absent"
    res["lm_last_abort"] = st.get("last_abort") if isinstance(st, dict) else "absent"
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["weight_sha"] = _params_sha(model)
    res["grad_norms"] = [res["weight_sha"]]
    res["hf_grad_norms"] = [h.get("grad_norm") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])


class _OOMOnce:
    """Replace module.attr with a wrapper that raises one torch.OutOfMemoryError on the first call, counting calls."""

    def __init__(self, module, attr, fail = 1):
        self.module, self.attr, self.fail = module, attr, fail
        self.calls = 0
        self.errors = 0
        self.real = getattr(module, attr)

    def __enter__(self):
        import torch
        real = self.real

        def wrapper(*a, **k):
            self.calls += 1
            if self.calls <= self.fail:
                raise torch.OutOfMemoryError("HIP out of memory. Tried to allocate 2.00 MiB (injected by the gate)")
            try:
                return real(*a, **k)
            except Exception:
                self.errors += 1
                raise
        setattr(self.module, self.attr, wrapper)
        return self

    def __exit__(self, *exc):
        setattr(self.module, self.attr, self.real)
        return False


def _verdict(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return getattr(v, "__name__", None) or type(v).__name__


def _oom_probe(name, reset, call, cached, module, attr):
    """One probe: reset its cache, call it with one injected OOM in module.attr, read the cache, call it again
    (counting op calls: 0 = answered from a latched verdict)."""
    rec = {}
    try:
        reset()
        with _OOMOnce(module, attr) as inj:
            rec["verdict_after_oom"] = _verdict(call())
            rec["oom_raised"] = inj.calls >= 1
            rec["ops_first_call"] = inj.calls
        rec["cached_after_oom"] = _verdict(cached())
        with _OOMOnce(module, attr, fail = 0) as cnt:
            rec["verdict_after_retry"] = _verdict(call())
            rec["ops_on_retry"] = cnt.calls
            rec["retry_op_errors"] = cnt.errors  # the real op refused on retry (no kernel here): no verdict is fine
        rec["cached_after_retry"] = _verdict(cached())
        rec["latched"] = rec["oom_raised"] and rec["ops_on_retry"] == 0
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:400]
        rec["traceback"] = traceback.format_exc()[-1200:]
    res.setdefault("probes", {})[name] = rec
    dump()
    return rec


def cell_oomprobe():
    """unsloth #19931 (fp8.py row-wise backend + fp32-out probes, ROCm Triton probe), zoo #2889 (moe_utils and
    moe_grouped_modulelist grouped_mm probes), unsloth #19951 (remote MoE eval shim grouped GEMM probe), plus
    fp8_lora.rowwise_supported (#19900). Per probe: one injected torch.OutOfMemoryError in the op it calls, cached
    verdict, then a clean retry and how many op calls it made. BEFORE latches (retry makes 0 op calls), AFTER
    records no verdict and the retry probes for real. Non-HIP hosts spoof _is_hip_build for the Triton probe only."""
    import torch
    versions()
    dev = torch.device("cuda", torch.cuda.current_device())
    idx = dev.index
    stage("fp8")
    from unsloth.kernels import fp8 as F8
    res["fp8_rowwise_env"] = getattr(F8, "_FP8_ROWWISE_BACKEND_ENV", "absent")
    res["fp8_has_fbgemm"] = safe(F8._has_fbgemm_rowwise) if hasattr(F8, "_has_fbgemm_rowwise") else "absent"
    real_fb = getattr(F8, "_has_fbgemm_rowwise", None)
    if real_fb is not None:
        F8._has_fbgemm_rowwise = lambda: False  # the _scaled_mm route is the one injected
    if hasattr(F8, "_FP8_ROWWISE_BACKEND_ENV"):
        F8._FP8_ROWWISE_BACKEND_ENV = ""

    def lru_state(fn, store_name):
        store = getattr(F8, store_name, None)
        if isinstance(store, dict):
            return store.get(dev, "none")
        info = getattr(fn, "cache_info", None)
        if info is None:
            return "absent"
        return "none" if info().currsize == 0 else f"lru cached ({info().currsize})"
    try:
        _oom_probe("fp8_rowwise_backend", lambda: F8._probe_fp8_rowwise_backend.cache_clear(),
                   lambda: F8._probe_fp8_rowwise_backend(dev), lambda: lru_state(F8._probe_fp8_rowwise_backend, "_FP8_ROWWISE_BACKEND_BY_DEVICE"),
                   torch, "_scaled_mm")
        _oom_probe("fp8_scaled_mm_f32_out", lambda: F8._probe_scaled_mm_float32_out.cache_clear(),
                   lambda: F8._probe_scaled_mm_float32_out(dev), lambda: lru_state(F8._probe_scaled_mm_float32_out, "_SCALED_MM_FLOAT32_OUT_BY_DEVICE"),
                   torch, "_scaled_mm")
    finally:
        if real_fb is not None:
            F8._has_fbgemm_rowwise = real_fb
    stage("fp8_lora")
    try:
        from unsloth.kernels import fp8_lora as FL

        def fl_reset():
            FL._ROWWISE_PROBED.pop(dev, None)
            FL._ROWWISE_UNSUPPORTED.discard(dev)
        _oom_probe("fp8_lora_rowwise", fl_reset, lambda: FL.rowwise_supported(dev),
                   lambda: ("unsupported" if dev in FL._ROWWISE_UNSUPPORTED else FL._ROWWISE_PROBED.get(dev, "none")),
                   torch, "_scaled_mm")
    except Exception as e:  # noqa: BLE001
        res.setdefault("probes", {})["fp8_lora_rowwise"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    stage("triton")
    import unsloth.models._utils as U
    import unsloth.models._triton_probe_kernel as TK
    res["hip_build"] = safe(U._is_hip_build) if hasattr(U, "_is_hip_build") else "absent"
    real_hip = getattr(U, "_is_hip_build", None)
    res["triton_hip_spoofed"] = res["hip_build"] is not True
    if res["triton_hip_spoofed"] and real_hip is not None:
        U._is_hip_build = lambda: True
    real_kernel = TK._add_one
    import types as _types
    holder = _types.SimpleNamespace(launch = lambda grid, *a, **k: real_kernel[grid](*a, **k))

    class _Proxy:
        """The probe's kernel: kernel[grid](...) -> holder.launch (the injection point, one Triton launch)."""

        def __getitem__(self, grid):
            return lambda *a, **k: holder.launch(grid, *a, **k)
    try:
        TK._add_one = _Proxy()
        _oom_probe("rocm_triton", lambda: U._TRITON_RUNS_ON_DEVICE.pop(idx, None), lambda: U.triton_runs_on_device(idx),
                   lambda: U._TRITON_RUNS_ON_DEVICE.get(idx, "none"), holder, "launch")
    finally:
        TK._add_one = real_kernel
        if real_hip is not None:
            U._is_hip_build = real_hip
    stage("zoo_moe")
    from unsloth_zoo.temporary_patches import moe_utils as MU

    def mu_reset():
        for k in ("_TORCH_GROUPED_MM_SUPPORTED", "_TRANSPOSED_VIEW_GROUPED_MM_SAFE", "_SELECTED_MOE_BACKEND"):
            if hasattr(MU, k):
                setattr(MU, k, None)
        for k in ("_TORCH_GROUPED_MM_SUPPORTED_BY_KIND", "_TRANSPOSED_VIEW_SAFE_BY_KIND"):
            if isinstance(getattr(MU, k, None), dict):
                getattr(MU, k).clear()
        if getattr(MU, "_TORCH_GROUPED_MM_AVAILABLE", None) is not None:
            MU._TORCH_GROUPED_MM_AVAILABLE = hasattr(torch, "_grouped_mm")

    def mu_state():
        by = getattr(MU, "_TORCH_GROUPED_MM_SUPPORTED_BY_KIND", None)
        by = dict(by) if isinstance(by, dict) else {}
        if MU._TORCH_GROUPED_MM_SUPPORTED is None and not by:
            return "none"
        return f"{MU._TORCH_GROUPED_MM_SUPPORTED} by_kind {by}"
    res["grouped_mm_survives"] = getattr(MU, "_GROUPED_MM_SURVIVES", "absent")
    _oom_probe("zoo_moe_utils", mu_reset, MU._check_torch_grouped_mm_supported, mu_state, torch, "_grouped_mm")
    from unsloth_zoo.temporary_patches import moe_grouped_modulelist as ML

    def ml_reset():
        mu_reset()
        ML._GROUPED_MM_SUPPORTED = None
    _oom_probe("zoo_modulelist", ml_reset, ML._grouped_mm_supported, lambda: ML._GROUPED_MM_SUPPORTED, torch, "_grouped_mm")
    stage("remote_moe")
    from unsloth.models import remote_moe_shims as R
    torch.manual_seed(0)
    block = torch.nn.Module()
    block.experts = torch.nn.ModuleList()
    for _ in range(2):
        ex = torch.nn.Module()
        for nm in ("gate_proj", "up_proj", "down_proj"):
            setattr(ex, nm, torch.nn.Linear(16, 16, bias = False).to(dev, torch.bfloat16))
        ex.act_fn = torch.nn.functional.silu
        block.experts.append(ex)
    res["remote_candidates"] = safe(lambda: [f.__name__ for f in R._grouped_mm_candidates(block.experts[0].gate_proj.weight)])

    def rm_state():
        if "_unsloth_grouped_experts" not in block.__dict__:
            return "none"
        v = block.__dict__["_unsloth_grouped_experts"]
        return "loop (None)" if v is None else _verdict(v[-1])

    def rm_call():
        out = R._grouped_experts(block)
        return "loop (None)" if out is None else _verdict(out[-1])
    _oom_probe("remote_moe_shim", lambda: block.__dict__.pop("_unsloth_grouped_experts", None), rm_call, rm_state, torch, "_grouped_mm")
    pr = res.get("probes", {})
    res["latched"] = {k: v.get("latched") for k, v in pr.items()}
    res["probe_errors"] = {k: v["error"][:200] for k, v in pr.items() if v.get("error")}
    stage("fwd")
    g = torch.Generator(device = "cpu").manual_seed(0)
    w = (torch.randn(64, 64, generator = g) * 0.1).to(dev).requires_grad_(True)
    x = torch.randn(8, 64, generator = g).to(dev)
    loss = torch.nn.functional.silu(x @ w).pow(2).mean()
    loss.backward()
    finish_losses([float(loss.detach())])


def cell_grpo_sc():
    """zoo #2898: score centering keeps GRPO sequence packing on. No vLLM on the runner, so a GRPOTrainer run never
    reaches the centering lookup (grpo_accumulated_loss gates it on trainer.use_vllm). This cell calls the zoo's
    grpo_accumulated_loss directly on the GPU (as tests/test_grpo_score_centering_packed.py does on CPU) with the
    real tiny Qwen3 LoRA (FastLanguageModel), the real UnslothEfficientGRPO loss, loss_type="reinforce",
    UNSLOTH_GRPO_SCORE_CENTERING=8, and sampler top-k heads registered through the zoo's record_rollout_topk from
    the model's own log-probs (seeded jitter = sampler mismatch). 4 rows: left-padded prompts of 3 lengths,
    right-padded completions of 4 lengths. 3 AdamW steps. Records packed forwards (model calls with
    packed_seq_lengths), centering-term calls (non-None), score_centering_stats, packing flags, losses, LoRA sha.
    BEFORE: packing skipped when centering is on (0 packed forwards); AFTER: packed."""
    import collections
    import types
    import torch
    from unsloth import FastLanguageModel
    versions()
    res["env_sc"] = {k: os.environ.get(k) for k in ("UNSLOTH_GRPO_SCORE_CENTERING", "UNSLOTH_RETURN_HIDDEN_STATES",
                                                    "UNSLOTH_GRPO_SEQ_PACKING", "UNSLOTH_GRPO_PREFIX_GROUPER")}
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["grpo_txt"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    import unsloth_zoo.rl_replacements as RL
    import unsloth_zoo.score_centering as SC
    SC.reset_score_centering()
    try:
        import unsloth_zoo.fused_losses.fused_grpo as FG
        res["grpo_fwd_grad"] = getattr(FG, "GRPO_FWD_GRAD", "absent")
    except Exception as e:  # noqa: BLE001
        res["grpo_fwd_grad"] = f"ERR {type(e).__name__}"
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    pad = tt.pad_token_id
    dev = model.get_input_embeddings().weight.device
    K = SC.score_centering_top_k()
    res["sc_k"] = K
    prompts = [tt(t, add_special_tokens = False)["input_ids"] for t in (DOCS[0], DOCS[1][:30], DOCS[0][:18], DOCS[1])]
    g = torch.Generator(device = "cpu").manual_seed(7)
    clens, W = [6, 8, 3, 7], 8
    comps = [torch.randint(1000, 5000, (n,), generator = g).tolist() for n in clens]
    P = max(len(p) for p in prompts)
    input_ids = torch.full((4, P + W), pad, dtype = torch.long)
    for b in range(4):
        input_ids[b, P - len(prompts[b]):P] = torch.tensor(prompts[b])
        input_ids[b, P:P + clens[b]] = torch.tensor(comps[b])
    input_ids = input_ids.to(dev)
    attention_mask = (input_ids != pad).long()
    completion_mask = (input_ids[:, P:] != pad).long()
    res["layout"] = {"prompt_lens": [len(p) for p in prompts], "completion_lens": clens, "P": P, "W": W, "pad": pad}
    stage("record")
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    lm_head = model.get_output_embeddings().weight
    with torch.no_grad():
        model.eval()
        hid = model(input_ids = input_ids, attention_mask = attention_mask).logits
        model.train()
        res["record_forward_shape"] = list(hid.shape)
        logits = hid.float() @ lm_head.float().T if hid.shape[-1] != lm_head.shape[0] else hid.float()
        logp = torch.log_softmax(logits, -1).cpu()
    jit = torch.Generator(device = "cpu").manual_seed(11)
    outs = []
    for b in range(4):
        positions = []
        for j in range(clens[b]):
            lp = logp[b, P + j - 1] + 0.05 * torch.randn(logp.shape[-1], generator = jit)
            top = torch.topk(lp, K)
            positions.append({int(t): types.SimpleNamespace(rank = r + 1, logprob = float(v))
                              for r, (t, v) in enumerate(zip(top.indices.tolist(), top.values.tolist()))})
        outs.append(types.SimpleNamespace(prompt_token_ids = prompts[b],
                                          outputs = [types.SimpleNamespace(token_ids = comps[b], logprobs = positions)]))
    res["recorded_rows"] = SC.record_rollout_topk(outs, K)
    stage("loss")
    cnt = {"forwards": 0, "packed_forwards": 0, "sc_term_calls": 0, "sc_term_nonnull": 0, "sc_reached_loss": 0}
    real_fwd = model.forward

    def counting_forward(*a, **k):
        cnt["forwards"] += 1
        if k.get("packed_seq_lengths") is not None:
            cnt["packed_forwards"] += 1
        return real_fwd(*a, **k)
    model.forward = counting_forward
    real_term = RL.grpo_score_centering_term

    def counting_term(*a, **k):
        cnt["sc_term_calls"] += 1
        out = real_term(*a, **k)
        cnt["sc_term_nonnull"] += out is not None
        return out
    RL.grpo_score_centering_term = counting_term
    real_apply = RL.UnslothEfficientGRPO.apply
    own_apply = "apply" in RL.UnslothEfficientGRPO.__dict__

    def counting_apply(*a):
        if len(a) >= 14 and a[13] is not None:
            cnt["sc_reached_loss"] += 1
        return real_apply(*a)
    RL.UnslothEfficientGRPO.apply = counting_apply
    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(unsloth_grpo_mini_batch = 1, unsloth_logit_chunk_multiplier = 1),
        processing_class = tt, model = model,
        accelerator = types.SimpleNamespace(unwrap_model = lambda m, keep_fp32_wrapper = False: m, scaler = None,
                                            gather = lambda x: x),
        use_vllm = True, _autocast_dtype = torch.bfloat16, beta = 0.0,
        _metrics = {"train": collections.defaultdict(list)})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr = args.lr)
    advantages = torch.linspace(-1, 1, 4, device = dev)
    losses, per_step = [], []
    torch.cuda.reset_peak_memory_stats()
    try:
        for s_ in range(3):
            before = dict(cnt)
            out = RL.grpo_accumulated_loss(trainer, input_ids, attention_mask, W, completion_mask, advantages, None, None,
                                           loss_type = "reinforce", num_items_in_batch = int(completion_mask.sum()))
            loss = out[0] if isinstance(out, (tuple, list)) else out
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(float(loss.detach().float()))
            per_step.append({k: cnt[k] - before[k] for k in cnt})
            res["per_step"] = per_step
            res["losses_so_far"] = losses
            dump()
    finally:
        RL.grpo_score_centering_term = real_term
        if own_apply:
            RL.UnslothEfficientGRPO.apply = real_apply
        else:
            del RL.UnslothEfficientGRPO.apply
        model.forward = real_fwd
    peak()
    res.update(cnt)
    res["packing_engaged"] = cnt["packed_forwards"] > 0
    res["sc_engaged"] = cnt["sc_reached_loss"] > 0
    res["score_centering_stats"] = SC.score_centering_stats()
    res["sc_metrics"] = {k: [float(x) for x in v][:6] for k, v in trainer._metrics["train"].items() if "score_centering" in k}
    res["seq_packing_flags"] = {k: (v if isinstance(v, (bool, int, float, str, type(None))) else repr(v)[:80])
                                for k, v in vars(model).items() if k.startswith("_unsloth_seq_packing")}
    res["weight_sha"] = _params_sha(model)
    res["grad_norms"] = [res["weight_sha"]]
    finish_losses(losses)
    res["decreasing"] = None


def cell_fp8rw():
    """unsloth #19900: fp8_lora.rowwise_supported(cuda device) runs the real tensorwise + row-wise _scaled_mm probe
    on ROCm too (BEFORE: returns True on any HIP build without probing). Records the verdict, the _scaled_mm calls
    it made, the cached state, torch.version.hip, the device name; a tiny fwd + bwd for a finite number."""
    import torch
    versions()
    dev = torch.device("cuda", torch.cuda.current_device())
    res["torch_version_hip"] = torch.version.hip
    res["device_name"] = torch.cuda.get_device_name(dev)
    from unsloth.kernels import fp8_lora as FL
    res["probed_initial"] = {str(k): v for k, v in getattr(FL, "_ROWWISE_PROBED", {}).items()}
    FL._ROWWISE_PROBED.pop(dev, None)
    FL._ROWWISE_UNSUPPORTED.discard(dev)
    errs = []
    with _OOMOnce(torch, "_scaled_mm", fail = 0) as cnt:
        real = cnt.module._scaled_mm

        def spy(*a, **k):
            try:
                return real(*a, **k)
            except Exception as e:  # noqa: BLE001
                errs.append(f"{type(e).__name__}: {e}"[:200])
                raise
        torch._scaled_mm = spy
        res["rowwise_supported"] = safe(lambda: FL.rowwise_supported(dev))
    res["scaled_mm_calls"] = cnt.calls
    res["scaled_mm_errors"] = errs
    res["probe_ran"] = cnt.calls > 0
    res["probed_cached"] = str(FL._ROWWISE_PROBED.get(dev, "none"))
    res["rowwise_unsupported_set"] = dev in FL._ROWWISE_UNSUPPORTED
    with _OOMOnce(torch, "_scaled_mm", fail = 0) as cnt2:
        res["rowwise_supported_again"] = safe(lambda: FL.rowwise_supported(dev))
    res["scaled_mm_calls_again"] = cnt2.calls
    g = torch.Generator(device = "cpu").manual_seed(0)
    w = (torch.randn(64, 64, generator = g) * 0.1).to(dev, torch.bfloat16).requires_grad_(True)
    x = torch.randn(16, 64, generator = g).to(dev, torch.bfloat16)
    loss = (x @ w).float().pow(2).mean()
    loss.backward()
    res["grad_norms"] = [float(w.grad.float().norm())]
    finish_losses([float(loss.detach())])


CELLS.update({"lmga": cell_lmga, "lmga_off": cell_lmga, "oomprobe": cell_oomprobe, "grpo_sc": cell_grpo_sc,
              "fp8rw": cell_fp8rw})


# ---------------------------------------------------------------------------------------------------------------
# Gate 21 cells (2026-11-28): features merged between gate 20 AFTER (unsloth 3f4a7e5fc5 / zoo c2b1a436e9) and
# gate 21 AFTER. Features new at AFTER record "absent" at BEFORE (the criteria then judge the head alone).
# ---------------------------------------------------------------------------------------------------------------


def _src_tests_dir():
    import unsloth
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(unsloth.__file__))), "tests")


def _load_file_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _greedy(model, enc, n = 10):
    import torch
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens = n, do_sample = False, use_cache = True)
    return out[:, enc["input_ids"].shape[1]:].tolist()


def _rows_prompt(tok, dev, rows):
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    tt.padding_side = "left"
    words = (DOCS[0] + " " + DOCS[1]).split()
    prompts = [" ".join(words[(i * 2) % len(words): (i * 2) % len(words) + 3 + i % 5]) or "the" for i in range(rows)]
    enc = tt(prompts, return_tensors = "pt", padding = True)
    tt.padding_side = "right"
    return {k: v.to(dev) for k, v in enc.items()}


def _keep_decisions():
    out = {}
    for m in ("unsloth.models._decode_graphs", "unsloth.models._generic_decode_graphs"):
        mod = sys.modules.get(m)
        out[m.rsplit(".", 1)[-1]] = dict(getattr(mod, "KEEP_DECISIONS", {}) or {}) if mod is not None else "absent"
    gm = sys.modules.get("unsloth.models._generic_decode_graphs")
    out["generic_max_bsz"] = getattr(gm, "MAX_BSZ", "absent") if gm is not None else "absent"
    return out


def cell_decg():
    """unsloth #20017 / #20101 on the FastLanguageModel decode graphs (gfx1151 RL default): 32 left-padded rows,
    greedy, graphs forced (=1) vs eager (=0) before and after one AdamW step; KEEP_DECISIONS; counters."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    dev = model.get_input_embeddings().weight.device
    enc = _rows_prompt(tok, dev, 32)

    def gen(flag):
        os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = flag
        FastLanguageModel.for_inference(model)
        return _greedy(model, enc)
    stage("generate_before")
    e0 = gen("0")
    g0 = gen("1")
    res["counters_after_first_generate"] = module_counters()
    res["graphs_eq_eager_before"] = g0 == e0
    res["rows_differ_before"] = sum(1 for a, b in zip(g0, e0) if a != b)
    stage("train_step")
    FastLanguageModel.for_training(model)
    batch = text_batch(tok, dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 5e-2)
    losses = []
    for _ in range(2):
        out = model(**batch)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
    res["keep_decisions_after_step"] = _keep_decisions()
    stage("generate_after")
    e1 = gen("0")
    g1 = gen("1")
    os.environ.pop("UNSLOTH_DECODE_CUDA_GRAPHS", None)
    res["graphs_eq_eager_after"] = g1 == e1
    res["rows_differ_after"] = sum(1 for a, b in zip(g1, e1) if a != b)
    res["step_changed_tokens"] = e1 != e0
    res["counters_end"] = module_counters()
    res["gen_ok"] = True
    finish_losses(losses)


def cell_decg_fm():
    """FastModel (generic decode graphs, refused on HIP by _Cuda.available): 32 rows greedy generate with the default
    vs UNSLOTH_DECODE_GENERIC_GRAPHS=0, one step, again; generic graph stats + KEEP_DECISIONS (unsloth #20017 / #20101)."""
    import torch
    from unsloth import FastModel
    versions()
    stage("load")
    model, tok = FastModel.from_pretrained(MODELS["bswap"], max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    dev = model.get_input_embeddings().weight.device
    enc = _rows_prompt(tok, dev, 32)
    gm = None
    try:
        gm = __import__("unsloth.models._generic_decode_graphs", fromlist = ["x"])
        res["generic_available"] = safe(gm._Cuda.available)
    except Exception as e:  # noqa: BLE001
        res["generic_module"] = f"absent ({type(e).__name__})"

    def gen(flag):
        if flag is None:
            os.environ.pop("UNSLOTH_DECODE_GENERIC_GRAPHS", None)
        else:
            os.environ["UNSLOTH_DECODE_GENERIC_GRAPHS"] = flag
        FastModel.for_inference(model)
        return _greedy(model, enc)
    stage("generate_before")
    d0 = gen(None)
    e0 = gen("0")
    res["default_eq_eager_before"] = d0 == e0
    res["generic_stats_before"] = safe(lambda: gm.stats(model)) if gm is not None else "absent"
    stage("train_step")
    FastModel.for_training(model)
    batch = text_batch(tok, dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 5e-2)
    losses = []
    for _ in range(2):
        out = model(**batch)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
    res["keep_decisions_after_step"] = _keep_decisions()
    stage("generate_after")
    d1 = gen(None)
    e1 = gen("0")
    os.environ.pop("UNSLOTH_DECODE_GENERIC_GRAPHS", None)
    res["default_eq_eager_after"] = d1 == e1
    res["generic_stats_after"] = safe(lambda: gm.stats(model)) if gm is not None else "absent"
    res["gen_ok"] = True
    finish_losses(losses)


def cell_otf():
    """unsloth #19991: FastLanguageModel load_in_4bit = 'nvfp4' / 'mxfp4' on a tiny 2-layer Qwen3 (the PR's own
    tests/_onthefly_fp4_case.py build + run_case, 3 LoRA steps + generate + save). A clean refusal (an exception
    whose message names Unsloth) is recorded as refused; anything else is an error."""
    versions()
    mode = "nvfp4" if args.cell == "otf_nvfp4" else "mxfp4"
    path = os.path.join(_src_tests_dir(), "_onthefly_fp4_case.py")
    res["case_file"] = path if os.path.isfile(path) else "absent"
    try:
        __import__("unsloth.models.onthefly_quant", fromlist = ["x"])
        res["onthefly_module"] = "present"
    except Exception as e:  # noqa: BLE001
        res["onthefly_module"] = f"absent ({type(e).__name__})"
        raise
    case = _load_file_module("_g21_onthefly_case", path)
    work = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"otf_{mode}")
    os.makedirs(work, exist_ok = True)
    d = os.path.join(work, "tiny_qwen3")
    stage("build")
    if not os.path.isfile(os.path.join(d, "config.json")):
        case.build(d)
    stage("train")
    try:
        rep = case.run_case(d, "FastLanguageModel", mode, work, steps = 3)
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        res["refusal"] = msg[:600]
        res["refused"] = "Unsloth" in msg
        res["traceback"] = traceback.format_exc()[-2000:]
        if not res["refused"]:
            raise
        res["stage"] = "refused"
        res["finite"] = None
        return
    res["report"] = {k: v for k, v in rep.items() if k not in ("losses", "grad_norms")}
    res["grad_norms"] = rep.get("grad_norms")
    res["refused"] = False
    peak()
    finish_losses(rep.get("losses") or [])


def cell_int8env():
    """unsloth #19965: UNSLOTH_LORA_BASE_INT8=1 on a 16-bit LoRA load: on ROCm int8_lora_supported refuses, so the
    load prints why and trains as loaded. Records the message, the reason, the fp8_lora marker, 3 losses."""
    import contextlib
    import io
    import torch
    from unsloth import FastLanguageModel
    versions()
    try:
        F = __import__("unsloth.models.float8_training", fromlist = ["x"])
        res["int8_unavailable"] = safe(F.int8_lora_unavailable) if hasattr(F, "int8_lora_unavailable") else "absent"
        res["int8_requested"] = safe(F.int8_lora_requested) if hasattr(F, "int8_lora_requested") else "absent"
    except Exception as e:  # noqa: BLE001
        res["int8_unavailable"] = f"ERR {e}"[:200]
    stage("load")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                       load_in_4bit = False)
    out = buf.getvalue()
    print(out)
    res["int8_messages"] = [ln.strip()[:300] for ln in out.splitlines() if "INT8" in ln or "int8" in ln][:6]
    res["fp8_lora_marker"] = str(getattr(model, "_unsloth_fp8_lora_recipe", None))
    res["int8_ignored_msg"] = any("ignored here" in m for m in res["int8_messages"])
    res["int8_run_msg"] = any("running it as requested" in m for m in res["int8_messages"])
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    kinds = sorted({type(m).__name__ for m in model.modules() if "int8" in type(m).__name__.lower() or "Int8" in type(m).__name__})
    res["int8_module_types"] = kinds
    res["int8_engaged"] = bool(kinds) or "int8" in res["fp8_lora_marker"]
    dev = model.get_input_embeddings().weight.device
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, text_batch(tok, dev), 3)
    peak()


def cell_int8rec():
    """unsloth #19965: FastModel float8_training = 'int8_lora' (explicit): on ROCm a refusal naming the reason;
    elsewhere it trains. Records the refusal or 3 losses."""
    import torch
    from unsloth import FastModel
    versions()
    stage("load")
    try:
        model, tok = FastModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                               load_in_4bit = False, float8_training = "int8_lora")
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        res["refusal"] = msg[:600]
        res["refused"] = "Unsloth" in msg or "int8" in msg.lower()
        res["traceback"] = traceback.format_exc()[-1500:]
        if not res["refused"]:
            raise
        res["stage"] = "refused"
        res["finite"] = None
        return
    res["refused"] = False
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     target_modules = TARGETS, use_gradient_checkpointing = "unsloth", random_state = 0)
    res["int8_module_types"] = sorted({type(m).__name__ for m in model.modules() if "int8" in type(m).__name__.lower()})
    dev = model.get_input_embeddings().weight.device
    stage("train")
    manual_loop(model, text_batch(tok, dev), 3)
    peak()


def cell_afit():
    """unsloth #20007 / #20063 / #20102: bf16 full finetuning (tiny built llama, SFTTrainer, GA 1, adamw_torch,
    max_grad_norm 1.0, lr 1e-4, 4 steps). afit forces UNSLOTH_AUTO_FIT_OPTIMIZER=in_backward, afit_off = 0,
    afit_auto unset. Records the tier the trainer ran, updates_in_backward, printed auto-fit lines, losses, peak."""
    import contextlib
    import io
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    res["env_auto_fit"] = os.environ.get("UNSLOTH_AUTO_FIT_OPTIMIZER")
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = True)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 4,
                    learning_rate = 1e-4, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False, optim = "adamw_torch",
                    max_grad_norm = 1.0)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
        res["auto_fit_installed"] = bool(getattr(trainer, "_unsloth_auto_fit_installed", False))
        trainer.train()
    out = buf.getvalue()
    print(out)
    peak()
    res["auto_fit_messages"] = [ln.strip()[:300] for ln in out.splitlines() if "backward" in ln.lower() or "auto-fit" in ln.lower() or "lomo" in ln.lower()][:8]
    res["auto_fit_tier"] = getattr(trainer, "_unsloth_auto_fit_tier", "absent")
    res["auto_fit_marked_in_backward"] = bool(getattr(trainer, "_unsloth_updates_in_backward", False))
    res["optimizer_class"] = type(trainer.optimizer).__name__
    res["auto_fit_engaged"] = "InBackward" in res["optimizer_class"] or res["auto_fit_marked_in_backward"]
    try:
        af = __import__("unsloth.optimizers.auto_fit", fromlist = ["x"])
        res["updates_in_backward"] = safe(lambda: af.updates_in_backward(trainer))
        res["auto_fit_mode"] = safe(af.auto_fit_mode)
    except Exception as e:  # noqa: BLE001
        res["auto_fit_module"] = f"absent ({type(e).__name__})"
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    res["weight_sha"] = _params_sha(model)
    finish_losses([float(h["loss"]) for h in logs])


def _write_tiny_gguf(path, T, gp):
    """The tiny llama GGUF of tests/test_gguf_packed_lora.py (_write_llama_gguf), its own writer and block maker."""
    import types
    fake = types.SimpleNamespace(importorskip = lambda name: __import__(name))
    T.pytest = fake
    T._write_llama_gguf(path)


def cell_ggufpk():
    """unsloth #20022 / #20091 + zoo #2927 / #2937 / #2938: the tiny llama GGUF of tests/test_gguf_packed_lora.py,
    loaded dense and packed (gguf_packed_load + gguf_packed_quantization_config) in float32, moved to the GPU;
    LoRA r4 (init_lora_weights False, seed 0) on both: loss + grads packed vs dense; then 3 AdamW steps packed.
    Records the kernel namespace (zoo / reference), zoo kernel calls, census."""
    import torch
    versions()
    res["env_gguf_kernels"] = os.environ.get("UNSLOTH_GGUF_KERNELS")
    try:
        gp = __import__("unsloth.models.gguf_packed", fromlist = ["x"])
    except Exception as e:  # noqa: BLE001
        res["gguf_packed_module"] = f"absent ({type(e).__name__})"
        raise
    res["gguf_packed_supported"] = gp.gguf_packed_supported()
    res["gguf_pkg"] = safe(lambda: __import__("gguf").__version__ if hasattr(__import__("gguf"), "__version__") else "present")
    T = _load_file_module("_g21_gguf_packed_test", os.path.join(_src_tests_dir(), "test_gguf_packed_lora.py"))
    work = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"gguf_{args.cell}")
    os.makedirs(work, exist_ok = True)
    stage("write_gguf")
    _write_tiny_gguf(os.path.join(work, "tiny.gguf"), T, gp)
    from transformers import AutoModelForCausalLM
    import peft
    stage("load")
    dense = AutoModelForCausalLM.from_pretrained(work, gguf_file = "tiny.gguf", dtype = torch.float32)
    with gp.gguf_packed_load():
        packed = AutoModelForCausalLM.from_pretrained(work, gguf_file = "tiny.gguf", dtype = torch.float32,
                                                      attn_implementation = "eager",
                                                      quantization_config = gp.gguf_packed_quantization_config())
    res["census"] = {k: (v if not isinstance(v, (list, set, tuple)) else sorted(map(str, v))) for k, v in dict(getattr(packed, "_unsloth_gguf_packed_census", {}) or {}).items()}
    ops = gp.gguf_ops()
    res["kernels"] = ops.name
    calls = {"linear": 0, "dx": 0, "dequant": 0}
    try:
        import unsloth_zoo.gguf_kernels as zk
        res["zoo_compile_traced_dequantize"] = getattr(zk, "COMPILE_TRACED_DEQUANTIZE", "absent")
        for attr, key in (("gguf_linear", "linear"), ("gguf_linear_backward_input", "dx"), ("dequantize_gguf", "dequant")):
            real = getattr(zk, attr, None)
            if callable(real):
                def wrap(*a, _r = real, _k = key, **k):
                    calls[_k] += 1
                    return _r(*a, **k)
                setattr(zk, attr, wrap)
    except Exception as e:  # noqa: BLE001
        res["zoo_kernels"] = f"absent ({type(e).__name__}: {e})"[:200]
    dev = torch.device("cuda", torch.cuda.current_device())
    vocab = T._VOCAB
    ids = torch.randint(0, vocab, (2, 24), generator = torch.Generator().manual_seed(0)).to(dev)
    out = {}
    for name, m in (("dense", dense), ("packed", packed)):
        stage(f"lora_{name}")
        m = m.to(dev)
        torch.manual_seed(0)
        pm = peft.get_peft_model(m, peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False))
        loss = pm(input_ids = ids, labels = ids).loss
        loss.backward()
        out[name] = (float(loss.detach()), {n: p.grad.detach().float().clone() for n, p in pm.named_parameters() if p.requires_grad and p.grad is not None}, pm)
    ld, gd, _ = out["dense"]
    lp, gpk, pm = out["packed"]
    res["loss_dense"], res["loss_packed"] = ld, lp
    res["loss_rel"] = abs(lp - ld) / max(1e-6, abs(ld))
    res["grad_keys_equal"] = sorted(gd) == sorted(gpk)
    res["grad_max_rel"] = max((float((gpk[k] - gd[k]).norm() / max(1e-12, float(gd[k].norm()))) for k in gd if k in gpk), default = None)
    res["zoo_calls_first_step"] = dict(calls)
    del out
    stage("train")
    pm.zero_grad(set_to_none = True)
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr = 1e-2)
    losses = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        loss = pm(input_ids = ids, labels = ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(loss.detach()))
    peak()
    res["zoo_calls_total"] = dict(calls)
    res["packed_params_uint8"] = sum(1 for _, p in pm.named_parameters() if p.dtype == torch.uint8)
    finish_losses(losses)


def cell_nf4gen():
    """unsloth #14623: NF4 GEMV for 2-4 decode rows. Records the GEMV row cap for this device (ROCm: 1 unless
    UNSLOTH_GEMV_MAX_ROWS), _gemv_rows for 2 / 3 / 4 rows vs the dequantized matmul on one real NF4 projection,
    and greedy decode of 1 / 2 / 4 identical rows (each row must equal the single-row output)."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    res["env_gemv_max_rows"] = os.environ.get("UNSLOTH_GEMV_MAX_ROWS")
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = True)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    dev = model.get_input_embeddings().weight.device
    import unsloth.kernels.utils as KU
    res["gemv_rows_cap"] = safe(lambda: KU._gemv_rows_cap(dev)) if hasattr(KU, "_gemv_rows_cap") else "absent"
    lin = None
    for n, m in model.named_modules():
        w = getattr(m, "weight", None)
        if w is not None and getattr(w, "quant_state", None) is not None and n.endswith("gate_proj.base_layer"):
            lin = m
            break
    rows = {}
    if lin is not None and hasattr(KU, "_gemv_rows"):
        W, qs = lin.weight, lin.weight.quant_state
        dense = KU.fast_dequantize(W, qs)
        g = torch.Generator(device = "cpu").manual_seed(0)
        for M in ((2, 3, 4, 6, 8) if args.cell == "nf4gen_r8" else (2, 3, 4)):
            X = torch.randn(M, dense.shape[1], generator = g).to(dev, torch.bfloat16)
            ref = (X.float() @ dense.float().t())
            try:
                y = KU._gemv_rows(X, W, qs, None)
                if y is None:
                    rows[M] = {"path": "dequantize"}
                else:
                    rows[M] = {"path": "gemv_rows", "max_abs": float((y.float().reshape(M, -1) - ref).abs().max()),
                               "ref_max": float(ref.abs().max())}
            except Exception as e:  # noqa: BLE001
                rows[M] = {"error": f"{type(e).__name__}: {e}"[:300]}
    res["gemv_rows"] = rows
    stage("generate")
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    FastLanguageModel.for_inference(model)
    gens = {}
    for n in (1, 2, 4):
        enc = tt([DOCS[0][:24]] * n, return_tensors = "pt").to(dev)
        gens[n] = _greedy(model, enc, 12)
    res["gen_rows_equal"] = {n: all(r == gens[1][0] for r in gens[n]) for n in (2, 4)}
    res["gen_tokens_1"] = gens[1][0]
    res["counters"] = module_counters()
    FastLanguageModel.for_training(model)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, text_batch(tok, dev), 3)
    peak()


CELLS.update({"lmga_auto": cell_lmga, "decg": cell_decg, "decg_fm": cell_decg_fm, "otf_nvfp4": cell_otf,
              "otf_mxfp4": cell_otf, "int8env": cell_int8env, "int8rec": cell_int8rec, "afit": cell_afit,
              "afit_off": cell_afit, "afit_auto": cell_afit, "ggufpk": cell_ggufpk, "ggufpk_ref": cell_ggufpk,
              "nf4gen": cell_nf4gen, "nf4gen_r4": cell_nf4gen})
_G21_ENV = {"lmga_auto": {"UNSLOTH_OFFLOAD_LAYER_MAJOR": None}, "int8env": {"UNSLOTH_LORA_BASE_INT8": "1"},
            "afit": {"UNSLOTH_AUTO_FIT_OPTIMIZER": "in_backward"}, "afit_off": {"UNSLOTH_AUTO_FIT_OPTIMIZER": "0"},
            "afit_auto": {"UNSLOTH_AUTO_FIT_OPTIMIZER": None}, "ggufpk": {"UNSLOTH_GGUF_KERNELS": None},
            "ggufpk_ref": {"UNSLOTH_GGUF_KERNELS": "reference"}, "nf4gen": {"UNSLOTH_GEMV_MAX_ROWS": None},
            "nf4gen_r4": {"UNSLOTH_GEMV_MAX_ROWS": "4"}}




# ---------------------------------------------------------------------------------------------------------------
# Gate 22 cells (2026-11-28): features merged between gate 21 AFTER (unsloth 7d692c5761 / zoo 429e00f97f) and
# gate 22 AFTER. Features new at AFTER record "absent" at BEFORE (the criteria then judge the head alone).
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "srlora": "built:llama FastLanguageModel bf16 LoRA + modules_to_save embed_tokens / lm_head, SFTTrainer 4 steps (unsloth #20133: SR for trained bf16 weights under LoRA)",
    "srlora_off": "as srlora with UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 (kill switch: the reference)",
    "nf4shim": "built:llama FastLanguageModel load_in_4bit LoRA with UNSLOTH_BNB_SHIM=1 (unsloth #20096 NF4 stand-in over the real bitsandbytes): trains or refuses cleanly",
    "mgsa_offl": "mgsa_llama with UNSLOTH_GC_SAVE_ATTENTION=offload (zoo #2959: offload through the GC pinned pool)",
    "mgsa_aoff": "mgsa_llama with UNSLOTH_GC_SAVE_ATTENTION auto, UNSLOTH_GC_SAVE_ATTENTION_AUTO_OFFLOAD=1, MIN_SEQ=16 (zoo #2959 opt-in host fallback)",
    "ggufpk_fi": "tiny llama GGUF, FastLanguageModel gguf_file + fast_inference = True (unsloth #20098): a named refusal before anything loads",
    "prec_fp8bw": "built:llama FastModel float8_training = 'fp8_blockwise' (unsloth #20136 measured gates): refusal on ROCm, or trains",
    "prec_mxfp8g": "built:llama FastModel float8_training = 'mxfp8_grouped' (unsloth #20136): refusal on ROCm, or trains",
    "nf4gen_r8": "as nf4gen with UNSLOTH_GEMV_MAX_ROWS=8, _gemv_rows for 2 / 3 / 4 / 6 / 8 rows (unsloth #20138: one row per program above 4 rows on ROCm)",
})


def _sr_marks(trainer):
    opt = getattr(trainer, "optimizer", None)
    seen, out = set(), {}
    while opt is not None and id(opt) not in seen:
        seen.add(id(opt))
        v = getattr(opt, "_unsloth_bf16_stochastic_rounding", None)
        if v is not None:
            out[type(opt).__name__] = v
        opt = getattr(opt, "optimizer", None)
    return out


def cell_srlora():
    """unsloth #20133: bf16 LoRA with modules_to_save embed_tokens / lm_head through SFTTrainer. Records the dtypes
    of trained non-adapter weights, the SR marker on the optimizer (number of bf16 weights it rounds), the printed
    SR line, losses and the trained embedding's change."""
    import contextlib
    import io
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    res["env_sr"] = os.environ.get("UNSLOTH_BF16_STOCHASTIC_ROUNDING")
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS,
                                             modules_to_save = ["embed_tokens", "lm_head"],
                                             use_gradient_checkpointing = "unsloth", random_state = 0)
    trained = {n: str(p.dtype) for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n}
    res["trained_non_lora"] = dict(list(trained.items())[:8])
    res["trained_non_lora_bf16"] = sum(1 for v in trained.values() if v == "torch.bfloat16")
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 4,
                    learning_rate = 5e-5, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False, optim = "adamw_torch")
    emb = [p for n, p in model.named_parameters() if p.requires_grad and "embed_tokens" in n]
    emb0 = emb[0].detach().float().clone() if emb else None
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
        trainer.train()
    out = buf.getvalue()
    print(out)
    peak()
    res["sr_messages"] = [ln.strip()[:300] for ln in out.splitlines() if "stochastic" in ln.lower()][:4]
    res["sr_marks"] = _sr_marks(trainer)
    res["sr_engaged"] = any(isinstance(v, int) and v > 0 for v in res["sr_marks"].values())
    if emb0 is not None:
        d = (emb[0].detach().float() - emb0)
        res["embed_rows_changed"] = int((d.abs().sum(-1) > 0).sum())
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])


def cell_nf4shim():
    """unsloth #20096: UNSLOTH_BNB_SHIM=1 forces the NF4 stand-in over an installed bitsandbytes. Records whether
    the imported bitsandbytes is the stand-in, the Linear4bit module types, then trains as flm4. A clean refusal
    (exception naming Unsloth / bitsandbytes) is recorded as refused."""
    versions()
    try:
        shim = __import__("unsloth.bnb_shim", fromlist = ["x"])
        res["shim_module"] = "present"
        res["shim_active"] = safe(shim.is_active)
    except Exception as e:  # noqa: BLE001
        res["shim_module"] = f"absent ({type(e).__name__})"
        raise
    import bitsandbytes as bnb
    res["bnb_is_shim"] = bool(getattr(bnb, "__unsloth_shim__", False))
    res["bnb_file"] = str(getattr(bnb, "__file__", ""))[-120:]
    try:
        cell_flm(True)
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        res["refusal"] = msg[:600]
        res["refused"] = ("Unsloth" in msg or "bitsandbytes" in msg) and res.get("stage") == "load"
        res["traceback"] = traceback.format_exc()[-2000:]
        if not res["refused"]:
            raise
        res["stage"] = "refused"
        res["finite"] = None
        return
    res["refused"] = False
    res["bnb_is_shim_after"] = bool(getattr(sys.modules.get("bitsandbytes"), "__unsloth_shim__", False))


def cell_flm16_sa():
    """zoo #2959: mgsa_llama (16384-token LoRA, GC unsloth) under UNSLOTH_GC_SAVE_ATTENTION=offload / auto +
    AUTO_OFFLOAD=1 (flm16's 64 tokens never route to saved attention). Adds the saved attention stats, whether this
    device keeps anything, the pooled host bytes and the ROCm kernel probe."""
    import torch
    cell_mg("mgsa_llama")
    try:
        import importlib
        sa = importlib.import_module("unsloth_zoo.saved_attention")
        res["saved_attention_stats"] = dict(getattr(sa, "SAVED_ATTENTION_STATS", {}) or {})
        dev = torch.device("cuda", torch.cuda.current_device())
        res["sa_requested"] = safe(sa.save_attention_requested)
        res["sa_enabled_device"] = safe(lambda: sa.save_attention_enabled(dev))
        res["sa_offload_mode"] = safe(sa.save_attention_offload)
        res["sa_rocm_kept"] = safe(lambda: sa._rocm_sdpa_is_kept(dev)) if hasattr(sa, "_rocm_sdpa_is_kept") else "absent"
        res["sa_host_pool_bytes"] = safe(sa.host_pool_bytes) if hasattr(sa, "host_pool_bytes") else "absent"
        res["sa_has_pool"] = hasattr(sa, "release_saved_attention_host_pool")
        res["sa_auto_host_setting"] = safe(sa._auto_host_setting) if hasattr(sa, "_auto_host_setting") else "absent"
    except Exception as e:  # noqa: BLE001
        res["sa_module"] = f"absent ({type(e).__name__}: {e})"[:200]


def cell_ggufpk_fi():
    """unsloth #20098: FastLanguageModel(gguf_file = ..., fast_inference = True) must refuse with a reason before
    anything loads (vLLM has no gguf_file argument). Records the exception; loading anyway is recorded too."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    T = _load_file_module("_g22_gguf_packed_test", os.path.join(_src_tests_dir(), "test_gguf_packed_lora.py"))
    work = os.path.join(os.path.dirname(os.path.abspath(args.out)), "gguf_fi")
    os.makedirs(work, exist_ok = True)
    stage("write_gguf")
    _write_tiny_gguf(os.path.join(work, "tiny.gguf"), T, None)
    res["tokenizer_files"] = sorted(f for f in os.listdir(work) if f.startswith("tok"))
    stage("load")
    try:
        model, tok = FastLanguageModel.from_pretrained(work, gguf_file = "tiny.gguf", fast_inference = True,
                                                       max_seq_length = 128, dtype = torch.bfloat16, load_in_4bit = False)
    except BaseException as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        res["refusal"] = msg[:800]
        res["refused_named"] = type(e).__name__ == "NotImplementedError" and "fast_inference" in msg and "GGUF" in msg
        res["refused"] = res["refused_named"]
        res["traceback"] = traceback.format_exc()[-1500:]
        res["stage"] = "refused"
        res["finite"] = None
        return
    res["refused"] = False
    res["loaded_class"] = type(model).__name__
    res["finite"] = None


def cell_prec():
    """unsloth #20136: FastModel float8_training = 'fp8_blockwise' / 'mxfp8_grouped'. On ROCm the gate table says
    refused: the load must refuse naming the recipe; elsewhere it may train. Records the refusal or 3 losses."""
    import torch
    from unsloth import FastModel
    versions()
    recipe = {"prec_fp8bw": "fp8_blockwise", "prec_mxfp8g": "mxfp8_grouped"}[args.cell]
    res["recipe"] = recipe
    try:
        R = __import__("unsloth.precision.recipes", fromlist = ["x"])
        rec = getattr(R, "RECIPES", {}).get(recipe)
        res["rocm_gate"] = str(getattr(rec, "gates", {}).get("rocm"))[:300] if rec is not None else "absent"
    except Exception as e:  # noqa: BLE001
        res["rocm_gate"] = f"ERR {e}"[:200]
    stage("load")
    try:
        model, tok = FastModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                               load_in_4bit = False, full_finetuning = True, float8_training = recipe)
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        res["refusal"] = msg[:600]
        res["refused"] = "Unsloth" in msg or recipe in msg
        res["traceback"] = traceback.format_exc()[-1500:]
        if not res["refused"]:
            raise
        res["stage"] = "refused"
        res["finite"] = None
        return
    res["refused"] = False
    dev = model.get_input_embeddings().weight.device
    stage("train")
    manual_loop(model, text_batch(tok, dev), 3)
    peak()


CELLS.update({"srlora": cell_srlora, "srlora_off": cell_srlora, "nf4shim": cell_nf4shim,
              "mgsa_offl": cell_flm16_sa, "mgsa_aoff": cell_flm16_sa, "ggufpk_fi": cell_ggufpk_fi,
              "prec_fp8bw": cell_prec, "prec_mxfp8g": cell_prec, "nf4gen_r8": cell_nf4gen})
_G21_ENV.update({"srlora": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None}, "srlora_off": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": "0"},
                 "nf4shim": {"UNSLOTH_BNB_SHIM": "1"},
                 "mgsa_offl": {"UNSLOTH_GC_SAVE_ATTENTION": "offload"},
                 "mgsa_aoff": {"UNSLOTH_GC_SAVE_ATTENTION": None, "UNSLOTH_GC_SAVE_ATTENTION_AUTO_OFFLOAD": "1",
                                  "UNSLOTH_GC_SAVE_ATTENTION_MIN_SEQ": "16"},
                 "nf4gen_r8": {"UNSLOTH_GEMV_MAX_ROWS": "8"}})


# ---------------------------------------------------------------------------------------------------------------
# Gate 23 cells (2026-11-28): training-path features merged between gate 22 AFTER (unsloth 41e4b2abc2 / zoo
# 1ddf94c7ce) and gate 23 AFTER (unsloth 33caeb68cf / zoo 30121e8d72). New features record "absent" at BEFORE.
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "grpo_eot": "tiny Qwen3 GRPO, conversational prompts, generation_config EOS = <|endoftext|> only (a base checkpoint with a chat template; unsloth #20181 / #20204 TRL <= 1.19 end-of-turn stop)",
    "grpo_eot_off": "as grpo_eot with UNSLOTH_RL_END_OF_TURN_STOP=0 (kill switch)",
    "sr_ao8": "built:llama bf16 full finetuning, optim adamw_torch_8bit (torchao AdamW8bit; unsloth #20173 SR for torchao)",
    "sr_ao8_off": "as sr_ao8 with UNSLOTH_BF16_STOCHASTIC_ROUNDING=0",
    "shim_a8": "built:llama load_in_4bit LoRA, UNSLOTH_BNB_SHIM=1, SFTTrainer optim adamw_8bit (unsloth #20126 blockwise 8-bit state on Triton)",
    "shim_a8_ref": "as shim_a8 with optim adamw_torch (fp32 state reference)",
    "qatlm": "small Qwen3 LoRA + QAT int4 with UNSLOTH_QAT_LORA_MERGED=1 (unsloth #20150 merged QAT-LoRA)",
    "ce_vocab": "Fast_CrossEntropyLoss vs torch fp32 at vocab 40000 / 128256 / 262144, bf16 + fp16, ignored labels (unsloth #14742 max_num_warps on wave32 RDNA)",
})


def cell_grpo_eot():
    """unsloth #20181: TRL <= 1.19 GRPO stops only on generation_config EOS ids. With EOS = <|endoftext|> and a
    chat template whose turns end in <|im_end|>, the head adds <|im_end|> to generation_config.eos_token_id.
    Records the EOS ids before / after trainer init, the printed line, completion lengths, losses."""
    import contextlib
    import io
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    versions()
    res["env_eot"] = os.environ.get("UNSLOTH_RL_END_OF_TURN_STOP")
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["grpo_txt"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    eot = tok.convert_tokens_to_ids("<|im_end|>")
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    res["ids"] = {"im_end": eot, "endoftext": eos, "tok_eos": tok.eos_token_id, "pad": tok.pad_token_id}
    if eos is None or eos == eot:
        raise RuntimeError(f"tokenizer lacks distinct <|endoftext|> / <|im_end|> ({res['ids']})")
    tok.eos_token = "<|endoftext|>"
    if tok.pad_token_id is None or tok.pad_token_id == eot:
        tok.pad_token = "<|endoftext|>"
    model.generation_config.eos_token_id = eos
    res["gen_eos_before"] = model.generation_config.eos_token_id
    lens = []
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": d}]} for d in DOCS * 4])

    def reward(completions, completion_ids = None, **kw):
        if completion_ids is not None:
            lens.extend(len(c) for c in completion_ids)
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
               per_device_train_batch_size = 2, num_generations = 2, max_completion_length = 16, max_prompt_length = None,
               max_steps = 2, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    out = buf.getvalue()
    print(out)
    res["eot_messages"] = [ln.strip()[:300] for ln in out.splitlines() if "end-of-turn" in ln][:3]
    gm = getattr(trainer.model, "generation_config", None) or model.generation_config
    after = gm.eos_token_id
    res["gen_eos_after"] = after
    res["eot_added"] = eot in (after if isinstance(after, list) else [after])
    res["trainer_eos_ids"] = str(getattr(trainer, "eos_token_ids", "absent"))[:200]
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    res["completion_lens"] = lens[:16]
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["completion_mean_length"] = [h.get("completions/mean_length") for h in logs]
    res["clipped_ratio"] = [h.get("completions/clipped_ratio") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None


def cell_sr_ao8():
    """unsloth #20173: bf16 full finetuning with optim adamw_torch_8bit (torchao). The head sets torchao's
    bf16_stochastic_round and seeds its draws; BEFORE leaves torchao alone. Records the flag, SR marks, fraction of
    weights changed after step 1, losses. torchao absent is recorded (refused = no torchao)."""
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    versions()
    try:
        import torchao
        res["torchao"] = torchao.__version__
    except Exception as e:  # noqa: BLE001
        res["torchao"] = f"absent: {e!r}"[:200]
        res["refused"] = True
        res["refusal"] = "torchao not installed"
        res["stage"] = "refused"
        res["finite"] = None
        return
    res["sr_env"] = os.environ.get("UNSLOTH_BF16_STOCHASTIC_ROUNDING")
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = True)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    res["trainable_dtypes"] = sorted({str(p.dtype) for _, p in params})
    snap = {n: p.detach().clone() for n, p in params}
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 4,
                    learning_rate = 1e-5, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False, optim = "adamw_torch_8bit")

    class _Step1(TrainerCallback):
        def on_step_end(self, a, state, control, **kw):
            if state.global_step == 1:
                changed = total = 0
                for n, p in params:
                    changed += int((p.detach() != snap[n]).sum())
                    total += p.numel()
                res["frac_changed_step1"] = changed / max(total, 1)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
    trainer.add_callback(_Step1())
    trainer.train()
    peak()
    opt = trainer.optimizer
    inner = getattr(opt, "optimizer", opt)
    res["optimizer_class"] = f"{type(inner).__module__}.{type(inner).__name__}"
    res["torchao_sr_flag"] = getattr(inner, "bf16_stochastic_round", "absent")
    res["torchao_sr_flag_type"] = type(getattr(inner, "bf16_stochastic_round", None)).__name__
    res["sr_marks"] = _sr_marks(trainer)
    res["sr_index"] = len(getattr(inner, "_unsloth_sr_index", {}) or {})
    res["refused"] = False
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None


def cell_shim_a8():
    """unsloth #20126: the bitsandbytes stand-in's AdamW8bit keeps blockwise 8-bit state on Triton kernels (BEFORE:
    a torch AdamW fallback with fp32 state). flm4-style QLoRA through SFTTrainer optim adamw_8bit vs adamw_torch.
    Records the optimizer class, state dtypes, losses."""
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    import bitsandbytes as bnb
    res["bnb_is_shim"] = bool(getattr(bnb, "__unsloth_shim__", False))
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = True)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    optim = "adamw_torch" if args.cell == "shim_a8_ref" else "adamw_8bit"
    res["optim"] = optim
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 5,
                    learning_rate = 2e-4, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False, optim = optim)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
    trainer.train()
    peak()
    opt = trainer.optimizer
    inner = getattr(opt, "optimizer", opt)
    res["optimizer_class"] = f"{type(inner).__module__}.{type(inner).__name__}"
    dt = {}
    for st in inner.state.values():
        for k, v in st.items():
            if hasattr(v, "dtype") and getattr(v, "numel", lambda: 0)() > 1:
                dt[f"{k}:{v.dtype}"] = dt.get(f"{k}:{v.dtype}", 0) + 1
    res["state_dtypes"] = dt
    res["state_uint8"] = sum(n for k, n in dt.items() if k.endswith("torch.uint8"))
    res["bnb_is_shim_after"] = bool(getattr(sys.modules.get("bitsandbytes"), "__unsloth_shim__", False))
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])


def cell_qatlm():
    """unsloth #20150: UNSLOTH_QAT_LORA_MERGED=1 trains Q(W + s * B @ A). Runs cell_qat('int4') (qat_int4 is the
    reference) and records the merged-mode stats (absent at BEFORE)."""
    cell_qat("int4")
    res["env_merged"] = os.environ.get("UNSLOTH_QAT_LORA_MERGED")
    try:
        m = __import__("unsloth.models._qat_lora_merged", fromlist = ["x"])
        res["qat_lora_merged_stats"] = m.qat_lora_merged_stats()
    except Exception as e:  # noqa: BLE001
        res["qat_lora_merged_stats"] = f"absent: {type(e).__name__}"


def cell_ce_vocab():
    """unsloth #14742: Fast_CrossEntropyLoss vs torch fp32 (loss and dlogits) at vocab 40000 (single block,
    BLOCK_SIZE 65536), 128256 and 262144 (chunked), bf16 + fp16, with ignored labels. Records max_num_warps
    (absent at BEFORE), the chunked config, errors and max relative errors."""
    import torch
    import importlib
    versions()
    ce = importlib.import_module("unsloth.kernels.cross_entropy_loss")
    ku = importlib.import_module("unsloth.kernels.utils")
    res["max_num_warps"] = safe(ku.max_num_warps) if hasattr(ku, "max_num_warps") else "absent"
    res["is_cdna"] = safe(ku.is_cdna)
    try:
        import triton
        res["warp_size"] = int(triton.runtime.driver.active.get_current_target().warp_size)
    except Exception as e:  # noqa: BLE001
        res["warp_size"] = f"ERR {e!r}"[:120]
    dev = torch.device("cuda", torch.cuda.current_device())
    out, worst = {}, 0.0
    stage("ce")
    for vocab in (40000, 128256, 262144):
        if hasattr(ce, "_chunked_forward_config"):
            res.setdefault("chunk_cfg", {})[str(vocab)] = str(safe(lambda: ce._chunked_forward_config(dev, vocab)))
        for dtype in (torch.bfloat16, torch.float16):
            key = f"{vocab}_{str(dtype).split('.')[-1]}"
            g = torch.Generator(device = "cpu").manual_seed(vocab)
            rows = 24
            logits = (torch.randn(rows, vocab, generator = g) * 4).to(dev, dtype)
            labels = torch.randint(0, vocab, (rows,), generator = g).to(dev)
            labels[3] = -100
            labels[7] = 0
            labels[11] = vocab - 1
            try:
                x = logits.clone().requires_grad_(True)
                loss = ce.fast_cross_entropy_loss(x.view(1, rows, vocab), labels.view(1, rows))
                loss.backward()
                xr = logits.float().clone().requires_grad_(True)
                ref = torch.nn.functional.cross_entropy(xr, labels, ignore_index = -100)
                ref.backward()
                lrel = abs(float(loss) - float(ref)) / max(1e-6, abs(float(ref)))
                gd = (x.grad.float() - xr.grad).abs().max().item()
                gref = xr.grad.abs().max().item()
                out[key] = {"loss": float(loss), "ref": float(ref), "loss_rel": lrel, "grad_max_abs": gd,
                            "grad_ref_max": gref, "finite": bool(torch.isfinite(x.grad).all())}
                worst = max(worst, lrel)
            except Exception as e:  # noqa: BLE001
                out[key] = {"error": f"{type(e).__name__}: {e}"[:300]}
            res["ce"] = out
            dump()
    res["ce_errors"] = sorted(k for k, v in out.items() if "error" in v)
    res["ce_worst_loss_rel"] = worst
    res["losses"] = [v.get("loss") for v in out.values() if "loss" in v]
    res["finite"] = not res["ce_errors"] and all(v.get("finite") for v in out.values())


CELLS.update({"grpo_eot": cell_grpo_eot, "grpo_eot_off": cell_grpo_eot, "sr_ao8": cell_sr_ao8, "sr_ao8_off": cell_sr_ao8,
              "shim_a8": cell_shim_a8, "shim_a8_ref": cell_shim_a8, "qatlm": cell_qatlm, "ce_vocab": cell_ce_vocab})
_G21_ENV.update({"grpo_eot": {"UNSLOTH_RL_END_OF_TURN_STOP": None}, "grpo_eot_off": {"UNSLOTH_RL_END_OF_TURN_STOP": "0"},
                 "sr_ao8": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None}, "sr_ao8_off": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": "0"},
                 "shim_a8": {"UNSLOTH_BNB_SHIM": "1"}, "shim_a8_ref": {"UNSLOTH_BNB_SHIM": "1"},
                 "qatlm": {"UNSLOTH_QAT_LORA_MERGED": "1"}})


def cell_sr_ao8_direct():
    """unsloth #20173 on the device: torchao AdamW8bit built directly (bool flag, as torchao's own default), then
    unsloth's enable_bf16_stochastic_rounding. Records the count it returns, the flag, whether the step leaves the
    caller's RNG untouched, the fraction of bf16 weights changed after step 1 and losses (manual loop, 4 steps).
    sr_ao8 shows the HF Trainer route; this cell runs the PR's torchao branch itself."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    try:
        import torchao.optim as tao
        import torchao
        res["torchao"] = torchao.__version__
    except Exception as e:  # noqa: BLE001
        res["torchao"] = f"absent: {e!r}"[:200]
        res["refused"] = True
        res["refusal"] = "torchao not installed"
        res["stage"] = "refused"
        res["finite"] = None
        return
    sr = __import__("unsloth.optimizers.bf16_stochastic_rounding", fromlist = ["x"])
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = True)
    params = [p for p in model.parameters() if p.requires_grad]
    bf = [p for p in params if p.dtype == torch.bfloat16]
    res["bf16_params"] = len(bf)
    snap = [p.detach().clone() for p in bf]
    opt = tao.AdamW8bit(params, lr = 1e-5, weight_decay = 0.0)
    res["flag_before"] = repr(getattr(opt, "bf16_stochastic_round", "absent"))
    if os.environ.get("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "1") != "0":
        try:
            res["sr_enabled_count"] = sr.enable_bf16_stochastic_rounding(opt, verbose = False)
        except Exception as e:  # noqa: BLE001
            res["sr_enabled_count"] = f"ERR {type(e).__name__}: {e}"[:300]
    res["flag_after"] = repr(getattr(opt, "bf16_stochastic_round", "absent"))
    batch = text_batch(tok, model.get_input_embeddings().weight.device)
    model.train()
    losses, rng_kept = [], []
    stage("train")
    for s in range(4):
        out = model(**batch)
        out.loss.backward()
        before = torch.cuda.get_rng_state()
        opt.step()
        rng_kept.append(bool(torch.equal(before, torch.cuda.get_rng_state())))
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
        if s == 0:
            changed = sum(int((p.detach() != q).sum()) for p, q in zip(bf, snap))
            res["frac_changed_step1"] = changed / max(1, sum(p.numel() for p in bf))
    res["cuda_rng_untouched_by_step"] = rng_kept
    res["refused"] = False
    finish_losses(losses)
    res["decreasing"] = None


CELLS.update({"sr_ao8_direct": cell_sr_ao8_direct, "sr_ao8_direct_off": cell_sr_ao8_direct})
_G21_ENV.update({"sr_ao8_direct": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None}, "sr_ao8_direct_off": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": "0"}})
MODELS.update({"sr_ao8_direct": "built:llama bf16 full finetuning, torchao AdamW8bit + enable_bf16_stochastic_rounding, manual loop (unsloth #20173 torchao branch)",
               "sr_ao8_direct_off": "as sr_ao8_direct without enabling SR (reference)"})



# ---------------------------------------------------------------------------------------------------------------
# Gate 24 cells, group A (optimizer merges between gate 23 AFTER unsloth 33caeb68cf and gate 24 AFTER cef0a8dca5):
# unsloth #20165 + #20228 multi-tensor bf16 SR AdamW, #20164 optimizer state offload element ranges / residency,
# #20146 + #20239 get_peft_model(lora_dtype = torch.bfloat16). New features record 0 / absent at BEFORE.
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "srmt": "built:llama bf16 full finetuning, SFTTrainer adamw_torch (unsloth #20165 / #20228 multi-tensor SR AdamW) + in-process multi vs per-weight bitwise A/B",
    "srmt_off": "as srmt with UNSLOTH_BF16_SR_MULTI_TENSOR=0 (kill switch)",
    "osrng": "built:llama bf16 full finetuning, UNSLOTH_OFFLOAD_OPTIMIZER_STATE=1, SEGMENT_MB=1 (unsloth #20164 element ranges) + in-process ranges vs SEGMENT_MB=0 bitwise A/B",
    "osrng_off": "as osrng with UNSLOTH_OFFLOAD_OPTIMIZER_STATE_SEGMENT_MB=0 (kill switch)",
    "osres": "built:llama bf16 full finetuning, UNSLOTH_OFFLOAD_OPTIMIZER_STATE=1, RESIDENT=0.25 GiB (unsloth #20164 residency) + in-process resident vs streamed bitwise A/B",
    "lorabf16": "built:llama bf16 LoRA, get_peft_model(lora_dtype = torch.bfloat16), SFTTrainer adamw_torch (unsloth #20146)",
    "lorabf16_fp16": "built:llama loaded float16, get_peft_model(lora_dtype = torch.bfloat16): adapters stay float32 (unsloth #20239)",
})

_G24A_SR_COUNTERS = ("_unsloth_sr_multi_tensor_launches", "_unsloth_sr_fused_steps", "_unsloth_sr_segmented_steps",
                     "_unsloth_sr_bnb_fused_steps", "_unsloth_bf16_stochastic_rounding")


def _g24a_inner(opt):
    seen, chain = set(), []
    while opt is not None and id(opt) not in seen:
        seen.add(id(opt))
        chain.append(opt)
        opt = getattr(opt, "optimizer", None)
    return chain


def _g24a_counters(opt):
    out = {}
    for o in _g24a_inner(opt):
        for k in _G24A_SR_COUNTERS:
            v = o.__dict__.get(k)
            if isinstance(v, (int, bool)) and not isinstance(v, bool):
                out[k] = out.get(k, 0) + v
        off = getattr(o, "_unsloth_state_offloader", None)
        if off is not None:
            out["offload_resident_weights"] = len(getattr(off, "resident", ()) or ())
            out["offload_resident_bytes"] = int(getattr(off, "resident_bytes", 0) or 0)
            out["offload_overlapped_steps"] = int(getattr(off, "overlapped_steps", 0) or 0)
            out["offload_bytes"] = int(getattr(off, "offloaded_bytes", 0) or 0)
    for k in ("_unsloth_sr_multi_tensor_launches", "_unsloth_sr_segmented_steps", "_unsloth_sr_fused_steps"):
        out.setdefault(k, 0)
    return out


def _g24a_hash(tensors):
    import hashlib
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach()
        if hasattr(t, "to_local"):
            t = t.to_local()
        h.update(t.contiguous().cpu().reshape(-1).view(torch_uint8()).numpy().tobytes())
    return h.hexdigest()[:16]


def torch_uint8():
    import torch
    return torch.uint8


def _g24a_state_tensors(opt, params):
    inner = _g24a_inner(opt)[-1]
    out = []
    for p in params:
        st = inner.state.get(p) or {}
        for k in sorted(st):
            v = st[k]
            if hasattr(v, "detach") and v.numel() > 1:
                out.append(v)
    return out


def _g24a_probe_state():
    try:
        m = __import__("unsloth.optimizers.bf16_stochastic_rounding", fromlist = ["x"])
    except Exception as e:  # noqa: BLE001
        return {"absent": repr(e)[:120]}
    return {"multi_ok": dict(getattr(m, "_MULTI_OK", {"absent": True})),
            "has_multi_kernel": hasattr(m, "_adamw_multi_kernel")}


def _g24a_manual_ab(envs, offload, steps = 4):
    """Same synthetic bf16 weights + gradients through torch AdamW + enable_bf16_stochastic_rounding (+ state
    offload) once per env dict, in this process: weights / moments hashes and SR / offload counters per run."""
    import torch
    from unsloth.optimizers.bf16_stochastic_rounding import enable_bf16_stochastic_rounding
    shapes = [(2048, 256), (512, 256), (256,), (1000, 300), (3,), (257, 129)]
    gen = torch.Generator().manual_seed(0)
    init = [(torch.randn(s, generator = gen) * 0.05).to(torch.bfloat16) for s in shapes]
    grads = [[(torch.randn(s, generator = gen) * 1e-3).to(torch.bfloat16) for s in shapes] for _ in range(steps)]
    runs = []
    for env in envs:
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            params = [torch.nn.Parameter(w.clone().cuda()) for w in init]
            opt = torch.optim.AdamW(params, lr = 1e-3, weight_decay = 0.01)
            covered = enable_bf16_stochastic_rounding(opt, seed = 0, verbose = False)
            if offload:
                from unsloth.optimizers.state_offload import offload_optimizer_state
                offload_optimizer_state(opt)
            for s in range(steps):
                for p, g in zip(params, grads[s]):
                    p.grad = g.cuda()
                opt.step()
                opt.zero_grad(set_to_none = True)
            torch.cuda.synchronize()
            runs.append({"env": env, "covered": covered, "counters": _g24a_counters(opt),
                         "w": _g24a_hash(params), "state": _g24a_hash(_g24a_state_tensors(opt, params))})
        except Exception as e:  # noqa: BLE001
            runs.append({"env": env, "error": f"{type(e).__name__}: {e}"[:400]})
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    ok = [r for r in runs if "error" not in r]
    eq = len(ok) == len(runs) and len({(r["w"], r["state"]) for r in ok}) == 1
    return {"runs": runs, "bitwise_equal": eq}


def _g24a_sft(lora = False, dtype = "bfloat16", lora_dtype = None):
    import contextlib
    import io
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    res["env_g24a"] = {k: v for k, v in os.environ.items() if k.startswith(("UNSLOTH_BF16", "UNSLOTH_OFFLOAD_OPTIMIZER"))}
    stage("load")
    td = getattr(torch, dtype)
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = td,
                                                   load_in_4bit = False, full_finetuning = not lora)
    buf = io.StringIO()
    if lora:
        kw = dict(r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none", target_modules = TARGETS,
                  use_gradient_checkpointing = "unsloth", random_state = 0)
        with contextlib.redirect_stdout(buf):
            try:
                model = FastLanguageModel.get_peft_model(model, lora_dtype = lora_dtype, **kw)
                res["lora_dtype_accepted"] = True
            except TypeError as e:
                if "lora_dtype" not in str(e):
                    raise
                res["lora_dtype_accepted"] = False
                res["lora_dtype_error"] = str(e)[:200]
                model = FastLanguageModel.get_peft_model(model, **kw)
        ad = {n: str(p.dtype) for n, p in model.named_parameters() if p.requires_grad and "lora_" in n}
        res["adapter_dtypes"] = sorted(set(ad.values()))
        res["adapters"] = len(ad)
        res["lora_bf16_adapters"] = sum(1 for v in ad.values() if v == "torch.bfloat16")
        res["lora_fp32_adapters"] = sum(1 for v in ad.values() if v == "torch.float32")
    params = [p for p in model.parameters() if p.requires_grad]
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 4,
                    learning_rate = 1e-5 if not lora else 5e-5, logging_steps = 1, bf16 = dtype == "bfloat16",
                    fp16 = dtype == "float16", report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False, optim = "adamw_torch")
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    with contextlib.redirect_stdout(buf):
        trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
        trainer.train()
    out = buf.getvalue()
    print(out)
    peak()
    res["messages"] = [ln.strip()[:300] for ln in out.splitlines()
                       if any(k in ln.lower() for k in ("stochastic", "offload", "lora_dtype", "optimizer state"))][:8]
    res["probe_unavailable"] = [m for m in res["messages"] if "unavailable" in m or "differs" in m or "failed" in m]
    res["sr_marks"] = _sr_marks(trainer)
    res["counters_sr"] = _g24a_counters(trainer.optimizer)
    res["probe"] = _g24a_probe_state()
    res["weights_hash"] = _g24a_hash(params)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    return trainer


def cell_srmt():
    _g24a_sft()
    res["engaged"] = res["counters_sr"]["_unsloth_sr_multi_tensor_launches"]
    if args.cell == "srmt":
        stage("manual_ab")
        res["ab"] = _g24a_manual_ab([{"UNSLOTH_BF16_SR_MULTI_TENSOR": "1"}, {"UNSLOTH_BF16_SR_MULTI_TENSOR": "0"}], offload = False)
        res["ab_multi_launches"] = [r.get("counters", {}).get("_unsloth_sr_multi_tensor_launches") for r in res["ab"]["runs"]]
        res["probe_after_ab"] = _g24a_probe_state()
        stage("done_ab")


def cell_osrng():
    _g24a_sft()
    res["engaged"] = res["counters_sr"]["_unsloth_sr_segmented_steps"]
    if args.cell == "osrng":
        stage("manual_ab")
        res["ab"] = _g24a_manual_ab([{"UNSLOTH_OFFLOAD_OPTIMIZER_STATE_SEGMENT_MB": "0.25"},
                                     {"UNSLOTH_OFFLOAD_OPTIMIZER_STATE_SEGMENT_MB": "0"}], offload = True)
        res["ab_segmented_steps"] = [r.get("counters", {}).get("_unsloth_sr_segmented_steps") for r in res["ab"]["runs"]]
        stage("done_ab")


def cell_osres():
    _g24a_sft()
    res["engaged"] = res["counters_sr"].get("offload_resident_weights", 0)
    stage("manual_ab")
    res["ab"] = _g24a_manual_ab([{"UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT": "0.25"},
                                 {"UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT": "0"}], offload = True)
    res["ab_resident_weights"] = [r.get("counters", {}).get("offload_resident_weights") for r in res["ab"]["runs"]]
    stage("done_ab")


def cell_lorabf16():
    fp16 = args.cell == "lorabf16_fp16"
    import torch
    _g24a_sft(lora = True, dtype = "float16" if fp16 else "bfloat16", lora_dtype = torch.bfloat16)
    if fp16:  # #20239: lora_dtype accepted, adapters kept float32 with the printed reason
        res["kept_fp32_message"] = any("needs a bfloat16 model" in m for m in res["messages"])
        res["engaged"] = int(bool(res.get("lora_dtype_accepted")) and res["kept_fp32_message"]
                             and res.get("lora_bf16_adapters") == 0)
    else:
        res["engaged"] = res.get("lora_bf16_adapters", 0) if res.get("lora_dtype_accepted") else 0
        res["sr_covered"] = max([v for v in res["sr_marks"].values() if isinstance(v, int)] or [0])


CELLS.update({"srmt": cell_srmt, "srmt_off": cell_srmt, "osrng": cell_osrng, "osrng_off": cell_osrng, "osres": cell_osres,
              "lorabf16": cell_lorabf16, "lorabf16_fp16": cell_lorabf16})
_G21_ENV.update({
    "srmt": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None, "UNSLOTH_BF16_SR_MULTI_TENSOR": None},
    "srmt_off": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None, "UNSLOTH_BF16_SR_MULTI_TENSOR": "0"},
    "osrng": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None, "UNSLOTH_OFFLOAD_OPTIMIZER_STATE": "1",
              "UNSLOTH_OFFLOAD_OPTIMIZER_STATE_SEGMENT_MB": "1", "UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT": "0"},
    "osrng_off": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None, "UNSLOTH_OFFLOAD_OPTIMIZER_STATE": "1",
                  "UNSLOTH_OFFLOAD_OPTIMIZER_STATE_SEGMENT_MB": "0", "UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT": "0"},
    "osres": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None, "UNSLOTH_OFFLOAD_OPTIMIZER_STATE": "1",
              "UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT": "0.25"},
    "lorabf16": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None},
    "lorabf16_fp16": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None},
})


# ---------------------------------------------------------------------------------------------------------------
# Gate 24 cells, group B (2026-11-28): decode / RL / QAT merges between gate 23 AFTER (unsloth 33caeb68cf / zoo
# 30121e8d72) and gate 24 AFTER (unsloth cef0a8dca5 / zoo 3713f5ea4f). New paths record 0 / "absent" at BEFORE.
#   decst / decst_off   unsloth #20220 decode CUDA graphs, one capture stream per captured step
#   decrc / decrc_off   unsloth #20211 decode row compaction (generic graphs: refused on HIP by design)
#   opdf / opdf_off     unsloth #20212 OPD teacher scoring from hidden states through the zoo head kernel
#   qatf8 / qatf8_off   unsloth #20234 fp8 QAT straight-through fake quantizer backward
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "decst": "Qwen2.5-0.5B projection shapes (2 layers, random, built here) FastLanguageModel: generate b16 -> b64 -> empty_cache -> b64, decode graphs forced (unsloth #20220 per-step capture streams)",
    "decst_off": "as decst with UNSLOTH_DECODE_CUDA_GRAPHS=0 (eager twin)",
    "decrc": "tiny Qwen3 FastModel, 32 left-padded rows, static cache, EOS ids spread so rows stop at different steps, generic decode graphs (unsloth #20211 row compaction)",
    "decrc_off": "as decrc with UNSLOTH_DECODE_COMPACT_ROWS=0",
    "opdf": "tiny Qwen3 LoRA GRPO with unsloth_distillation_coef (adapter-off teacher) + direct score_completion_logps (unsloth #20212 hidden-state scoring)",
    "opdf_off": "as opdf with UNSLOTH_OPD_FUSED_SCORING=0",
    "qatf8": "small Qwen3 LoRA + QAT fp8-fp8 through SFTTrainer + standalone Float8FakeQuantizer backward (unsloth #20234 STE)",
    "qatf8_off": "as qatf8 with UNSLOTH_QAT_FP8_STE=0",
})


def _decst_model_dir():
    """Qwen2.5-0.5B projection shapes, 2 layers, seeded random bf16 weights, Coder tokenizer (the PR's repro)."""
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    d = os.path.join(os.path.dirname(os.path.abspath(args.out)), "decst_qwen2")
    if os.path.exists(os.path.join(d, "config.json")):
        return d
    tok = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5-Coder")
    cfg = Qwen2Config(vocab_size = 151936, hidden_size = 896, intermediate_size = 4864, num_hidden_layers = 2,
                      num_attention_heads = 14, num_key_value_heads = 2, tie_word_embeddings = True,
                      max_position_embeddings = 32768, rope_theta = 1000000.0)
    torch.manual_seed(0)
    Qwen2ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(d)
    tok.save_pretrained(d)
    return d


def cell_decst():
    """unsloth #20220: batch 16 then batch 64 (keep_only drops the b16 step) then empty_cache then b64 again, graphs
    forced (G.ENABLED = True, as the PR test) vs the eager twin. Records capture streams per call (spy on G._begin),
    live StreamClaims (engagement, absent at BEFORE), replays, tokens."""
    import torch
    from unsloth import FastLanguageModel
    import unsloth.models._decode_graphs as G
    versions()
    graphs = args.cell == "decst"
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(_decst_model_dir(), max_seq_length = 1024, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    prompts = ["Once upon a time there was", "The capital of France is Paris and", "def f(x):", "1, 2, 3,"] * 16
    captured = []
    begin = G._begin

    def spy(graph, pool):
        captured.append(torch.cuda.current_stream().cuda_stream)
        return begin(graph, pool)
    G._begin = spy

    def gen(bsz, on):
        G.ENABLED = on
        enc = tok(prompts[:bsz], return_tensors = "pt", padding = True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens = 32, min_new_tokens = 32, do_sample = False)
        torch.cuda.synchronize()
        return out
    stage("generate")
    eager = gen(64, False)
    gen(16, graphs)
    s16 = set(captured)
    captured.clear()
    gen(64, graphs)
    s64 = set(captured)
    # Recorded before the replay that crashes at BEFORE (illegal memory access), so both arms report them.
    res["capture_streams_b16"] = len(s16)
    res["capture_streams_b64"] = len(s64)
    res["capture_stream_overlap"] = len(s16 & s64)
    res["graph_keys"] = safe(lambda: [str(k[0]) for k in G._state(model).graphs])
    res["stream_claims"] = len(G._CLAIMS) if hasattr(G, "_CLAIMS") else "absent"
    res["engaged"] = int(res["stream_claims"]) if isinstance(res["stream_claims"], int) else 0
    torch.cuda.empty_cache()
    stage("replay_after_empty_cache")
    r0 = safe(lambda: G.stats(model).get("replays"))
    again = gen(64, graphs)
    G.ENABLED = None
    res["stats"] = safe(lambda: {k: v for k, v in G.stats(model).items() if isinstance(v, (int, float, str, bool))})
    res["replays_before_last"] = r0
    res["replays_after_last"] = safe(lambda: G.stats(model).get("replays"))
    res["tokens_eq_eager"] = bool(torch.equal(again, eager))
    res["tokens_hash"] = hash(tuple(again[:, -32:].flatten().tolist())) & 0xFFFFFFFF
    res["finite"] = True
    res["losses"] = None


def cell_decrc():
    """unsloth #20211: FastModel tiny Qwen3, 32 rows, static cache, greedy, EOS ids chosen from an eager probe so rows
    stop at different steps; eager (generic graphs off) vs default graphs. Records STATS (compactions; absent at
    BEFORE), whether generic graphs are available (HIP refuses them: _generic_decode_graphs._Cuda.available)."""
    import torch
    from unsloth import FastModel
    versions()
    stage("load")
    model, tok = FastModel.from_pretrained(MODELS["bswap"], max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    FastModel.for_inference(model)
    dev = model.get_input_embeddings().weight.device
    enc = _rows_prompt(tok, dev, 32)
    new = 24
    gm = __import__("unsloth.models._generic_decode_graphs", fromlist = ["x"])
    res["generic_available"] = safe(gm._Cuda.available)
    try:
        R = __import__("unsloth.models._decode_row_compaction", fromlist = ["x"])
    except Exception as e:  # noqa: BLE001
        R = None
        res["compaction_module"] = f"absent ({type(e).__name__})"

    def gen(generic, eos):
        if generic:
            os.environ.pop("UNSLOTH_DECODE_GENERIC_GRAPHS", None)
        else:
            os.environ["UNSLOTH_DECODE_GENERIC_GRAPHS"] = "0"
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens = new, do_sample = False, cache_implementation = "static",
                                 pad_token_id = 0, eos_token_id = eos, use_cache = True)
        torch.cuda.synchronize()
        return out[:, enc["input_ids"].shape[1]:]
    stage("probe")
    probe = gen(False, None)
    rows = probe.shape[0]
    eos = sorted({int(probe[r, 2 + (r * 5) % (new - 4)]) for r in range(0, rows, 2)})
    hits = torch.isin(probe, torch.tensor(eos, device = probe.device))
    first = torch.where(hits.any(1), hits.float().argmax(1), torch.full((rows,), new, device = probe.device))
    res["eos_ids"] = eos[:16]
    res["stop_steps"] = first.tolist()
    stage("generate")
    eager = gen(False, eos)
    if R is not None:
        R.STATS.clear()
    graphed = gen(True, eos)
    os.environ.pop("UNSLOTH_DECODE_GENERIC_GRAPHS", None)
    res["compaction_stats"] = dict(R.STATS) if R is not None else "absent"
    res["engaged"] = int(R.STATS.get("compactions", 0)) if R is not None else 0
    res["generic_stats"] = safe(lambda: {k: v for k, v in gm.stats(model).items() if isinstance(v, (int, float, str, bool))})
    res["tokens_eq_eager"] = bool(torch.equal(graphed, eager))
    res["rows_differ"] = int((graphed != eager).any(1).sum())
    res["tokens_hash"] = hash(tuple(graphed.flatten().tolist())) & 0xFFFFFFFF
    res["finite"] = True
    res["losses"] = None


def cell_opdf():
    """unsloth #20212: tiny Qwen3 LoRA GRPO, 2 steps, unsloth_distillation_coef 0.5 (adapter-off base teacher), then a
    direct score_completion_logps on fixed completions with the route on vs UNSLOTH_OPD_FUSED_SCORING=0 (read per
    call). Records SCORING_ROUTES (engagement; absent at BEFORE) and the max |dlogp| between the two scorings."""
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["grpo_txt"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    opd = __import__("unsloth.models._on_policy_distillation", fromlist = ["x"])
    routes = getattr(opd, "SCORING_ROUTES", None)
    ds = Dataset.from_list([{"prompt": d} for d in DOCS * 4])

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
               per_device_train_batch_size = 2, num_generations = 2, max_completion_length = 16, max_prompt_length = None,
               max_steps = 2, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False, unsloth_distillation_coef = 0.5)
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    res["routes_after_train"] = dict(routes) if routes is not None else "absent"
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["distill_logs"] = [{k: v for k, v in h.items() if "distill" in k or "teacher" in k} for h in logs][:2]
    stage("score")
    g = torch.Generator().manual_seed(1)
    V = model.get_output_embeddings().weight.shape[0]
    dev = model.get_input_embeddings().weight.device
    p_ids = torch.randint(0, V, (4, 12), generator = g).to(dev)
    p_mask = torch.ones_like(p_ids)
    p_mask[1, :3] = 0
    c_ids = torch.randint(0, V, (4, 10), generator = g).to(dev)
    c_mask = torch.ones_like(c_ids)
    c_mask[2, 7:] = 0
    model.eval()
    prior = os.environ.get("UNSLOTH_OPD_FUSED_SCORING")
    with torch.no_grad():
        got = opd.score_completion_logps(model, p_ids, p_mask, c_ids, c_mask, autocast_dtype = torch.bfloat16)
        os.environ["UNSLOTH_OPD_FUSED_SCORING"] = "0"
        ref = opd.score_completion_logps(model, p_ids, p_mask, c_ids, c_mask, autocast_dtype = torch.bfloat16)
    if prior is None:
        os.environ.pop("UNSLOTH_OPD_FUSED_SCORING", None)
    else:
        os.environ["UNSLOTH_OPD_FUSED_SCORING"] = prior
    m = c_mask.bool()
    res["score_max_abs_vs_logits"] = float((got - ref)[m].abs().max())
    res["score_mean_abs"] = float(ref[m].abs().mean())
    res["score_finite"] = bool(torch.isfinite(got[m]).all())
    res["routes_end"] = dict(routes) if routes is not None else "absent"
    res["engaged"] = int(routes.get("hidden_states", 0)) if routes is not None else 0
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None


def cell_qatf8():
    """unsloth #20234: cell_qat('fp8-fp8') (6 SFT steps), then the model's first Float8FakeQuantizer run standalone
    on a bf16 activation with cross-entropy sized upstream gradients (1e-3): fraction of exactly-zero / NaN input
    gradient. Engagement = Float8FakeQuantizer modules under Unsloth's STE forward (0 at BEFORE / kill switch)."""
    import torch
    cell_qat("fp8-fp8")
    res["env_ste"] = os.environ.get("UNSLOTH_QAT_FP8_STE")
    try:
        from torchao.quantization.qat.fake_quantizer import Float8FakeQuantizer
    except Exception as e:  # noqa: BLE001
        res["fp8_quantizer"] = f"absent: {type(e).__name__}"
        res["engaged"] = 0
        return
    fwd = Float8FakeQuantizer.__dict__.get("forward")
    marked, f, n = False, fwd, 0
    while f is not None and n < 8:
        marked = marked or bool(getattr(f, "_unsloth_fp8_ste", False))
        f, n = getattr(f, "__wrapped__", None), n + 1
    res["ste_forward_installed"] = marked
    qs = []
    import gc
    for obj in gc.get_objects():
        try:
            if isinstance(obj, Float8FakeQuantizer):
                qs.append(obj)
        except Exception:  # noqa: BLE001
            pass
    res["fp8_quantizers"] = len(qs)
    res["engaged"] = len(qs) if marked else 0
    if not qs:
        return
    stage("ste_probe")
    q = qs[0]
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(16, 256, generator = g)).to("cuda", torch.bfloat16).requires_grad_(True)
    up = (torch.randn(16, 256, generator = g) * 1e-3).to("cuda", torch.bfloat16)
    was = q.enabled if hasattr(q, "enabled") else None
    try:
        if hasattr(q, "enabled"):
            q.enabled = True
        y = q(x)
        y.backward(up)
    finally:
        if was is not None:
            q.enabled = was
    gr = x.grad.float()
    res["ste_zero_frac"] = float((gr == 0).float().mean())
    res["ste_nan_frac"] = float(torch.isnan(gr).float().mean())
    res["ste_grad_rel_vs_up"] = float(((gr - up.float()).norm() / up.float().norm()))


CELLS.update({"decst": cell_decst, "decst_off": cell_decst, "decrc": cell_decrc, "decrc_off": cell_decrc,
              "opdf": cell_opdf, "opdf_off": cell_opdf, "qatf8": cell_qatf8, "qatf8_off": cell_qatf8})
_G21_ENV.update({"decst": {"UNSLOTH_DECODE_CUDA_GRAPHS": None}, "decst_off": {"UNSLOTH_DECODE_CUDA_GRAPHS": "0"},
                 "decrc": {"UNSLOTH_DECODE_COMPACT_ROWS": None, "UNSLOTH_DECODE_CUDA_GRAPHS": "1"},
                 "decrc_off": {"UNSLOTH_DECODE_COMPACT_ROWS": "0", "UNSLOTH_DECODE_CUDA_GRAPHS": "1"},
                 "opdf": {"UNSLOTH_OPD_FUSED_SCORING": None}, "opdf_off": {"UNSLOTH_OPD_FUSED_SCORING": "0"},
                 "qatf8": {"UNSLOTH_QAT_FP8_STE": None}, "qatf8_off": {"UNSLOTH_QAT_FP8_STE": "0"}})


# ---------------------------------------------------------------------------------------------------------------
# Gate 24 cells, group C (2026-11-28): layer-major / MoE / zoo merges between gate 23 AFTER (unsloth 33caeb68cf /
# zoo 30121e8d72) and gate 24 AFTER (unsloth cef0a8dca5 / zoo 3713f5ea4f). Each records an integer engagement
# count of its new path (`g24_engaged`) and has a kill / reference twin. New paths record 0 / "absent" at BEFORE.
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "lmmoe": "unsloth #20158 + zoo #2965: 6-layer tiny Qwen3-MoE (router aux on), FastModel LoRA, offload_layers = 2, Trainer GA 3, UNSLOTH_OFFLOAD_LAYER_MAJOR=1",
    "lmmoe_off": "as lmmoe with UNSLOTH_OFFLOAD_LAYER_MAJOR=0 (reference)",
    "lmdrop": "unsloth #20158 + zoo #2965: 8-layer tiny Qwen3, FastModel LoRA lora_dropout 0.1, offload_layers = 2, Trainer GA 3, UNSLOTH_OFFLOAD_LAYER_MAJOR=1",
    "lmdrop_off": "as lmdrop with UNSLOTH_OFFLOAD_LAYER_MAJOR=0 (reference)",
    "moegc": "unsloth #20189: FastModel tiny Qwen3-MoE (router_aux_loss_coef 0.001, output_router_logits False) LoRA, GC 'unsloth', manual loop: Unsloth reentrant checkpoint calls",
    "moegc_aux": "as moegc with output_router_logits True (aux loss on: non-reentrant at both arms, reference)",
    "moeload": "unsloth #20200: tiny Qwen3-MoE (output_router_logits True) SFTTrainer 3 steps, UNSLOTH_LOG_MOE_LOAD=1 + _DUMP: ep rank load / dead expert keys, dump lines",
    "moeload_off": "as moeload without UNSLOTH_LOG_MOE_LOAD (reference)",
    "bshuf": "zoo #2969: block swap codec encode (bf16 tiny-model + synthetic regions, fp8 bytes) and DeviceDecoder fetch on the GPU: kind per region, Triton self-check, bit-exact round trip",
    "bshuf_v1": "as bshuf with UNSLOTH_BLOCK_SWAP_CODEC=v1 (kill switch)",
    "flapr": "zoo #2990: vendored fla chunk_bwd_dqkwg (128x128 tile) + chunk_gated_delta_rule fwd/bwd, cold autotune: never-win configs dropped (0 on ROCm by design)",
    "flapr_off": "as flapr with UNSLOTH_FLA_AUTOTUNE_PRUNE=0 (kill switch)",
    "mx4mse": "unsloth #20143: load_in_4bit='mxfp4' on-the-fly tiny Qwen3 (default mse), 3 LoRA steps: exponents raised by mse, packed sha",
    "mx4rtn": "as mx4mse with UNSLOTH_MXFP4_WEIGHT_QUANT=rtn (previous bytes)",
    "mimal": "unsloth #20215: subprocess `import unsloth`, MIMALLOC_PURGE_DELAY afterwards (10000 on Windows at AFTER; no-op on Linux)",
    "mimal_off": "as mimal with UNSLOTH_CPU_HEAP_REUSE=0 (kill switch)",
})
_G21_ENV.update({
    "lmmoe": {"UNSLOTH_OFFLOAD_LAYER_MAJOR": "1"}, "lmmoe_off": {"UNSLOTH_OFFLOAD_LAYER_MAJOR": "0"},
    "lmdrop": {"UNSLOTH_OFFLOAD_LAYER_MAJOR": "1"}, "lmdrop_off": {"UNSLOTH_OFFLOAD_LAYER_MAJOR": "0"},
    "moeload": {"UNSLOTH_LOG_MOE_LOAD": "1"}, "moeload_off": {"UNSLOTH_LOG_MOE_LOAD": None, "UNSLOTH_LOG_MOE_LOAD_DUMP": None},
    "bshuf": {"UNSLOTH_BLOCK_SWAP_CODEC": None}, "bshuf_v1": {"UNSLOTH_BLOCK_SWAP_CODEC": "v1"},
    "flapr": {"UNSLOTH_FLA_AUTOTUNE_PRUNE": None, "UNSLOTH_FLA_FULL_AUTOTUNE": None, "FLA_CACHE_MODE": None},
    "flapr_off": {"UNSLOTH_FLA_AUTOTUNE_PRUNE": "0", "UNSLOTH_FLA_FULL_AUTOTUNE": None, "FLA_CACHE_MODE": None},
    "mx4mse": {"UNSLOTH_MXFP4_WEIGHT_QUANT": None}, "mx4rtn": {"UNSLOTH_MXFP4_WEIGHT_QUANT": "rtn"},
})


def _tiny_qwen3moe(layers = 6, aux = True):
    """Seeded tiny Qwen3-MoE (MODELS['moe'] config, `layers` decoder layers), built once next to --out."""
    import torch
    import transformers
    d = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"tiny_qwen3moe_{layers}l_{int(aux)}")
    if not os.path.isfile(os.path.join(d, "config.json")):
        cfg = transformers.AutoConfig.from_pretrained(MODELS["moe"])
        cfg.num_hidden_layers = layers
        if getattr(cfg, "layer_types", None):
            cfg.layer_types = [cfg.layer_types[0]] * layers
        cfg.output_router_logits = bool(aux)
        cfg.router_aux_loss_coef = 0.01 if aux else 0.001
        torch.manual_seed(0)
        m = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype = torch.bfloat16)
        tmp = f"{d}.tmp{os.getpid()}"
        m.save_pretrained(tmp)
        transformers.AutoTokenizer.from_pretrained(MODELS["moe"]).save_pretrained(tmp)
        del m
        try:
            os.rename(tmp, d)
        except OSError:
            pass
    res["model_dir"] = d
    return d


def _g24_rows(tt, n = 24, seq = 48):
    import torch
    words = (DOCS[0] + " " + DOCS[1]).split()
    rows = [" ".join(words[(i * 3) % len(words):] + words[: (i * 3) % len(words)]) for i in range(n)]
    enc = tt(rows, padding = "max_length", truncation = True, max_length = seq, return_tensors = "pt")

    class _Rows(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            ids, am = enc["input_ids"][i], enc["attention_mask"][i]
            lab = ids.clone()
            lab[am == 0] = -100
            return {"input_ids": ids, "attention_mask": am, "labels": lab}
    return _Rows()


def cell_g24_lm():
    """unsloth #20158 / #20230 + zoo #2965: layer-major GA under offload_layers for MoE (router aux loss) and
    dropout models (cell_lmga's harness). lmmoe / lmdrop: UNSLOTH_OFFLOAD_LAYER_MAJOR=1; *_off: "0". On a
    unified-memory GPU (gfx1151) Unsloth refuses offload_layers (unsloth/models/_utils.py _check_block_swap), so
    the cell records that refusal and installs the zoo BlockSwap directly (the engine still runs on ROCm).
    Engagement: layer-major windows. Head: windows > 0, losses + LoRA sha bitwise equal to the off twin."""
    import contextlib
    import io
    import torch
    import transformers
    from unsloth import FastModel
    versions()
    moe = args.cell.startswith("lmmoe")
    res["env_layer_major"] = os.environ.get("UNSLOTH_OFFLOAD_LAYER_MAJOR")
    stage("build")
    d = _tiny_qwen3moe(6, aux = True) if moe else _tiny_qwen3_8l()
    stage("load")
    model, tok = FastModel.from_pretrained(d, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    buf = io.StringIO()
    kw = dict(r = 16, lora_alpha = 32, lora_dropout = 0.0 if moe else 0.1, bias = "none", finetune_vision_layers = False,
              finetune_language_layers = True, finetune_attention_modules = True, finetune_mlp_modules = True,
              use_gradient_checkpointing = "unsloth", random_state = 0)
    direct = os.environ.get("G24_LM_DIRECT") == "1"  # preflight only: the UMA route on a discrete card
    try:
        if direct:
            raise ValueError("G24_LM_DIRECT=1 (forced direct zoo BlockSwap)")
        with contextlib.redirect_stdout(buf):
            model = FastModel.get_peft_model(model, offload_layers = 2, **kw)
        res["offload_via"] = "get_peft_model(offload_layers = 2)"
    except (TypeError, ValueError) as e:
        res["uma_refused"] = "unified-memory" in str(e)
        res["offload_via"] = f"get_peft_model refused offload_layers ({e})"[:240]
        # The refusal can come after PEFT already wrapped the model (gfx1151: NoMatchingPeftModuleError on a
        # second get_peft_model): record that, then reload the base model before the plain LoRA wrap.
        res["wrapped_before_refusal"] = hasattr(model, "peft_config")
        if res["wrapped_before_refusal"] or direct:
            del model
            model, tok = FastModel.from_pretrained(d, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
        # Gate 25: the product skips the default keep-layers planner (#20255) on block-swapped models
        # (skip_checkpointing reads model._unsloth_block_swap); this plain wrap runs before the direct BlockSwap
        # below exists, so turn the planner off as offload_layers would, else every layer is kept and no
        # layer-major window can run.
        os.environ["UNSLOTH_GC_KEEP_LAYERS"] = "0"
        res["gc_keep_layers_forced_off"] = True
        model = FastModel.get_peft_model(model, **kw)
    try:
        lm = __import__("unsloth.models._layer_major_ga", fromlist = ["x"])
    except Exception as e:  # noqa: BLE001
        lm = None
        res["layer_major_module"] = f"absent ({type(e).__name__})"
    try:
        eng = __import__("unsloth_zoo.block_swap_layer_major", fromlist = ["x"])
        eng.layer_major_stats(reset = True)
    except Exception as e:  # noqa: BLE001
        eng = None
        res["layer_major_engine"] = f"absent ({type(e).__name__})"
    sw = None
    for m in model.modules():
        if isinstance(m, torch.nn.ModuleList) and m.__dict__.get("_unsloth_block_swap") is not None:
            sw = m.__dict__["_unsloth_block_swap"]
    if sw is None:
        from unsloth_zoo import block_swap as bsm
        with contextlib.redirect_stdout(buf):
            dl = bsm.find_decoder_layers(model)
            sw = bsm.BlockSwap(dl, 2, model = model)
        # As Unsloth's finish_block_swap_load: the layer-major hook finds the swap on the decoder ModuleList.
        dl.__dict__["_unsloth_block_swap"] = sw
        res["offload_via"] = str(res.get("offload_via")) + " + direct zoo BlockSwap(2)"
    res["swap_indices"] = sorted(getattr(sw, "indices", []) or [])
    res["trainer_patched"] = bool(getattr(transformers.Trainer.training_step, "_unsloth_layer_major", False))
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    targs = _cfg(transformers.TrainingArguments, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_" + args.cell),
                 per_device_train_batch_size = 2, gradient_accumulation_steps = 3, max_steps = 3, learning_rate = 5e-3,
                 logging_steps = 1, report_to = "none", save_strategy = "no", seed = 0, data_seed = 0, dataloader_num_workers = 0,
                 optim = "adamw_torch", lr_scheduler_type = "constant", warmup_steps = 0, bf16 = True, disable_tqdm = True,
                 remove_unused_columns = False)
    trainer = transformers.Trainer(model = model, args = targs, train_dataset = _g24_rows(tt))
    if lm is not None:
        layers, swapper = lm._block_swap_layers(trainer.model)
        res["layer_major_ineligible"] = safe(lambda: lm.layer_major_ineligible(trainer, trainer.model, layers, swapper)) if swapper is not None else "no block swap found"
        res["layer_major_mode"] = safe(lm._mode)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    with contextlib.redirect_stdout(buf):
        trainer.train()
    peak()
    out = buf.getvalue()
    print(out)
    res["offload_messages"] = [ln.strip()[:300] for ln in out.splitlines() if "offload_layers" in ln or "layer-major" in ln or "one after another" in ln][:12]
    st = dict(eng.layer_major_stats()) if eng is not None else {}
    res["layer_major_stats"] = st or "absent"
    res["lm_windows"] = st.get("windows", 0) if st else 0
    res["lm_aborts"] = st.get("aborts", 0) if st else 0
    res["lm_last_abort"] = st.get("last_abort") if st else None
    res["g24_engaged"] = int(res["lm_windows"] or 0)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["weight_sha"] = _params_sha(model)
    res["hf_grad_norms"] = [h.get("grad_norm") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])


def _ckpt_counters(model):
    """Wrap every layer's _gradient_checkpointing_func (what GradientCheckpointingLayer calls) and count calls per
    resolved checkpoint: the reentrant route (torch's / zoo's checkpoint, no _unsloth_original) vs the
    non-reentrant wrapper (_unsloth_original) vs anything else."""
    import functools
    box = {}

    def kind(f):
        g = f.func if isinstance(f, functools.partial) else f
        if getattr(g, "_unsloth_original", None) is not None:
            return "non_reentrant_wrapper"
        mod, name = str(getattr(g, "__module__", "")), str(getattr(g, "__name__", type(g).__name__))
        # unsloth/models/vision.py _reentrant_checkpoint: torch's checkpoint (Unsloth patches its reentrant
        # Function for "unsloth" GC) or zoo's shims are the reentrant route #20189 keeps.
        reent = mod == "torch.utils.checkpoint" or mod.startswith("unsloth_zoo")
        return ("reentrant:" if reent else "other:") + f"{mod}.{name}"
    for m in model.modules():
        f = m.__dict__.get("_gradient_checkpointing_func")
        if f is None or getattr(f, "_g24_wrapped", False):
            continue
        k = kind(f)
        box.setdefault(k, 0)

        def wrapped(*a, _f = f, _k = k, **kw):
            box[_k] += 1
            return _f(*a, **kw)
        wrapped._g24_wrapped = True
        m._gradient_checkpointing_func = wrapped
    return box


def cell_g24_moegc():
    """unsloth #20189: MoE with router_aux_loss_coef > 0 but output_router_logits False keeps Unsloth's reentrant
    offloaded checkpoint (BEFORE forced torch's non-reentrant one at load). moegc_aux: output_router_logits True
    (non-reentrant at both arms). Engagement: Unsloth checkpoint Function calls over 3 steps."""
    import torch
    import torch.utils.checkpoint as tc
    from unsloth import FastModel
    versions()
    stage("build")
    d = _tiny_qwen3moe(2, aux = args.cell == "moegc_aux")
    stage("load")
    model, tok = FastModel.from_pretrained(d, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    res["torch_checkpoint_non_reentrant_installed"] = getattr(tc.checkpoint, "_unsloth_original", None) is not None
    res["router_aux_switch_armed"] = any("_unsloth_router_aux_gc_switch" in m.__dict__ for m in model.modules())
    dev = model.get_input_embeddings().weight.device
    box = _ckpt_counters(model)
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    manual_loop(model, text_batch(tok, dev), 3)
    peak()
    res["unsloth_ckpt_calls"] = dict(box)
    res["torch_checkpoint_non_reentrant_after"] = getattr(tc.checkpoint, "_unsloth_original", None) is not None
    res["g24_engaged"] = int(sum(v for k, v in box.items() if k.startswith("reentrant:")))


def cell_g24_moeload():
    """unsloth #20200: UNSLOTH_LOG_MOE_LOAD=1 with a dump path on a tiny Qwen3-MoE (output_router_logits True)
    through TRL SFTTrainer. Records the moe_* keys logged, the dump lines. Engagement: logged steps carrying
    moe_ep2_rank_max_mean (new at AFTER)."""
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    versions()
    dump_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"{args.cell}_moe_dump.jsonl")
    if os.path.exists(dump_path):
        os.remove(dump_path)
    if args.cell == "moeload":
        os.environ["UNSLOTH_LOG_MOE_LOAD_DUMP"] = dump_path
    res["env_moe_load"] = os.environ.get("UNSLOTH_LOG_MOE_LOAD")
    stage("build")
    d = _tiny_qwen3moe(2, aux = True)
    stage("load")
    model, tok = FastModel.from_pretrained(d, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     finetune_vision_layers = False, finetune_language_layers = True,
                                     finetune_attention_modules = True, finetune_mlp_modules = True,
                                     use_gradient_checkpointing = "unsloth", random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_list([{"text": t} for t in DOCS * 4])
    cfg = _cfg(SFTConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_" + args.cell),
               per_device_train_batch_size = 2, max_steps = 3, learning_rate = 5e-4, logging_steps = 1, report_to = "none",
               save_strategy = "no", seed = 0, bf16 = True, max_length = 64, dataset_text_field = "text", packing = False,
               dataset_num_proc = 1)
    trainer = SFTTrainer(model = model, args = cfg, train_dataset = ds, processing_class = tt)
    res["moe_callback"] = [type(c).__name__ for c in trainer.callback_handler.callbacks if "MoE" in type(c).__name__]
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["moe_keys"] = sorted({k for h in logs for k in h if k.startswith("moe_")})
    res["moe_logs"] = [{k: v for k, v in h.items() if k.startswith("moe_") and not k.startswith("moe_load_layer")} for h in logs][:3]
    lines = []
    if os.path.exists(dump_path):
        with open(dump_path, encoding = "utf-8") as fh:
            lines = [json.loads(ln) for ln in fh if ln.strip()]
    res["dump_lines"] = len(lines)
    res["dump_first"] = {k: (v if k != "hard" else str(v)[:200]) for k, v in (lines[0].items() if lines else {})}
    res["g24_engaged"] = sum(1 for h in logs if "moe_ep2_rank_max_mean" in h)
    finish_losses([float(h["loss"]) for h in logs])


def cell_g24_bshuf():
    """zoo #2969: block swap codec regions encoded on the host and decoded on the card through DeviceDecoder.fetch
    (the product decode path, Triton when its self-check passes). Regions: the tiny Llama's bf16 weights, 2M
    synthetic bf16 words, fp8 bytes (kind 'bytes', AFTER only). Records per region: codec kind, encoded / raw
    bytes, decoder use_triton, bit-exact round trip. Engagement: Huffman regions decoded bit-exact on the card."""
    import inspect
    import torch
    from unsloth_zoo import block_swap_codec as C
    versions()
    dev = torch.device("cuda", torch.cuda.current_device())
    res["codec_env"] = os.environ.get("UNSLOTH_BLOCK_SWAP_CODEC")
    res["huff_enabled"] = safe(C.huff_enabled) if hasattr(C, "huff_enabled") else "absent"
    res["triton_decode_available"] = safe(C.triton_decode_available)
    sc = C.self_check(dev)
    res["self_check"] = list(sc) if isinstance(sc, tuple) else sc
    res["huff_broken"] = dict(getattr(C, "_HUFF_BROKEN", {"absent": True}))
    has_kind = "kind" in inspect.signature(C.encode_region).parameters
    stage("build")
    from safetensors.torch import load_file
    bl = built_llama()
    sd = {}
    for f in sorted(os.listdir(bl)):
        if f.endswith(".safetensors"):
            sd.update(load_file(os.path.join(bl, f)))
    flat = torch.cat([t.reshape(-1).to(torch.bfloat16) for _, t in sorted(sd.items())])
    g = torch.Generator().manual_seed(0)
    regions = [("tiny_llama_bf16", flat.view(torch.uint8), "bf16"),
               ("synthetic_bf16", (torch.randn(1 << 21, generator = g) * 0.02).to(torch.bfloat16).view(torch.uint8), "bf16")]
    if hasattr(torch, "float8_e4m3fn"):
        regions.append(("fp8_bytes", (torch.randn(1 << 21, generator = g) * 4).to(torch.float8_e4m3fn).view(torch.uint8), "bytes"))
    chunk = 4 * C.GROUP
    out_rows, engaged = {}, 0
    stage("decode")
    for name, raw, kind in regions:
        raw = raw[: raw.numel() - raw.numel() % 512].contiguous()
        row = {"raw_nbytes": int(raw.numel())}
        try:
            if kind == "bytes" and not has_kind:
                row["result"] = "absent (encode_region has no kind)"
                out_rows[name] = row
                continue
            enc = C.encode_region(raw, chunk = chunk, kind = kind) if has_kind else C.encode_region(raw, chunk = chunk)
            if enc is None:
                row["result"] = "not encoded (ratio / escapes)"
                out_rows[name] = row
                continue
            parts, codec = enc
            blob = torch.zeros(codec.nbytes, dtype = torch.uint8)
            C.write_parts(blob, parts)
            huff = getattr(codec, "kind", "v1") == "huff"
            stg = codec.max_chunk_nbytes if huff else min(codec.chunk, codec.words) * 3 // 2
            dec = C.DeviceDecoder(dev, stg, codec.aux_nbytes, use_triton = bool(res["self_check"][1]) if isinstance(res["self_check"], list) else True)
            out = torch.full((codec.raw_nbytes,), 0xAB, dtype = torch.uint8, device = dev)
            done = torch.cuda.Event()
            cs = torch.cuda.Stream(device = dev)
            cs.wait_stream(torch.cuda.current_stream(dev))
            dec.fetch(codec, blob, out, cs, done)
            torch.cuda.current_stream(dev).wait_event(done)
            exact = bool(torch.equal(out.cpu(), raw))
            row.update(kind = getattr(codec, "kind", "v1"), mode = getattr(codec, "mode", None), enc_nbytes = int(codec.nbytes),
                       ratio = round(codec.nbytes / raw.numel(), 4), use_triton = dec.use_triton, failed = str(dec.failed)[:200] if dec.failed else None,
                       exact = exact)
            if huff and exact:
                engaged += 1
            if not exact:
                res.setdefault("mismatch", []).append(name)
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"[:300]
            res.setdefault("mismatch", []).append(name)
        out_rows[name] = row
    res["regions"] = out_rows
    res["g24_engaged"] = engaged
    res["finite"] = not res.get("mismatch")


def cell_g24_flapr():
    """zoo #2990: cold autotune of vendored fla kernels (chunk_bwd_dqkwg on a 128x128 tile, then
    chunk_gated_delta_rule fwd + bwd, bf16). Counts prune_configs calls and the configs _drop_never_win drops;
    the prune returns early on ROCm (torch.version.hip), so 0 there by design. Records finite outputs / grads."""
    import torch
    versions()
    from unsloth_zoo.temporary_patches.fla_vendor import patch_vendor_fla
    patch_vendor_fla()
    import fla.ops.utils.cache as cm
    import fla.ops.common.chunk_o as chunk_o
    res["fla_cache_file"] = cm.__file__
    res["torch_version_hip"] = torch.version.hip
    stats = {"prune_calls": 0, "offered": 0, "kept": 0, "kernels": {}}
    dn = getattr(cm, "_drop_never_win", None)
    res["drop_never_win"] = "present" if dn is not None else "absent"
    res["prune_enabled"] = safe(cm._autotune_prune_enabled) if hasattr(cm, "_autotune_prune_enabled") else "absent"
    if dn is not None:
        def _dnw(autotuner, configs, kwargs, *a, **k):
            kept = dn(autotuner, configs, kwargs, *a, **k)
            name = getattr(autotuner, "kernel_name", "?")
            stats["prune_calls"] += 1
            stats["offered"] += len(configs)
            stats["kept"] += len(kept)
            r = stats["kernels"].setdefault(name, [0, 0])
            r[0] += len(configs)
            r[1] += len(kept)
            return kept
        cm._drop_never_win = _dnw
    else:
        real = cm.CachedAutotuner.prune_configs

        def _pc(self, kwargs, *a, **k):
            out = real(self, kwargs, *a, **k)
            stats["prune_calls"] += 1
            stats["offered"] += len(out)
            stats["kept"] += len(out)
            r = stats["kernels"].setdefault(getattr(self, "kernel_name", "?"), [0, 0])
            r[0] += len(out)
            r[1] += len(out)
            return out
        cm.CachedAutotuner.prune_configs = _pc
    dev = "cuda"
    stage("dqkwg")
    g0 = torch.Generator(device = dev).manual_seed(0)
    B, T, H, D, BT = 1, 128, 2, 128, 64
    NT = T // BT
    mk = lambda *s: torch.randn(*s, device = dev, generator = g0) * 0.2  # noqa: E731
    q, k, v, do, w, dv = (mk(B, T, H, D).to(torch.bfloat16) for _ in range(6))
    h = (torch.randn(B, NT, H, D, D, device = dev, generator = g0)).to(torch.bfloat16)
    dh = (torch.randn(B, NT, H, D, D, device = dev, generator = g0)).to(torch.bfloat16)
    g = -torch.rand(B, T, H, device = dev, generator = g0) * 0.1
    run = chunk_o.chunk_bwd_dqkwg(q, k, v, do = do, h = h, dh = dh, w = w, dv = dv, g = g, scale = D ** -0.5, chunk_size = BT)
    res["dqkwg_finite"] = all(bool(torch.isfinite(t).all()) for t in run if torch.is_tensor(t))
    stage("gdn")
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        q2, k2, v2 = (torch.randn(1, 128, 2, 64, device = dev, generator = g0).to(torch.bfloat16).requires_grad_() for _ in range(3))
        k2n = torch.nn.functional.normalize(k2.float(), dim = -1).to(torch.bfloat16)
        gg = (-torch.rand(1, 128, 2, device = dev, generator = g0) * 0.1).requires_grad_()
        beta = torch.rand(1, 128, 2, device = dev, generator = g0).to(torch.bfloat16).requires_grad_()
        o = chunk_gated_delta_rule(q2, k2n, v2, gg, beta)
        o = o[0] if isinstance(o, tuple) else o
        o.float().pow(2).sum().backward()
        res["gdn_finite"] = bool(torch.isfinite(o).all()) and all(bool(torch.isfinite(t.grad).all()) for t in (q2, k2, v2, gg, beta))
    except Exception as e:  # noqa: BLE001
        res["gdn_finite"] = False
        res["gdn_error"] = f"{type(e).__name__}: {e}"[:400]
    torch.cuda.synchronize()
    res["prune_stats"] = stats
    res["configs_dropped"] = stats["offered"] - stats["kept"]
    res["g24_engaged"] = int(res["configs_dropped"])
    res["finite"] = bool(res.get("dqkwg_finite")) and bool(res.get("gdn_finite"))


def cell_g24_mx4():
    """unsloth #20143: FastLanguageModel load_in_4bit = 'mxfp4' (on-the-fly, the PR's tests/_onthefly_fp4_case.py
    harness as cell_otf), 3 LoRA steps. Wraps fp4_quantize_weight (sha of every packed / scale output) and
    _raise_clipping_exponents_ (blocks whose exponent mse raised; absent at BEFORE). Head: mx4mse raises > 0
    blocks and its packed sha differs from mx4rtn; mx4rtn raises 0."""
    import hashlib
    import torch
    versions()
    import unsloth.kernels.fp4_quantize as fq
    res["mxfp4_env"] = os.environ.get("UNSLOTH_MXFP4_WEIGHT_QUANT")
    res["mxfp4_method"] = safe(fq.mxfp4_weight_quant_method) if hasattr(fq, "mxfp4_weight_quant_method") else "absent"
    hsh = hashlib.sha256()
    box = {"weights": 0, "raised": 0, "tried_calls": 0}
    real_q = fq.fp4_quantize_weight

    def _q(weight, fmt, *a, **k):
        out = real_q(weight, fmt, *a, **k)
        box["weights"] += 1
        for t in out:
            hsh.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes() if t.element_size() == 1 else t.detach().float().cpu().numpy().tobytes())
        return out
    fq.fp4_quantize_weight = _q
    rce = getattr(fq, "_raise_clipping_exponents_", None)
    res["mse_function"] = "present" if rce is not None else "absent"
    if rce is not None:
        def _r(w, bmax, e):
            before = e.clone()
            rce(w, bmax, e)
            box["tried_calls"] += 1
            box["raised"] += int((e != before).sum())
        fq._raise_clipping_exponents_ = _r
    path = os.path.join(_src_tests_dir(), "_onthefly_fp4_case.py")
    case = _load_file_module("_g24_onthefly_case", path)
    work = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"g24_{args.cell}")
    os.makedirs(work, exist_ok = True)
    d = os.path.join(work, "tiny_qwen3")
    stage("build")
    if not os.path.isfile(os.path.join(d, "config.json")):
        case.build(d)
    stage("train")
    rep = case.run_case(d, "FastLanguageModel", "mxfp4", work, steps = 3)
    res["report"] = {k: v for k, v in rep.items() if k not in ("losses", "grad_norms")}
    res["quantized_weights"] = box["weights"]
    res["mse_raised_blocks"] = box["raised"]
    res["packed_sha"] = hsh.hexdigest()[:24]
    res["g24_engaged"] = int(box["raised"])
    peak()
    finish_losses(rep.get("losses") or [])


def cell_g24_mimal():
    """unsloth #20215: `import unsloth` in a fresh subprocess (torch not yet imported, MIMALLOC_PURGE_DELAY unset):
    the head sets MIMALLOC_PURGE_DELAY=10000 on Windows before torch loads; Linux / the kill switch
    (UNSLOTH_CPU_HEAP_REUSE=0, mimal_off) leave it unset. Engagement: 1 when the subprocess saw 10000."""
    import platform
    import subprocess
    versions()
    env = {k: v for k, v in os.environ.items() if k != "MIMALLOC_PURGE_DELAY"}
    if args.cell == "mimal_off":
        env["UNSLOTH_CPU_HEAP_REUSE"] = "0"
    else:
        env.pop("UNSLOTH_CPU_HEAP_REUSE", None)
    code = ("import os, sys, json\nimport unsloth\n"
            "m = None\ntry:\n    import unsloth._cpu_allocator_env as m\nexcept Exception:\n    pass\n"
            "print('G24MIMAL ' + json.dumps({'delay': os.environ.get('MIMALLOC_PURGE_DELAY'), 'module': m is not None}))\n")
    res["platform"] = platform.system()
    stage("subprocess")
    p = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 600,
                       encoding = "utf-8", errors = "replace")
    res["returncode"] = p.returncode
    got = [ln for ln in p.stdout.splitlines() if ln.startswith("G24MIMAL ")]
    if got:
        r = json.loads(got[-1][len("G24MIMAL "):])
        res["mimalloc_purge_delay"] = r.get("delay")
        res["allocator_env_module"] = r.get("module")
    else:
        res["stderr_tail"] = p.stderr[-1500:]
    res["g24_engaged"] = 1 if res.get("mimalloc_purge_delay") == "10000" else 0
    res["finite"] = p.returncode == 0 and bool(got)


CELLS.update({"lmmoe": cell_g24_lm, "lmmoe_off": cell_g24_lm, "lmdrop": cell_g24_lm, "lmdrop_off": cell_g24_lm,
              "moegc": cell_g24_moegc, "moegc_aux": cell_g24_moegc, "moeload": cell_g24_moeload, "moeload_off": cell_g24_moeload,
              "bshuf": cell_g24_bshuf, "bshuf_v1": cell_g24_bshuf, "flapr": cell_g24_flapr, "flapr_off": cell_g24_flapr,
              "mx4mse": cell_g24_mx4, "mx4rtn": cell_g24_mx4, "mimal": cell_g24_mimal, "mimal_off": cell_g24_mimal})



# ---------------------------------------------------------------------------------------------------------------
# Gate 25 cells, group D (2026-11-29): QAT merges between gate 24 AFTER (unsloth cef0a8dca5 / zoo 3713f5ea4f) and
# gate 25 AFTER (unsloth a8d2bbafe2 / zoo 528e5a14b6). New paths record 0 / "absent" at BEFORE.
#   qatdef / qatdef_base  unsloth #20218 merged QAT-LoRA Q(W + s B A) is the default (base twin: UNSLOTH_QAT_LORA_MODE
#                         =base) + #20247 base-only merged-export warning (engagement of the base twin)
#   qatdist               unsloth #20151 QAT distillation (UNSLOTH_QAT_DISTILL=0.5, the 16-bit base as teacher)
#   qatmoe / qatmoe_base  unsloth #20238 merged QAT-LoRA on MoE expert stacks + zoo #2992 MERGED_WEIGHT_HOOK export;
#                         base twin: #20232 export onto the rounded stacks + zoo #2988 MERGE_BASE_HOOK
# #20245 / #20234 fp8 STE stay in the gate 24 qatf8 cells (unit c5).
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "qatdef": "small Qwen3 LoRA + QAT int4 through SFTTrainer, no mode env (unsloth #20218: merged QAT-LoRA default)",
    "qatdef_base": "as qatdef with UNSLOTH_QAT_LORA_MODE=base + the base-only export warning (unsloth #20247)",
    "qatdist": "as qatdef with UNSLOTH_QAT_DISTILL=0.5 (unsloth #20151 QAT distillation from the 16-bit base)",
    "qatmoe": "tiny gpt-oss (1 layer, 4 experts, built here) LoRA on q_proj + both expert stacks, QAT int4 merged, 3 AdamW steps, zoo LoRA merge export (unsloth #20238 + zoo #2992)",
    "qatmoe_base": "as qatmoe with base-only QAT (stacks rounded in place), export onto the rounded stacks (unsloth #20232 + zoo #2988)",
})


def _g25d_stats():
    out = {}
    for modname, fn in (("unsloth.models._qat_lora_merged", "qat_lora_merged_stats"),
                        ("unsloth.models._qat_lora_merged_experts", "lora_merged_expert_stats"),
                        ("unsloth.models.qat_expert_stacks", "qat_expert_stack_stats"),
                        ("unsloth.models._qat_distill", "qat_distill_stats")):
        try:
            mod = __import__(modname, fromlist = ["x"])
            v = getattr(mod, fn)()
            out[fn] = {k: (x if isinstance(x, (int, float, bool, str, type(None), dict)) else repr(x)[:80]) for k, x in v.items()}
        except Exception as e:  # noqa: BLE001
            out[fn] = f"absent: {type(e).__name__}"
    return out


def cell_g25d_qat():
    """qatdef / qatdef_base / qatdist: cell_qat('int4') with the cell's env (_G21_ENV), then the merged-layer count
    (#20218), the base-only layer count and warning text from the export hook (#20247, called directly: the real
    torchao int4 save is not exercised), and the distillation step count (#20151)."""
    import warnings
    from unsloth import FastLanguageModel
    orig = FastLanguageModel.__dict__["get_peft_model"]
    orig_fn = orig.__func__ if isinstance(orig, staticmethod) else orig

    def capture(*a, **k):
        m = orig_fn(*a, **k)
        globals()["_G25D_MODEL"] = m
        return m
    FastLanguageModel.get_peft_model = staticmethod(capture)
    try:
        cell_qat("int4")
    finally:
        FastLanguageModel.get_peft_model = orig
    res["env_mode"] = os.environ.get("UNSLOTH_QAT_LORA_MODE")
    res["env_distill"] = os.environ.get("UNSLOTH_QAT_DISTILL")
    st = _g25d_stats()
    res["g25d_stats"] = st
    ml = st.get("qat_lora_merged_stats")
    res["merged_layers"] = int(ml.get("layers", 0)) if isinstance(ml, dict) else 0
    res["merged_calls"] = int(ml.get("calls", 0)) if isinstance(ml, dict) else 0
    dl = st.get("qat_distill_stats")
    res["distill_steps"] = int(dl.get("steps", 0)) if isinstance(dl, dict) else 0
    res["distill_fused"] = int(dl.get("fused", 0)) if isinstance(dl, dict) else 0
    try:
        _kd = __import__("unsloth.models._qat_distill", fromlist = ["x"])._STATS.get("last_kd")
        res["distill_last_kd"] = None if _kd is None else float(_kd)
    except Exception as e:  # noqa: BLE001
        res["distill_last_kd"] = f"absent: {type(e).__name__}"
    try:
        m = __import__("unsloth.models._qat_lora_merged", fromlist = ["x"])
        fn = getattr(m, "warn_base_only_qat_export")
    except Exception as e:  # noqa: BLE001
        res["base_only_warn"] = f"absent: {type(e).__name__}"
        res["base_only_layers"] = 0
    else:
        model = globals().get("_G25D_MODEL")
        with warnings.catch_warnings(record = True) as w:
            warnings.simplefilter("always")
            res["base_only_layers"] = int(fn(model)) if model is not None else "no model"
        res["base_only_warn"] = [str(x.message)[:160] for x in w if "base-only" in str(x.message)][:1]
    c = args.cell
    res["engaged"] = (res["distill_steps"] if c == "qatdist" else
                      res["base_only_layers"] if c == "qatdef_base" else res["merged_layers"])
    if not isinstance(res["engaged"], int):
        res["engaged"] = 0


def _g25d_gpt_oss():
    import torch
    import transformers
    torch.manual_seed(0)
    cfg = transformers.GptOssConfig(
        vocab_size = 256, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32, num_local_experts = 4,
        num_experts_per_tok = 2, layer_types = ["full_attention"])
    return transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype = torch.float32)


def cell_qatmoe():
    """unsloth #20238 / #20232 + zoo #2992 / #2988 (the PR tests' tiny gpt-oss, on the GPU, fp32): LoRA on q_proj and
    both expert stacks, _prepare_model_for_qat(int4, lora_merged = cell is qatmoe), 3 AdamW steps, then the zoo LoRA
    merge of each stack (create_lora_statistics + _merge_moe_fused_*). Records the merged expert stacks, how often the
    experts module's export hooks ran (engagement; no hook exists at BEFORE), and the exported stack vs what training
    computed: qatmoe Q(W + delta) (the stack's own quantizer on the unrounded W), qatmoe_base rounded stack + delta."""
    import torch
    import peft
    from unsloth.models._utils import _prepare_model_for_qat
    from unsloth_zoo import saving_utils as SU
    versions()
    try:
        import torchao
        res["torchao"] = torchao.__version__
    except Exception as e:  # noqa: BLE001
        res["torchao"] = f"absent: {e!r}"[:200]
    merged = args.cell == "qatmoe"
    stage("build")
    model = _g25d_gpt_oss()
    experts = model.model.layers[0].mlp.experts
    names = ("gate_up_proj", "down_proj")
    downloaded = {a: getattr(experts, a).detach().clone() for a in names}
    cfg = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"],
                          target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
    model = peft.get_peft_model(model, cfg)
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    model = model.to("cuda")
    downloaded = {a: t.to("cuda") for a, t in downloaded.items()}
    stage("prepare_qat")
    model = _prepare_model_for_qat(model, "int4", lora_merged = merged)
    wrappers = {m.parameter_name: m for m in model.modules() if type(m).__name__ == "ParamWrapper"}
    res["param_wrappers"] = sorted(wrappers)
    res["stats_after_prepare"] = _g25d_stats()
    hooks = {"_unsloth_merged_weight": 0, "_unsloth_merge_base": 0}
    for hname in hooks:
        h = experts.__dict__.get(hname)
        if h is None:
            continue

        def counted(*a, _h = h, _n = hname, **k):
            hooks[_n] += 1
            return _h(*a, **k)
        experts.__dict__[hname] = counted
    res["hooks_present"] = sorted(k for k in hooks if k in experts.__dict__)
    stage("train")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-3)
    x = torch.randint(0, 256, (2, 12), generator = torch.Generator().manual_seed(3)).to("cuda")
    model.train()
    losses = []
    for _ in range(3):
        out = model(input_ids = x, labels = x)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss))
    torch.cuda.synchronize()
    res["stats_after_train"] = _g25d_stats()
    stage("export")
    lw, _ = SU.create_lora_statistics(model, return_state_dict = False)
    stats = {s.parameter_name: s for s in lw.values() if getattr(s, "parameter_name", None)}
    res["lora_stats_stacks"] = sorted(stats)
    merge = {"gate_up_proj": SU._merge_moe_fused_gate_up_expert, "down_proj": SU._merge_moe_fused_down_proj_expert}
    exp = {}
    for name in names:
        if name not in stats or name not in wrappers:
            exp[name] = {"error": "no lora stats / wrapper"}
            continue
        try:
            with torch.no_grad():
                exported = merge[name](downloaded[name].clone(), stats[name], torch.float32, is_transposed = True).float()
                delta = wrappers[name].get_delta_weight("default").detach().float()
                live = experts._parameters[name].detach().float()  # merged: the residual R; base: the rounded stack
                plain = downloaded[name].float() + delta
                d = {"vs_plain_merge": float((exported - plain).abs().max()),
                     "vs_live_plus_delta": float((exported - (live + delta)).abs().max()),
                     "live_vs_downloaded": float((live - downloaded[name].float()).abs().max()),
                     "finite": bool(torch.isfinite(exported).all())}
                try:
                    from unsloth.models.qat_expert_stacks import _quantize_stack
                    from unsloth.models._qat_lora_merged_experts import _PLAN
                    stp = experts.__dict__[_PLAN][name]
                    qm = _quantize_stack((downloaded[name] + delta.to(downloaded[name].dtype)).to(downloaded[name].dtype),
                                         stp.quantizer, stp.transposed).float()
                    d["vs_q_of_merge"] = float((exported - qm).abs().max())
                except Exception as e:  # noqa: BLE001
                    d["vs_q_of_merge"] = f"n/a {type(e).__name__}"
            exp[name] = d
        except Exception as e:  # noqa: BLE001
            exp[name] = {"error": f"{type(e).__name__}: {e}"[:300]}
    res["export"] = exp
    res["hook_calls"] = dict(hooks)
    me = res["stats_after_train"].get("lora_merged_expert_stats")
    res["merged_stacks"] = int(me.get("stacks", 0)) if isinstance(me, dict) else 0
    res["engaged"] = hooks["_unsloth_merged_weight" if merged else "_unsloth_merge_base"]
    finish_losses(losses)
    res["decreasing"] = None


CELLS.update({"qatdef": cell_g25d_qat, "qatdef_base": cell_g25d_qat, "qatdist": cell_g25d_qat,
              "qatmoe": cell_qatmoe, "qatmoe_base": cell_qatmoe})
_G21_ENV.update({"qatdef": {"UNSLOTH_QAT_LORA_MODE": None, "UNSLOTH_QAT_LORA_MERGED": None, "UNSLOTH_QAT_DISTILL": None},
                 "qatdef_base": {"UNSLOTH_QAT_LORA_MODE": "base", "UNSLOTH_QAT_LORA_MERGED": None, "UNSLOTH_QAT_DISTILL": None},
                 "qatdist": {"UNSLOTH_QAT_LORA_MODE": None, "UNSLOTH_QAT_LORA_MERGED": None, "UNSLOTH_QAT_DISTILL": "0.5"},
                 "qatmoe": {"UNSLOTH_QAT_LORA_MODE": None, "UNSLOTH_QAT_LORA_MERGED": None},
                 "qatmoe_base": {"UNSLOTH_QAT_LORA_MODE": None, "UNSLOTH_QAT_LORA_MERGED": None}})


# ---------------------------------------------------------------------------------------------------------------
# Gate 25 cells, group E (2026-11-29): load / decode / RL / GC merges between gate 24 AFTER (unsloth cef0a8dca5 /
# zoo 3713f5ea4f) and gate 25 AFTER (unsloth a8d2bbafe2 / zoo 528e5a14b6). New paths record 0 / "absent" at BEFORE.
#   shimrows / shimrows_off  unsloth #20207 bnb stand-in 2-16 row decode (CUDA builds only: off on ROCm by design)
#   l8int8                   unsloth #20095 load_in_8bit = 'int8' -> rotated int8 LoRA base (ROCm: int8 refusal)
#   skinny                   unsloth #20243 skinny decode default on sm80: ROCm route must be unchanged (base == head)
#   gkdfg / gkdfg_off        unsloth #20242 GKD on-policy rollouts through Unsloth's unwrap + KV cache (TRL >= 0.29)
#   gcnr                     unsloth #20255 GC keep-layers under non-reentrant checkpointing + the DDP default decision
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "shimrows": "built:llama load_in_4bit under UNSLOTH_BNB_SHIM=1: Linear4bit forward on 4 / 8 rows vs dequantized reference + batch-4 generate (unsloth #20207 rows kernels)",
    "shimrows_off": "as shimrows with UNSLOTH_SHIM_ROWS=0 (kill switch)",
    "l8int8": "built:llama FastModel load_in_8bit = 'int8' (unsloth #20095) + what load_in_8bit = True resolves to on this GPU",
    "skinny": "built:llama 16-bit LoRA FastLanguageModel inference, batch-4 greedy decode + direct fast_linear_forward on 4 rows (unsloth #20243: ROCm skinny route unchanged) + faked arch decisions",
    "gkdfg": "tiny Qwen3 LoRA GKDTrainer lmbda 1 (every step on-policy), GC unsloth (unsloth #20242 experimental fast generate)",
    "gkdfg_off": "as gkdfg with UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE=0",
    "gcnr": "tiny HF Qwen3 fp32, non-reentrant GC, skip_checkpointing(model, 'auto'), 3 steps vs a checkpointed reference (unsloth #20255) + distributed default decision",
})


def _g25e_first_4bit(model):
    for name, m in model.named_modules():
        w = getattr(m, "weight", None)
        if w is not None and getattr(w, "quant_state", None) is not None and type(m).__name__.startswith("Linear4bit"):
            return name, m
    return None, None


def cell_shimrows():
    """unsloth #20207: UNSLOTH_BNB_SHIM=1 (stand-in over bitsandbytes), load_in_4bit, inference. Direct Linear4bit
    forward on 4 and 8 rows vs X @ dequantize_4bit(W).T, then a batch-4 greedy generate. Engagement = SHIM_ROWS_STATS
    calls (absent at BEFORE; 0 on ROCm by design: utils._SHIM_ROWS needs torch.version.hip None and not a +rocm torch)."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    import bitsandbytes as bnb
    res["bnb_is_shim"] = bool(getattr(bnb, "__unsloth_shim__", False))
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = True)
    FastLanguageModel.for_inference(model)
    from unsloth.kernels import utils as ku
    stats = getattr(ku, "SHIM_ROWS_STATS", None)
    res["shim_rows_flag"] = getattr(ku, "_SHIM_ROWS", "absent")
    res["shim_mma_flag"] = getattr(ku, "_SHIM_MMA", "absent")
    res["nf4_kernels"] = getattr(ku, "_USE_NF4_KERNELS", None)
    res["hip"] = torch.version.hip
    if stats is not None:
        for k in stats:
            stats[k] = 0
    name, lin = _g25e_first_4bit(model)
    res["linear4bit"] = name
    stage("rows")
    g = torch.Generator().manual_seed(7)
    errs = {}
    if lin is not None:
        from bitsandbytes.functional import dequantize_4bit
        Wd = dequantize_4bit(lin.weight.data, lin.weight.quant_state).to(torch.bfloat16)
        K = Wd.shape[1]
        for M in (4, 8):
            X = torch.randn(M, K, generator = g).to(Wd.device, torch.bfloat16)
            with torch.no_grad():
                y = lin(X).float()
                ref = (X.float() @ Wd.float().T)
            errs[M] = float((y - ref).abs().max() / ref.abs().max().clamp_min(1e-6))
    res["rows_rel_err"] = errs
    res["stats_direct"] = dict(stats) if stats is not None else "absent"
    stage("generate")
    dev = model.get_input_embeddings().weight.device
    enc = _rows_prompt(tok, dev, 4)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens = 8, do_sample = False, pad_token_id = 0)
    res["tokens_hash"] = hash(tuple(out[:, -8:].flatten().tolist())) & 0xFFFFFFFF
    res["stats_end"] = dict(stats) if stats is not None else "absent"
    res["engaged"] = int(sum(stats.values())) if stats is not None else 0
    res["finite"] = all(math.isfinite(v) for v in errs.values()) if errs else True
    res["losses"] = None


def cell_l8int8():
    """unsloth #20095: FastModel load_in_8bit = 'int8' -> a 16-bit load with float8_training = 'int8_lora'. ROCm: the
    int8 recipe refuses (as int8rec); CUDA: int8 modules, 3 LoRA steps. Records what load_in_8bit = True resolves to
    here (resolve_int8_8bit on a copy of the arguments; 'bnb' off RTX 50 / RTX PRO 6000). BEFORE: no resolver."""
    import torch
    from unsloth import FastModel
    versions()
    try:
        ofq = __import__("unsloth.models.onthefly_quant", fromlist = ["x"])
    except Exception as e:  # noqa: BLE001
        ofq = None
        res["onthefly_quant"] = f"absent ({type(e).__name__})"
    resolver = getattr(ofq, "resolve_int8_8bit", None) if ofq is not None else None
    res["resolver"] = resolver is not None
    if resolver is not None:
        res["true_device_reason"] = safe(ofq._int8_auto_device_reason) if hasattr(ofq, "_int8_auto_device_reason") else "absent"
        a = {"model_name": built_llama(), "load_in_8bit": True, "kwargs": {}}
        res["true_resolves"] = safe(lambda: resolver(a, "kwargs"))
        b = {"model_name": built_llama(), "load_in_8bit": "int8", "kwargs": {}}
        res["int8_resolves"] = safe(lambda: resolver(b, "kwargs"))
        res["int8_resolved_kwargs"] = str(b.get("kwargs"))[:200]
    res["engaged"] = int(res.get("int8_resolves") == "int8")
    stage("load")
    try:
        model, tok = FastModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                               load_in_8bit = "int8")
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        res["refusal"] = msg[:600]
        res["refused"] = "Unsloth" in msg or "int8" in msg.lower()
        res["traceback"] = traceback.format_exc()[-1500:]
        if not res["refused"]:
            raise
        res["stage"] = "refused"
        res["finite"] = None
        return
    res["refused"] = False
    res["fp8_lora_marker"] = str(getattr(model, "_unsloth_fp8_lora_recipe", None))
    model = FastModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                     target_modules = TARGETS, use_gradient_checkpointing = "unsloth", random_state = 0)
    res["int8_module_types"] = sorted({type(m).__name__ for m in model.modules() if "int8" in type(m).__name__.lower()})
    dev = model.get_input_embeddings().weight.device
    stage("train")
    manual_loop(model, text_batch(tok, dev), 3)
    peak()


def _g25e_fake_skinny(path):
    """rocm_skinny_linear.py loaded alone with the arch faked (as tests/test_rocm_skinny_linear.py _load): which
    archs take the route by default on a ROCm build and on a CUDA build."""
    import importlib.util
    import types
    import torch
    out = {}
    real_props, real_cap, real_cur = torch.cuda.get_device_properties, torch.cuda.get_device_capability, torch.cuda.current_device
    old_hip, old_cuda = torch.version.hip, torch.version.cuda
    saved = {k: os.environ.pop(k, None) for k in ("UNSLOTH_ROCM_SKINNY_LINEAR", "UNSLOTH_CUDA_SKINNY_LINEAR", "UNSLOTH_ROCM_SKINNY_LINEAR_CONFIG")}
    try:
        for build, archs in (("hip", ("gfx1151", "gfx1100", "gfx942", "gfx90a")), ("cuda", ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (7, 5)))):
            torch.version.hip = "7.0" if build == "hip" else None
            torch.version.cuda = None if build == "hip" else (old_cuda or "12.8")
            spec = importlib.util.spec_from_file_location(f"_g25e_rsl_{build}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for a in archs:
                mod._SUPPORTED.clear()
                torch.cuda.current_device = lambda: 0
                if build == "hip":
                    torch.cuda.get_device_properties = lambda i, a = a: types.SimpleNamespace(gcnArchName = a + ":sramecc-:xnack-")
                else:
                    torch.cuda.get_device_capability = lambda i = None, a = a: a
                key = a if build == "hip" else f"sm{a[0]}{a[1]}"
                out[f"{build}:{key}"] = bool(mod.skinny_linear_supported(torch.device("cuda", 0))) if mod.triton is not None else "no triton"
        return out
    finally:
        torch.cuda.get_device_properties, torch.cuda.get_device_capability, torch.cuda.current_device = real_props, real_cap, real_cur
        torch.version.hip, torch.version.cuda = old_hip, old_cuda
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def cell_skinny():
    """unsloth #20243 (sm80 joins the CUDA default; ROCm untouched): 16-bit LoRA inference, batch-4 greedy decode and
    one direct fast_linear_forward on 4 decode rows. Records rocm_skinny_linear.STATS calls, the live route decision,
    _ARCHS / _CUDA_ARCHS, token + output hashes, and faked per-arch decisions of the module file. Judged base vs head:
    everything on the ROCm side must match; only cuda:sm80 may flip."""
    import hashlib
    import torch
    from unsloth import FastLanguageModel
    versions()
    from unsloth.kernels import rocm_skinny_linear as R
    from unsloth.kernels import utils as ku
    res["archs"] = list(R._ARCHS)
    res["cuda_archs"] = [list(x) for x in getattr(R, "_CUDA_ARCHS", ())]
    res["route_enabled"] = bool(getattr(ku, "_ROCM_SKINNY_LINEAR", False))
    res["fake_decisions"] = safe(lambda: _g25e_fake_skinny(R.__file__))
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, random_state = 0)
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():  # non-zero B so the LoRA term is in the output
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_((torch.randn(p.shape, generator = g) * 0.02).to(p.dtype))
    FastLanguageModel.for_inference(model)
    dev = model.get_input_embeddings().weight.device
    res["supported_here"] = bool(R.skinny_linear_supported(dev))
    R.STATS["calls"] = 0
    stage("direct")
    proj = None
    for n, m in model.named_modules():
        if n.endswith("q_proj") and hasattr(m, "base_layer"):
            proj = m
            break
    K = proj.base_layer.weight.shape[1]
    X = (torch.randn(4, 1, K, generator = g)).to(dev, torch.bfloat16)
    with torch.no_grad():
        y = ku.fast_linear_forward(proj, X)
    res["direct_calls"] = R.STATS["calls"]
    res["direct_sha"] = hashlib.sha256(y.float().cpu().numpy().tobytes()).hexdigest()[:16]
    stage("generate")
    enc = _rows_prompt(tok, dev, 4)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens = 16, do_sample = False, pad_token_id = 0)
    torch.cuda.synchronize()
    res["tokens_hash"] = hash(tuple(out[:, -16:].flatten().tolist())) & 0xFFFFFFFF
    res["calls_end"] = R.STATS["calls"]
    res["engaged"] = int(R.STATS["calls"])
    res["finite"] = bool(torch.isfinite(y).all())
    res["losses"] = None


def cell_gkdfg():
    """unsloth #20242: GKD (trl.experimental.gkd on TRL >= 0.29) lmbda 1.0 so every step rolls out on-policy, GC
    unsloth. A counting wrapper around the gkd_trainer module's unwrap_model_for_generation records each rollout and
    which context it is (Unsloth's experimental wrapper at AFTER, TRL's at BEFORE / kill switch) plus the trainer's
    generation_config.use_cache. Engagement = rollouts through Unsloth's wrapper."""
    import tempfile
    from contextlib import contextmanager
    import torch
    from unsloth import FastLanguageModel
    versions()
    try:
        from trl.experimental.gkd import GKDConfig, GKDTrainer
        import trl.experimental.gkd.gkd_trainer as gmod
    except ImportError:
        from trl import GKDConfig, GKDTrainer
        import trl.trainer.gkd_trainer as gmod
    import transformers
    from datasets import Dataset
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["gkd"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    torch.manual_seed(0)
    teacher = transformers.AutoModelForCausalLM.from_pretrained(MODELS["gkd"], dtype = torch.bfloat16)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():  # a teacher that differs from the student, so the distillation loss is not ~0
        for prm in teacher.parameters():
            prm.add_((torch.randn(prm.shape, generator = g) * 0.05).to(prm.dtype))
    ds = Dataset.from_list([{"messages": [{"role": "user", "content": d}, {"role": "assistant", "content": d}]}
                            for d in DOCS * 4])
    cfg = GKDConfig(output_dir = tempfile.mkdtemp(), max_steps = 3, per_device_train_batch_size = 2,
                    gradient_accumulation_steps = 1, learning_rate = 1e-4, logging_steps = 1, report_to = "none",
                    bf16 = True, lmbda = 1.0, beta = 0.5, max_new_tokens = 8, max_length = 128, seed = 0,
                    save_strategy = "no", gradient_checkpointing = True)
    tr = GKDTrainer(model = model, teacher_model = teacher, args = cfg, train_dataset = ds, processing_class = tok)
    # The rollout looks unwrap_model_for_generation up in the module of whichever class defines training_step
    # (TRL's gkd_trainer, or Unsloth's compiled trainer module): spy on every module in the MRO that has it.
    mods = []
    for cls in type(tr).__mro__:
        mod = sys.modules.get(cls.__module__)
        if mod is not None and hasattr(mod, "unwrap_model_for_generation") and mod not in mods:
            mods.append(mod)
    if gmod not in mods:
        mods.append(gmod)
    res["unwrap_by_module"] = {m.__name__: getattr(m.unwrap_model_for_generation, "__name__", "?")[:80] for m in mods}
    orig = getattr(gmod, "unwrap_model_for_generation", None)
    res["unwrap_name"] = getattr(orig, "__name__", str(orig))[:120]
    res["unwrap_module"] = getattr(orig, "__module__", None)
    gc_ = getattr(tr, "generation_config", None)
    res["use_cache"] = getattr(gc_, "use_cache", "absent")
    calls = []

    def make_spy(o):
        @contextmanager
        def spy(m, *a, **k):
            calls.append((getattr(o, "__name__", "?"), bool(getattr(m, "training", False))))
            with o(m, *a, **k) as u:
                yield u
        return spy
    saved = {m: m.unwrap_model_for_generation for m in mods}
    for m in mods:
        m.unwrap_model_for_generation = make_spy(saved[m])
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    try:
        tr.train()
    finally:
        for m, o in saved.items():
            m.unwrap_model_for_generation = o
    peak()
    res["rollouts"] = len(calls)
    res["rollout_contexts"] = sorted({c[0] for c in calls})
    res["rollouts_training_mode"] = sum(c[1] for c in calls)
    res["engaged"] = sum(1 for c in calls if "unsloth" in c[0] and "experimental" in c[0])
    finish_losses([float(h["loss"]) for h in tr.state.log_history if "loss" in h])
    res["decreasing"] = None


def cell_gcnr():
    """unsloth #20255: tiny HF Qwen3 (6 layers, fp32, as tests/test_gc_skip_auto.py), non-reentrant gradient
    checkpointing, skip_checkpointing(model, 'auto'), 3 steps vs a checkpointed reference model: AFTER measures one
    unchecked layer then keeps what fits (planner.non_reentrant, kept), losses / grads bitwise; BEFORE prints 'needs
    reentrant' and keeps none. Also _default_checkpoint_skip_allowed(distributed_ok = True) with WORLD_SIZE=2 faked
    (True at AFTER, refused by UNSLOTH_GC_KEEP_LAYERS_DDP=0; TypeError at BEFORE)."""
    import torch
    import unsloth  # noqa: F401
    from unsloth.models import _utils as U
    from transformers import Qwen3Config, Qwen3ForCausalLM
    versions()
    dec = {}
    saved = {k: os.environ.get(k) for k in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "UNSLOTH_GC_KEEP_LAYERS_DDP")}
    try:
        os.environ["WORLD_SIZE"] = os.environ["LOCAL_WORLD_SIZE"] = "2"
        os.environ.pop("UNSLOTH_GC_KEEP_LAYERS_DDP", None)
        dec["ddp_default"] = safe(lambda: U._default_checkpoint_skip_allowed(distributed_ok = True))
        dec["ddp_single_caller"] = safe(lambda: U._default_checkpoint_skip_allowed())
        os.environ["UNSLOTH_GC_KEEP_LAYERS_DDP"] = "0"
        dec["ddp_kill_switch"] = safe(lambda: U._default_checkpoint_skip_allowed(distributed_ok = True))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    res["decisions"] = dec
    res["single_default"] = safe(U._default_checkpoint_skip_allowed)

    def mk():
        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size = 128, hidden_size = 64, intermediate_size = 256, num_hidden_layers = 6,
                          num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16)
        m = Qwen3ForCausalLM(cfg).float().cuda().train()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
        m.max_seq_length = 64
        return m

    def step(m, ids):
        m.zero_grad(set_to_none = True)
        loss = m(input_ids = ids, labels = ids).loss
        loss.backward()
        return loss.detach(), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    ids = torch.randint(0, 128, (2, 64), generator = torch.Generator().manual_seed(1)).cuda()
    stage("reference")
    ref = mk()
    rs = [step(ref, ids) for _ in range(3)]
    stage("planned")
    m = mk()
    res["skip_return"] = safe(lambda: str(U.skip_checkpointing(m, "auto")))
    planner = getattr(m, "_unsloth_auto_skip", None)
    got = [step(m, ids) for _ in range(3)]
    res["planner"] = planner is not None
    res["non_reentrant"] = getattr(planner, "non_reentrant", "absent") if planner is not None else None
    res["layer_bytes"] = getattr(planner, "layer_bytes", None) if planner is not None else None
    kept = list(getattr(planner, "kept", None) or []) if planner is not None else []
    res["kept"] = kept
    res["checkpointed_end"] = [bool(getattr(l, "gradient_checkpointing", False)) for l in m.model.layers]
    res["loss_bitwise"] = all(bool(torch.equal(a[0], b[0])) for a, b in zip(got, rs))
    res["grads_bitwise"] = all(a[1].keys() == b[1].keys() and all(torch.equal(a[1][n], b[1][n]) for n in a[1]) for a, b in zip(got, rs))
    res["engaged"] = len(kept)
    finish_losses([float(a[0]) for a in got])
    res["decreasing"] = None


CELLS.update({"shimrows": cell_shimrows, "shimrows_off": cell_shimrows, "l8int8": cell_l8int8, "skinny": cell_skinny,
              "gkdfg": cell_gkdfg, "gkdfg_off": cell_gkdfg, "gcnr": cell_gcnr})
_G21_ENV.update({"shimrows": {"UNSLOTH_BNB_SHIM": "1", "UNSLOTH_SHIM_ROWS": None},
                 "shimrows_off": {"UNSLOTH_BNB_SHIM": "1", "UNSLOTH_SHIM_ROWS": "0"},
                 "skinny": {"UNSLOTH_ROCM_SKINNY_LINEAR": None, "UNSLOTH_CUDA_SKINNY_LINEAR": None},
                 "gkdfg": {"UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE": None},
                 "gkdfg_off": {"UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE": "0"},
                 "gcnr": {"UNSLOTH_GC_KEEP_LAYERS": None, "UNSLOTH_GC_KEEP_LAYERS_DDP": None}})


# ---------------------------------------------------------------------------------------------------------------
# Gate 25 cells, group F (2026-11-29): zoo merges between gate 24 AFTER (zoo 3713f5ea4f) and gate 25 AFTER (zoo
# 528e5a14b6). Each records an integer engagement count `engaged` of its new path (0 / absent at BEFORE) and, where
# the merge has a switch, a kill twin. Block swap cells drive the zoo BlockSwap directly (gfx1151 UMA refuses
# get_peft_model(offload_layers)); CPU cells keep every tensor on the CPU even with a GPU visible.
#   bsauto / bsauto_off  zoo #2991 RAM-tier compression switched on automatically (UNSLOTH_BLOCK_SWAP_COMPRESS unset)
#   bsvram / bsvram_off  zoo #2982 compressed VRAM tier (UNSLOTH_OFFLOAD_VRAM_CODEC=1, opt in)
#   cpusr / cpusr_off    zoo #2993 CPU bf16 full finetuning AdamW stochastic rounding (Trainer, CPU)
#   cpuld                zoo #2994 FastCPUModel.get_peft_model(lora_dtype = ...)
#   lcppui               zoo #2996 llama.cpp source build retries without the web UI (commands stubbed, no build)
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "bsauto": "zoo #2991: 6 synthetic bf16 layers (d 512) + bf16 LoRA-like adapter, direct BlockSwap([1,3,5], depth 1), 6 checkpointed steps, COMPRESS unset (auto), AUTO_STALL=0: host layers encoded between steps; bitwise vs no swap",
    "bsauto_off": "as bsauto with UNSLOTH_BLOCK_SWAP_COMPRESS=0 (kill switch)",
    "bsvram": "zoo #2982: 12 synthetic bf16 layers (d 512), direct BlockSwap(positions 1..11, depth 2), UNSLOTH_OFFLOAD_VRAM_CODEC=1, 3 checkpointed steps: layers kept encoded on the card; bitwise vs no swap",
    "bsvram_off": "as bsvram without UNSLOTH_OFFLOAD_VRAM_CODEC (host RAM tier, reference)",
    "cpusr": "zoo #2993: tiny bf16 Llama full finetuning on CPU (use_cpu) through transformers Trainer + install_cpu_training_defaults, adamw_torch_fused lr 2e-5, 20 steps: SR steps, norm weights moved",
    "cpusr_off": "as cpusr with UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 (round to nearest)",
    "cpuld": "zoo #2994: FastCPUModel built:llama fp32, get_peft_model(lora_dtype = float32 / 'fp32' / bf16): fp32 accepted, bf16 refused before PEFT; 2 CPU LoRA steps",
    "lcppui": "zoo #2996: install_llama_cpp with cmake / try_execute stubbed: UI asset failure (make, MSBuild) retried once without the web UI; a compile failure never retried",
})
_G21_ENV.update({
    "bsauto": {"UNSLOTH_BLOCK_SWAP_COMPRESS": None, "UNSLOTH_BLOCK_SWAP_COMPRESS_AUTO_STALL": "0", "UNSLOTH_OFFLOAD_VRAM_CODEC": None},
    "bsauto_off": {"UNSLOTH_BLOCK_SWAP_COMPRESS": "0", "UNSLOTH_BLOCK_SWAP_COMPRESS_AUTO_STALL": "0", "UNSLOTH_OFFLOAD_VRAM_CODEC": None},
    "bsvram": {"UNSLOTH_OFFLOAD_VRAM_CODEC": "1", "UNSLOTH_BLOCK_SWAP_COMPRESS": "0"},
    "bsvram_off": {"UNSLOTH_OFFLOAD_VRAM_CODEC": None, "UNSLOTH_BLOCK_SWAP_COMPRESS": "0"},
    "cpusr": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None, "UNSLOTH_CPU_SDPA_GQA": "0"},
    "cpusr_off": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": "0", "UNSLOTH_CPU_SDPA_GQA": "0"},
    "lcppui": {"UNSLOTH_LLAMA_CPP_NO_UI": None},
})


def _g25f_layers(n, d, seed = 0):
    import torch
    import torch.nn as nn

    class _L(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(d, d, bias = False, dtype = torch.bfloat16).requires_grad_(False)
            self.up = nn.Linear(d, 2 * d, bias = False, dtype = torch.bfloat16).requires_grad_(False)
            self.norm_weight = nn.Parameter(torch.ones(d, dtype = torch.bfloat16), requires_grad = False)
            self.lora_A = nn.Parameter(torch.randn(d, 8, dtype = torch.bfloat16) * 0.01)

        def forward(self, x):
            h = x * self.norm_weight
            h = self.w(h) + (h @ self.lora_A) @ self.lora_A.t()
            return x + self.up(torch.tanh(h)).view(*x.shape, 2).sum(-1)
    torch.manual_seed(seed)
    return nn.ModuleList([_L() for _ in range(n)]).cuda()


def _g25f_steps(layers, sw, steps, x, comp_key = "compression"):
    """Checkpointed (non-reentrant) steps: per step the loss and each adapter grad, and the swap's stats."""
    import torch
    import torch.utils.checkpoint as cp
    outs, stats = [], []
    for _ in range(steps):
        for b in layers:
            b.lora_A.grad = None
        h = x.requires_grad_(True)
        for b in layers:
            h = cp.checkpoint(b, h, use_reentrant = False)
        loss = h.float().square().mean()
        loss.backward()
        torch.cuda.synchronize()
        outs.append([loss.detach().clone()] + [b.lora_A.grad.clone() for b in layers])
        if sw is not None:
            st = sw.stats(reset = False)
            stats.append({k: v for k, v in (st.get(comp_key) or {}).items() if isinstance(v, (int, float, bool, str)) or v is None}
                         if isinstance(st.get(comp_key), dict) else "absent")
        x = x.detach()
    return outs, stats


def _g25f_bitwise(ref, got):
    import torch
    return all(len(a) == len(b) and all(torch.equal(u, v) for u, v in zip(a, b)) for a, b in zip(ref, got)) and len(ref) == len(got)


def cell_g25_bsauto():
    """zoo #2991: UNSLOTH_BLOCK_SWAP_COMPRESS unset = auto: raw at install, the copy stall share measured after the
    depth settled, host RAM layers encoded in place once it passes UNSLOTH_BLOCK_SWAP_COMPRESS_AUTO_STALL (0 here:
    the decision itself is under test, not the box's PCIe). Engagement: compressed layers at the end (0 at BEFORE,
    where unset means off). Every step bitwise the no-swap step."""
    import torch
    from unsloth_zoo import block_swap as bsm
    from unsloth_zoo import block_swap_codec as C
    versions()
    res["compress_env"] = os.environ.get("UNSLOTH_BLOCK_SWAP_COMPRESS")
    res["compress_mode"] = safe(bsm._compress_mode) if hasattr(bsm, "_compress_mode") else "absent"
    res["can_register"] = safe(bsm._can_register)
    res["triton_decode_available"] = safe(C.triton_decode_available)
    stage("build")
    layers = _g25f_layers(6, 512)
    torch.manual_seed(0)
    x = torch.randn(4, 64, 512, device = "cuda", dtype = torch.bfloat16)
    ref, _ = _g25f_steps(layers, None, 6, x.clone())
    stage("swap")
    sw = bsm.BlockSwap(layers, [1, 3, 5], prefetch_depth = 1, device = "cuda")
    res["first"] = {k: v for k, v in sw.stats(reset = False)["compression"].items() if not isinstance(v, (dict, list))}
    got, stats = _g25f_steps(layers, sw, 6, x.clone())
    res["per_step_enabled"] = [s.get("enabled") if isinstance(s, dict) else s for s in stats]
    last = stats[-1] if stats else {}
    res["last"] = last
    res["bitwise_vs_noswap"] = _g25f_bitwise(ref, got)
    res["engaged"] = int(last.get("layers", 0)) if isinstance(last, dict) and last.get("enabled") else 0
    res["auto_stall_share"] = last.get("auto_stall_share") if isinstance(last, dict) else None
    safe(sw.remove)
    res["restored"] = all(b.w.weight.device.type == "cuda" and b.w.weight.numel() > 0 for b in layers)
    finish_losses([float(o[0]) for o in got])
    res["finite"] = bool(res["bitwise_vs_noswap"]) and all(torch.isfinite(o[0]).item() for o in got)
    res["decreasing"] = None


def cell_g25_bsvram():
    """zoo #2982: UNSLOTH_OFFLOAD_VRAM_CODEC=1 keeps the swapped bf16 layers encoded on the card and decodes each
    fetch into the slot pool (needs a Triton decoder that round trips: _vram_plan). Engagement: vram_codec layers
    (stats key absent at BEFORE). Host RAM bytes, fetches, stored / raw; every step bitwise the no-swap step."""
    import torch
    from unsloth_zoo import block_swap as bsm
    from unsloth_zoo import block_swap_codec as C
    versions()
    res["vram_env"] = os.environ.get("UNSLOTH_OFFLOAD_VRAM_CODEC")
    res["vram_requested"] = safe(bsm._vram_codec_requested) if hasattr(bsm, "_vram_codec_requested") else "absent"
    res["triton_decode_available"] = safe(C.triton_decode_available)
    res["self_check"] = safe(lambda: list(C.self_check(torch.device("cuda", torch.cuda.current_device()))))
    stage("build")
    layers = _g25f_layers(12, 512)
    torch.manual_seed(1)
    x = torch.randn(4, 32, 512, device = "cuda", dtype = torch.bfloat16)
    ref, _ = _g25f_steps(layers, None, 3, x.clone())
    stage("swap")
    sw = bsm.BlockSwap(layers, list(range(1, 12)), prefetch_depth = 2, device = "cuda")
    got, stats = _g25f_steps(layers, sw, 3, x.clone(), comp_key = "vram_codec")
    st = sw.stats(reset = False)
    vc = st.get("vram_codec")
    res["vram_codec"] = vc if isinstance(vc, dict) else "absent"
    res["ram_bytes"] = st.get("ram_bytes")
    res["pinned_bytes"] = st.get("pinned_bytes")
    res["bitwise_vs_noswap"] = _g25f_bitwise(ref, got)
    res["engaged"] = int(vc.get("layers", 0)) if isinstance(vc, dict) else 0
    res["vram_fetches"] = int(vc.get("fetches", 0)) if isinstance(vc, dict) else 0
    safe(sw.remove)
    res["restored"] = all(b.w.weight.device.type == "cuda" and b.w.weight.numel() > 0 for b in layers)
    finish_losses([float(o[0]) for o in got])
    res["finite"] = bool(res["bitwise_vs_noswap"]) and all(torch.isfinite(o[0]).item() for o in got)
    res["decreasing"] = None


def cell_g25_cpusr():
    """zoo #2993: tiny bf16 Llama (norm weights exactly 1.0) full finetuning on the CPU through transformers'
    Trainer after install_cpu_training_defaults, adamw_torch_fused, lr 2e-5, 20 steps. Every norm update is below
    half the bf16 spacing of 1.0: round to nearest moves none. Engagement: the optimizer's SR steps (absent at
    BEFORE). Records norm weights moved / total, SR weights per step, losses."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
    versions()
    res["sr_env"] = os.environ.get("UNSLOTH_BF16_STOCHASTIC_ROUNDING")
    res["fused_adamw"] = hasattr(torch, "_fused_adamw_")
    install_cpu_training_defaults()
    res["sr_patch_installed"] = bool(getattr(Trainer.create_optimizer, "_unsloth_cpu", False))
    stage("build")
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                      num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    norms = {n: p.detach().clone() for n, p in model.named_parameters() if "norm" in n}
    ids = torch.randint(0, 128, (16, 32), generator = torch.Generator().manual_seed(0))
    data = [{"input_ids": row, "labels": row} for row in ids]
    targs = TrainingArguments(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                              max_steps = 20, per_device_train_batch_size = 4, learning_rate = 2e-5,
                              lr_scheduler_type = "constant", logging_steps = 1, save_strategy = "no", report_to = [],
                              use_cpu = True, bf16 = False, optim = "adamw_torch_fused", seed = 0, dataloader_num_workers = 0)
    trainer = Trainer(model = model, args = targs, train_dataset = data)
    stage("train")
    trainer.train()
    res["model_device"] = str(next(model.parameters()).device)
    res["norm_moved"] = sum(int((p.detach() != norms[n]).sum()) for n, p in model.named_parameters() if n in norms)
    res["norm_total"] = sum(p.numel() for p in norms.values())
    opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    res["optimizer_class"] = type(opt).__name__
    res["sr_steps"] = int(opt.__dict__.get("_unsloth_cpu_sr_steps", 0))
    res["sr_weights"] = int(opt.__dict__.get("_unsloth_cpu_sr_weights", 0))
    res["engaged"] = res["sr_steps"]
    losses = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h]
    finish_losses(losses)
    res["finite"] = all(math.isfinite(v) for v in losses) and bool(losses)
    res["decreasing"] = None


def cell_g25_cpuld():
    """zoo #2994: FastCPUModel (stock transformers + PEFT on CPU) built:llama fp32, get_peft_model with
    lora_dtype float32 / 'fp32' (accepted: fp32 adapters) and bfloat16 (refused before PEFT touches the model).
    BEFORE passes lora_dtype into LoraConfig (TypeError). Engagement: outcomes as the merge intends (3 at AFTER).
    Then 2 CPU LoRA SGD steps on the fp32 adapters."""
    import torch
    from unsloth_zoo.cpu.loader import FastCPUModel
    versions()
    path = built_llama()
    outcomes = {}

    def load():
        m, t = FastCPUModel.from_pretrained(path, load_in_4bit = False, dtype = torch.float32)
        return m, t
    stage("peft")
    pm = None
    for key, ld in (("float32", torch.float32), ("fp32_str", "fp32")):
        m, _ = load()
        try:
            p = FastCPUModel.get_peft_model(m, r = 4, lora_alpha = 4, lora_dtype = ld)
            ad = [q for n, q in p.named_parameters() if q.requires_grad and ".lora_" in n]
            ok = bool(ad) and all(q.dtype == torch.float32 for q in ad)
            outcomes[key] = {"result": "accepted", "adapters": len(ad), "fp32": ok}
            pm = p if pm is None else pm
        except Exception as e:  # noqa: BLE001
            outcomes[key] = {"result": f"{type(e).__name__}: {e}"[:240]}
    m, _ = load()
    try:
        FastCPUModel.get_peft_model(m, r = 4, lora_alpha = 4, lora_dtype = torch.bfloat16)
        outcomes["bfloat16"] = {"result": "accepted"}
    except Exception as e:  # noqa: BLE001
        outcomes["bfloat16"] = {"result": f"{type(e).__name__}: {e}"[:240], "exc": type(e).__name__,
                                "cpu_message": "not supported on the CPU backend" in str(e),
                                "model_untouched": not any(".lora_" in n for n, _ in m.named_parameters())}
    res["outcomes"] = outcomes
    eng = sum(1 for k in ("float32", "fp32_str") if outcomes[k].get("result") == "accepted" and outcomes[k].get("fp32"))
    b = outcomes["bfloat16"]
    eng += int(b.get("exc") == "ValueError" and bool(b.get("cpu_message")) and bool(b.get("model_untouched")))
    res["engaged"] = eng
    stage("train")
    if pm is None:  # BEFORE: no lora_dtype route; train the plain get_peft_model so the cell still records losses
        m, _ = load()
        pm = FastCPUModel.get_peft_model(m, r = 4, lora_alpha = 4)
    pm.train()
    params = [q for q in pm.parameters() if q.requires_grad]
    opt = torch.optim.SGD(params, lr = 1e-2)
    g = torch.Generator().manual_seed(0)
    V = pm.get_input_embeddings().weight.shape[0]
    ids = torch.randint(0, V, (2, 32), generator = g)
    losses = []
    for _ in range(2):
        out = pm(input_ids = ids, labels = ids)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss))
    res["adapter_device"] = str(params[0].device) if params else None
    finish_losses(losses)
    res["finite"] = all(math.isfinite(v) for v in losses)
    res["decreasing"] = None


_G25F_UI_MAKE = ('-- UI: download dist.tar.gz.sha256 from b12372 failed: "HTTP response code said error"\n'
                 "CMake Error at /tmp/llama.cpp/scripts/ui-assets.cmake:137 (message):\n  UI: no assets available\n"
                 "make[2]: *** [tools/ui/CMakeFiles/llama-ui-assets.dir/build.make:70: tools/ui/CMakeFiles/llama-ui-assets] Error 1\n")
_G25F_UI_MSBUILD = ("C:\\Program Files\\Microsoft Visual Studio\\2022\\BuildTools\\MSBuild\\Microsoft\\VC\\v170\\Microsoft.CppCommon.targets(254,5): "
                    "error MSB8066: Custom build for '...' exited with code 1. [C:\\llama.cpp\\build\\tools\\ui\\llama-ui-assets.vcxproj]\n")
_G25F_COMPILE = ('-- UI: download dist.tar.gz.sha256 from b12372 failed: "HTTP response code said error"\n'
                 "src/llama.cpp:12:5: error: 'foo' was not declared in this scope\n"
                 "make[2]: *** [src/CMakeFiles/llama.dir/build.make:76: src/CMakeFiles/llama.dir/llama.cpp.o] Error 1\n")


def cell_g25_lcppui():
    """zoo #2996: unsloth_zoo.llama_cpp.install_llama_cpp with every external step stubbed (check / prebuilt /
    requirements / cmake through try_execute and subprocess.run), a fake tree under the cell dir; the first
    `cmake --build` fails with a UI asset error. Scenarios: Linux make, Windows MSBuild (UI failures: retried once
    with -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF and built), Linux compile failure (never retried).
    Engagement: UI scenarios that built on the no-UI retry (0 at BEFORE: the build fails)."""
    import shutil
    import types
    import unsloth_zoo.llama_cpp as L
    versions()
    base = os.path.join(os.path.dirname(os.path.abspath(args.out)), "lcppui_tree")
    no_ui = ("-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF")
    real_run = L.subprocess.run
    is_build = lambda c: "--build" in c  # noqa: E731
    is_conf = lambda c: (c[0] if isinstance(c, list) else c.split()[0]) == "cmake" and "--build" not in c  # noqa: E731
    out = {}
    stage("scenarios")
    try:
        for name, windows, fails in (("linux_make", False, [_G25F_UI_MAKE]), ("windows_msbuild", True, [_G25F_UI_MSBUILD]),
                                     ("linux_compile", False, [_G25F_COMPILE])):
            folder = os.path.join(base, name, "llama.cpp")
            shutil.rmtree(os.path.dirname(folder), ignore_errors = True)
            for d in ("src", "ggml", "common"):
                os.makedirs(os.path.join(folder, d), exist_ok = True)
            calls = {"check": 0}
            cmds, fails = [], list(fails)

            def fake_check(llama_cpp_folder = None, _c = calls, _f = folder):
                _c["check"] += 1
                if _c["check"] == 1:
                    raise RuntimeError("no binaries yet")
                return os.path.join(_f, "llama-quantize"), os.path.join(_f, "convert_hf_to_gguf.py")

            def outcome(cmd, _cmds = cmds, _fails = fails):
                _cmds.append(cmd)
                return _fails.pop(0) if is_build(cmd) and _fails else None

            def fake_try(command, *a, **k):
                o = outcome(command)
                if o is not None:
                    raise RuntimeError(f"[FAIL] Command `{command}` failed with exit code 2\nstdout: {o}\n")
                return ""

            def fake_run(argv, **k):
                o = outcome(argv)
                return types.SimpleNamespace(returncode = 1 if o is not None else 0, stdout = o or "", stderr = "")
            for attr, val in (("IS_WINDOWS", windows), ("check_llama_cpp", fake_check), ("_auto_install_enabled", lambda: True),
                              ("_maybe_install_llama_cpp_prebuilt", lambda *a, **k: None), ("check_build_requirements", lambda: ([], "debian")),
                              ("do_we_need_sudo", lambda system_type = None: False), ("check_pip", lambda: "pip"),
                              ("_is_cmake_only_llama_cpp", lambda f: True), ("_find_lib_path", lambda n: None),
                              ("_find_visual_studio", lambda: ("Visual Studio 17 2022", None)), ("_find_openssl_root", lambda: None),
                              ("try_execute", fake_try)):
                setattr(L, attr, val)
            L.subprocess.run = fake_run
            err = None
            try:
                L.install_llama_cpp(llama_cpp_folder = folder, gpu_support = False)
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"[:200]
            finally:
                L.subprocess.run = real_run
            confs = [c for c in cmds if is_conf(c)]
            builds = [c for c in cmds if is_build(c)]
            out[name] = {"error": err, "configures": len(confs), "builds": len(builds),
                         "retry_no_ui": len(confs) >= 2 and all(f in confs[-1] for f in no_ui),
                         "first_has_no_ui": bool(confs) and any(f in confs[0] for f in no_ui)}
    finally:
        L.subprocess.run = real_run
    res["scenarios"] = out
    res["engaged"] = sum(1 for k in ("linux_make", "windows_msbuild") if out.get(k, {}).get("error") is None and out[k]["retry_no_ui"])
    res["compile_retried"] = bool(out.get("linux_compile", {}).get("retry_no_ui"))
    res["finite"] = True
    res["losses"] = None


CELLS.update({"bsauto": cell_g25_bsauto, "bsauto_off": cell_g25_bsauto, "bsvram": cell_g25_bsvram, "bsvram_off": cell_g25_bsvram,
              "cpusr": cell_g25_cpusr, "cpusr_off": cell_g25_cpusr, "cpuld": cell_g25_cpuld, "lcppui": cell_g25_lcppui})


# ---------------------------------------------------------------------------------------------------------------
# Gate 25 cells, group G (2026-11-29): unsloth #20251 fused int4 QAT-LoRA residual (Triton), merged after gate 25
# AFTER; unit g25q51 = its parent 457f1d98d5 vs fd70e986f6 on torchao 0.18. On ROCm the kernel must not run
# (qat_int4.supported refuses HIP): fallbacks > 0, calls 0, losses bitwise the parent and the kill-switch twin.
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "qatfz": "as qatdef (int4 merged QAT-LoRA default) + _qat_lora_merged.fused_stats() (unsloth #20251 fused int4 residual)",
    "qatfz_off": "as qatfz with UNSLOTH_QAT_LORA_FUSED=0 (kill switch)",
})


def cell_qatfz():
    cell_g25d_qat()
    try:
        qlm = __import__("unsloth.models._qat_lora_merged", fromlist = ["x"])
        fs = qlm.fused_stats() if hasattr(qlm, "fused_stats") else "absent"
    except Exception as e:  # noqa: BLE001
        fs = f"absent ({type(e).__name__})"
    res["fused_stats"] = fs
    res["fused_calls"] = int(fs.get("calls", 0)) if isinstance(fs, dict) else 0
    res["fused_fallbacks"] = int(fs.get("fallbacks", 0)) if isinstance(fs, dict) else 0
    try:
        k = __import__("unsloth.kernels.qat_int4", fromlist = ["x"])
        res["kernel_module"] = "present"
        res["kernel_supported_probe"] = safe(lambda: bool(k.supported(
            __import__("torch").zeros(128, 128, device = "cuda"), __import__("torch").zeros(128, 128, device = "cuda", dtype = __import__("torch").bfloat16), 32)))
    except Exception as e:  # noqa: BLE001
        res["kernel_module"] = f"absent ({type(e).__name__})"
    # engaged: the head's decision ran (fallback on ROCm, kernel on CUDA); 0 where the module lacks the counters.
    res["engaged"] = res["fused_calls"] + res["fused_fallbacks"]


CELLS.update({"qatfz": cell_qatfz, "qatfz_off": cell_qatfz})
_G21_ENV.update({"qatfz": {"UNSLOTH_QAT_LORA_MODE": None, "UNSLOTH_QAT_LORA_MERGED": None, "UNSLOTH_QAT_DISTILL": None, "UNSLOTH_QAT_LORA_FUSED": None},
                 "qatfz_off": {"UNSLOTH_QAT_LORA_MODE": None, "UNSLOTH_QAT_LORA_MERGED": None, "UNSLOTH_QAT_DISTILL": None, "UNSLOTH_QAT_LORA_FUSED": "0"}})


# ---------------------------------------------------------------------------------------------------------------
# Gate 26 cells, group H (2026-11-29): block compile / DPO merges between gate 25 AFTER (unsloth a8d2bbafe2 / zoo
# 528e5a14b6) and gate 26 AFTER (unsloth 957eac0b1c / zoo 62d71aa1b7). New paths record 0 / "absent" at BEFORE.
#   dpofr / dpofr_k / dpofr_c0  unsloth #20281 (eager bf16 casts in block compile: fresh-adapter DPO = log 2),
#                               #20260 (fresh adapter: no TRL "ref" adapter copy), #20265 (fast disable_adapter)
#   bcpk                        unsloth #20280 packed replay trial + RoPE table marks: dynamo frame census
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "dpofr": "tiny Qwen3 fresh LoRA, Unsloth DPO, learning_rate 0, 3 steps, no GC: every step = log 2 (unsloth #20281), no \"ref\" adapter copy (#20260), fast disable_adapter (#20265)",
    "dpofr_k": "as dpofr with UNSLOTH_DPO_REF_ADAPTER_COPY=1 + UNSLOTH_FAST_DISABLE_ADAPTER=0 (kill switches; bit-identical claims)",
    "dpofr_c0": "as dpofr with UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS=0 (Inductor may elide the bf16 casts again)",
    "bcpk": "toy packed decoder layers through unsloth's block compile _wrap on the GPU, dynamo CompileCounter: replay / later-batch / RoPE-width frames (unsloth #20280)",
})


def _g26h_block_state(model):
    try:
        bc = __import__("unsloth.models._block_compile", fromlist = ["x"])
    except Exception as e:  # noqa: BLE001
        return {"module": f"absent ({type(e).__name__})"}
    out = {"emulate_precision_casts": bc._COMPILE_OPTIONS.get("emulate_precision_casts"),
           "emulate_supported": safe(bc._emulate_precision_casts_supported) if hasattr(bc, "_emulate_precision_casts_supported") else "absent",
           "enabled": safe(bc._enabled)}
    names = set()
    for m in model.modules():
        f = getattr(type(m), "forward", None)
        if f is not None and getattr(f, "_unsloth_block_original", None) is not None:
            names.add(type(m).__name__)
    out["block_compiled_classes"] = sorted(names)
    return out


def cell_dpofr():
    import math
    import tempfile
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    versions()
    res["env"] = {k: os.environ.get(k) for k in ("UNSLOTH_DPO_REF_ADAPTER_COPY", "UNSLOTH_FAST_DISABLE_ADAPTER", "UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS")}
    try:
        fd = __import__("unsloth.models._fast_disable_adapter", fromlist = ["x"])
        fd.STATS.update({k: 0 for k in fd.STATS})
    except Exception as e:  # noqa: BLE001
        fd = None
        res["fast_disable_module"] = f"absent ({type(e).__name__})"
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["dpo_txt"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 8, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = False,
                                             random_state = 3407)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    rows = [{"prompt": f"Question {i}: what is {i} plus {i}?\n", "chosen": f"It is {2 * i}, since {i} + {i} = {2 * i}.",
             "rejected": f"It is {2 * i + 1}."} for i in range(12)]
    cfg = _cfg(DPOConfig, output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 4, max_steps = 3,
               learning_rate = 0.0, logging_steps = 1, report_to = "none", bf16 = True, seed = 3407,
               save_strategy = "no", max_length = 128, beta = 0.1, remove_unused_columns = False)
    trainer = DPOTrainer(model = model, ref_model = None, args = cfg, train_dataset = Dataset.from_list(rows),
                         processing_class = tt)
    pc = getattr(trainer.model, "peft_config", None) or getattr(model, "peft_config", {}) or {}
    res["adapters_after_init"] = sorted(pc)
    res["ref_adapter_copy"] = "ref" in pc
    stage("train")
    trainer.train()
    res["block"] = _g26h_block_state(trainer.model)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    losses = [float(h["loss"]) for h in logs]
    finish_losses(losses)
    res["decreasing"] = None
    res["log2_dev"] = [abs(x - math.log(2)) for x in losses]
    res["log2_max_dev"] = max(res["log2_dev"]) if losses else None
    res["fast_disable_stats"] = dict(fd.STATS) if fd is not None else "absent"
    res["fast_disable_calls"] = int(fd.STATS.get("fast", 0)) if fd is not None else 0
    # engaged: the head's new paths that ran (fast disable_adapter replays + 1 for the skipped ref copy).
    res["engaged"] = res["fast_disable_calls"] + (0 if res["ref_adapter_copy"] else 1) if fd is not None else 0


def cell_bcpk():
    """unsloth #20280, as tests/test_block_compile_packed_trial.py but on the GPU with the product module: dynamo
    frames compiled by the packed replay in backward, by a later packed batch, and when the packed length equals the
    RoPE table width (all 0 at AFTER); packed trial signatures recorded per layer (absent at BEFORE)."""
    import torch
    from torch._dynamo.testing import CompileCounter
    versions()
    import unsloth  # noqa: F401
    M = __import__("unsloth.models._block_compile", fromlist = ["x"])
    counter = CompileCounter()
    real_compile = torch.compile
    torch.compile = lambda fn, **kw: real_compile(fn, backend = counter, fullgraph = False, dynamic = None)
    dev = "cuda"

    def packed(lengths):
        return dict(position_ids = torch.cat([torch.arange(n) for n in lengths])[None].to(dev),
                    packed_seq_lengths = torch.tensor(lengths, dtype = torch.int32, device = dev))

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, position_ids = None, packed_seq_lengths = None, position_embeddings = None, **kw):
            out = self.proj(hidden_states)
            if position_embeddings is not None:
                cos, _ = position_embeddings
                out = out + cos[position_ids[0]][None, :, :8]
            if packed_seq_lengths is None:
                return out
            cu = torch.nn.functional.pad(packed_seq_lengths.cumsum(0), (1, 0))
            return out * (cu[-1].to(out.dtype) / hidden_states.shape[1])

    class G26PackedDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attention()
            self.norm = torch.nn.LayerNorm(8)

        def forward(self, hidden_states, attention_mask = None, position_ids = None, **kw):
            return hidden_states + self.self_attn(self.norm(hidden_states), position_ids = position_ids, **kw)

    class G26RopeDecoderLayer(G26PackedDecoderLayer):
        pass

    try:
        stage("replay")
        torch._dynamo.reset()
        M._wrap(G26PackedDecoderLayer, {})
        layer = G26PackedDecoderLayer().to(dev).train()
        with torch.no_grad():
            layer(torch.randn(2, 6, 8, device = dev), position_ids = torch.arange(6, device = dev)[None].expand(2, 6))
        lengths = [5, 4, 3]
        with torch.no_grad():
            layer(torch.randn(1, sum(lengths), 8, device = dev), **packed(lengths))
        b = counter.frame_count
        x = torch.randn(1, sum(lengths), 8, device = dev, requires_grad = True)
        layer(x, **packed(lengths)).sum().backward()
        res["replay_frames"] = counter.frame_count - b
        lengths = [6, 6, 2, 2]
        b = counter.frame_count
        with torch.no_grad():
            layer(torch.randn(1, sum(lengths), 8, device = dev), **packed(lengths))
        y = torch.randn(1, sum(lengths), 8, device = dev, requires_grad = True)
        layer(y, **packed(lengths)).sum().backward()
        res["later_frames"] = counter.frame_count - b
        tr = layer.__dict__.get("_unsloth_block_packed_trials")
        res["packed_trials"] = len(tr) if tr is not None else "absent"
        stage("rope")
        torch._dynamo.reset()
        M._wrap(G26RopeDecoderLayer, {})
        rl = G26RopeDecoderLayer().to(dev).train()
        table = torch.randn(64, 16, device = dev)

        def step(lengths):
            z = torch.randn(1, sum(lengths), 8, device = dev, requires_grad = True)
            rl(z, position_embeddings = (table, table), **packed(lengths)).sum().backward()
        step([5, 4, 3])
        b = counter.frame_count
        step([8, 8])  # 16 tokens == the table width
        step([7, 6])
        res["rope_frames"] = counter.frame_count - b
        res["frames_total"] = counter.frame_count
    finally:
        torch.compile = real_compile
        torch._dynamo.reset()
    res["midrun_frames"] = res["replay_frames"] + res["later_frames"] + res["rope_frames"]
    res["engaged"] = res["packed_trials"] if isinstance(res["packed_trials"], int) else 0
    res["finite"] = True
    res["losses"] = None


CELLS.update({"dpofr": cell_dpofr, "dpofr_k": cell_dpofr, "dpofr_c0": cell_dpofr, "bcpk": cell_bcpk})
_G21_ENV.update({
    "dpofr": {"UNSLOTH_DPO_REF_ADAPTER_COPY": None, "UNSLOTH_FAST_DISABLE_ADAPTER": None, "UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS": None},
    "dpofr_k": {"UNSLOTH_DPO_REF_ADAPTER_COPY": "1", "UNSLOTH_FAST_DISABLE_ADAPTER": "0", "UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS": None},
    "dpofr_c0": {"UNSLOTH_DPO_REF_ADAPTER_COPY": None, "UNSLOTH_FAST_DISABLE_ADAPTER": None, "UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS": "0"},
})


# ---------------------------------------------------------------------------------------------------------------
# Gate 26 cells, group I (2026-11-29): zoo merges between gate 25 AFTER (zoo 528e5a14b6) and gate 26 AFTER
# (zoo 62d71aa1b7). Each GRPO cell carries a compiled-frame census per step (frames_per_step, frames_after_step1).
#   grpozc               zoo #3005 zero-advantage steps share one compiled GRPO loss graph (keep >= 2 rows,
#                        full-batch counts on every skip-eligible step, contiguous column slices)
#   pgwarm / pgwarm_off  zoo #3006 PrefixGrouper flex kernels compiled by a no-grad forward on the first step
#   grpo1row             zoo #3002 a one-row batch stays on the padded loop once packing is trusted
#   cpusrn / cpusrn_eager zoo #3001 CPU bf16 SR AdamW: one native pass per weight slice, bit-identical to eager
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "grpozc": "zoo #3005: UnslothEfficientGRPO loss on the GPU through the zoo's own compile (Inductor), the real zero-advantage skip block exec'd per step over zero/zero/nonzero/zero/partial/nonzero advantages + 3 sliced old-logps offsets: compiled frames per step, rows kept on an all-zero step",
    "pgwarm": "zoo #3006: grpo_accumulated_loss's PrefixGrouper block exec'd on GPU ids (stub layout builder, tiny compiled stand-in model): no-grad warm forwards on step 1, compiled frames at a later step's first no-grad PrefixGrouper forward",
    "pgwarm_off": "as pgwarm with UNSLOTH_GRPO_PREFIX_GROUPER_WARMUP=0",
    "grpo1row": "zoo #3002: grpo_accumulated_loss's padded / packed block exec'd on GPU (the zoo test harness model, its forward compiled): one-row batch, 2-row trusted packed batch, one-row batch again: path taken + compiled frames per step",
    "cpusrn": "zoo #3001: tiny bf16 Llama full finetuning on CPU (Trainer, adamw_torch_fused, SR on), 8 steps: native SR calls, weights sha",
    "cpusrn_eager": "as cpusrn with UNSLOTH_CPU_SR_NATIVE=0 (the eager five-pass path; must be bitwise cpusrn)",
})
_G21_ENV.update({
    "grpozc": {"UNSLOTH_GRPO_SKIP_ZERO_ADVANTAGE": None, "UNSLOTH_GRPO_SEQ_PACKING": None},
    "pgwarm": {"UNSLOTH_GRPO_PREFIX_GROUPER_WARMUP": None},
    "pgwarm_off": {"UNSLOTH_GRPO_PREFIX_GROUPER_WARMUP": "0"},
    "grpo1row": {"UNSLOTH_GRPO_SEQ_PACKING": None, "UNSLOTH_GRPO_SEQ_PACKING_VERIFY": None},
    "cpusrn": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None, "UNSLOTH_CPU_SR_NATIVE": None, "UNSLOTH_CPU_SDPA_GQA": "0"},
    "cpusrn_eager": {"UNSLOTH_BF16_STOCHASTIC_ROUNDING": None, "UNSLOTH_CPU_SR_NATIVE": "0", "UNSLOTH_CPU_SDPA_GQA": "0"},
})


def _g26i_frames():
    """Dynamo's compiled-graph count so far (unique_graphs), 0 when the counter is absent."""
    try:
        from torch._dynamo.utils import counters
        return int(counters["stats"]["unique_graphs"])
    except Exception:  # noqa: BLE001
        return 0


def _g26i_block(fn, start_marker, end_marker):
    import inspect
    import textwrap
    src = inspect.getsource(fn)
    start = src.rindex("\n", 0, src.index(start_marker)) + 1
    end = src.rindex("\n", 0, src.index(end_marker)) + 1
    return textwrap.dedent(src[start:end])


def cell_g26_grpozc():
    """zoo #3005: the zoo test's census (tests/test_grpo_zero_step_compiles_once.py) on the GPU with the zoo's real
    compile instead of the eager backend. Engagement: all-zero steps that keep 2 rows (1 at BEFORE: the lone row
    compiles the loss at size 1, then recompiles at a later step)."""
    import torch
    from types import SimpleNamespace
    import unsloth_zoo.rl_replacements as rr
    versions()
    dev = torch.device("cuda")
    ROWS, COLS = 8, 6
    block = _g26i_block(rr.grpo_accumulated_loss, "# Skip zero-advantage rows",
                        "unwrapped_model = trainer.accelerator.unwrap_model")

    def skip(adv, loss_type, seed):
        g = torch.Generator().manual_seed(seed)
        lengths = torch.randint(2, COLS + 1, (ROWS,), generator = g)
        mask = (torch.arange(COLS)[None] < lengths[:, None]).to(torch.float32)
        old = -torch.rand(ROWS, COLS, generator = g)
        trainer = SimpleNamespace(
            beta = 0.0, use_vllm = True, num_generations = ROWS, _metrics = {"train": {}},
            _unsloth_zero_advantage_policy_ok = True, is_deepspeed_enabled = False, is_fsdp_enabled = False,
            args = SimpleNamespace(unsloth_grpo_mini_batch = None, unsloth_logit_chunk_multiplier = None))
        ns = {
            "os": rr.os, "torch": torch, "trainer": trainer, "_training": True,
            "pixel_values": None, "token_type_ids": None, "mm_token_type_ids": None,
            "_sampler_kl_coef": 0.0, "_need_entropy": False, "_rollout_logps_as_old": False,
            "_rollout_metrics_on": False, "_collective_forwards": False,
            "kwargs": dict(loss_type = loss_type), "advantages": adv.clone().to(dev), "total_rows": ROWS,
            "input_ids": torch.randint(1, 50, (ROWS, COLS + 3), generator = g).to(dev),
            "attention_mask": torch.ones(ROWS, COLS + 3, dtype = torch.long, device = dev),
            "completion_input_ids": torch.randint(1, 50, (ROWS, COLS), generator = g).to(dev),
            "completion_mask": mask.to(dev), "kept_completion_rows": None,
            "old_logps": old.to(dev), "ref_logps": None, "sampling_per_token_logps": None,
            "left_pad_tokens_per_prompt": torch.zeros(ROWS, dtype = torch.long, device = dev), "pad_eos_rows": None,
            "autotune_batch_and_chunks": rr.autotune_batch_and_chunks,
            "seq_len": COLS + 3, "hidden_dim": 8, "vocab_dim": 50, "dtype_bytes": 32, "B": 1, "multiplier": 1,
        }
        exec(block, ns)
        return ns

    def loss_of(ns, loss_type):
        kw = dict(loss_type = loss_type, importance_sampling_level = "token", epsilon_low = 0.2, epsilon_high = 0.28,
                  max_completion_length = COLS, current_gradient_accumulation_steps = 1, num_processes = 1,
                  steps_per_generation = 1, num_items_in_batch = ns["completion_mask"].sum(), use_vllm = False,
                  vllm_importance_sampling_correction = False)
        kw.update(ns["kwargs"])
        new = (ns["old_logps"] + 0.01).requires_grad_(True)
        loss = rr.UnslothEfficientGRPO.apply(new, ns["old_logps"].detach(), None, None, None, ns["completion_input_ids"],
                                             ns["completion_mask"], ns["advantages"], 0.0, None, 1, kw, None)[0]
        (grad,) = torch.autograd.grad(loss, new)
        torch.cuda.synchronize()
        return float(loss.detach()), bool(torch.isfinite(grad).all())

    def adv_of(kind, seed):
        a = torch.randn(ROWS, generator = torch.Generator().manual_seed(100 + seed))
        if kind == "zero":
            return torch.zeros(ROWS)
        if kind == "partial":
            a[[1, 4, 5]] = 0.0
        return a

    stage("census")
    torch._dynamo.reset()
    kinds = ["zero", "zero", "nonzero", "zero", "partial", "nonzero"]
    per, kept, losses, finite = [], [], [], True
    for step, kind in enumerate(kinds):
        f0 = _g26i_frames()
        ns = skip(adv_of(kind, step), "dapo", step)
        rk = ns.get("_row_keep")
        kept.append(ROWS if rk is None else int(rk.numel()))
        l, ok = loss_of(ns, "dapo")
        losses.append(l)
        finite = finite and ok
        per.append(_g26i_frames() - f0)
    res["kinds"] = kinds
    res["frames_per_step"] = per
    res["frames_after_step1"] = sum(per[1:])
    res["rows_kept"] = kept
    res["zero_step_rows"] = [k for k, kind in zip(kept, kinds) if kind == "zero"]
    res["keep_two_steps"] = sum(1 for k, kind in zip(kept, kinds) if kind == "zero" and k == 2)
    stage("offsets")
    torch._dynamo.reset()
    off = []
    for step, lead in enumerate([ROWS, ROWS + 3, ROWS + 5]):
        ns = skip(adv_of("nonzero", step), "dapo", step)
        wide = torch.zeros(ROWS, lead + COLS, device = dev)
        wide[:, lead:] = ns["old_logps"]
        ns["old_logps"] = wide[:, lead:]
        f0 = _g26i_frames()
        loss_of(ns, "dapo")
        off.append(_g26i_frames() - f0)
    res["offset_frames_per_step"] = off
    res["offset_frames_after_step1"] = sum(off[1:])
    res["engaged"] = int(res["keep_two_steps"])
    finish_losses(losses)
    res["finite"] = finite and all(math.isfinite(v) for v in losses)
    res["decreasing"] = None


def cell_g26_pgwarm():
    """zoo #3006: the PrefixGrouper block of grpo_accumulated_loss exec'd as the zoo test does, with real GPU ids
    and a stand-in model whose PrefixGrouper forward runs one compiled function. Step 1 is a not-worth-it batch (the
    layout builder declines); step 2 calls the PrefixGrouper grad forward on the same layout. Engagement: no-grad warm
    forwards in step 1 (0 at BEFORE / kill switch). Census: compiled frames in step 2 (0 once warmed)."""
    import contextlib
    import sys
    import types
    import torch
    from types import SimpleNamespace
    import unsloth_zoo.rl_replacements as rr
    versions()
    dev = torch.device("cuda")
    PAD_ID, G, P, R, KEEP = 0, 4, 6, 3, 3
    res["warmup_env"] = os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER_WARMUP")
    block = _g26i_block(rr.grpo_accumulated_loss, "        _pg_result = None\n", "# ---- Sequence packing (default-on")
    res["block_has_warmup"] = "_unsloth_prefix_grouper_warmed" in block
    torch._dynamo.reset()
    emb = torch.nn.Embedding(16, 8).to(dev)

    @torch.compile(dynamic = False)
    def pg_kernel(ids, pos):
        h = emb(ids) * torch.cos(pos.to(torch.float32))[..., None]
        return torch.softmax(h @ h.transpose(-1, -2), -1).sum(-1)

    class StandIn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace()
            self.pg_calls = []

        def forward(self, input_ids = None, prefix_seg_info = None, position_ids = None, **kw):
            if prefix_seg_info is not None:
                self.pg_calls.append((torch.is_grad_enabled(), tuple(input_ids.shape)))
                pg_kernel(input_ids, position_ids)
            return SimpleNamespace(logits = torch.zeros(1, input_ids.shape[-1], 2, device = input_ids.device))

    def build(input_ids, logits_to_keep, pad_id, num_generations, left_pad, *, apply_tokr_gate = True, max_segment_cap = None):
        if apply_tokr_gate:
            return None
        T = P + int((input_ids[:, -logits_to_keep:] != pad_id).sum())
        return SimpleNamespace(flat_ids = torch.ones(1, T, dtype = torch.long, device = input_ids.device),
                               position_ids = torch.arange(T, device = input_ids.device)[None],
                               prefix_seg_info = "SEG", signature = ("pg", False, False))
    model = StandIn()
    ids = torch.cat([torch.arange(1, P + 1).repeat(G, 1), torch.full((G, R), 7)], dim = 1).to(dev)
    fake = types.ModuleType("unsloth.utils.prefix_grouper")
    fake.min_saved = lambda: 0
    saved = sys.modules.get("unsloth.utils.prefix_grouper")
    sys.modules["unsloth.utils.prefix_grouper"] = fake
    ns = {
        "os": rr.os, "torch": torch, "_pg_engage": True,
        "_pg_funcs": (build, lambda model = None: True, lambda: True, lambda: 0.7, 5.0),
        "trainer": SimpleNamespace(num_generations = G, processing_class = SimpleNamespace(pad_token_id = PAD_ID)),
        "unwrapped_model": model, "pixel_values": None, "token_type_ids": None, "mm_token_type_ids": None,
        "input_ids": ids, "logits_to_keep": KEEP, "max_left_pad": 0, "batch_size": G,
        "left_pad_tokens_per_prompt": torch.zeros(G, dtype = torch.long, device = dev),
        "_pg_warm_src": (ids, torch.zeros(G, dtype = torch.long, device = dev), G * ids.shape[1]),
        "autocaster": contextlib.nullcontext(), "UNSLOTH_ENABLE_LOGGING": False,
    }
    stage("step1")
    f0 = _g26i_frames()
    try:
        exec(block, ns)
    finally:
        if saved is None:
            sys.modules.pop("unsloth.utils.prefix_grouper", None)
        else:
            sys.modules["unsloth.utils.prefix_grouper"] = saved
    f1 = _g26i_frames()
    res["step1_pg_layout"] = ns.get("_pg_layout") is not None
    res["warm_forwards"] = sum(1 for g, _ in model.pg_calls if not g)
    res["warmed_flag"] = bool(getattr(model, "_unsloth_prefix_grouper_warmed", False))
    stage("step2")
    # A later step's first PrefixGrouper use, no-grad (its self-verify forward): the frame the warm-up moved to step 1.
    lay = build(ids, KEEP, PAD_ID, G, None, apply_tokr_gate = False)
    with torch.no_grad():
        model(input_ids = lay.flat_ids, position_ids = lay.position_ids, prefix_seg_info = lay.prefix_seg_info)
    torch.cuda.synchronize()
    f2 = _g26i_frames()
    # The grad forward after it: dynamo's grad-mode guard recompiles the graph at both arms (Inductor's kernels are
    # cached by then); recorded, not judged.
    with torch.enable_grad():
        model(input_ids = lay.flat_ids, position_ids = lay.position_ids, prefix_seg_info = lay.prefix_seg_info)
    torch.cuda.synchronize()
    res["grad_forward_frames"] = _g26i_frames() - f2
    res["frames_per_step"] = [f1 - f0, f2 - f1]
    res["frames_after_step1"] = f2 - f1
    res["pg_calls"] = model.pg_calls
    res["engaged"] = int(res["warm_forwards"])
    res["finite"] = True
    res["losses"] = None


def cell_g26_grpo1row():
    """zoo #3002: the padded / packed block of grpo_accumulated_loss via the zoo's own test harness
    (tests/test_grpo_packed_grad_oom_recovery.py, at this arm's checkout) on the GPU, with the harness model's
    forward compiled (dynamic = False). Steps: one row (packing untrusted: padded), the 2-row LONG batch (packing
    trusted), one row again. Engagement: the last one-row step stays padded (1; BEFORE packs it). Census: frames in
    the steps after step 1 that are not the LONG step (BEFORE compiles a size-1 packed stream mid-run)."""
    import importlib.util
    import torch
    import unsloth_zoo
    versions()
    dev = torch.device("cuda")
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(unsloth_zoo.__file__))), "tests",
                        "test_grpo_packed_grad_oom_recovery.py")
    res["harness"] = path
    if not os.path.exists(path):
        res["refused"] = True
        res["refusal"] = f"zoo test harness absent at this checkout ({path})"
        res["engaged"] = 0
        return
    spec = importlib.util.spec_from_file_location("g26_grpo_pack_harness", path)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    torch._dynamo.reset()
    model = h._Model().to(dev)

    @torch.compile(dynamic = False)
    def core(ids):
        return model.head(torch.tanh(model.emb(ids)))

    def forward(input_ids = None, position_ids = None, packed_seq_lengths = None, use_cache = None, **kw):
        if packed_seq_lengths is not None:
            model.packed_calls += 1
        return __import__("types").SimpleNamespace(logits = core(input_ids))
    model.forward = forward
    one = h.LONG[1:].clone().to(dev)
    long = h.LONG.clone().to(dev)
    steps, per, paths = [("one", one), ("long", long), ("one", one)], [], []
    stage("census")
    for name, ids in steps:
        f0 = _g26i_frames()
        ns = h._run(model, ids, lm_head = model.head.weight)
        torch.cuda.synchronize()
        per.append(_g26i_frames() - f0)
        paths.append("packed" if ns.get("_pack_use") else "padded")
    res["steps"] = [n for n, _ in steps]
    res["paths"] = paths
    res["frames_per_step"] = per
    res["frames_after_step1"] = per[2]   # the one-row step after packing is trusted
    res["packing_trusted"] = bool(getattr(model, "_unsloth_seq_packing_grad_ok", False))
    res["engaged"] = int(paths[2] == "padded" and paths[1] == "packed")
    res["finite"] = True
    res["losses"] = None


def cell_g26_cpusrn():
    """zoo #3001: as gate 25's cpusr (CPU Trainer, bf16 full finetuning, adamw_torch_fused, SR on), 8 steps.
    Engagement: native SR calls (0 at BEFORE and under UNSLOTH_CPU_SR_NATIVE=0). Weights sha must match the eager
    twin and BEFORE (bit-identical). Records whether the native build is available on this CPU / compiler."""
    import hashlib
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
    versions()
    res["native_env"] = os.environ.get("UNSLOTH_CPU_SR_NATIVE")
    try:
        nat = __import__("unsloth_zoo.cpu.stochastic_rounding_native", fromlist = ["x"])
        res["native_module"] = "present"
        stage("native_build")
        res["native_available"] = safe(nat.native_sr_available)
    except Exception as e:  # noqa: BLE001
        res["native_module"] = f"absent ({type(e).__name__})"
        res["native_available"] = False
    install_cpu_training_defaults()
    stage("build")
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                      num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    ids = torch.randint(0, 128, (16, 32), generator = torch.Generator().manual_seed(0))
    data = [{"input_ids": row, "labels": row} for row in ids]
    targs = TrainingArguments(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                              max_steps = 8, per_device_train_batch_size = 4, learning_rate = 2e-5,
                              lr_scheduler_type = "constant", logging_steps = 1, save_strategy = "no", report_to = [],
                              use_cpu = True, bf16 = False, optim = "adamw_torch_fused", seed = 0, dataloader_num_workers = 0)
    trainer = Trainer(model = model, args = targs, train_dataset = data)
    stage("train")
    trainer.train()
    res["model_device"] = str(next(model.parameters()).device)
    opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    res["sr_steps"] = int(opt.__dict__.get("_unsloth_cpu_sr_steps", 0))
    res["native_calls"] = int(opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0))
    hsh = hashlib.sha256()
    for n, p in sorted(model.named_parameters()):
        hsh.update(p.detach().float().contiguous().numpy().tobytes())
    res["weight_sha"] = hsh.hexdigest()[:24]
    res["engaged"] = res["native_calls"]
    losses = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h]
    finish_losses(losses)
    res["finite"] = all(math.isfinite(v) for v in losses) and bool(losses)
    res["decreasing"] = None


CELLS.update({"grpozc": cell_g26_grpozc, "pgwarm": cell_g26_pgwarm, "pgwarm_off": cell_g26_pgwarm,
              "grpo1row": cell_g26_grpo1row, "cpusrn": cell_g26_cpusrn, "cpusrn_eager": cell_g26_cpusrn})


# ---- gate 27 group J1 (scripts/amdgate27/cells_J1.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 27 cells, group J1 (2026-11-29): RL merges between gate 26 AFTER (unsloth 957eac0b1c / zoo 62d71aa1b7) and
# gate 27 AFTER (unsloth 0aea13383b / zoo 5e1dbc70ab). New paths record 0 / "absent" at BEFORE.
#   ktofr / ktofr_c0      unsloth #20281 follow-up: fresh-adapter KTO at lr 0, every step = 0.5 (casts twin off)
#   grpokl0 / grpokl0_c0  unsloth #20281 follow-up: fresh-adapter GRPO at lr 0, beta 0.04: logged KL = 0
#   dposm                 unsloth #20287: DPO sigmoid + label_smoothing 0.1 warns once (TRL >= 0.29); losses bitwise
#   grpoent               unsloth #20288 + zoo #3008: top_entropy_quantile 0.5 -> TRL `entropy` metric logged
#   rmbatch / rmbatch_off unsloth #20308: sequence-classification reward model scored in length-sorted
#                         micro-batches (UNSLOTH_REWARD_MODEL_BATCH_TOKENS=32 / 0); rewards equal the off twin
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "ktofr": "tiny Qwen3 fresh LoRA, Unsloth KTO, learning_rate 0, 3 steps: every step = 0.5 (unsloth #20281: eager bf16 casts in the no-grad reference)",
    "ktofr_c0": "as ktofr with UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS=0",
    "grpokl0": "tiny Qwen3 fresh LoRA, Unsloth GRPO, learning_rate 0, beta 0.04, 2 steps: logged KL = 0 (unsloth #20281)",
    "grpokl0_c0": "as grpokl0 with UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS=0",
    "dposm": "tiny Qwen3 LoRA, Unsloth DPO, loss_type sigmoid + label_smoothing 0.1, 3 steps: one 'has no effect' warning (unsloth #20287), losses bitwise",
    "grpoent": "tiny Qwen3 LoRA, Unsloth GRPO, top_entropy_quantile 0.5, 2 steps: TRL entropy metric logged from the zoo loss's entropies (unsloth #20288 + zoo #3008)",
    "rmbatch": "tiny Qwen3 LoRA GRPO, lr 0, 2 steps, reward = tiny Qwen3 sequence-classification model (fp32, seeded head), UNSLOTH_REWARD_MODEL_BATCH_TOKENS=32: length-sorted micro-batches (unsloth #20308)",
    "rmbatch_off": "as rmbatch with UNSLOTH_REWARD_MODEL_BATCH_TOKENS=0 (one padded forward, TRL's path)",
})
_G21_ENV.update({
    "ktofr": {"UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS": None},
    "ktofr_c0": {"UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS": "0"},
    "grpokl0": {"UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS": None},
    "grpokl0_c0": {"UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS": "0"},
    "rmbatch": {"UNSLOTH_REWARD_MODEL_BATCH_TOKENS": "32"},
    "rmbatch_off": {"UNSLOTH_REWARD_MODEL_BATCH_TOKENS": "0"},
})


class _G27Tee:
    """stdout tee: keeps the text the product prints (warnings go through print) for the cell to count."""

    def __init__(self, inner):
        self.inner, self.buf = inner, []

    def write(self, s):
        self.buf.append(s)
        return self.inner.write(s)

    def flush(self):
        return self.inner.flush()

    def __getattr__(self, k):
        return getattr(self.inner, k)


def _g27_lora(max_seq = 256, gc = False, r = 8):
    import torch
    from unsloth import FastLanguageModel
    model, tok = FastLanguageModel.from_pretrained(MODELS["dpo_txt"], max_seq_length = max_seq, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = r, lora_alpha = r, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth" if gc else False,
                                             random_state = 3407)
    return model, tok


def cell_g27_ktofr():
    """#20281 follow-up: KTO with a fresh adapter (LoRA B = 0) at lr 0: the reference (adapter off, no grad) and the
    policy score the same logps, so every step's loss is exactly 0.5 when the block-compiled casts match eager."""
    import tempfile
    import torch
    from datasets import Dataset
    from trl import KTOConfig, KTOTrainer
    versions()
    res["env"] = {k: os.environ.get(k) for k in ("UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS",)}
    stage("load")
    model, tok = _g27_lora()
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    rows = [{"prompt": f"Question {i}: what is {i} plus {i}?\n", "completion": f"It is {2 * i + (i % 2)}.",
             "label": i % 2 == 0} for i in range(16)]
    cfg = _cfg(KTOConfig, output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 4, max_steps = 3,
               learning_rate = 0.0, logging_steps = 1, report_to = "none", bf16 = True, seed = 3407,
               save_strategy = "no", max_length = 128, beta = 0.1, remove_unused_columns = False)
    trainer = KTOTrainer(model = model, ref_model = None, args = cfg, train_dataset = Dataset.from_list(rows),
                         processing_class = tt)
    res["trainer_class"] = type(trainer).__name__
    stage("train")
    trainer.train()
    res["block"] = _g26h_block_state(trainer.model)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    losses = [float(h["loss"]) for h in logs]
    finish_losses(losses)
    res["decreasing"] = None
    res["half_dev"] = [abs(x - 0.5) for x in losses]
    res["half_max_dev"] = max(res["half_dev"]) if losses else None
    res["kl"] = [h.get("kl") for h in logs]
    res["rewards_margins"] = [h.get("rewards/margins") for h in logs]


def cell_g27_grpokl0():
    """#20281 follow-up: GRPO with a fresh adapter at lr 0 and beta 0.04: ref logps (adapter off, no grad) equal the
    policy's, so the logged KL is exactly 0 at every step when the compiled casts match eager."""
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    versions()
    res["env"] = {k: os.environ.get(k) for k in ("UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS",)}
    stage("load")
    model, tok = _g27_lora(r = 16)
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": d}]} for d in DOCS * 4])

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_" + args.cell),
               per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 12, max_prompt_length = None,
               max_steps = 2, learning_rate = 0.0, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False, beta = 0.04)
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    res["trainer_class"] = type(trainer).__name__
    stage("train")
    trainer.train()
    res["block"] = _g26h_block_state(trainer.model)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["kl"] = [h.get("kl") for h in logs]
    kl = [abs(float(x)) for x in res["kl"] if x is not None]
    res["kl_max_abs"] = max(kl) if kl else None
    res["entropy_logged"] = [("entropy" in h) for h in logs]


def cell_g27_dposm():
    """unsloth #20287: DPO loss_type sigmoid + label_smoothing 0.1 on TRL >= 0.29 (label smoothing ignored there):
    Unsloth prints one 'has no effect' line at trainer init (0 at BEFORE); training itself is untouched."""
    import tempfile
    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    versions()
    stage("load")
    model, tok = _g27_lora()
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    rows = [{"prompt": f"Question {i}: what is {i} plus {i}?\n", "chosen": f"It is {2 * i}, since {i} + {i} = {2 * i}.",
             "rejected": f"It is {2 * i + 1}."} for i in range(12)]
    cfg = _cfg(DPOConfig, output_dir = tempfile.mkdtemp(), per_device_train_batch_size = 4, max_steps = 3,
               learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 3407,
               save_strategy = "no", max_length = 128, beta = 0.1, remove_unused_columns = False,
               loss_type = ["sigmoid"], label_smoothing = 0.1)
    res["cfg"] = {k: str(getattr(cfg, k, None)) for k in ("loss_type", "label_smoothing")}
    tee = _G27Tee(sys.stdout)
    sys.stdout = tee
    try:
        trainer = DPOTrainer(model = model, ref_model = None, args = cfg, train_dataset = Dataset.from_list(rows),
                             processing_class = tt)
        trainer2 = DPOTrainer(model = model, ref_model = None, args = cfg, train_dataset = Dataset.from_list(rows),
                              processing_class = tt)  # a second trainer: the warning is once per process
        del trainer2
    finally:
        sys.stdout = tee.inner
    text = "".join(tee.buf)
    res["warn_count"] = text.count("has no effect with loss_type = 'sigmoid'")
    res["trainer_loss_types"] = str(getattr(trainer, "loss_types", "absent"))
    dpo = sys.modules.get("unsloth.models.dpo")
    res["warn_helper"] = "present" if dpo is not None and hasattr(dpo, "warn_sigmoid_label_smoothing") else "absent"
    stage("train")
    trainer.train()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["engaged"] = res["warn_count"]


def cell_g27_grpoent():
    """unsloth #20288 + zoo #3008: GRPO with top_entropy_quantile 0.5 makes the zoo loss score entropies; the head
    logs TRL's `entropy` metric from them (absent at BEFORE). Losses unchanged."""
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    versions()
    stage("load")
    model, tok = _g27_lora(r = 16)
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": d}]} for d in DOCS * 4])

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_" + args.cell),
               per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 12, max_prompt_length = None,
               max_steps = 2, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False, top_entropy_quantile = 0.5)
    res["top_entropy_quantile"] = getattr(cfg, "top_entropy_quantile", "absent")
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    stage("train")
    trainer.train()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["entropy"] = [h.get("entropy") for h in logs]
    res["engaged"] = sum(1 for x in res["entropy"] if isinstance(x, (int, float)) and math.isfinite(x))


def cell_g27_rmbatch():
    """unsloth #20308: a sequence-classification reward model is scored in length-sorted micro-batches of at most
    UNSLOTH_REWARD_MODEL_BATCH_TOKENS padded tokens (32 here, 0 = TRL's single padded forward). lr 0, so both twins
    generate the same completions; the scores the trainer saw are recorded per call."""
    import torch
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification
    from trl import GRPOConfig, GRPOTrainer
    versions()
    res["env"] = {"UNSLOTH_REWARD_MODEL_BATCH_TOKENS": os.environ.get("UNSLOTH_REWARD_MODEL_BATCH_TOKENS")}
    stage("load")
    model, tok = _g27_lora(r = 16)
    tt = getattr(tok, "tokenizer", tok)
    torch.manual_seed(1234)
    rm = AutoModelForSequenceClassification.from_pretrained(MODELS["grpo_txt"], num_labels = 1, torch_dtype = torch.float32).to("cuda").eval()
    rm.config.pad_token_id = tt.pad_token_id if tt.pad_token_id is not None else tt.eos_token_id
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": d}]} for d in DOCS * 4])
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_" + args.cell),
               per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 16, max_prompt_length = None,
               max_steps = 2, learning_rate = 0.0, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False)
    trainer = GRPOTrainer(model = model, reward_funcs = [rm], reward_processing_classes = [tt], args = cfg,
                          train_dataset = ds, processing_class = tok)
    rf = trainer.reward_funcs[0]
    inner = rf.forward
    res["wrapped"] = bool(getattr(inner, "_unsloth_length_sorted_forward", False))
    scores, shapes = [], []

    def rec(*a, **kw):
        out = inner(*a, **kw)
        ids = kw.get("input_ids")
        shapes.append(list(ids.shape) if torch.is_tensor(ids) else None)
        scores.append([float(x) for x in out.logits[:, 0].detach().float().cpu()])
        return out
    rf.forward = rec
    try:
        rb = importlib.import_module("unsloth.models._reward_model_batching")
        rb.COUNTS.update(batches = 0, chunks = 0)
    except Exception as e:  # noqa: BLE001
        rb = None
        res["rb_module"] = f"absent ({type(e).__name__})"
    stage("train")
    trainer.train()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["scores"] = scores
    res["score_shapes"] = shapes
    res["counts"] = dict(rb.COUNTS) if rb is not None else "absent"
    res["engaged"] = int(rb.COUNTS.get("chunks", 0)) if rb is not None else 0
    res["reward_means"] = [h.get("reward") for h in logs]


import importlib  # noqa: E402  (cell_g27_rmbatch)
CELLS.update({"ktofr": cell_g27_ktofr, "ktofr_c0": cell_g27_ktofr, "grpokl0": cell_g27_grpokl0, "grpokl0_c0": cell_g27_grpokl0,
              "dposm": cell_g27_dposm, "grpoent": cell_g27_grpoent, "rmbatch": cell_g27_rmbatch, "rmbatch_off": cell_g27_rmbatch})


# ---- gate 27 group J2 (scripts/amdgate27/cells_J2.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 27 cells, group J2 (2026-11-29): unsloth core / ROCm / memory merges between gate 26 AFTER (unsloth
# 957eac0b1c / zoo 62d71aa1b7) and gate 27 AFTER (unsloth 0aea13383b / zoo 5e1dbc70ab).
#   rocmg   unsloth #20296: every gate it routed through is_rocm_torch, decision read on this device (+ #20297's
#           generic decode graphs availability and parallel_capabilities._sm, both CUDA-only reads)
#   rmsso   unsloth #20296: RMSNorm save-output guard keyed on optimizer steps (device-level flip) and a GA = 2 SFT
#           run with UNSLOTH_RMSNORM_SAVE_OUTPUT=1 (save-output engagement count, losses)
#   gcplan  unsloth #20298: keep-layers planner margin = max(1 GiB, 5% of the card), _fit_to_peak re-plan census
#   srcpu   unsloth #20303: CPU-resident bf16 weights stepped by Unsloth's SR AdamW through zoo's native CPU step;
#           eager twin (UNSLOTH_CPU_SR_NATIVE=0) and zoo's own enable_cpu_bf16_stochastic_rounding as references
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "rocmg": "gate decisions on this device for unsloth #20296's is_rocm_torch routes (no training)",
    "rmsso": "RMSNorm save-output guard vs an optimizer step that skips the version bump; tiny Llama SFT GA 2, UNSLOTH_RMSNORM_SAVE_OUTPUT=1, block compile off (unsloth #20296)",
    "gcplan": "tiny Qwen3 LoRA, GC keep-layers auto planner: 5% card margin, _fit_to_peak census (unsloth #20298)",
    "srcpu": "CPU bf16 weights, torch fused AdamW + enable_bf16_stochastic_rounding, 3 steps: zoo native CPU SR step (unsloth #20303)",
})
_G21_ENV.update({"rmsso": {"UNSLOTH_RMSNORM_SAVE_OUTPUT": "1", "UNSLOTH_BLOCK_COMPILE": "0"}, "gcplan": {"UNSLOTH_GC_KEEP_LAYERS": None},
                 "srcpu": {"UNSLOTH_CPU_SR_NATIVE": None, "UNSLOTH_BF16_SR_FUSED": None, "UNSLOTH_BF16_STOCHASTIC_ROUNDING": None}})


def cell_g27_rocmg():
    """Each gate #20296 touched, evaluated on this device at this arm. On a ROCm torch with torch.version.hip set
    the decisions must equal BEFORE's (is_rocm_torch == hip is not None there); the PR changes them only for a
    +rocm-tagged build that leaves hip unset."""
    import torch
    versions()
    stage("gates")
    dev = torch.device("cuda", torch.cuda.current_device())
    d = {}
    try:
        from unsloth.rocm_build import is_rocm_torch
        res["is_rocm_torch"] = bool(is_rocm_torch(torch))
    except Exception as e:  # noqa: BLE001
        res["is_rocm_torch"] = f"ERR {type(e).__name__}"
    res["version_hip"] = torch.version.hip
    res["torch_version"] = str(torch.__version__)
    cap = safe(lambda: tuple(torch.cuda.get_device_capability(dev)))
    from unsloth.kernels import utils as ku
    d["kernels.utils._ROCM_SKINNY_LINEAR"] = safe(lambda: bool(ku._ROCM_SKINNY_LINEAR))
    d["kernels.utils._SHIM_ROWS"] = safe(lambda: bool(ku._SHIM_ROWS))
    d["kernels.utils.norm_num_warps(arch table)"] = safe(lambda: ku.norm_num_warps({(cap, 1024): 8, (cap[0], 1024): 8}, 1024, 4, dev))
    d["kernels.utils._gemv_rows_cap"] = safe(lambda: ku._gemv_rows_cap(dev))
    import unsloth.kernels.adam8bit_blockwise as a8
    d["adam8bit_blockwise._EXACT"] = safe(lambda: bool(a8._EXACT))
    import unsloth.kernels.nf4_gemm_rows as ngr
    d["nf4_gemm_rows_supported"] = safe(lambda: bool(ngr.nf4_gemm_rows_supported(dev)))
    import unsloth.kernels.qat_int4 as qi
    W = torch.randn(128, 256, device = dev, dtype = torch.bfloat16)
    d["qat_int4.supported"] = safe(lambda: bool(qi.supported(W.float(), W, 64)))
    import unsloth.models.onthefly_quant as oq
    d["onthefly._int8_auto_device_reason"] = safe(oq._int8_auto_device_reason)
    d["onthefly._fp8_fallback_device_reason"] = safe(oq._fp8_fallback_device_reason)
    try:
        bo = __import__("unsloth.bnb_shim.bitsandbytes.optim.optimizer", fromlist = ["x"])
        d["bnb_shim.optim._bf16_triton_ok"] = safe(lambda: bool(bo._bf16_triton_ok(dev)))
    except Exception as e:  # noqa: BLE001
        res["bnb_shim_import"] = f"{type(e).__name__}: {e}"[:200]
    # #20297 reads (both CUDA-only by design): generic decode graphs host, parallel plan sm.
    gg = __import__("unsloth.models._generic_decode_graphs", fromlist = ["x"])
    d["generic_decode_graphs._Cuda.available"] = safe(lambda: bool(gg._Cuda.available()))
    pc = __import__("unsloth.parallel_capabilities", fromlist = ["x"])
    lin = torch.nn.Linear(4, 4).to(dev)
    d["parallel_capabilities._sm(model)"] = safe(lambda: pc._sm(lin) if "model" in pc._sm.__code__.co_varnames else pc._sm())
    res["gates"] = d
    res["gate_errors"] = sorted(k for k, v in d.items() if isinstance(v, str) and v.startswith("ERR"))
    finish_losses([float(len(d))])


def cell_g27_rmsso():
    """unsloth #20296: (1) device-level: W = 0.5 passes the save-output guard; W.data.zero_() (no _version bump, as a
    fused optimizer writes) then an optimizer step: AFTER re-checks (False), BEFORE returns the stale True.
    (2) tiny Llama SFT, GA 2, 3 optimizer steps, adamw_torch_fused, UNSLOTH_RMSNORM_SAVE_OUTPUT=1, UNSLOTH_BLOCK_COMPILE=0
    (block-compiled layers take the traced rms op, which never saves its output): guard calls and
    saved-output norms (frozen norm weights: same decisions at both arms), losses."""
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    import unsloth.kernels.rms_layernorm as rl
    res["save_output_flag"] = bool(getattr(rl, "_SAVE_OUTPUT", False))
    stage("guard")
    dev = "cuda"
    w = torch.full((64,), 0.5, device = dev, dtype = torch.bfloat16)
    g = {"first": rl._save_output_ok(w, False, torch.bfloat16)}
    v0 = w._version
    w.data.zero_()
    g["version_bumped"] = w._version != v0
    g["before_step"] = rl._save_output_ok(w, False, torch.bfloat16)
    p = torch.nn.Parameter(torch.zeros(4, device = dev))
    p.grad = torch.ones_like(p)
    opt = torch.optim.AdamW([p], lr = 0.0, fused = True)
    opt.step()
    g["after_step"] = rl._save_output_ok(w, False, torch.bfloat16)
    from unsloth.kernels import utils as ku
    g["optimizer_steps_counter"] = getattr(ku, "_OPTIMIZER_STEPS", "absent")
    res["guard"] = g
    stats = {"calls": 0, "true": 0}
    orig = rl._save_output_ok

    def counted(W, gemma, dtype):
        out = orig(W, gemma, dtype)
        stats["calls"] += 1
        stats["true"] += int(bool(out))
        return out
    rl._save_output_ok = counted
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth", random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 2, max_steps = 3,
                    learning_rate = args.lr, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False, optim = "adamw_torch_fused")
    trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
    stage("train")
    trainer.train()
    rl._save_output_ok = orig
    res["save_output_stats"] = stats
    res["optimizer_steps_after_train"] = getattr(ku, "_OPTIMIZER_STEPS", "absent")
    res["engaged"] = stats["true"]
    finish_losses([float(h["loss"]) for h in trainer.state.log_history if "loss" in h])
    res["decreasing"] = None


def cell_g27_gcplan():
    """unsloth #20298 on this card: tiny Qwen3 LoRA under the default auto keep-layers planner. AFTER: sizing has
    margin = max(MARGIN, total // 20) and target; _fit_to_peak runs on every training forward (re-plans only when a
    new peak lands inside the margin, recorded). BEFORE: no margin key, no _fit_to_peak."""
    import torch
    import unsloth.models._utils as uu
    from unsloth import FastLanguageModel
    cls = getattr(uu, "_AutoCheckpointSkip", None)
    fit = {"calls": 0, "replans": []}
    if cls is not None and hasattr(cls, "_fit_to_peak"):
        orig = cls._fit_to_peak

        def counted(self):
            before = getattr(self, "planned", None)
            out = orig(self)
            fit["calls"] += 1
            if getattr(self, "planned", None) != before:
                fit["replans"].append([before, getattr(self, "planned", None)])
            return out
        cls._fit_to_peak = counted
        res["fit_to_peak"] = "present"
    else:
        res["fit_to_peak"] = "absent"
    res["cls_MARGIN"] = getattr(cls, "MARGIN", None) if cls is not None else None
    res["card_total"] = int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
    res["expected_margin"] = max(int(res["cls_MARGIN"] or 0), res["card_total"] // 20)
    cell_causal(FastLanguageModel, MODELS["gcdef_qwen3"])
    res["fit"] = fit
    sizing = [getattr(pl, "sizing", None) for pl in _GCSKIP_LIVE]
    res["sizing_margin"] = [s.get("margin") if isinstance(s, dict) else None for s in sizing]
    res["sizing_target"] = [s.get("target") if isinstance(s, dict) else None for s in sizing]
    res["planned"] = [getattr(pl, "planned", None) for pl in _GCSKIP_LIVE]
    res["kept"] = [len(getattr(pl, "kept", []) or []) for pl in _GCSKIP_LIVE]
    res["engaged"] = fit["calls"]


def cell_g27_srcpu():
    """unsloth #20303: three CPU bf16 weights (one above a zoo chunk) + one fp32, torch AdamW(fused = True) on the CPU,
    enable_bf16_stochastic_rounding, 3 steps. Runs: Unsloth (native allowed), Unsloth with UNSLOTH_CPU_SR_NATIVE=0
    (eager), zoo's enable_cpu_bf16_stochastic_rounding (reference). AFTER: native (or eager where the native build is
    unavailable) counters > 0 and bf16 weights bitwise the zoo reference and the eager twin. BEFORE: counters 0."""
    import hashlib
    import torch
    versions()
    from unsloth.optimizers import bf16_stochastic_rounding as usr
    from unsloth_zoo.cpu import stochastic_rounding as zsr
    try:
        nat = __import__("unsloth_zoo.cpu.stochastic_rounding_native", fromlist = ["x"])
        stage("native_build")
        res["native_available"] = safe(nat.native_sr_available)
    except Exception as e:  # noqa: BLE001
        res["native_available"] = f"absent ({type(e).__name__})"
    g = torch.Generator().manual_seed(0)
    shapes = [(1100, 600), (600,), (37, 5)]
    weights = [(torch.randn(s, generator = g) * 0.05).to(torch.bfloat16) for s in shapes]
    grads = [[(torch.randn(s, generator = g) * 1e-2).to(torch.bfloat16) for s in shapes] for _ in range(3)]
    extra = torch.randn(16, 8, generator = g)
    extra_grads = [torch.randn(16, 8, generator = g) for _ in range(3)]

    def train(kind):
        params = [torch.nn.Parameter(w.clone()) for w in weights]
        fp32 = torch.nn.Parameter(extra.clone())
        opt = torch.optim.AdamW(params + [fp32], lr = 1e-3, weight_decay = 0.01, fused = True)
        if kind == "zoo":
            ok = zsr.enable_cpu_bf16_stochastic_rounding(opt, seed = 3407)
        else:
            ok = usr.enable_bf16_stochastic_rounding(opt, seed = 3407, verbose = False)
        for step in range(3):
            for p, gr in zip(params, grads[step]):
                p.grad = gr.clone()
            fp32.grad = extra_grads[step].clone()
            opt.step()
        h = hashlib.sha256()
        for p in params:
            h.update(p.detach().view(torch.int16).contiguous().numpy().tobytes())
        cnt = {k: v for k, v in opt.__dict__.items() if k.startswith("_unsloth_sr")
               and isinstance(v, int) and not isinstance(v, bool)}
        moved = float(sum((p.detach().float() - w.float()).abs().sum() for p, w in zip(params, weights)))
        return {"enabled": ok if isinstance(ok, (bool, int)) else str(ok), "sha": h.hexdigest()[:24], "counters": cnt,
                "moved": moved, "fp32_sha": hashlib.sha256(fp32.detach().numpy().tobytes()).hexdigest()[:16]}
    stage("unsloth")
    runs = {"unsloth": train("unsloth")}
    os.environ["UNSLOTH_CPU_SR_NATIVE"] = "0"
    stage("unsloth_eager")
    runs["unsloth_eager"] = train("unsloth")
    os.environ.pop("UNSLOTH_CPU_SR_NATIVE", None)
    stage("zoo")
    runs["zoo"] = train("zoo")
    res["runs"] = runs
    c, ce = runs["unsloth"]["counters"], runs["unsloth_eager"]["counters"]
    res["native_weights"] = int(c.get("_unsloth_sr_cpu_native_weights", 0))
    res["eager_weights"] = int(c.get("_unsloth_sr_cpu_eager_weights", 0)) + 0
    res["eager_twin_eager_weights"] = int(ce.get("_unsloth_sr_cpu_eager_weights", 0))
    res["eager_twin_native_weights"] = int(ce.get("_unsloth_sr_cpu_native_weights", 0))
    res["eq_zoo"] = runs["unsloth"]["sha"] == runs["zoo"]["sha"]
    res["eq_eager_twin"] = runs["unsloth"]["sha"] == runs["unsloth_eager"]["sha"]
    res["engaged"] = res["native_weights"] + res["eager_weights"]
    finish_losses([runs[k]["moved"] for k in ("unsloth", "unsloth_eager", "zoo")])
    res["decreasing"] = None


CELLS.update({"rocmg": cell_g27_rocmg, "rmsso": cell_g27_rmsso, "gcplan": cell_g27_gcplan, "srcpu": cell_g27_srcpu})


# ---- gate 27 group K (scripts/amdgate27/cells_K.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 27 cells, group K (2026-11-29): zoo merges between gate 26 AFTER (zoo 62d71aa1b7) and gate 27 AFTER
# (zoo 5e1dbc70ab). New paths record 0 / "absent" at BEFORE.
#   zceign0   zoo #3013 custom ignore_index CE with num_items_in_batch == 0 (tensor and int): loss 0, not NaN
#   zgnorm    zoo #3012 CPU grad norm patch reaches the public torch.nn.utils.get_total_norm (accelerate 1.16)
#   zroutes   zoo #3009 MoE auto backend reads the home card; #3010 sm75 LoRA rows (CUDA table only);
#             #3015 GGUF pre-sm80 FMA route; #3016 vLLM NF4 A100 route: the decision on gfx1151 at each arm
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "zceign0": "zoo #3013: Unsloth's patched ForCausalLM loss on the GPU, ignore_index=-1, all labels ignored, num_items_in_batch tensor(0) / 0: loss and grads (0, not NaN), plus a nonzero window vs F.cross_entropy",
    "zgnorm": "zoo #3012: patch_cpu_grad_total_norm on CPU float32 grads (row-wise path): torch.nn.utils.get_total_norm and clip_grad_norm_ both reach the zoo norm, vs a float64 reference",
    "zroutes": "zoo #3009 / #3010 / #3015 / #3016 route decisions on gfx1151: MoE auto backend + home-card reads, Triton grouped-MM row limits, GGUF FMA / fused-row routing, vLLM NF4 route",
})
_G21_ENV.update({
    "zceign0": {}, "zgnorm": {"UNSLOTH_CPU_GRAD_NORM": None},
    "zroutes": {"UNSLOTH_MOE_BACKEND": None, "UNSLOTH_MOE_GROUPED_TRITON": None, "UNSLOTH_DISABLE_MOE_TRITON": None,
                "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS": None, "UNSLOTH_GGUF_PRE_SM80_FUSED": None,
                "UNSLOTH_GGUF_FUSED_MAX_ROWS": None, "UNSLOTH_VLLM_NF4_KERNELS": None},
})


def cell_g27_zceign0():
    """zoo #3013 through the product: unsloth's patch_loss_functions installs the zoo's ForCausalLM loss; the
    custom ignore_index branch divides the summed loss by num_items_in_batch. BEFORE: 0 / 0 = NaN for an
    all-ignored window; AFTER: 0 with zero grads. A nonzero window must match F.cross_entropy at both arms."""
    import math
    import torch
    import transformers.loss.loss_utils as lu
    from unsloth.kernels.cross_entropy_loss import patch_loss_functions
    versions()
    pre = lu.LOSS_MAPPING.get("ForCausalLM")
    res["loss_fn_before_patch"] = f"{getattr(pre, '__module__', None)}.{getattr(pre, '__qualname__', None)}"
    patch_loss_functions(torch_compile = False)
    fn = lu.LOSS_MAPPING["ForCausalLM"]
    res["loss_fn"] = f"{getattr(fn, '__module__', None)}.{getattr(fn, '__qualname__', None)}"
    dev = torch.device("cuda")
    V = 11
    cases = {}
    for name, n_items in (("tensor0", torch.tensor(0, device = dev)), ("int0", 0)):
        g = torch.Generator(device = "cpu").manual_seed(0)
        logits = torch.randn(2, 6, V, generator = g).to(dev, torch.bfloat16).requires_grad_(True)
        labels = torch.full((2, 6), -1, device = dev)
        stage(f"zero_{name}")
        loss = fn(logits, labels, V, num_items_in_batch = n_items, ignore_index = -1)
        loss.backward()
        lv = float(loss.detach().float().item())
        gr = logits.grad.float()
        cases[name] = {"loss": lv if math.isfinite(lv) else str(lv), "loss_finite": math.isfinite(lv),
                       "grad_finite": bool(torch.isfinite(gr).all()), "grad_nonzero": int((gr != 0).sum()),
                       "zero": math.isfinite(lv) and lv == 0.0 and bool(torch.isfinite(gr).all()) and not bool(gr.any())}
    stage("nonzero")
    g = torch.Generator(device = "cpu").manual_seed(1)
    logits = torch.randn(2, 6, V, generator = g)
    labels = torch.randint(0, V, (2, 6), generator = g)
    labels[0, :3] = -1
    n = torch.tensor(5)
    got = fn(logits.to(dev), labels.to(dev), V, num_items_in_batch = n.to(dev), ignore_index = -1)
    ref = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, V).float(), labels[:, 1:].reshape(-1),
                                            ignore_index = -1, reduction = "sum") / n
    res["nonzero_loss"] = float(got.float().item())
    res["nonzero_ref"] = float(ref.item())
    res["nonzero_abs_diff"] = abs(res["nonzero_loss"] - res["nonzero_ref"])
    res["cases"] = cases
    res["engaged"] = sum(1 for c in cases.values() if c["zero"])
    res["losses"] = None
    res["finite"] = math.isfinite(res["nonzero_loss"])  # the cell ran; NaN at the zero windows is the observation


def cell_g27_zgnorm():
    """zoo #3012: the row-wise CPU float32 grad norm (patch_cpu_grad_total_norm) now also replaces the public
    torch.nn.utils.get_total_norm, which accelerate >= 1.16 clips through. Engagement: calls of the zoo's row-wise
    norm through each entry point (public 0 at BEFORE). The norm is compared with a float64 reference."""
    import torch
    import torch.nn.utils as nn_utils
    from torch.nn.utils import clip_grad
    import unsloth_zoo.cpu.ops as ops
    versions()
    orig_private, orig_public = clip_grad._get_total_norm, getattr(nn_utils, "get_total_norm", None)
    res["public_is_private_before"] = orig_public is orig_private
    stage("patch")
    res["patched"] = safe(ops.patch_cpu_grad_total_norm)
    pub = getattr(nn_utils, "get_total_norm", None)
    res["public_is_zoo"] = bool(getattr(pub, "_unsloth_cpu", False))
    res["private_is_zoo"] = bool(getattr(clip_grad._get_total_norm, "_unsloth_cpu", False))
    calls = {"n": 0}
    real = ops._rowwise_total_norm

    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    ops._rowwise_total_norm = counted
    g = torch.Generator().manual_seed(0)
    grads = [torch.randn(1024, 2048, generator = g) * 3.0, torch.randn(256, 64, generator = g), torch.randn(4096, 1024, generator = g)]
    ref = float(torch.sqrt(sum((t.double() ** 2).sum() for t in grads)))
    out = {}
    try:
        stage("public")
        calls["n"] = 0
        v = float(pub(grads, 2.0)) if pub is not None else None
        out["public"] = {"norm": v, "rowwise_calls": calls["n"]}
        stage("clip_grad_norm_")
        params = [torch.nn.Parameter(torch.zeros_like(t)) for t in grads]
        for p, t in zip(params, grads):
            p.grad = t.clone()
        calls["n"] = 0
        v = float(torch.nn.utils.clip_grad_norm_(params, 1e12))
        out["clip_grad_norm_"] = {"norm": v, "rowwise_calls": calls["n"]}
        try:
            import accelerate
            res["accelerate"] = accelerate.__version__
        except Exception as e:  # noqa: BLE001
            res["accelerate"] = f"ERR {type(e).__name__}"
    finally:
        ops._rowwise_total_norm = real
    for k, d in out.items():
        if isinstance(d.get("norm"), float):
            d["rel_err_vs_fp64"] = abs(d["norm"] - ref) / ref
    res["ref_fp64"] = ref
    res["entry_points"] = out
    res["engaged"] = int((out.get("public") or {}).get("rowwise_calls") or 0)
    res["finite"] = all(isinstance(d.get("norm"), float) for d in out.values())


def cell_g27_zroutes():
    """Route decisions on the runner's card for zoo #3009 (home-card reads), #3010 (sm75 LoRA row table), #3015
    (GGUF FMA tile route below sm80) and #3016 (vLLM NF4 route on A100): every shared decision must equal BEFORE;
    the new functions are recorded (absent at BEFORE). Engagement: calls of #3009's _moe_home_index."""
    import torch
    versions()
    import unsloth_zoo.temporary_patches.moe_utils as mu
    out = {}
    hi = getattr(mu, "_moe_home_index", None)
    calls = {"n": 0, "props_args": []}
    if hi is not None:
        def counted():
            calls["n"] += 1
            return hi()
        mu._moe_home_index = counted
    real_props = torch.cuda.get_device_properties

    def props(d = None):
        calls["props_args"].append(repr(d))
        return real_props(d)

    torch.cuda.get_device_properties = props
    try:
        stage("moe")
        out["rocm_prefers_unsloth_triton"] = safe(mu._rocm_arch_prefers_unsloth_triton)
        out["unsloth_triton_beats_loop"] = safe(mu._unsloth_triton_beats_loop)
        out["backend"] = safe(mu._select_moe_backend)
    finally:
        torch.cuda.get_device_properties = real_props
        if hi is not None:
            mu._moe_home_index = hi
    out["home"] = repr(safe(mu._grouped_mm_home))
    out["home_index"] = safe(hi) if hi is not None else "absent"
    out["home_index_calls"] = calls["n"]
    out["props_args"] = calls["props_args"][:8]
    out["triton_rows"] = {k: safe(lambda k = k: mu._triton_grouped_mm_max_rows(0, k)) for k in ("lora", "many", "few", "dw", "dw_few")}
    out["sm75_lora_table"] = (getattr(mu, "_TRITON_GROUPED_MM_AUTO_ROWS", {}).get((7, 5)) or {}).get("lora")
    out["triton_capability"] = repr(safe(lambda: mu._triton_grouped_mm_capability(0)))
    stage("gguf")
    gg = {}
    try:
        import unsloth_zoo.gguf_kernels.ops as go
        dev = torch.device("cuda", 0)
        gg["fma_dot"] = safe(lambda: go._fma_dot(dev)) if hasattr(go, "_fma_dot") else "absent"
        gg["tensor_core_dot"] = safe(lambda: go._tensor_core_dot(0)) if hasattr(go, "_tensor_core_dot") else "absent"
        gg["fused_max_rows"] = {t: safe(lambda t = t: go._fused_max_rows(dev, getattr(go.T, t))) for t in ("Q4_K", "Q8_0", "Q6_K")}
    except Exception as e:  # noqa: BLE001
        gg["error"] = f"{type(e).__name__}: {e}"[:300]
    out["gguf"] = gg
    stage("vllm_nf4")
    vn = {}
    try:
        import unsloth_zoo.vllm_nf4 as v4
        vn["load_kernels"] = repr(safe(v4._load_kernels))[:120]
        vn["route"] = repr(safe(lambda: v4._route(torch.device("cuda", 0))))
    except ImportError as e:
        vn["module"] = f"absent ({type(e).__name__})"
    out["vllm_nf4"] = vn
    res["routes"] = out
    res["engaged"] = calls["n"]
    res["finite"] = True


CELLS.update({"zceign0": cell_g27_zceign0, "zgnorm": cell_g27_zgnorm, "zroutes": cell_g27_zroutes})


# ---- gate 28 group L1 (scripts/amdgate28/cells_L1.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 28 cells, group L1 (2026-12-01): RL / loss merges between gate 27 AFTER (unsloth 0aea13383b / zoo 5e1dbc70ab)
# and gate 28 AFTER (unsloth 424470c57a / zoo a0d2068cac). New paths record 0 / absent at BEFORE.
#   l1mbs / l1mbs_off  unsloth #20332: GRPO old / ref logps scored on the loss's own micro-batches
#                      (trainer._unsloth_grpo_micro_batch_scored), fresh adapter, lr 0, beta 0.04, GA 2: KL exactly 0;
#                      kill switch UNSLOTH_GRPO_MICRO_BATCH_SCORING=0 (counter 0)
#   l1jsdk             zoo #3027: fused_linear_jsd(candidate_k) on this GPU: K = V vs the full op (loss + grads),
#                      K = 8 vs an fp64 oracle renormalized over the teacher top-8, CALLS["jsd_candidates"] census
#   l1qdk / l1qdoff    unsloth #20347: QAT int4 LoRA SFT with qat_distill candidate_k = V (capped) vs the full KD twin
#   l1cpus / l1cpus_off unsloth #20338 (+ #20315): UNSLOTH_CPU_OPTIMIZER_STEP=1 bf16 full finetuning, GA 2, GA offload
#                      on: CPU steps, host accumulator adds, GPU gradients held after a non-final micro-batch.
#                      ROCm is refused by design ("no CUDA device"): NOT APPLICABLE there, losses = the off twin.
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "l1mbs": "tiny Qwen3 fresh LoRA, Unsloth GRPO, lr 0, beta 0.04, batch 4 x GA 2 (steps_per_generation 2), 2 steps: micro-batch scoring count, KL = 0 (unsloth #20332)",
    "l1mbs_off": "as l1mbs with UNSLOTH_GRPO_MICRO_BATCH_SCORING=0 (one whole-batch scoring pass)",
    "l1jsdk": "zoo #3027 fused_linear_jsd candidate_k on this GPU (fp32, 64 rows x 64 hidden x 512 vocab): K = V vs full, K = 8 vs fp64 oracle, CALLS census",
    "l1qdk": "QAT int4 LoRA SFT (cell_qat) with UNSLOTH_QAT_DISTILL=coef=0.5,candidate_k=1e8 (capped at V = full KD) (unsloth #20347 + zoo #3027)",
    "l1qdoff": "as l1qdk with UNSLOTH_QAT_DISTILL=0.5 (no candidate_k: the full-vocabulary KD path)",
    "l1cpus": "tiny Llama bf16 full finetuning, adamw_torch, GA 2, 3 steps, UNSLOTH_CPU_OPTIMIZER_STEP=1 + _GA_OFFLOAD=1 (unsloth #20338 / #20315)",
    "l1cpus_off": "as l1cpus with UNSLOTH_CPU_OPTIMIZER_STEP=0",
})
_G21_ENV.update({
    "l1mbs": {"UNSLOTH_GRPO_MICRO_BATCH_SCORING": None},
    "l1mbs_off": {"UNSLOTH_GRPO_MICRO_BATCH_SCORING": "0"},
    "l1qdk": {"UNSLOTH_QAT_LORA_MODE": None, "UNSLOTH_QAT_LORA_MERGED": None, "UNSLOTH_QAT_DISTILL": "coef=0.5,candidate_k=100000000"},
    "l1qdoff": {"UNSLOTH_QAT_LORA_MODE": None, "UNSLOTH_QAT_LORA_MERGED": None, "UNSLOTH_QAT_DISTILL": "0.5"},
    "l1cpus": {"UNSLOTH_CPU_OPTIMIZER_STEP": "1", "UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD": "1", "UNSLOTH_AUTO_FIT_OPTIMIZER": "0"},
    "l1cpus_off": {"UNSLOTH_CPU_OPTIMIZER_STEP": "0", "UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD": None, "UNSLOTH_AUTO_FIT_OPTIMIZER": "0"},
})


def cell_g28_l1mbs():
    """unsloth #20332: GRPO fresh adapter at lr 0, beta 0.04, GA 2 so a scoring pass sees 8 rows = 2 loss micro-batches.
    AFTER scores ref logps per micro-batch (trainer._unsloth_grpo_micro_batch_scored counts merged passes) and the
    logged KL is exactly 0; the kill switch scores the batch whole (counter 0)."""
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    versions()
    res["env"] = {"UNSLOTH_GRPO_MICRO_BATCH_SCORING": os.environ.get("UNSLOTH_GRPO_MICRO_BATCH_SCORING")}
    stage("load")
    model, tok = _g27_lora(r = 16)
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": d}]} for d in DOCS * 4])

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_" + args.cell),
               per_device_train_batch_size = 4, gradient_accumulation_steps = 2, num_generations = 4,
               max_completion_length = 12, max_prompt_length = None, max_steps = 2, learning_rate = 0.0,
               logging_steps = 1, report_to = "none", bf16 = True, seed = 0, save_strategy = "no", temperature = 1.0,
               use_vllm = False, beta = 0.04)
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tok)
    res["trainer_class"] = type(trainer).__name__
    res["steps_per_generation"] = getattr(trainer.args, "steps_per_generation", None)
    res["policy_fn_present"] = "_unsloth_grpo_policy_micro_batches" in (getattr(sys.modules.get(type(trainer).__module__), "__dict__", {}) or {})
    stage("train")
    trainer.train()
    res["micro_batch_scored"] = int(getattr(trainer, "_unsloth_grpo_micro_batch_scored", 0) or 0)
    res["engaged"] = res["micro_batch_scored"]
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["kl"] = [h.get("kl") for h in logs]
    kl = [abs(float(x)) for x in res["kl"] if x is not None]
    res["kl_max_abs"] = max(kl) if kl else None


def cell_g28_l1jsdk():
    """zoo #3027 on this GPU, fp32: fused_linear_jsd(candidate_k = V) vs the default op (loss, dX, dW) for beta 0 / 0.5,
    candidate_k = 8 vs an fp64 oracle over the teacher's top-8, and the CALLS["jsd_candidates"] census (default call
    adds 0, each candidate call 1). BEFORE: no candidate_k argument (candidate_api False, engaged 0)."""
    import inspect
    import math as _m
    import torch
    versions()
    from unsloth_zoo.fused_losses import fused_linear as fl
    stage("op")
    res["candidate_api"] = "candidate_k" in inspect.signature(fl.fused_linear_jsd).parameters
    dev = "cuda"
    g = torch.Generator().manual_seed(0)
    N, H, V = 64, 64, 512
    hs = (torch.randn(N, H, generator = g) * 0.7)
    ws = torch.randn(V, H, generator = g) * 0.3
    ht = hs + 0.3 * torch.randn(N, H, generator = g)
    wt = ws + 0.2 * torch.randn(V, H, generator = g)
    hs, ws, ht, wt = (x.to(dev) for x in (hs, ws, ht, wt))

    def run(beta, k = None):
        h = hs.clone().requires_grad_(True)
        w = ws.clone().requires_grad_(True)
        kw = {} if k is None else {"candidate_k": k}
        c0 = int(fl.CALLS.get("jsd_candidates", 0))
        loss = fl.fused_linear_jsd(h, w, ht, wt, beta = beta, **kw)
        loss.backward()
        return float(loss), h.grad.detach().clone(), w.grad.detach().clone(), int(fl.CALLS.get("jsd_candidates", 0)) - c0

    def rel(a, b):
        return float((a - b).norm() / max(float(b.norm()), 1e-30))
    out = {}
    full = {b: run(b) for b in (0.0, 0.5)}
    out["default_call_candidate_delta"] = [full[b][3] for b in full]
    out["full_loss"] = {str(b): full[b][0] for b in full}
    losses = [full[b][0] for b in full]
    engaged = 0
    if res["candidate_api"]:
        kv = {}
        for b in (0.0, 0.5):
            l, dh, dw, d = run(b, V)
            engaged += d
            kv[str(b)] = {"loss": l, "loss_rel": abs(l - full[b][0]) / max(abs(full[b][0]), 1e-30),
                          "dh_rel": rel(dh, full[b][1]), "dw_rel": rel(dw, full[b][2]), "calls": d}
            losses.append(l)
        out["k_eq_v"] = kv
        # K = 8 vs fp64 oracle (TRL GKD convention, renormalized over the teacher's top-8 ids).
        k8 = {}
        for b in (0.0, 0.5):
            l, dh, dw, d = run(b, 8)
            engaged += d
            h64 = hs.double().clone().requires_grad_(True)
            w64 = ws.double().clone().requires_grad_(True)
            s = h64 @ w64.t()
            with torch.no_grad():
                t = ht.double() @ wt.double().t()
            ids = t.topk(8, dim = -1).indices
            ls = torch.log_softmax(s.gather(1, ids), -1)
            lt = torch.log_softmax(t.gather(1, ids), -1)
            if b == 0.0:
                row = (lt.exp() * (lt - ls)).sum(-1)
            else:
                mm = torch.logsumexp(torch.stack([ls + _m.log(1 - b), lt + _m.log(b)]), 0)
                row = b * (lt.exp() * (lt - mm)).sum(-1) + (1 - b) * (ls.exp() * (ls - mm)).sum(-1)
            ref = row.sum() / N
            ref.backward()
            k8[str(b)] = {"loss": l, "oracle": float(ref), "loss_rel": abs(l - float(ref)) / max(abs(float(ref)), 1e-30),
                          "dh_rel": rel(dh.double(), h64.grad), "dw_rel": rel(dw.double(), w64.grad), "calls": d,
                          "differs_from_full": abs(l - full[b][0]) > 1e-6}
            losses.append(l)
        out["k8"] = k8
    res["jsd"] = out
    res["engaged"] = engaged
    finish_losses(losses)
    res["decreasing"] = None


def cell_g28_l1qd():
    """unsloth #20347: cell_qat('int4') via cell_g25d_qat with the cell's UNSLOTH_QAT_DISTILL. l1qdk passes candidate_k
    = 1e8 (capped at the vocabulary: exactly the full KD), so its losses track l1qdoff; the zoo candidate op count
    (fused path) or the dense fallback count proves which path ran. BEFORE: the env key is unknown (ValueError)."""
    try:
        import torchao  # noqa: F401
    except Exception as e:  # noqa: BLE001
        versions()
        res["refused"] = True
        res["refusal"] = f"torchao not importable: {type(e).__name__}: {e}"[:200]
        finish_losses([0.0])
        return
    c0 = None
    try:
        from unsloth_zoo.fused_losses import fused_linear as fl
        c0 = int(fl.CALLS.get("jsd_candidates", 0))
    except Exception as e:  # noqa: BLE001
        res["zoo_calls_err"] = f"{type(e).__name__}: {e}"[:200]
    cell_g25d_qat()
    try:
        from unsloth_zoo.fused_losses import fused_linear as fl
        res["jsd_candidate_calls"] = int(fl.CALLS.get("jsd_candidates", 0)) - (c0 or 0)
    except Exception:  # noqa: BLE001
        res["jsd_candidate_calls"] = 0
    try:
        qd = __import__("unsloth.models._qat_distill", fromlist = ["x"])
        m = globals().get("_G25D_MODEL")
        cfg = qd.qat_distill_config(m) if m is not None else None
        res["distill_config"] = cfg
    except Exception as e:  # noqa: BLE001
        res["distill_config"] = f"ERR {type(e).__name__}: {e}"[:200]
    cand = isinstance(res.get("distill_config"), dict) and res["distill_config"].get("candidate_k") is not None
    res["candidate_configured"] = cand
    # Engagement: the zoo candidate op ran (fused path), or the dense fallback ran with candidate_k set.
    res["engaged"] = res["jsd_candidate_calls"] + (res.get("distill_steps", 0) - res.get("distill_fused", 0) if cand else 0)


def cell_g28_l1cpus():
    """unsloth #20338 / #20315: bf16 full finetuning with UNSLOTH_CPU_OPTIMIZER_STEP=1 and GA offload on (GA 2).
    Records whether the step installed (or the printed refusal), the wrapper / engine counters (steps, hook steps,
    host accumulator adds, native / eager SR updates), and after each micro-batch how many owned weights still hold a
    GPU gradient (0 after a non-final micro-batch when offloading). Off twin (=0): no wrapper, counters 0."""
    import torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    res["env"] = {k: os.environ.get(k) for k in ("UNSLOTH_CPU_OPTIMIZER_STEP", "UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD")}
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = True)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    ds = Dataset.from_dict({"text": [d + (tt.eos_token or "") for d in DOCS] * 8})
    cfg = SFTConfig(output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"trainer_{args.cell}"),
                    per_device_train_batch_size = 2, gradient_accumulation_steps = 2, max_steps = 3,
                    learning_rate = 1e-5, logging_steps = 1, bf16 = True, report_to = "none", seed = 0,
                    dataset_text_field = "text", max_length = 64, save_strategy = "no", dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "constant", packing = False, optim = "adamw_torch")
    tee = _G27Tee(sys.stdout)
    sys.stdout = tee
    try:
        trainer = SFTTrainer(model = model, train_dataset = ds, processing_class = tt, args = cfg)
        res["trainer_class"] = type(trainer).__name__
        held = []
        orig_ts = trainer.training_step

        def ts(*a, **k):
            out = orig_ts(*a, **k)
            w = getattr(trainer, "_unsloth_cpu_optimizer_step", None)
            owned = list(getattr(w, "owned", {}).values()) if w is not None else []
            held.append(sum(1 for p in owned if p.grad is not None and p.grad.is_cuda))
            return out
        trainer.training_step = ts
        stage("train")
        trainer.train()
    finally:
        sys.stdout = tee.inner
    text = "".join(tee.buf)
    res["refusal_line"] = next((ln.strip() for ln in text.splitlines() if "UNSLOTH_CPU_OPTIMIZER_STEP=1 ignored" in ln), None)
    res["engaged_line"] = next((ln.strip()[:200] for ln in text.splitlines() if "weights on the CPU during backward" in ln), None)
    w = getattr(trainer, "_unsloth_cpu_optimizer_step", None)
    res["wrapper"] = w is not None
    st = {}
    if w is not None:
        st = {"owned": len(getattr(w, "owned", {}) or {}), "steps": w.steps, "hook_steps": w.hook_steps,
              "late_steps": w.late_steps, "accumulate": bool(w.accumulate)}
        e = getattr(w, "engine", None)
        if e is not None:
            for k in ("updates", "acc_adds", "acc_steps", "acc_direct", "sr_native_updates", "sr_eager_updates"):
                st[k] = getattr(e, k, None)
    res["cpu_step"] = st
    res["gpu_grads_held_per_micro_batch"] = held
    try:
        mod = __import__("unsloth.optimizers.cpu_offload_step", fromlist = ["x"])
        res["module"] = "present"
        res["rocm_refused_by_design"] = bool(mod._rocm())
    except Exception as e:  # noqa: BLE001
        res["module"] = f"absent: {type(e).__name__}"
    res["engaged"] = int(st.get("steps") or 0)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None


CELLS.update({"l1mbs": cell_g28_l1mbs, "l1mbs_off": cell_g28_l1mbs, "l1jsdk": cell_g28_l1jsdk,
              "l1qdk": cell_g28_l1qd, "l1qdoff": cell_g28_l1qd, "l1cpus": cell_g28_l1cpus, "l1cpus_off": cell_g28_l1cpus})


# ---- gate 28 group L2 (scripts/amdgate28/cells_L2.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 28 cells, group L2 (2026-12-01): distributed / memory merges between gate 27 AFTER (unsloth 0aea13383b /
# zoo 5e1dbc70ab) and gate 28 AFTER (unsloth 424470c57a / zoo a0d2068cac).
#   l2sort  unsloth #20346: TP / EP expert combine through tp_native._rows_sum / _rows_gather (sorted accumulate);
#           one process, collectives replaced by their world-size-1 identity; bitwise repeatability over 6 calls
#           and the fp32 error vs a float64 run of the same function
#   l2zc    unsloth #20348: optimizer state offload with UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY=1 vs =0 (same
#           process): zero-copy step count (0 on ROCm by design: torch.version.hip refuses it), losses / weights
#   l2hg    unsloth #20340: native FSDP2 world size 1 (nccl / rccl on the GPU; gloo CPU mesh where nccl is absent),
#           float32 decoder Linears under float16 autocast: half-gather count, UNSLOTH_FSDP2_HALF_GATHER=0 twin
#   l2lm    unsloth #20329 + zoo #3022: FSDP2 layer-major window gates on this process (needs 2+ ranks, kill switch
#           UNSLOTH_FSDP2_LAYER_MAJOR=0), zoo provider hook; the PR's own 2-rank gloo CPU engine worker (Linux)
#   l2frac  unsloth #20344: keep-layers margin under set_per_process_memory_fraction vs uncapped
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "l2sort": "TP _sharded_experts / EP _ep_experts on one process (identity collectives), 16 experts top-8, 8192 tokens: sorted-combine engagement and bitwise repeatability (unsloth #20346)",
    "l2zc": "optimizer state offload, 5-layer MLP fp32 AdamW 5 steps, UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY=1 vs 0 (unsloth #20348; off on ROCm by design)",
    "l2hg": "native FSDP2 world size 1, fp32 decoder Linears under fp16 autocast, 3 steps: half-gather count vs UNSLOTH_FSDP2_HALF_GATHER=0 twin (unsloth #20340)",
    "l2lm": "FSDP2 layer-major window gates on one process + the PR's 2-rank gloo CPU engine worker (unsloth #20329 + zoo #3022)",
    "l2frac": "keep-layers card margin under set_per_process_memory_fraction(0.25) vs 1.0 (unsloth #20344)",
})
_G21_ENV.update({"l2zc": {"UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP": "1", "UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY": None},
                 "l2hg": {"UNSLOTH_FSDP2_HALF_GATHER": None},
                 "l2lm": {"UNSLOTH_FSDP2_LAYER_MAJOR": None}})


def _l2_repo_root():
    import importlib.util
    spec = importlib.util.find_spec("unsloth")
    return os.path.dirname(os.path.dirname(os.path.abspath(spec.origin)))


def _l2_zoo_dir():
    import importlib.util
    spec = importlib.util.find_spec("unsloth_zoo")
    return os.path.dirname(list(spec.submodule_search_locations)[0])


def cell_g28_l2sort():
    """unsloth #20346 on this device: the TP and EP expert combines, called on one process. The collectives are the
    identity at world size 1, so they are replaced by it (no process group); the change under test is local (index_add /
    index_select -> sorted index_put_ accumulate). Engagement = calls of _rows_sum / _rows_gather (absent at BEFORE)."""
    import types
    import torch
    import torch.distributed as dist
    versions()
    stage("import")
    from unsloth.models import tp_native as tp, ep_native as ep
    calls = {"rows_sum": 0, "rows_gather": 0}
    res["rows_helpers"] = hasattr(tp, "_rows_sum") and hasattr(tp, "_rows_gather")
    if res["rows_helpers"]:
        o_sum, o_gather = tp._rows_sum, tp._rows_gather

        def c_sum(*a, **k):
            calls["rows_sum"] += 1
            return o_sum(*a, **k)

        def c_gather(*a, **k):
            calls["rows_gather"] += 1
            return o_gather(*a, **k)
        tp._rows_sum, tp._rows_gather = c_sum, c_gather
    tp._all_reduce = lambda t, group: t.contiguous()  # world size 1: all-reduce is the identity

    def a2a_single(out, inp, output_split_sizes = None, input_split_sizes = None, group = None, async_op = False):
        out.copy_(inp)
        return None
    dist.all_to_all_single = a2a_single  # world size 1: every row goes to and comes from rank 0
    E, k, H, tokens = 16, 8, 64, 8192
    dev = torch.device("cuda", torch.cuda.current_device())

    def setup(dtype):
        torch.manual_seed(1)
        w = (torch.randn(E, H, H, device = dev, dtype = torch.float64) / H ** 0.5).to(dtype)

        def prior(xc, ic, wc):
            return torch.bmm(xc.unsqueeze(1), w[ic[:, 0]]).squeeze(1) * wc
        g = torch.Generator(device = dev).manual_seed(2)
        index = torch.rand(tokens, E, device = dev, generator = g).topk(k, -1).indices
        weights = torch.rand(tokens, k, device = dev, generator = g, dtype = torch.float64).to(dtype)
        torch.manual_seed(3)
        x0 = torch.randn(tokens, H, device = dev, dtype = torch.float64).to(dtype)
        return prior, index, weights, x0

    def tp_call(prior, index, weights):
        shard = types.SimpleNamespace(leaf = None, group = None, experts = E, lo = 0, hi = E, per_rank = E, swaps = ())
        return lambda x: tp._sharded_experts(shard, prior, x, index, weights)

    def ep_call(prior, index, weights):
        shard = types.SimpleNamespace(leaf = None, group = None, experts = E, ep = 1, lo = 0, hi = E, per_rank = E, swaps = (), calls = 0)
        return lambda x: ep._ep_experts(shard, prior, x, index, weights)

    def run(call, x0, n):
        outs = []
        for _ in range(n):
            x = x0.clone().requires_grad_(True)
            y = call(x)
            (gx,) = torch.autograd.grad(y, x, torch.ones_like(y))
            outs.append((y.detach(), gx.detach()))
        return outs
    stage("combine")
    out = {}
    for name, make in (("tp", tp_call), ("ep", ep_call)):
        try:
            p32 = setup(torch.float32)
            p64 = setup(torch.float64)
            before = dict(calls)
            o32 = run(make(*p32[:3]), p32[3], 6)
            engaged = {key: calls[key] - before[key] for key in calls}
            (y64, g64), = run(make(*p64[:3]), p64[3], 1)
            out[name] = {
                "y_repeatable": all(torch.equal(y, o32[0][0]) for y, _ in o32[1:]),
                "grad_repeatable": all(torch.equal(g, o32[0][1]) for _, g in o32[1:]),
                "y_err_vs_fp64": float((o32[0][0].double() - y64).abs().max()),
                "grad_err_vs_fp64": float((o32[0][1].double() - g64).abs().max()),
                "y_scale": float(y64.abs().max()),
                "calls": engaged,
            }
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    res["combine"] = out
    res["engaged"] = calls["rows_sum"] + calls["rows_gather"]
    errs = [v.get("y_err_vs_fp64") for v in out.values()]
    if any(e is None for e in errs):
        raise RuntimeError("; ".join(f"{n}: {v.get('error')}" for n, v in out.items() if "error" in v))
    finish_losses([float(e) for e in errs])
    res["decreasing"] = None


def cell_g28_l2zc():
    """unsloth #20348: offload_optimizer_state on a small fp32 model, the same 5 AdamW steps with
    UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY=1 and =0 (read per step). On ROCm (torch.version.hip) the plan refuses, so
    zero_copy_steps stays 0 and both runs take the ring: bitwise equal. On CUDA it engages and must stay bitwise."""
    import torch
    versions()
    stage("import")
    import unsloth.optimizers.state_offload as so
    res["zero_copy_supported"] = hasattr(so, "_zero_copy_enabled")
    res["hip"] = torch.version.hip
    res["decision"] = ("off: torch.version.hip is set (ROCm refuses zero copy by design)" if torch.version.hip else "eligible: CUDA") if res["zero_copy_supported"] else "absent"
    dev = torch.device("cuda", torch.cuda.current_device())
    if hasattr(so, "_device_alias"):
        h = torch.zeros(1024, dtype = torch.float32).pin_memory()
        a = safe(lambda: so._device_alias(h, dev))
        res["alias_probe"] = a if isinstance(a, str) else (None if a is None else f"alias on {a.device}")

    def train(zero_copy):
        os.environ["UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY"] = "1" if zero_copy else "0"
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Embedding(512, 256), torch.nn.Linear(256, 2048), torch.nn.GELU(),
                                    torch.nn.Linear(2048, 256), torch.nn.Linear(256, 512)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr = 1e-3, weight_decay = 0.01)
        off = so.offload_optimizer_state(opt, chunk_bytes = 1, pin_memory = True)
        tokens = torch.randint(0, 512, (8, 32), device = dev, generator = torch.Generator(device = dev).manual_seed(5))
        losses, on_host = [], True
        for step in range(5):
            logits = model((tokens + step) % 512).float()
            loss = torch.nn.functional.cross_entropy(logits.view(-1, 512), tokens.view(-1))
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(float(loss.item()))
            on_host = on_host and all(v.device.type == "cpu" for s in opt.state.values() for v in s.values()
                                      if isinstance(v, torch.Tensor) and v.dim() > 0)
        torch.cuda.synchronize()
        return {"losses": losses, "zero_copy_steps": getattr(off, "zero_copy_steps", "absent"),
                "zero_copy_failed": getattr(off, "zero_copy_failed", "absent"), "state_on_host": on_host,
                "weights": [p.detach().cpu().clone() for p in model.parameters()]}
    stage("train")
    on = train(True)
    off = train(False)
    os.environ.pop("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY", None)
    res["weights_bitwise_twin"] = all(torch.equal(a, b) for a, b in zip(on.pop("weights"), off.pop("weights")))
    res["losses_bitwise_twin"] = on["losses"] == off["losses"]
    res["zc_on"], res["zc_off"] = on, off
    zs = on["zero_copy_steps"]
    res["engaged"] = zs if isinstance(zs, int) else 0
    finish_losses(on["losses"])


def cell_g28_l2hg():
    """unsloth #20340: FSDP2 on a world-size-1 process group (nccl, i.e. RCCL on ROCm; where nccl is absent, a gloo CPU
    mesh with the module's CPU skip cleared, as the PR's test does). float32 decoder Linears under float16 autocast, 3
    steps; UNSLOTH_FSDP2_HALF_GATHER=0 twin first (fresh model, same seed), then the default. Half gathers counted
    by the module's own stats; losses and weights must be bitwise equal between the twins."""
    import importlib.util
    import tempfile
    import torch
    import torch.distributed as dist
    versions()
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    path = os.path.join(_l2_repo_root(), "unsloth", "models", "fsdp2_half_gather.py")
    res["module"] = os.path.isfile(path)
    half = None
    if res["module"]:
        spec = importlib.util.spec_from_file_location("_g28_fsdp2_half_gather", path)
        half = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(half)
    nccl = dist.is_available() and dist.is_nccl_available()
    dev = torch.device("cuda", torch.cuda.current_device()) if nccl else torch.device("cpu")
    res["mesh"] = f"{'nccl' if nccl else 'gloo'} world 1 on {dev.type}"
    if half is not None and dev.type == "cpu":
        half._SKIP_DEVICE_TYPES = ()
    store = os.path.join(tempfile.mkdtemp(prefix = "g28hg_"), "store")
    stage("init")
    dist.init_process_group("nccl" if nccl else "gloo", init_method = "file://" + store, rank = 0, world_size = 1,
                            **({"device_id": dev} if nccl else {}))

    class Block(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.q_proj = torch.nn.Linear(d, d, bias = False)
            self.up_proj = torch.nn.Linear(d, 2 * d, bias = True)
            self.down_proj = torch.nn.Linear(2 * d, d, bias = False)

        def forward(self, x):
            return x + self.down_proj(torch.nn.functional.silu(self.up_proj(self.q_proj(x))))

    class Inner(torch.nn.Module):
        def __init__(self, vocab, d):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(vocab, d)
            self.layers = torch.nn.ModuleList([Block(d) for _ in range(3)])

    class Model(torch.nn.Module):
        def __init__(self, vocab = 61, d = 64):
            super().__init__()
            self.model = Inner(vocab, d)
            self.lm_head = torch.nn.Linear(d, vocab, bias = False)

        def forward(self, ids):
            h = self.model.embed_tokens(ids)
            for b in self.model.layers:
                h = b(h)
            return self.lm_head(h).float()

    def train(enabled):
        if enabled:
            os.environ.pop("UNSLOTH_FSDP2_HALF_GATHER", None)
        else:
            os.environ["UNSLOTH_FSDP2_HALF_GATHER"] = "0"
        torch.manual_seed(0)
        model = Model().to(dev)
        kw = dict(mp_policy = MixedPrecisionPolicy(param_dtype = None, reduce_dtype = torch.float32), reshard_after_forward = True)
        for b in model.model.layers:
            fully_shard(b, **kw)
        fully_shard(model, **kw)
        marked = half.install_half_gather(model, None, agree = lambda f: f) if half is not None else "absent"
        g0 = half.half_gather_stats()["half_gathers"] if half is not None else 0
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2, weight_decay = 0.01)
        g = torch.Generator().manual_seed(100)
        losses = []
        for _ in range(3):
            ids = torch.randint(0, 61, (2, 16), generator = g).to(dev)
            with torch.autocast(dev.type, dtype = torch.float16):
                logits = model(ids)
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.shape[-1]), ids.view(-1))
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(float(loss.detach()))
        return {"marked": marked, "half_gathers": (half.half_gather_stats()["half_gathers"] - g0) if half is not None else 0,
                "losses": losses, "weights": [p.to_local().detach().cpu().clone() for p in model.parameters()]}
    try:
        stage("train")
        off = train(False)
        on = train(True)
    finally:
        os.environ.pop("UNSLOTH_FSDP2_HALF_GATHER", None)
        dist.destroy_process_group()
    res["weights_bitwise_twin"] = all(torch.equal(a, b) for a, b in zip(on.pop("weights"), off.pop("weights")))
    res["losses_bitwise_twin"] = on["losses"] == off["losses"]
    res["hg_on"], res["hg_off"] = on, off
    if half is not None:
        res["stats"] = half.half_gather_stats()
    if not on["half_gathers"] and half is not None:
        res["world1_note"] = "world size 1: FSDP2 issues no all-gather, so the half-gather input hook is never called"
    # 2 gloo CPU ranks (file rendezvous, no libuv: Linux and Windows), the PR test's own setup: engagement + bitwise.
    if half is not None:
        stage("gloo2")
        res["gloo2"] = _l2_hg_gloo2(path)
    g2 = res.get("gloo2") or {}
    res["engaged"] = int((g2.get("on") or {}).get("half_gathers") or 0)
    finish_losses(on["losses"])
    res["decreasing"] = None


_L2_HG_WORKER = r"""
import datetime, importlib.util, json, os, sys
import torch, torch.distributed as dist
rank, world, store, path, out, enabled = int(sys.argv[1]), 2, sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] == "1"
if enabled:
    os.environ.pop("UNSLOTH_FSDP2_HALF_GATHER", None)
else:
    os.environ["UNSLOTH_FSDP2_HALF_GATHER"] = "0"
dist.init_process_group("gloo", init_method = "file://" + store, rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 300))
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
spec = importlib.util.spec_from_file_location("_g28hg", path)
half = importlib.util.module_from_spec(spec)
spec.loader.exec_module(half)
half._SKIP_DEVICE_TYPES = ()
class Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj = torch.nn.Linear(d, d, bias = False)
        self.up_proj = torch.nn.Linear(d, 2 * d, bias = True)
        self.down_proj = torch.nn.Linear(2 * d, d, bias = False)
    def forward(self, x):
        return x + self.down_proj(torch.nn.functional.silu(self.up_proj(self.q_proj(x))))
class Inner(torch.nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab, d)
        self.layers = torch.nn.ModuleList([Block(d) for _ in range(3)])
class Model(torch.nn.Module):
    def __init__(self, vocab = 61, d = 24):
        super().__init__()
        self.model = Inner(vocab, d)
        self.lm_head = torch.nn.Linear(d, vocab, bias = False)
    def forward(self, ids):
        h = self.model.embed_tokens(ids)
        for b in self.model.layers:
            h = b(h)
        return self.lm_head(h).float()
torch.manual_seed(0)
model = Model()
kw = dict(mp_policy = MixedPrecisionPolicy(param_dtype = None, reduce_dtype = torch.float32), reshard_after_forward = True)
for b in model.model.layers:
    fully_shard(b, **kw)
fully_shard(model, **kw)
marked = half.install_half_gather(model, None, agree = lambda f: f)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2, weight_decay = 0.01)
g = torch.Generator().manual_seed(100 + rank)
losses = []
for _ in range(3):
    ids = torch.randint(0, 61, (2, 7), generator = g)
    with torch.autocast("cpu", dtype = torch.float16):
        logits = model(ids)
    loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.shape[-1]), ids.view(-1))
    loss.backward()
    opt.step()
    opt.zero_grad()
    losses.append(loss.detach().view(torch.int32).item())
w = [p.to_local().detach().reshape(-1).view(torch.int32).tolist() for p in model.parameters()]
with open(out, "w", encoding = "utf-8") as fh:
    json.dump({"marked": marked, "stats": half.half_gather_stats(), "losses_bits": losses, "weights_bits": w}, fh)
dist.destroy_process_group()
"""


def _l2_hg_gloo2(path):
    """unsloth #20340 on 2 gloo CPU ranks (the PR test's setup): half gather on vs UNSLOTH_FSDP2_HALF_GATHER=0."""
    import json
    import subprocess
    import tempfile
    tmp = tempfile.mkdtemp(prefix = "g28hg2_")
    wf = os.path.join(tmp, "worker.py")
    with open(wf, "w", encoding = "utf-8") as fh:
        fh.write(_L2_HG_WORKER)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_FSDP2_")}
    env.update(CUDA_VISIBLE_DEVICES = "", HIP_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1")
    if sys.platform == "darwin":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    out = {}
    for arm, flag in (("on", "1"), ("off", "0")):
        store = os.path.join(tmp, f"store_{arm}")
        procs = [subprocess.Popen([sys.executable, wf, str(r), store, path, os.path.join(tmp, f"{arm}_{r}.json"), flag], env = env,
                                  stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True) for r in (0, 1)]
        tails, rcs = [], []
        for p in procs:
            try:
                o, _ = p.communicate(timeout = 600)
            except subprocess.TimeoutExpired:
                p.kill()
                o, _ = p.communicate()
            rcs.append(p.returncode)
            tails.append((o or "")[-600:])
        reps = {}
        for r in (0, 1):
            fp = os.path.join(tmp, f"{arm}_{r}.json")
            if os.path.isfile(fp):
                with open(fp, encoding = "utf-8") as fh:
                    reps[r] = json.load(fh)
        out[arm] = {"rc": rcs, "marked": [reps.get(r, {}).get("marked") for r in (0, 1)],
                    "half_gathers": sum(int((reps.get(r, {}).get("stats") or {}).get("half_gathers") or 0) for r in (0, 1)),
                    "fp32_gathers": sum(int((reps.get(r, {}).get("stats") or {}).get("fp32_gathers") or 0) for r in (0, 1)),
                    "losses_bits": [reps.get(r, {}).get("losses_bits") for r in (0, 1)], "_w": [reps.get(r, {}).get("weights_bits") for r in (0, 1)]}
        if any(rcs) or len(reps) != 2:
            out[arm]["tail"] = tails
    wo, wf_ = out.get("on", {}).pop("_w", None), out.get("off", {}).pop("_w", None)
    out["ok"] = all(not any((out.get(a) or {}).get("rc") or [1]) for a in ("on", "off"))
    out["losses_bitwise"] = out["ok"] and out["on"]["losses_bits"] == out["off"]["losses_bits"]
    out["weights_bitwise"] = out["ok"] and wo == wf_
    return out


def cell_g28_l2lm():
    """unsloth #20329 + zoo #3022: (1) gates on this one-GPU process: the zoo engine's provider hook, the FSDP2 mode
    under UNSLOTH_FSDP2_LAYER_MAJOR unset / 0 / 1, the world-size refusal; (2) the PR's own engine worker
    (tests/_layer_major_fsdp2_worker.py) on 2 gloo CPU ranks via torch.distributed.run (Linux: Windows torch has no
    libuv rendezvous): windows run, FSDP2 unit reduces, gathers per window step = 2 x layers, bitwise vs standard."""
    import json
    import subprocess
    import tempfile
    import torch
    versions()
    stage("gates")
    import unsloth  # noqa: F401
    try:
        from unsloth.models import _layer_major_ga as lmg
    except Exception as e:  # noqa: BLE001
        lmg = None
        res["lmg_import"] = f"{type(e).__name__}: {str(e)[:200]}"
    gates = {"fsdp2_module": safe(lambda: __import__("unsloth.models._layer_major_fsdp2", fromlist = ["x"]) is not None)}
    if lmg is not None and hasattr(lmg, "_fsdp2_mode"):
        gates["engine_provider"] = safe(lmg._engine_provider)
        gates["world_size"] = safe(lmg._world_size)
        modes = {}
        for v in (None, "0", "1"):
            if v is None:
                os.environ.pop("UNSLOTH_FSDP2_LAYER_MAJOR", None)
            else:
                os.environ["UNSLOTH_FSDP2_LAYER_MAJOR"] = v
            modes["unset" if v is None else v] = lmg._fsdp2_mode()
        os.environ.pop("UNSLOTH_FSDP2_LAYER_MAJOR", None)
        gates["modes"] = modes
        gates["refusal_one_rank"] = safe(lambda: lmg.layer_major_ineligible(None, torch.nn.Linear(2, 2), [], None, fsdp = True))
    else:
        gates["fsdp2_mode"] = "absent"
    res["gates"] = gates
    worker = os.path.join(_l2_repo_root(), "tests", "_layer_major_fsdp2_worker.py")
    res["worker_present"] = os.path.isfile(worker)
    eng = {"windows": 0}
    if sys.platform == "win32":
        res["worker_refused"] = "torch.distributed.run rendezvous needs libuv, absent from Windows torch builds"
    elif not res["worker_present"]:
        res["worker_refused"] = "tests/_layer_major_fsdp2_worker.py absent at this arm"
    else:
        stage("worker")
        tmp = tempfile.mkdtemp(prefix = "g28lm_")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ACCELERATE_", "UNSLOTH_FSDP2_", "UNSLOTH_OFFLOAD_LAYER_MAJOR"))}
        env.update(CUDA_VISIBLE_DEVICES = "", TMPDIR = tmp, OMP_NUM_THREADS = "1")
        env.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        p = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", str(port),
                            worker, _l2_zoo_dir(), tmp], env = env, capture_output = True, text = True, timeout = 1500)
        res["worker_rc"] = p.returncode
        if p.returncode != 0:
            res["worker_tail"] = (p.stdout + p.stderr)[-1500:]
        reports = {}
        for r in (0, 1):
            fp = os.path.join(tmp, f"RANK_REPORT_{r}.json")
            if os.path.isfile(fp):
                with open(fp, encoding = "utf-8") as fh:
                    reports[r] = json.load(fh)
        arms = {}
        for r, rep in reports.items():
            for arm in ("skip", "prefetch2", "dropout", "moe", "full_mixed", "each"):
                a = rep.get(arm) or {}
                arms[f"{arm}_r{r}"] = {"windows": a.get("windows"), "aborts": a.get("aborts"), "unit_reduces": (a.get("fsdp2") or {}).get("unit_reduces"),
                                       "head_gathers": [s.get("gathers") for s in a.get("head_per_step") or []],
                                       "base_gathers": [s.get("gathers") for s in a.get("base_per_step") or []],
                                       "losses_equal": a.get("losses_equal"), "grads_bitwise": a.get("grads_bitwise"),
                                       "weights_bitwise": a.get("weights_bitwise"), "max_grad_diff": a.get("max_grad_diff")}
            for arm in ("rank1_forward_abort", "rank1_backward_veto", "rank1_commit_veto", "dropped_reduce"):
                a = rep.get(arm) or {}
                arms[f"{arm}_r{r}"] = {"windows": a.get("windows"), "aborts": a.get("aborts"), "grads_bitwise": a.get("grads_bitwise")}
        res["worker_arms"] = arms
        eng["windows"] = sum(int(v.get("windows") or 0) for k, v in arms.items() if not k.startswith(("rank1_", "dropped_")))
    res["engaged"] = eng["windows"]
    finish_losses([float(eng["windows"])])
    res["finite"] = True
    res["decreasing"] = None


def cell_g28_l2frac():
    """unsloth #20344: _AutoCheckpointSkip._card_margin with set_per_process_memory_fraction(0.25) and 1.0 on this card.
    AFTER: 5% of min(card - foreign, card x fraction), at least MARGIN; BEFORE: 5% of the card whatever the cap."""
    import torch
    versions()
    import unsloth.models._utils as uu
    cls = uu._AutoCheckpointSkip
    dev = torch.cuda.current_device()
    inst = object.__new__(cls)
    total = int(torch.cuda.get_device_properties(dev).total_memory)
    get_f = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    res["has_get_fraction"] = get_f is not None
    orig = safe(lambda: float(get_f(dev))) if get_f is not None else None
    res["fraction_at_start"] = orig
    res["card_total"] = total
    res["MARGIN"] = int(cls.MARGIN)
    res["fraction_limit_fn"] = hasattr(cls, "_fraction_limit")
    out = {}
    try:
        for f in (0.25, 1.0):
            torch.cuda.set_per_process_memory_fraction(f, dev)
            foreign = safe(lambda: int(uu._foreign_cuda_bytes(dev))) if hasattr(uu, "_foreign_cuda_bytes") else None
            out[str(f)] = {"margin": int(inst._card_margin(dev)), "foreign": foreign,
                           "read_back": safe(lambda: float(get_f(dev))) if get_f is not None else None}
    finally:
        torch.cuda.set_per_process_memory_fraction(orig if isinstance(orig, float) else 1.0, dev)
    res["margins"] = out
    m25, m1 = out["0.25"]["margin"], out["1.0"]["margin"]
    res["expected_capped"] = max(res["MARGIN"], min(total - int(out["0.25"]["foreign"] or 0), int(total * 0.25)) // 20)
    res["engaged"] = int(m25 < m1)
    finish_losses([float(m25), float(m1)])
    res["decreasing"] = None


CELLS.update({"l2sort": cell_g28_l2sort, "l2zc": cell_g28_l2zc, "l2hg": cell_g28_l2hg, "l2lm": cell_g28_l2lm, "l2frac": cell_g28_l2frac})


# ---- gate 28 group L3 (scripts/amdgate28/cells_L3.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 28 cells, group L3 (2026-12-01): zoo / CPU / bitsandbytes merges between gate 27 AFTER (unsloth 0aea13383b /
# zoo 5e1dbc70ab) and gate 28 AFTER (unsloth 424470c57a / zoo a0d2068cac). New paths record 0 / "absent" at BEFORE.
#   l3ckw    zoo #3028 + unsloth #20355: bnb.matmul_4bit under checkpoint(use_reentrant=False), weight moved and the
#            old bytes overwritten between forward and backward: dX vs the unmoved run; checkpoint-weight saves
#   l3ckwm   the same through the product: 8-layer tiny Qwen3 FastModel 4-bit LoRA, offload_layers = 2 (block swap)
#            vs offload 0: LoRA grads after one fwd + bwd, checkpoint-weight saves
#   l3sdpa   zoo #3023: CPU tiny Llama forward + backward, right-padded batch (600 / 571 tokens), sdpa: is_causal
#            engagement count and logits / loss / grads vs the masked call (UNSLOTH_CPU_SDPA_CAUSAL_PAD=0 twin in-process)
#   l3trim   zoo #3029: Trainer.train wrapped by _patch_cpu_heap_reuse (CPU AdamW steps); trim registrations and
#            malloc_trim runs after the trainer is freed (Linux glibc only; elsewhere the reason is recorded)
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "l3ckw": "zoo #3028 / unsloth #20355: bnb.matmul_4bit under non-reentrant checkpoint, weight moved + old bytes overwritten before backward: dX vs unmoved, checkpoint-weight saves",
    "l3ckwm": "zoo #3028 / unsloth #20355: 8-layer tiny Qwen3 FastModel load_in_4bit LoRA, offload_layers = 2 vs 0: LoRA grads after one fwd + bwd, checkpoint-weight saves",
    "l3sdpa": "zoo #3023: CPU tiny Llama fp32 sdpa, right-padded 600 / 571 batch: is_causal engagement, logits / loss / grads vs the masked call",
    "l3trim": "zoo #3029: _patch_cpu_heap_reuse-wrapped train() with CPU AdamW steps: trim registrations, malloc_trim runs after the trainer is freed",
})
_G21_ENV.update({
    "l3ckw": {}, "l3ckwm": {"UNSLOTH_OFFLOAD_LAYER_MAJOR": None},
    "l3sdpa": {"UNSLOTH_IS_PRESENT": "1", "UNSLOTH_CPU_SDPA_CAUSAL_PAD": None},
    "l3trim": {"UNSLOTH_IS_PRESENT": "1", "UNSLOTH_CPU_HEAP_TRIM": None, "UNSLOTH_CPU_HEAP_REUSE": None},
})


def _l3_ckpt_counter():
    """Wrap every _in_checkpoint_saved_tensors_hooks the MatMul4Bit patches read (zoo temporary patch for real
    bitsandbytes, unsloth's bnb stand-in): count True answers = weights saved through save_for_backward."""
    import importlib
    cnt = {"true": 0, "calls": 0, "sites": []}
    for name in ("unsloth_zoo.temporary_patches.bitsandbytes", "unsloth.bnb_shim.bitsandbytes.autograd._functions",
                 "bitsandbytes.autograd._functions"):
        try:
            mod = importlib.import_module(name)
        except Exception:  # noqa: BLE001
            continue
        fn = getattr(mod, "_in_checkpoint_saved_tensors_hooks", None)
        if fn is None or getattr(fn, "_l3_wrapped", False):
            continue

        def wrapped(*a, _fn = fn, **k):
            out = _fn(*a, **k)
            cnt["calls"] += 1
            cnt["true"] += int(bool(out))
            return out
        wrapped._l3_wrapped = True
        setattr(mod, "_in_checkpoint_saved_tensors_hooks", wrapped)
        cnt["sites"].append(name)
    return cnt


def _l3_bnb_info():
    import sys
    import bitsandbytes as bnb
    from bitsandbytes.autograd import _functions as bf
    res["bnb_is_shim"] = bool(getattr(bnb, "__unsloth_shim__", False))
    res["bnb_file"] = getattr(bnb, "__file__", None)
    res["bnb_version"] = getattr(bnb, "__version__", None)
    res["matmul4bit_zoo_patched"] = bool(getattr(bf.MatMul4Bit, "_unsloth_checkpoint_weight", False))
    res["bnb_modules"] = sorted(k for k in sys.modules if k.startswith("bitsandbytes.autograd"))[:4]
    return bnb


def cell_g28_l3ckw():
    """zoo #3028 (real bitsandbytes) / unsloth #20355 (stand-in): MatMul4Bit kept the packed weight as a ctx
    attribute, so a non-reentrant checkpoint's backward read the forward-time view. Move the weight after the
    checkpointed forward and overwrite the old storage (what block swap's slot reuse does): AFTER dX equals the
    unmoved run (weight saved through save_for_backward, counted); BEFORE dX is computed from the overwritten bytes."""
    import torch
    from torch.utils.checkpoint import checkpoint
    import unsloth  # noqa: F401  (installs the zoo temporary patches / the stand-in, as a user import does)
    versions()
    bnb = _l3_bnb_info()
    res["patched_by_import"] = res["matmul4bit_zoo_patched"]
    if not res["bnb_is_shim"] and not res["matmul4bit_zoo_patched"]:
        # Real bitsandbytes: the zoo temporary patches run at model load; apply this one as the load would.
        import unsloth_zoo.temporary_patches.bitsandbytes as zb
        fn = getattr(zb, "patch_bitsandbytes_matmul4bit_checkpoint_weight", None)
        res["zoo_patch_applied"] = safe(fn) if fn else "absent"
        _l3_bnb_info()
    cnt = _l3_ckpt_counter()
    res["counter_sites"] = cnt["sites"]
    dev = torch.device("cuda")
    cases = {}
    for dt in ("float16", "bfloat16", "float32"):
        dtype = getattr(torch, dt)
        stage(f"case_{dt}")
        try:
            torch.manual_seed(0)
            w = torch.randn(96, 128, device = dev, dtype = torch.float16) / 128 ** 0.5
            packed, qs = bnb.functional.quantize_4bit(w, quant_type = "nf4")
            holder = {"w": packed}
            x0 = torch.randn(4, 16, 128, device = dev, dtype = dtype)

            def layer(x):
                return bnb.matmul_4bit(x, holder["w"].t(), quant_state = qs)
            xr = x0.clone().requires_grad_(True)
            yr = layer(xr)
            (ref,) = torch.autograd.grad(yr, xr, torch.ones_like(yr))
            t0 = cnt["true"]
            x = x0.clone().requires_grad_(True)
            y = checkpoint(layer, x, use_reentrant = False)
            old = holder["w"]
            holder["w"] = old.clone()
            old.fill_(0x77)
            (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
            torch.cuda.synchronize()
            diff = float((dx.float() - ref.float()).abs().max())
            cases[dt] = {"equal": bool(torch.equal(dx, ref)), "max_abs_diff": diff, "finite": bool(torch.isfinite(dx).all()),
                         "ref_absmax": float(ref.float().abs().max()), "saves": cnt["true"] - t0}
            # No checkpoint: attribute path kept, nothing saved (the patch must not engage outside a checkpoint).
            t1 = cnt["true"]
            xn = x0.clone().requires_grad_(True)
            yn = bnb.matmul_4bit(xn, packed.t(), quant_state = qs)
            cases[dt]["plain_saved_tensors"] = safe(lambda: len(yn.grad_fn.saved_tensors))
            cases[dt]["plain_saves"] = cnt["true"] - t1
        except Exception as e:  # noqa: BLE001
            cases[dt] = {"error": f"{type(e).__name__}: {e}"[:300]}
    res["cases"] = cases
    res["ckpt_counter"] = {"calls": cnt["calls"], "true": cnt["true"]}
    res["engaged"] = cnt["true"]
    ok = [c for c in cases.values() if "error" not in c]
    res["losses"] = None
    res["finite"] = bool(ok)  # the cell ran; a wrong / NaN dX from stale bytes is the observation


def cell_g28_l3ckwm():
    """The product path for zoo #3028 / unsloth #20355: get_peft_model(offload_layers = 2) on a 4-bit 8-layer tiny
    Qwen3 (block swap refills a shared slot pool, so a stale forward-time view holds another layer's bytes). One
    fwd + bwd: LoRA grads vs a fresh offload 0 load (same seed); checkpoint-weight saves counted during the swap run."""
    import contextlib
    import io
    import torch
    from unsloth import FastModel
    versions()
    stage("build")
    d = _tiny_qwen3_8l()
    kw = dict(r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none", finetune_vision_layers = False,
              finetune_language_layers = True, finetune_attention_modules = True, finetune_mlp_modules = True,
              use_gradient_checkpointing = "unsloth", random_state = 0)
    cnt = None

    def run(offload):
        nonlocal cnt
        model, tok = FastModel.from_pretrained(d, max_seq_length = 256, dtype = torch.bfloat16, load_in_4bit = True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            model = FastModel.get_peft_model(model, offload_layers = offload, **kw) if offload else FastModel.get_peft_model(model, **kw)
        if cnt is None:
            _l3_bnb_info()
            cnt = _l3_ckpt_counter()
            res["counter_sites"] = cnt["sites"]
        msgs = [ln.strip()[:200] for ln in buf.getvalue().splitlines() if "offload" in ln.lower()][:6]
        batch = text_batch(tok, model.get_input_embeddings().weight.device)
        model.train()
        t0 = cnt["true"]
        out = model(**batch)
        out.loss.backward()
        torch.cuda.synchronize()
        g = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
        r = {"loss": float(out.loss.detach()), "saves": cnt["true"] - t0, "messages": msgs, "n_grads": len(g)}
        del model, out
        torch.cuda.empty_cache()
        return r, g
    try:
        stage("swap")
        rs, gs = run(2)
        stage("ref")
        r0, g0 = run(0)
    except Exception as e:  # noqa: BLE001
        res["refused"] = True
        res["refusal"] = f"{type(e).__name__}: {e}"[:300]
        res["stage"] = "done"
        res["finite"] = True
        return
    rel = {}
    for n, a in g0.items():
        b = gs.get(n)
        if b is not None:
            rel[n] = float((a - b).abs().max() / a.abs().max().clamp_min(1e-30))
    res["swap"], res["ref"] = rs, r0
    res["grads_compared"] = len(rel)
    res["grads_bitwise"] = sum(1 for n in rel if torch.equal(g0[n], gs[n]))
    res["grad_max_rel"] = max(rel.values()) if rel else None
    res["grad_worst"] = sorted(rel.items(), key = lambda kv: -kv[1])[:3]
    res["ckpt_counter"] = {"calls": cnt["calls"], "true": cnt["true"]}
    res["engaged"] = rs["saves"]
    finish_losses([rs["loss"], r0["loss"]])
    res["decreasing"] = None


def cell_g28_l3sdpa():
    """zoo #3023 on CPU: tiny Llama (fp32, attn_implementation sdpa), right-padded batch of 600 / 571 tokens (>= 513
    keys). Reference = the masked call (sdpa before the patch); then the zoo patches in install order
    (patch_cpu_bf16_sdpa_fp32, patch_cpu_sdpa_causal_right_pad): AFTER engages is_causal (SDPA_CAUSAL_PAD_ENGAGED
    counts, F.sdpa sees attn_mask None + is_causal) and logits on real tokens, loss, grads match; BEFORE: absent, 0."""
    import torch
    import torch.nn.functional as F
    import transformers
    versions()
    stage("load")
    d = built_llama()
    model = transformers.AutoModelForCausalLM.from_pretrained(d, torch_dtype = torch.float32, attn_implementation = "sdpa")
    model.train()
    for n, p in model.named_parameters():
        p.requires_grad_(n.endswith("q_proj.weight") or n.endswith("v_proj.weight"))
    seq, lengths = 600, (600, 571)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(5, model.config.vocab_size, (2, seq), generator = g)
    am = torch.zeros(2, seq, dtype = torch.long)
    for b, n in enumerate(lengths):
        am[b, :n] = 1
    labels = ids.clone()
    labels[am == 0] = -100
    real = am.bool()[..., None]
    calls = []
    real_sdpa = F.scaled_dot_product_attention

    def spy(q, k, v, attn_mask = None, is_causal = False, **kw):
        calls.append([attn_mask is None, bool(is_causal)])
        return real_sdpa(q, k, v, attn_mask = attn_mask, is_causal = is_causal, **kw)

    def fwd_bwd():
        model.zero_grad(set_to_none = True)
        del calls[:]
        F.scaled_dot_product_attention = spy
        try:
            out = model(input_ids = ids, attention_mask = am, labels = labels)
            out.loss.backward()
        finally:
            F.scaled_dot_product_attention = real_sdpa
        return (out.logits.detach() * real, float(out.loss.detach()),
                {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}, [list(c) for c in calls])
    stage("ref")
    l0, loss0, g0, c0 = fwd_bwd()
    stage("patch")
    import unsloth_zoo.cpu.ops as ops
    res["patch_present"] = hasattr(ops, "patch_cpu_sdpa_causal_right_pad")
    res["bf16_patch"] = safe(ops.patch_cpu_bf16_sdpa_fp32)
    res["patched"] = safe(ops.patch_cpu_sdpa_causal_right_pad) if res["patch_present"] else "absent"
    stage("patched")
    l1, loss1, g1, c1 = fwd_bwd()
    res["engaged"] = int(getattr(ops, "SDPA_CAUSAL_PAD_ENGAGED", [0])[0])
    res["calls_ref"] = c0[:2]
    res["calls_patched"] = c1[:2]
    res["n_calls"] = [len(c0), len(c1)]
    res["causal_calls"] = sum(1 for a, c in c1 if a and c)
    res["logits_equal"] = bool(torch.equal(l0, l1))
    res["logits_max_abs"] = float((l0 - l1).abs().max())
    res["logits_absmax"] = float(l0.abs().max())
    res["loss"] = [loss0, loss1]
    res["loss_abs_diff"] = abs(loss0 - loss1)
    res["grad_max_rel"] = max(float((g0[n] - g1[n]).abs().max() / g0[n].abs().max().clamp_min(1e-30)) for n in g0)
    finish_losses([loss0, loss1])
    res["decreasing"] = None


def cell_g28_l3trim():
    """zoo #3029: Trainer.train wrapped by zoo's _patch_cpu_heap_reuse (the CPU defaults' wrapper) on a class whose
    train() builds a CPU AdamW over 64 MB of parameters and steps it 3 times (allocations inside the reuse scope).
    AFTER on Linux glibc: trim_heap_when_freed registers the trainer / optimizer, freeing them schedules
    _trim_if_idle, which runs malloc_trim(0) (counted). Not Linux glibc: eligibility reason, no trim, by design.
    BEFORE: trim_heap_when_freed absent, 0 trims after the scope's own exit trim."""
    import gc
    import time
    import torch
    from unsloth_zoo.cpu import runtime as rt
    from unsloth_zoo.cpu.trainer import _patch_cpu_heap_reuse
    versions()
    libc, reason = rt._heap_reuse_eligible()
    res["eligible"] = reason
    res["trim_api_present"] = hasattr(rt, "trim_heap_when_freed")
    st = {"registered": 0, "scheduled": 0, "trim_if_idle": 0, "malloc_trim": 0}
    if hasattr(rt, "trim_heap_when_freed"):
        o_reg, o_sched, o_idle = rt.trim_heap_when_freed, rt._schedule_heap_trim, rt._trim_if_idle

        def reg(obj):
            st["registered"] += 1
            return o_reg(obj)

        def sched():
            st["scheduled"] += 1
            return o_sched()

        def idle():
            st["trim_if_idle"] += 1
            return o_idle()
        rt.trim_heap_when_freed, rt._schedule_heap_trim, rt._trim_if_idle = reg, sched, idle
    if libc is not None:
        real_trim = libc.malloc_trim

        class _L:  # count malloc_trim through the handle every caller shares
            def __getattr__(self, k):
                return getattr(libc, k)

            def malloc_trim(self, n):
                st["malloc_trim"] += 1
                return real_trim(n)
        rt._ALLOCATOR_ELIGIBLE = (_L(), reason)

    class T:
        def train(self):
            torch.manual_seed(0)
            ps = [torch.nn.Parameter(torch.randn(2048, 2048)) for _ in range(4)]
            self.optimizer = torch.optim.AdamW(ps, lr = 1e-3)
            for _ in range(3):
                for p in ps:
                    p.grad = torch.randn_like(p)
                self.optimizer.step()
            return float(sum(float(p.detach().double().sum()) for p in ps))
    _patch_cpu_heap_reuse(T)
    res["train_wrapped"] = bool(getattr(T.train, "_unsloth_cpu", False))
    stage("train")
    t = T()
    out = t.train()
    res["after_train"] = dict(st)
    stage("free")
    del t
    gc.collect()
    time.sleep(1.0)
    res["after_free"] = dict(st)
    res["engaged"] = st["trim_if_idle"]
    finish_losses([out])
    res["decreasing"] = None


CELLS.update({"l3ckw": cell_g28_l3ckw, "l3ckwm": cell_g28_l3ckwm, "l3sdpa": cell_g28_l3sdpa, "l3trim": cell_g28_l3trim})


# ---- gate 29 group M2 (scripts/amdgate29/cells_M2.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 29 cells, group M2 (2026-12-02): memory / distributed / compile merges between gate 28 AFTER (unsloth
# 424470c57a / zoo a0d2068cac) and gate 29 AFTER (unsloth f07ed41ee9 / zoo 653da7fefb). New paths record 0 / absent
# at BEFORE; every cell sets res["engaged"].
#   m2pin            unsloth #20707: optimizer state offload with one injected pinned-allocation failure (the 2nd):
#                    offloader.pin_failures 1, the failed buffer re-pinned on the retry (pageable {}), pin_memory kept,
#                    losses + weights bitwise the no-failure twin (BEFORE: pin_memory flips False, no counter)
#   m2pg             unsloth #20703 + #20589: native FSDP2 world size 1 on the GPU mesh (RCCL), cpu_offload from env:
#                    default (pinned), UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY=0 (pageable shards, losses + weights bitwise
#                    pinned), UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS=1 (only the last decoder unit on the host). Windows torch
#                    has no NCCL / RCCL: NOT APPLICABLE there (a CPU mesh never pins)
#   m2lmr / m2lmr_off zoo #3084: layer-major windows (cell_g24_lm harness, direct zoo BlockSwap on unified memory) on a
#                    float32 tiny Qwen3 under bf16 autocast, UNSLOTH_OFFLOAD_FP32=bf16, UNSLOTH_GC_KEEP_ON_DEVICE=0,
#                    checkpoint MINIMUM_SIZE 0: Unsloth's checkpoint stores layer inputs in bf16, the window recomputes
#                    from the same rounded copy (BEFORE: refused, 0 windows); off twin UNSLOTH_OFFLOAD_LAYER_MAJOR=0
#   m2bcs            unsloth #20666: get_block_compile_stats() after 2 LoRA steps on tiny Qwen3: compiled layers per
#                    class, fallback (eager after a failed compile), recompile_limit, causes
#   m2ack / m2ack_off unsloth #20584: UNSLOTH_ASYNC_CHECKPOINT=1 SFT LoRA, save_steps 1, 3 steps (checkpoint-1 / -2
#                    deferred, -3 final sync): deferred saves, no .unsloth-tmp left, checkpoint bytes == sync twin
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "m2pin": "optimizer state offload, 5-layer MLP fp32 AdamW 5 steps, 2nd pinned allocation fails once vs no failure (unsloth #20707)",
    "m2pg": "native FSDP2 world 1 (RCCL), tiny Llama fp32 cpu_offload 3 AdamW steps: pinned / UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY=0 / _UNITS=1 (unsloth #20703 + #20589)",
    "m2lmr": "zoo #3084: 8-layer tiny Qwen3 float32 under bf16 autocast, LoRA, Unsloth GC with bf16-stored inputs (MINIMUM_SIZE 0), zoo BlockSwap(2), GA 3, UNSLOTH_OFFLOAD_LAYER_MAJOR=1",
    "m2lmr_off": "as m2lmr with UNSLOTH_OFFLOAD_LAYER_MAJOR=0 (standard accumulation reference)",
    "m2bcs": "tiny Qwen3 LoRA (block compile default), 2 manual AdamW steps: get_block_compile_stats() (unsloth #20666)",
    "m2ack": "tiny Qwen3 LoRA SFTTrainer 3 steps, save_steps 1, UNSLOTH_ASYNC_CHECKPOINT=1: deferred saves, checkpoint bytes (unsloth #20584)",
    "m2ack_off": "as m2ack without UNSLOTH_ASYNC_CHECKPOINT (synchronous reference)",
})
_M2_LMR_ENV = {"UNSLOTH_OFFLOAD_FP32": "bf16", "UNSLOTH_GC_KEEP_ON_DEVICE": "0", "UNSLOTH_GC_KEEP_LAYERS": "0"}
_G21_ENV.update({
    "m2pin": {"UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP": "1", "UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY": None},
    "m2pg": {"UNSLOTH_FSDP2_CPU_OFFLOAD": None, "UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY": None, "UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS": None,
             "UNSLOTH_FSDP2_HALF_GATHER": None},
    "m2lmr": dict(_M2_LMR_ENV, UNSLOTH_OFFLOAD_LAYER_MAJOR = "1"),
    "m2lmr_off": dict(_M2_LMR_ENV, UNSLOTH_OFFLOAD_LAYER_MAJOR = "0"),
    "m2ack": {"UNSLOTH_ASYNC_CHECKPOINT": "1"},
    "m2ack_off": {"UNSLOTH_ASYNC_CHECKPOINT": None},
})


def cell_g29_m2pin():
    """unsloth #20707: offload_optimizer_state(chunk_bytes = 1, pin_memory = True) on a small fp32 model, 5 AdamW steps,
    twice: no failure, then torch.empty(pin_memory = True) raising on its 2nd call (the injected transient failure).
    AFTER: pin_failures 1, the buffer retried and pinned (pageable empty), pin_memory still True, every host buffer
    pinned; losses + weights bitwise the no-failure run. BEFORE: no counter, pin_memory False after the failure."""
    import torch
    versions()
    stage("import")
    import unsloth.optimizers.state_offload as so
    res["pin_api"] = hasattr(so, "_PIN_ATTEMPTS")
    dev = torch.device("cuda", torch.cuda.current_device())
    real_empty = torch.empty

    class Faults:
        def __init__(self, fail_on):
            self.fail_on, self.calls, self.failed = set(fail_on), 0, 0

        def __call__(self, *a, pin_memory = False, **kw):
            if not pin_memory:
                return real_empty(*a, **kw)
            self.calls += 1
            if self.calls in self.fail_on:
                self.failed += 1
                raise RuntimeError("CUDA error: out of memory (cudaHostAlloc) [g29 m2pin injected]")
            return real_empty(*a, pin_memory = True, **kw)

    def train(fail_on):
        faults = Faults(fail_on)
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Embedding(512, 256), torch.nn.Linear(256, 1024), torch.nn.GELU(),
                                    torch.nn.Linear(1024, 256), torch.nn.Linear(256, 512)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr = 1e-3, weight_decay = 0.01)
        off = so.offload_optimizer_state(opt, chunk_bytes = 1, pin_memory = True)
        tokens = torch.randint(0, 512, (8, 32), device = dev, generator = torch.Generator(device = dev).manual_seed(5))
        losses = []
        torch.empty = faults
        try:
            for step in range(5):
                logits = model((tokens + step) % 512).float()
                loss = torch.nn.functional.cross_entropy(logits.view(-1, 512), tokens.view(-1))
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none = True)
                losses.append(float(loss.item()))
        finally:
            torch.empty = real_empty
        torch.cuda.synchronize()
        bufs = list(getattr(off, "buffers", {}).values())
        return {"losses": losses, "injected": faults.failed, "pinned_calls": faults.calls,
                "pin_failures": getattr(off, "pin_failures", "absent"),
                "pageable_left": len(off.pageable) if isinstance(getattr(off, "pageable", None), dict) else "absent",
                "pin_memory_flag": getattr(off, "pin_memory", None), "buffers": len(bufs),
                "buffers_pinned": sum(int(b.is_pinned()) for b in bufs),
                "overlapped_steps": getattr(off, "overlapped_steps", "absent"),
                "zero_copy_steps": getattr(off, "zero_copy_steps", "absent"),
                "state_on_host": all(v.device.type == "cpu" for s in opt.state.values() for v in s.values()
                                     if isinstance(v, torch.Tensor) and v.dim() > 0),
                "weights": [p.detach().cpu().clone() for p in model.parameters()]}
    stage("train")
    ref = train(())
    inj = train((2,))
    res["weights_bitwise_twin"] = all(torch.equal(a, b) for a, b in zip(ref.pop("weights"), inj.pop("weights")))
    res["losses_bitwise_twin"] = ref["losses"] == inj["losses"]
    res["ref"], res["inj"] = ref, inj
    pf = inj["pin_failures"]
    res["engaged"] = int(pf) if isinstance(pf, int) and not isinstance(pf, bool) and inj["pageable_left"] == 0 else 0
    finish_losses(inj["losses"])
    res["decreasing"] = None


def cell_g29_m2pg():
    """unsloth #20703 + #20589: fsdp2_native.shard_model on a world-size-1 GPU mesh (nccl = RCCL on ROCm), tiny Llama
    float32, config from env with UNSLOTH_FSDP2_CPU_OFFLOAD=1, 3 AdamW steps per arm: pinned (default), pageable
    (UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY=0), partial (UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS=1). Engagement: the pageable arm
    keeps every CPU shard unpinned (+1) and the partial arm offloads fewer params than the full one (+1)."""
    import tempfile
    import torch
    import torch.distributed as dist
    versions()
    if not (dist.is_available() and dist.is_nccl_available()):
        res["refused"] = True
        res["refusal"] = "no NCCL / RCCL in this torch build: native FSDP2 cpu_offload pins only on a GPU mesh (a CPU mesh never pins)"
        res["engaged"] = 0
        res["stage"], res["finite"] = "done", True
        return
    stage("import")
    import transformers
    from torch.distributed.tensor import DTensor
    from unsloth.models import fsdp2_native as native
    d = built_llama()
    res["pin_api"] = hasattr(native, "_offload_pin_memory")
    res["units_api"] = "cpu_offload_units" in getattr(native.FSDP2Config, "__dataclass_fields__", {})
    dev = torch.device("cuda", torch.cuda.current_device())
    store = os.path.join(tempfile.mkdtemp(prefix = "g29pg_"), "store")
    for k, v in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")):
        os.environ.setdefault(k, v)
    stage("init")
    dist.init_process_group("nccl", init_method = "file://" + store, rank = 0, world_size = 1, device_id = dev)
    env_keys = ("UNSLOTH_FSDP2_CPU_OFFLOAD", "UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY", "UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS")

    def run(env):
        for k in env_keys:
            os.environ.pop(k, None)
        os.environ.update(env)
        cfg = native.FSDP2Config.from_env()
        for k in env_keys:
            os.environ.pop(k, None)
        cfg.param_dtype = torch.float32
        cfg.fit_layout = False
        cfg.device = "cuda"
        torch.manual_seed(0)
        model = transformers.AutoModelForCausalLM.from_pretrained(d, torch_dtype = torch.float32).to(dev).train()
        native.shard_model(model, cfg)
        locs = [p._local_tensor if isinstance(p, DTensor) else p for p in model.parameters()]
        out = {"config_pin": getattr(cfg, "cpu_offload_pin_memory", "absent"), "config_units": getattr(cfg, "cpu_offload_units", "absent"),
               "params": len(locs), "on_cpu": sum(int(t.device.type == "cpu") for t in locs),
               "pinned": sum(int(t.device.type == "cpu" and t.is_pinned()) for t in locs)}
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-3)
        losses = []
        for step in range(3):
            ids = torch.randint(3, 1000, (2, 16), generator = torch.Generator().manual_seed(step)).to(dev)
            loss = model(input_ids = ids, labels = ids, use_cache = False).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(float(loss.item()))
        out["losses"] = losses
        w = [(p.full_tensor() if isinstance(p, DTensor) else p).detach().float().cpu() for p in model.parameters()]
        del model, opt
        torch.cuda.empty_cache()
        return out, w
    try:
        stage("pinned")
        pinned, wp = run({"UNSLOTH_FSDP2_CPU_OFFLOAD": "1"})
        stage("pageable")
        pageable, wg = run({"UNSLOTH_FSDP2_CPU_OFFLOAD": "1", "UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY": "0"})
        stage("partial")
        partial, wu = run({"UNSLOTH_FSDP2_CPU_OFFLOAD": "1", "UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS": "1"})
    finally:
        dist.destroy_process_group()
    res["pinned_run"], res["pageable_run"], res["partial_run"] = pinned, pageable, partial
    res["pageable_weights_bitwise"] = all(torch.equal(a, b) for a, b in zip(wp, wg))
    res["pageable_losses_bitwise"] = pinned["losses"] == pageable["losses"]
    res["partial_max_loss_rel"] = max(abs(a - b) / max(abs(a), 1e-12) for a, b in zip(pinned["losses"], partial["losses"]))
    res["partial_max_weight_abs"] = max(float((a - b).abs().max()) for a, b in zip(wp, wu))
    eng_pageable = int(pinned["on_cpu"] > 0 and pinned["pinned"] == pinned["on_cpu"] and pageable["on_cpu"] == pinned["on_cpu"] and pageable["pinned"] == 0)
    eng_partial = int(0 < partial["on_cpu"] < pinned["on_cpu"])
    res["engaged_parts"] = {"pageable": eng_pageable, "partial": eng_partial}
    res["engaged"] = eng_pageable + eng_partial
    finish_losses(pageable["losses"])
    res["decreasing"] = None


def cell_g29_m2lmr():
    """zoo #3084 through cell_g24_lm's harness (8-layer tiny Qwen3, LoRA dropout 0.1, offload_layers 2 or the direct
    zoo BlockSwap on unified memory, Trainer GA 3, 3 steps) with the model loaded in float32 under bf16 autocast:
    UNSLOTH_OFFLOAD_FP32=bf16 + autocast make Unsloth's checkpoint store layer inputs in bf16, MINIMUM_SIZE 0 so every
    non-last call rounds, UNSLOTH_GC_KEEP_ON_DEVICE=0 so a unified-memory card offloads (else #3084 refuses by
    design). AFTER: windows > 0 with rounded recompute inputs counted by gradient_checkpointing._offload_rounding;
    BEFORE: the window refuses ("stores float32 layer inputs in bfloat16"), 0 windows. m2lmr_off: standard GA."""
    import torch
    import unsloth  # noqa: F401
    from unsloth import FastModel
    import unsloth_zoo.gradient_checkpointing as G
    res["env_m2"] = {k: os.environ.get(k) for k in ("UNSLOTH_OFFLOAD_FP32", "UNSLOTH_GC_KEEP_ON_DEVICE", "UNSLOTH_OFFLOAD_LAYER_MAJOR")}
    res["rounding_api"] = hasattr(G, "_offload_rounding")
    cnt = {"calls": 0, "rounded": 0, "problems": {}}
    if res["rounding_api"]:
        o_round = G._offload_rounding

        def counted(arg, call_index):
            out = o_round(arg, call_index)
            cnt["calls"] += 1
            if out[0] is not None:
                cnt["rounded"] += 1
            if out[1] is not None:
                cnt["problems"][out[1]] = cnt["problems"].get(out[1], 0) + 1
            return out
        G._offload_rounding = counted
    o_init = G.initialize_unsloth_gradient_checkpointing

    def init(*a, **k):
        r = o_init(*a, **k)
        G.MINIMUM_SIZE = 0  # tiny model: every non-last checkpointed input is stored rounded
        return r
    G.initialize_unsloth_gradient_checkpointing = init
    frames = {"n": 0, "x_dtypes": {}, "fns": {}, "calls_none": 0, "no_grad_x": 0}
    try:
        import unsloth_zoo.block_swap_layer_major as _lmz
        o_frames = _lmz._unsloth_frames

        def frames_spy(layer, x, *a, **k):
            frames["n"] += 1
            frames["x_dtypes"][str(x.dtype)] = frames["x_dtypes"].get(str(x.dtype), 0) + 1
            fn = getattr(layer, "_gradient_checkpointing_func", None)
            nm = getattr(getattr(fn, "func", fn), "__name__", type(fn).__name__)
            frames["fns"][nm] = frames["fns"].get(nm, 0) + 1
            frames["calls_none"] += int(k.get("calls") is None)
            frames["no_grad_x"] += int(not x.requires_grad)
            frames["unsloth_fn"] = getattr(torch.utils.checkpoint.CheckpointFunction, "__name__", "")
            return o_frames(layer, x, *a, **k)
        _lmz._unsloth_frames = frames_spy
    except Exception as e:  # noqa: BLE001
        frames["error"] = repr(e)[:200]
    res["frames"] = frames
    o_fp = FastModel.from_pretrained

    def fp32(*a, **k):
        k["dtype"] = torch.float32
        k["max_seq_length"] = 1024  # below 512 apply_unsloth_gradient_checkpointing takes plain torch GC (no offload)
        return o_fp(*a, **k)
    FastModel.from_pretrained = fp32
    try:
        cell_g24_lm()
    finally:
        FastModel.from_pretrained = o_fp
    res["fp32_offload_mode"] = getattr(G, "FP32_OFFLOAD_MODE", None)
    res["minimum_size"] = getattr(G, "MINIMUM_SIZE", None)
    res["rounding"] = cnt
    res["gc_init_called"] = G.__dict__.get("LAST_GC_INDEX")
    res["engaged"] = int(res.get("lm_windows") or 0) if cnt["rounded"] else 0


def cell_g29_m2bcs():
    """unsloth #20666: per-layer block compile stats on gfx1151. Tiny Qwen3 LoRA (block compile on by default), 2 manual
    AdamW steps (the first compiles each block). get_block_compile_stats(): compiled / fallback / skipped /
    recompile_limit per decoder class; engaged = compiled layers (absent API at BEFORE = 0)."""
    import torch
    versions()
    stage("load")
    model, tok = _g27_lora()
    bc = __import__("unsloth.models._block_compile", fromlist = ["x"])
    res["stats_api"] = hasattr(bc, "get_block_compile_stats")
    if res["stats_api"]:
        bc.reset_block_compile_stats()
    tt = getattr(tok, "tokenizer", tok)
    ids = tt(DOCS[:4], return_tensors = "pt", padding = True).input_ids.to(model.device) if tt.pad_token else None
    if ids is None:
        tt.pad_token = tt.eos_token
        ids = tt(DOCS[:4], return_tensors = "pt", padding = True).input_ids.to(model.device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-3)
    model.train()
    losses = []
    stage("train")
    for _ in range(2):
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(loss.detach()))
    res["block"] = _g26h_block_state(model)
    st = bc.get_block_compile_stats() if res["stats_api"] else {}
    res["block_stats"] = st
    res["compiled"] = sum(int(v.get("compiled") or 0) for v in st.values())
    res["fallback"] = sum(int(v.get("fallback") or 0) for v in st.values())
    res["recompile_limit"] = sum(int(v.get("recompile_limit") or 0) for v in st.values())
    res["engaged"] = res["compiled"]
    finish_losses(losses)
    res["decreasing"] = None


def cell_g29_m2ack():
    """unsloth #20584: SFTTrainer LoRA on tiny Qwen3, save_steps 1, max_steps 3. m2ack: UNSLOTH_ASYNC_CHECKPOINT=1 (saves
    1 and 2 deferred to the writer thread, the final save synchronous); m2ack_off: unset. Records ASYNC_CHECKPOINT_STATS,
    leftover *.unsloth-tmp files and the sha256 of every checkpoint file (compared across the twins by the criteria)."""
    import hashlib
    import shutil
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    versions()
    res["env"] = {"UNSLOTH_ASYNC_CHECKPOINT": os.environ.get("UNSLOTH_ASYNC_CHECKPOINT")}
    try:
        ac = __import__("unsloth.models._async_checkpoint", fromlist = ["x"])
        res["module"] = "present"
    except Exception as e:  # noqa: BLE001
        ac = None
        res["module"] = f"absent ({type(e).__name__})"
    stage("load")
    model, tok = _g27_lora()
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    outdir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_" + args.cell)
    shutil.rmtree(outdir, ignore_errors = True)
    cfg = _cfg(SFTConfig, output_dir = outdir, per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = 3,
               learning_rate = 1e-3, logging_steps = 1, report_to = "none", bf16 = True, seed = 0, data_seed = 0,
               save_strategy = "steps", save_steps = 1, save_total_limit = 5, dataset_text_field = "text",
               max_length = 128, packing = False, dataloader_num_workers = 0, disable_tqdm = True)
    trainer = SFTTrainer(model = model, args = cfg, train_dataset = Dataset.from_list([{"text": t} for t in DOCS * 2]),
                         processing_class = tt)
    res["installed"] = bool(trainer.__dict__.get("_unsloth_async_checkpoint"))
    stage("train")
    trainer.train()
    torch.cuda.synchronize()
    st = dict(ac.ASYNC_CHECKPOINT_STATS) if ac is not None else {}
    res["async_stats"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()}
    files, tmp = {}, []
    for root, _, names in os.walk(outdir):
        for n in names:
            p = os.path.join(root, n)
            rel = os.path.relpath(p, outdir).replace(os.sep, "/")
            if n.endswith(".unsloth-tmp"):
                tmp.append(rel)
            if n == "adapter_model.safetensors":  # tensor bytes (a deferred write must hold the step's weights)
                with open(p, "rb") as fh:
                    files[rel] = hashlib.sha256(fh.read()).hexdigest()[:20]
            elif n == "optimizer.pt":  # loaded contents: the pickled container differs (snapshot copies), not the state
                hsh = hashlib.sha256()

                def walk(o, key = ""):
                    if isinstance(o, torch.Tensor):
                        hsh.update(key.encode())
                        hsh.update(o.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
                    elif isinstance(o, dict):
                        for kk in sorted(o, key = str):
                            walk(o[kk], f"{key}/{kk}")
                    elif isinstance(o, (list, tuple)):
                        for i, v in enumerate(o):
                            walk(v, f"{key}[{i}]")
                    else:
                        hsh.update(f"{key}={o!r}".encode())
                walk(torch.load(p, map_location = "cpu", weights_only = False))
                files[rel] = hsh.hexdigest()[:20]
    res["ckpt_files"] = dict(sorted(files.items()))
    res["tmp_left"] = tmp
    res["checkpoints"] = sorted(x for x in os.listdir(outdir) if x.startswith("checkpoint-"))
    res["engaged"] = int(st.get("deferred_saves") or 0)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None


CELLS.update({"m2pin": cell_g29_m2pin, "m2pg": cell_g29_m2pg, "m2lmr": cell_g29_m2lmr, "m2lmr_off": cell_g29_m2lmr,
              "m2bcs": cell_g29_m2bcs, "m2ack": cell_g29_m2ack, "m2ack_off": cell_g29_m2ack})


# ---- gate 29 group M3 (scripts/amdgate29/cells_M3.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 29 cells, group M3 (2026-12-02): kernel / ROCm merges between gate 28 AFTER (unsloth 424470c57a / zoo
# a0d2068cac) and gate 29 AFTER (unsloth f07ed41ee9 / zoo 653da7fefb). New paths record 0 / absent at BEFORE.
#   m3sdpa            unsloth #20718: tiny Llama (GQA 4 / 2) LoRA, GC unsloth, 3 AdamW steps; _rocm_training_contiguous
#                     wrapped: calls, copies (ROCm + grad only), copies on no-grad calls (must be 0); the same run
#                     with the helper as identity (the view-passing BEFORE behaviour) in-process: losses compared.
#                     Correctness and engagement only (timing is owned elsewhere).
#   m3blas / m3blas_rb zoo #3030: preferred_blas_library() after import, load, get_peft_model (prepare) and training;
#                     ROCM_BLAS_STATE; 16-bit LoRA losses. m3blas: UNSLOTH_ROCM_PREFER_ROCBLAS unset (gfx1151 Linux
#                     HIP >= 7.13 -> hipBLASLt); m3blas_rb: =1 (rocBLAS kept). Windows / other archs: rocBLAS by design.
#   m3dg              unsloth #20712: decode graphs (segmented, bsz 2), grouped-decode crossover forced to T4's
#                     (256, 256, 256): eager short prompt, graphs long prompt (grouped core captured), graphs short
#                     prompt (reused step, SDPA core): tokens + logits vs eager; _bind_core route-switch copies counted.
#   m3fp8             zoo #3101: fp8_fused_enabled() on this GPU (ROCm refused by design: dequant path); off ROCm, the
#                     product gate at the real capability plus a forced sm80 capability (software e4m3 decode):
#                     forward / dX vs an fp32 dequant oracle, FP8_FUSED_STATS launches.
#   m3fce             zoo #3067: fused_linear_cross_entropy GA 4 x 2 windows, head gradient written into .grad in the
#                     loss forward vs the stock op in-process (bf16, fp32, a factor change, .grad set to None, a
#                     dropped forward): dX bitwise, dW rel, ce_head_inplace / repair / undo counters.
#   m3srn             zoo #3103: CPU bf16 stochastic-rounding AdamW, native step vs eager (UNSLOTH_CPU_SR_NATIVE=0),
#                     3 steps, bitwise; native calls; on Windows whether Visual Studio was found (MSVC build).
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "m3sdpa": "built:llama LoRA r16 GC unsloth, 3 AdamW steps: _rocm_training_contiguous calls / copies, losses vs the view-passing twin (unsloth #20718)",
    "m3blas": "built:llama 16-bit LoRA, UNSLOTH_ROCM_PREFER_ROCBLAS unset: BLAS backend after import / load / prepare / train, 3 steps (zoo #3030)",
    "m3blas_rb": "as m3blas with UNSLOTH_ROCM_PREFER_ROCBLAS=1 (rocBLAS kept)",
    "m3dg": "built:llama for_inference, bsz 2 segmented decode graphs, forced T4 grouped crossover: long then short prompt reuse vs eager (unsloth #20712)",
    "m3fp8": "zoo #3101 block-FP8 MoE W8A16 grouped GEMM gate on this GPU; off ROCm forced sm80 software e4m3 decode vs fp32 oracle",
    "m3fce": "zoo #3067 fused_linear_cross_entropy head gradient into .grad (GA 4 x 2) vs the stock op: dX, dW, counters",
    "m3srn": "zoo #3103 CPU bf16 stochastic-rounding AdamW native step vs eager, bitwise, native calls, MSVC on Windows",
})
_G21_ENV.update({
    "m3sdpa": {},
    "m3blas": {"UNSLOTH_ROCM_PREFER_ROCBLAS": None, "TORCH_BLAS_PREFER_HIPBLASLT": None, "TORCH_BLAS_PREFER_CUBLASLT": None},
    "m3blas_rb": {"UNSLOTH_ROCM_PREFER_ROCBLAS": "1", "TORCH_BLAS_PREFER_HIPBLASLT": None, "TORCH_BLAS_PREFER_CUBLASLT": None},
    "m3dg": {"UNSLOTH_GROUPED_DECODE": None, "UNSLOTH_DECODE_FULL_GRAPH_MAX_BSZ": None},
    "m3fp8": {"UNSLOTH_MOE_FP8_FUSED": None, "UNSLOTH_MOE_FP8_FUSED_SM80": None},
    "m3fce": {"UNSLOTH_FUSED_CE_HEAD_GRAD_INPLACE": None},
    "m3srn": {"UNSLOTH_CPU_SR_NATIVE": "1"},
})


def _m3_unpadded_batch(tok, dev, rows = 2, seq = 96):
    """Equal-length rows, no padding mask: the plain causal GQA SDPA route."""
    import torch
    tt = getattr(tok, "tokenizer", tok)
    ids = tt(" ".join(DOCS * 8), return_tensors = "pt")["input_ids"][0]
    need = rows * seq
    while ids.numel() < need:
        ids = torch.cat([ids, ids])
    ids = ids[:need].view(rows, seq).to(dev)
    return {"input_ids": ids, "labels": ids.clone()}


def _m3_lora(gc = "unsloth"):
    import torch
    from unsloth import FastLanguageModel
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = gc, random_state = 0)
    return model, tok


def _m3_steps(model, batch, steps = 3, lr = 5e-3):
    import torch
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = lr)
    losses = []
    for _ in range(steps):
        out = model(**batch)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(out.loss.detach()))
    return losses


def _m3_free(*objs):
    import gc as _gc
    import torch
    for o in objs:
        del o
    _gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cell_g29_m3sdpa():
    """unsloth #20718: ROCm copies Q / K / V contiguous only for GQA SDPA calls that will backward. Wrapped helper:
    calls, grad calls, copies, copies on no-grad calls (must be 0), grad calls handing SDPA a strided tensor (must be
    0 on ROCm). Twin: the helper as identity (BEFORE's views) on a fresh load, same seed: losses compared."""
    import torch
    versions()
    from unsloth.utils import attention_dispatch as ad
    orig = getattr(ad, "_rocm_training_contiguous", None)
    res["helper_present"] = orig is not None
    res["rocm_guard"] = bool(getattr(ad, "_ROCM_SDPA_GUARD", torch.version.hip is not None))
    cnt = {"calls": 0, "grad_calls": 0, "nograd_calls": 0, "strided_in": 0, "copies": 0, "copy_on_nograd": 0,
           "grad_strided_out": 0}

    def counting(Q, K, V):
        out = orig(Q, K, V)
        g = torch.is_grad_enabled() and (Q.requires_grad or K.requires_grad or V.requires_grad)
        cnt["calls"] += 1
        cnt["grad_calls" if g else "nograd_calls"] += 1
        cnt["strided_in"] += int(not (Q.is_contiguous() and K.is_contiguous() and V.is_contiguous()))
        copied = any(o is not i for o, i in zip(out, (Q, K, V)))
        cnt["copies"] += int(copied)
        cnt["copy_on_nograd"] += int(copied and not g)
        cnt["grad_strided_out"] += int(g and not all(o.is_contiguous() for o in out))
        return out

    def run(helper):
        if orig is not None:
            ad._rocm_training_contiguous = helper
        try:
            torch.manual_seed(0)
            model, tok = _m3_lora()
            batch = _m3_unpadded_batch(tok, model.get_input_embeddings().weight.device)
            losses = _m3_steps(model, batch)
        finally:
            if orig is not None:
                ad._rocm_training_contiguous = orig
        _m3_free(model)
        return losses
    stage("train_copy")
    lc = run(counting)
    res["counter"] = dict(cnt)
    stage("train_views")
    lv = run(lambda Q, K, V: (Q, K, V))
    res["losses_views"] = lv
    res["losses_bitwise_views"] = lc == lv
    res["losses_max_rel_views"] = max((abs(a - b) / max(abs(b), 1e-12) for a, b in zip(lc, lv)), default = None)
    res["engaged"] = cnt["copies"]
    finish_losses(lc)
    res["decreasing"] = None


def _m3_blas_now():
    import torch
    fn = getattr(getattr(torch.backends, "cuda", None), "preferred_blas_library", None)
    if not callable(fn):
        return "absent"
    return safe(lambda: str(fn()).rsplit(".", 1)[-1])


def _m3_hip_ge(minimum = (7, 13)):
    import torch
    try:
        parts = str(torch.version.hip).split("+")[0].split(".")
        return (int(parts[0]), int(parts[1])) >= minimum
    except Exception:  # noqa: BLE001
        return False


def cell_g29_m3blas():
    """zoo #3030: the GEMM backend after import, after the 16-bit load, after get_peft_model (prepare_model_for_training
    runs apply_training_blas_backend), after 3 LoRA steps. gfx1151 Linux HIP >= 7.13 with the flag unset: hipBLASLt
    (Cublaslt) from prepare on; =1 (m3blas_rb): rocBLAS (Cublas) throughout. Windows / other archs: rocBLAS."""
    import torch
    from unsloth import FastLanguageModel
    versions()
    v = res["versions"]
    arch = str(v.get("arch") or "").split(":")[0]
    res["rocm_gate"] = {"hip": torch.version.hip is not None, "arch": arch, "linux": sys.platform.startswith("linux"),
                        "hip_ge_7_13": _m3_hip_ge()}
    res["expect_hipblaslt"] = bool(torch.version.hip is not None and arch == "gfx1151" and sys.platform.startswith("linux")
                                   and _m3_hip_ge() and args.cell == "m3blas")
    res["rdna"] = bool(torch.version.hip is not None and arch.startswith(("gfx103", "gfx110", "gfx115", "gfx120")))
    res["env"] = {k: os.environ.get(k) for k in ("UNSLOTH_ROCM_PREFER_ROCBLAS", "TORCH_BLAS_PREFER_HIPBLASLT",
                                                  "TORCH_BLAS_PREFER_CUBLASLT", "DISABLE_ADDMM_HIP_LT")}
    try:
        from unsloth_zoo import rocm_blas as rb
        res["module"] = "present"
    except Exception as e:  # noqa: BLE001
        rb = None
        res["module"] = f"absent: {type(e).__name__}"
    blas = {"import": _m3_blas_now()}
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    blas["load"] = _m3_blas_now()
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    blas["prepare"] = _m3_blas_now()
    res["state_prepare"] = dict(rb.ROCM_BLAS_STATE) if rb is not None else None
    stage("train")
    torch.manual_seed(0)
    batch = _m3_unpadded_batch(tok, model.get_input_embeddings().weight.device)
    losses = _m3_steps(model, batch)
    blas["train"] = _m3_blas_now()
    res["blas"] = blas
    st = res["state_prepare"] or {}
    lt = str(blas["prepare"]).lower() == "cublaslt" and str(blas["train"]).lower() == "cublaslt"
    if args.cell == "m3blas":
        res["engaged"] = int(rb is not None and st.get("training") == "hipblaslt" and bool(st.get("applied")) and lt)
    else:  # =1 honoured: rocBLAS after prepare and training on an RDNA arch
        res["engaged"] = int(rb is not None and res["rdna"] and str(blas["prepare"]).lower() == "cublas"
                             and str(blas["train"]).lower() == "cublas")
    finish_losses(losses)
    res["decreasing"] = None


def cell_g29_m3dg():
    """unsloth #20712 (its CUDA test on this GPU): segmented decode graphs at bsz 2 with the grouped-decode crossover
    forced to T4's: a 400-token prompt captures the grouped core (persistent output buffer), a 12-token prompt reuses
    the step with the SDPA core (fresh tensor). AFTER copies it into the captured buffer (counted); BEFORE dropped it,
    so tokens / logits differ from eager."""
    import torch
    from unsloth import FastLanguageModel
    import unsloth.models._decode_graphs as G
    import unsloth.models.llama as L
    versions()
    res["bind_core_present"] = hasattr(G, "_bind_core")
    res["default_ok"] = getattr(G, "_DEFAULT_OK", None)
    cnt = {"binds": 0, "persistent": 0, "replays": 0, "switch_replays": 0}
    orig_bind = getattr(G, "_bind_core", None)
    if orig_bind is not None:
        def counting_bind(fn):
            ptrs = []

            def fn2():
                r = fn()
                ptrs.append(r.data_ptr())
                return r
            fixed, core = orig_bind(fn2)
            cnt["binds"] += 1
            persistent = len(ptrs) >= 2 and ptrs[0] == ptrs[1]
            cnt["persistent"] += int(persistent)
            addr = fixed.data_ptr()

            def core2():
                n = len(ptrs)
                out = core()
                cnt["replays"] += 1
                if persistent and len(ptrs) > n and ptrs[-1] != addr:
                    cnt["switch_replays"] += 1
                return out
            return fixed, core2
        G._bind_core = counting_bind
    old_rule, old_mode = L._grouped_decode_rule, L.GROUPED_DECODE
    L._grouped_decode_rule = lambda device: (256, 256, 256)
    L.GROUPED_DECODE = "auto"
    try:
        stage("load")
        model, tok = FastLanguageModel.from_pretrained(built_llama(), max_seq_length = 2048, dtype = torch.bfloat16,
                                                       load_in_4bit = False)
        FastLanguageModel.for_inference(model)
        dev = model.get_input_embeddings().weight.device
        g = torch.Generator().manual_seed(0)
        long_ids = torch.randint(100, 30000, (2, 400), generator = g).to(dev)
        short_ids = torch.randint(100, 30000, (2, 12), generator = g).to(dev)

        def run(ids, flag):
            os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = flag
            seen = []

            def record(input_ids, scores):
                seen.append(scores.float().cpu())
                return scores
            with torch.no_grad():
                toks = model.generate(input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = 24,
                                      min_new_tokens = 24, do_sample = False, pad_token_id = 0, logits_processor = [record])
            return toks.cpu(), torch.stack(seen)
        stage("eager_short")
        eager = run(short_ids, "0")
        c0 = L.GROUPED_DECODE_CALLS[0]
        stage("graphs_long")
        run(long_ids, "1")
        res["grouped_calls_long"] = L.GROUPED_DECODE_CALLS[0] - c0
        res["stats_after_long"] = safe(lambda: dict(G.stats(model)))
        c1 = L.GROUPED_DECODE_CALLS[0]
        stage("graphs_short")
        graph = run(short_ids, "1")
        res["grouped_calls_short"] = L.GROUPED_DECODE_CALLS[0] - c1
        res["stats_after_short"] = safe(lambda: dict(G.stats(model)))
        sa, sb = res["stats_after_long"], res["stats_after_short"]
        res["reused_step"] = bool(isinstance(sa, dict) and isinstance(sb, dict) and sa.get("captures") is not None
                                  and sa.get("captures") == sb.get("captures") and (sb.get("replays") or 0) > (sa.get("replays") or 0))
        res["tokens_equal"] = bool(torch.equal(eager[0], graph[0]))
        res["logits_equal"] = bool(eager[1].shape == graph[1].shape and torch.equal(eager[1], graph[1]))
        res["tokens_differ"] = int((eager[0] != graph[0]).sum()) if eager[0].shape == graph[0].shape else -1
        if eager[1].shape == graph[1].shape:  # min_new_tokens masks EOS to -inf: compare where both are finite
            both = torch.isfinite(eager[1]) & torch.isfinite(graph[1])
            res["logits_max_abs"] = float((eager[1] - graph[1])[both].abs().max()) if both.any() else None
            res["inf_mask_equal"] = bool(torch.equal(torch.isfinite(eager[1]), torch.isfinite(graph[1])))
        else:
            res["logits_max_abs"] = None
    finally:
        os.environ.pop("UNSLOTH_DECODE_CUDA_GRAPHS", None)
        L._grouped_decode_rule, L.GROUPED_DECODE = old_rule, old_mode
        if orig_bind is not None:
            G._bind_core = orig_bind
    res["counter"] = dict(cnt)
    res["engaged"] = cnt["switch_replays"]
    res["losses"] = None
    res["finite"] = bool(not torch.isnan(graph[1]).any())  # -inf from the min_new_tokens EOS mask is expected


def _m3_fp8_case(m, dev, transpose = True):
    """Forward + dX through fp8_block_grouped_mm (autograd) vs an fp32 dequant oracle on a ragged problem."""
    import torch
    gen = torch.Generator(device = dev).manual_seed(1)
    E, R, C, block = 4, 256, 384, (128, 128)
    w = (torch.randn(E, R, C, device = dev, generator = gen) * 0.5).to(m._FP8_DTYPE)
    s = torch.rand(E, 2, 3, device = dev, generator = gen) * 0.02 + 0.001
    counts = torch.tensor([7, 0, 33, 24], dtype = torch.int32, device = dev)
    rows = torch.repeat_interleave(torch.arange(E, device = dev), counts.long())
    scale = s.repeat_interleave(block[0], dim = 1)[:, :R].repeat_interleave(block[1], dim = 2)[:, :, :C]
    dense = w.float() * scale
    M = int(counts.sum())
    x = torch.randn(M, C, device = dev, generator = gen).to(torch.bfloat16).requires_grad_(True)
    st0 = dict(m.FP8_FUSED_STATS)
    y = m.fp8_block_grouped_mm(x, w, s, counts, True, block)
    g = torch.randn(M, R, device = dev, generator = gen).to(torch.bfloat16)
    (dx,) = torch.autograd.grad(y, x, g)
    torch.cuda.synchronize()
    want = torch.bmm(x.detach().float().unsqueeze(1), dense[rows].transpose(1, 2)).squeeze(1)
    want_dx = torch.bmm(g.float().unsqueeze(1), dense[rows]).squeeze(1)

    def rel(a, b):
        return float((a.float() - b).abs().max() / b.abs().max().clamp_min(1e-30))
    return {"fwd_rel": rel(y, want), "dx_rel": rel(dx, want_dx), "finite": bool(torch.isfinite(y).all() and torch.isfinite(dx).all()),
            "stats": {k: m.FP8_FUSED_STATS.get(k, 0) - st0.get(k, 0) for k in m.FP8_FUSED_STATS}}


def cell_g29_m3fp8():
    """zoo #3101: the product gate fp8_fused_enabled() on this GPU. ROCm: refused by design (the MoE experts dequantize
    to 16-bit and run the grouped GEMM), recorded as NOT APPLICABLE. Off ROCm: the real capability and a forced sm80
    capability (AFTER: software e4m3 decode in the fused kernel; BEFORE: refused below sm89), each with forward / dX vs
    an fp32 dequant oracle; fused launches counted (FP8_FUSED_STATS)."""
    import inspect
    import torch
    versions()
    from unsloth_zoo.temporary_patches import moe_fp8_grouped as m
    dev = torch.device("cuda", torch.cuda.current_device())
    res["rocm"] = torch.version.hip is not None
    res["sw_fp8_kernel"] = "SW_FP8" in inspect.getsource(m)
    res["fp8_dtype"] = str(getattr(m, "_FP8_DTYPE", None))
    res["capability"] = list(torch.cuda.get_device_capability(dev))
    res["min_capability"] = safe(lambda: list(m._min_capability())) if hasattr(m, "_min_capability") else "absent"
    stage("gate")
    res["fused_enabled"] = safe(lambda: m.fp8_fused_enabled(dev))
    res["engaged"] = 0
    if res["rocm"]:
        res["refused"] = res["fused_enabled"] is False
        res["refusal"] = "fp8_fused_enabled False on ROCm (is_rocm_torch): block-FP8 MoE experts take the dequant + grouped GEMM path by design; software e4m3 decode is sm80 / sm86 only"
        res["losses"], res["finite"] = None, True
        return
    cases = {}
    if res["fused_enabled"] is True:
        stage("native")
        cases["native"] = safe(lambda: _m3_fp8_case(m, dev))
    stage("forced_sm80")
    old_cap = dict(m._CAPABILITY)
    old_av = dict(getattr(m, "_AVAILABLE", {}))
    old_failed = dict(m.FAILED_SHAPES)
    try:
        m._CAPABILITY.clear()
        m._CAPABILITY[dev.index] = (8, 0)
        if hasattr(m, "_AVAILABLE"):
            m._AVAILABLE.clear()
        m.FAILED_SHAPES.clear()
        en = safe(lambda: m.fp8_fused_enabled(dev))
        cases["sm80"] = {"fused_enabled": en}
        if en is True:
            r = safe(lambda: _m3_fp8_case(m, dev))
            cases["sm80"].update(r if isinstance(r, dict) else {"error": r})
            cases["sm80"]["failed_shapes"] = len(m.FAILED_SHAPES)
    finally:
        m._CAPABILITY.clear()
        m._CAPABILITY.update(old_cap)
        if hasattr(m, "_AVAILABLE"):
            m._AVAILABLE.clear()
            m._AVAILABLE.update(old_av)
        m.FAILED_SHAPES.clear()
        m.FAILED_SHAPES.update(old_failed)
    res["cases"] = cases
    sm = cases.get("sm80") or {}
    st = sm.get("stats") or {}
    res["engaged"] = int(st.get("fwd", 0) + st.get("dx", 0)) if sm.get("fused_enabled") is True else 0
    res["losses"] = None
    res["finite"] = True


def cell_g29_m3fce():
    """zoo #3067 on this GPU: fused_linear_cross_entropy over GA 4 micro-batches x 2 windows, the head gradient written
    into lm_head.weight.grad in the loss forward (AFTER) vs the stock op (both in-process, fl._HEAD_INPLACE toggled).
    BEFORE has no in-place path: both arms are the stock op (engaged 0)."""
    import torch
    versions()
    from unsloth_zoo.fused_losses import fused_linear as fl
    res["inplace_api"] = hasattr(fl, "_HEAD_INPLACE")
    tracked = ("ce_head_inplace", "ce_head_repair", "ce_head_undo")
    V, H, N, GA = 8192, 128, 384, 4
    dev = "cuda"
    saved = getattr(fl, "_HEAD_INPLACE", None)

    def run(inplace, wdtype, scale_seq = None, event = None):
        if res["inplace_api"]:
            fl._HEAD_INPLACE = inplace
            fl._HEAD_S["last"] = None
        torch.manual_seed(0)
        w = torch.nn.Parameter((torch.randn(V, H, device = dev) * 0.02).to(wdtype))
        x0 = torch.randn(GA, N, H, device = dev).to(wdtype)
        t = torch.randint(0, V, (GA, N), device = dev)
        t[:, ::7] = -100
        before = {k: fl.CALLS.get(k, 0) for k in tracked}
        gx, g0 = [], None
        for step in range(2):
            for k in range(GA):
                x = x0[k].clone().requires_grad_(True)
                loss = fl.fused_linear_cross_entropy(x, w, None, t[k], divisor = (t[k] != -100).sum())
                ev = event if (step, k) == (1, 2) else None
                if ev == "drop":
                    del loss
                    continue
                if ev == "none":
                    w.grad = None
                out = loss * (1.0 / GA if scale_seq is None else scale_seq[k % len(scale_seq)])
                out.backward()
                gx.append(x.grad.float())
            if step == 0:
                g0 = None if w.grad is None else w.grad.float().clone()
                w.grad = None
        torch.cuda.synchronize()
        return (None if w.grad is None else w.grad.float()), g0, torch.stack(gx), {k: fl.CALLS.get(k, 0) - before[k] for k in tracked}

    def rel(a, b):
        if a is None or b is None:
            return None if a is None and b is None else float("inf")
        return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))
    cases = {"bf16": dict(wdtype = torch.bfloat16), "fp32": dict(wdtype = torch.float32),
             "factor_changes": dict(wdtype = torch.bfloat16, scale_seq = [0.25, 0.25, 1.0 / 3, 0.25]),
             "grad_set_to_none": dict(wdtype = torch.bfloat16, event = "none"),
             "forward_without_backward": dict(wdtype = torch.bfloat16, event = "drop")}
    out = {}
    try:
        for name, kw in cases.items():
            stage(f"case_{name}")
            try:
                ref = run(False, **kw)
                got = run(True, **kw)
                out[name] = {"dx_bitwise": bool(torch.equal(ref[2], got[2])), "dw_rel": rel(got[0], ref[0]),
                             "dw0_rel": rel(got[1], ref[1]), "half": kw["wdtype"] != torch.float32,
                             "eng": got[3], "ref_eng": ref[3],
                             "finite": bool(got[0] is None or torch.isfinite(got[0]).all())}
            except Exception as e:  # noqa: BLE001
                out[name] = {"error": f"{type(e).__name__}: {e}"[:300]}
    finally:
        if saved is not None:
            fl._HEAD_INPLACE = saved
            fl._HEAD_S["last"] = None
    res["cases"] = out
    res["engaged"] = sum(int((c.get("eng") or {}).get("ce_head_inplace", 0)) for c in out.values())
    res["losses"] = None
    res["finite"] = any("error" not in c for c in out.values())


def cell_g29_m3srn():
    """zoo #3103: CPU bf16 stochastic-rounding AdamW (fused, wd 0.01), 3 steps over odd-sized weights, the native step
    vs the eager step (UNSLOTH_CPU_SR_NATIVE=0), same seed: weights and moments bitwise; native calls. Windows: AFTER
    builds with MSVC when Visual Studio is found (BEFORE returned before building); without it, eager by design."""
    import time as _t
    import torch
    versions()
    from unsloth_zoo.cpu import stochastic_rounding as sr
    from unsloth_zoo.cpu import stochastic_rounding_native as nat
    res["platform"] = sys.platform
    res["msvc_api"] = hasattr(nat, "_msvc_env")
    if os.name == "nt":
        res["msvc_found"] = safe(lambda: nat._msvc_env() is not None) if res["msvc_api"] else "no MSVC path at this state"
    os.environ["UNSLOTH_CPU_SR_NATIVE"] = "1"
    safe(nat._load.cache_clear)
    stage("build")
    t0 = _t.time()
    res["native_available"] = safe(nat.native_sr_available)
    res["build_s"] = round(_t.time() - t0, 1)

    def run(native):
        os.environ["UNSLOTH_CPU_SR_NATIVE"] = "1" if native else "0"
        torch.manual_seed(0)
        ps = [torch.nn.Parameter((torch.randn(n) * 0.5).to(torch.bfloat16)) for n in (4097, 1 << 12, 300001)]
        opt = torch.optim.AdamW(ps, lr = 1e-3, weight_decay = 0.01, fused = True)
        ok = sr.enable_cpu_bf16_stochastic_rounding(opt, seed = 0)
        for step in range(3):
            g = torch.Generator().manual_seed(step)
            for p in ps:
                p.grad = (torch.randn(p.shape, generator = g) * 0.1).to(torch.bfloat16)
            opt.step()
        moments = [(opt.state[p]["exp_avg"].clone(), opt.state[p]["exp_avg_sq"].clone()) for p in ps]
        return [p.detach().clone() for p in ps], moments, int(opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0)), ok
    stage("eager")
    we, me, ce, oke = run(False)
    stage("native")
    wn, mn, cn, okn = run(True)
    os.environ["UNSLOTH_CPU_SR_NATIVE"] = "1"
    res["installed"] = [oke, okn]
    res["native_calls"] = {"eager_arm": ce, "native_arm": cn}
    res["weights_bitwise"] = all(torch.equal(a, b) for a, b in zip(we, wn))
    res["moments_bitwise"] = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(me, mn))
    res["engaged"] = cn
    res["losses"] = None
    res["finite"] = all(bool(torch.isfinite(w.float()).all()) for w in wn)


CELLS.update({"m3sdpa": cell_g29_m3sdpa, "m3blas": cell_g29_m3blas, "m3blas_rb": cell_g29_m3blas, "m3dg": cell_g29_m3dg,
              "m3fp8": cell_g29_m3fp8, "m3fce": cell_g29_m3fce, "m3srn": cell_g29_m3srn})


# ---- gate 29 group M1 (scripts/amdgate29/cells_M1.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 29 cells, group M1 (2026-12-02): RL / DoRA merges between gate 28 AFTER (unsloth 424470c57a / zoo a0d2068cac)
# and gate 29 AFTER (unsloth f07ed41ee9 / zoo 653da7fefb). New paths record 0 / absent at BEFORE.
#   m1dora / m1dora_nc  unsloth #20554 + #20710: DoRA factored weight norm cached once per optimizer step
#                       (unsloth.kernels.dora.STATS["norm_cached"] hits during SFT; UNSLOTH_DORA_NORM_CACHE=0 twin: 0
#                       hits, losses equal), plus a CUDA (HIP) graph capture of a warm DoRA layer, adapter update,
#                       replay vs eager: the capture computes the norm in line (STATS["norm"] delta), never stale
#   m1refoff / _off     unsloth #20596 + #20668: GRPO full finetuning, beta 0.04, UNSLOTH_OFFLOAD_REF_MODEL=1: the
#                       reference sits in pinned host memory (ref_offload.ENGAGED_COUNT per generation batch), its
#                       logps are bitwise a resident reference's, and a load failing half way rolls every parameter
#                       back to the host copy; the unset twin installs nothing (counter 0)
#   m1gspo              zoo #3104: grpo_compute_loss on this GPU (fp32) with importance_sampling_level = "sequence",
#                       use_bias_correction_kl: the k3 KL takes the per-token ratio (fp64 oracle), token level unchanged
#   m1pgpad / _off      zoo #3097 + unsloth #20687: GRPO (LoRA, no vLLM, beta 0) with pad = eos = <|im_end|> and
#                       ~1.2K-token chat prompts whose turn ends share the pad id: PrefixGrouper builds its layout from
#                       TRL's attention mask (build_group_layout calls with real_mask; BEFORE: PrefixGrouper off);
#                       UNSLOTH_GRPO_PREFIX_GROUPER=0 twin: grad norms within bf16 noise
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({
    "m1dora": "built:llama DoRA r16 all 7 projections bf16, GA 2, 5 SFT steps (cell_dora) + HIP graph capture of a warm standalone DoRA Linear (unsloth #20554 / #20710)",
    "m1dora_nc": "as m1dora with UNSLOTH_DORA_NORM_CACHE=0 (no cache, no optimizer step hook)",
    "m1refoff": "trl-internal-testing/tiny-Qwen3ForCausalLM full finetuning GRPO, beta 0.04, 2 steps, UNSLOTH_OFFLOAD_REF_MODEL=1 (unsloth #20596 / #20668)",
    "m1refoff_off": "as m1refoff with UNSLOTH_OFFLOAD_REF_MODEL unset (reference resident on the GPU)",
    "m1gspo": "zoo #3104 grpo_compute_loss on this GPU (fp32, 6 x 9 rows, beta 0.5): sequence-level bias-corrected KL vs fp64 per-token-ratio oracle",
    "m1pgpad": "trl-internal-testing/tiny-Qwen3ForCausalLM LoRA GRPO, pad = eos = <|im_end|>, ~1.2K-token chat prompts, 8 prompts x 4 generations, 2 steps (zoo #3097 / unsloth #20687)",
    "m1pgpad_off": "as m1pgpad with UNSLOTH_GRPO_PREFIX_GROUPER=0",
})
_G21_ENV.update({
    "m1dora": {"UNSLOTH_DORA_NORM_CACHE": None, "UNSLOTH_DORA_FACTORED_NORM": None},
    "m1dora_nc": {"UNSLOTH_DORA_NORM_CACHE": "0", "UNSLOTH_DORA_FACTORED_NORM": None},
    "m1refoff": {"UNSLOTH_OFFLOAD_REF_MODEL": "1"},
    "m1refoff_off": {"UNSLOTH_OFFLOAD_REF_MODEL": None},
    "m1pgpad": {"UNSLOTH_GRPO_PREFIX_GROUPER": None},
    "m1pgpad_off": {"UNSLOTH_GRPO_PREFIX_GROUPER": "0"},
})


def _g29m1_dora_capture():
    """A standalone DoRA Linear (peft, bf16, cuda): two eager calls (cache fill, then a hit), a graph capture of the
    forward, an in-place lora_B update, replay vs eager. Before #20710 the capture baked in the cached norm (stale
    after the update); now the capture computes it in line. STATS deltas per phase; error = max |replay - eager|."""
    import torch
    from peft import LoraConfig, get_peft_model
    out = {}
    try:
        import unsloth.kernels.dora as kd
    except Exception as e:  # noqa: BLE001
        return {"error": f"dora module absent: {type(e).__name__}"}
    # cell_dora wraps factored_dora_weight_norm with a host-reading finiteness count (a sync invalidates a capture):
    # put the module's own function back first.
    fn = kd.factored_dora_weight_norm
    for _ in range(4):
        if getattr(fn, "__name__", "") == "factored_dora_weight_norm":
            break
        inner = [c.cell_contents for c in (fn.__closure__ or ()) if callable(getattr(c, "cell_contents", None))
                 and getattr(c.cell_contents, "__name__", "") in ("factored_dora_weight_norm", "_fn_counted")]
        if not inner:
            break
        fn = inner[0]
    kd.factored_dora_weight_norm = fn
    out["norm_fn_unwrapped"] = getattr(fn, "__name__", "")

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(256, 384, bias = False)

        def forward(self, x):
            return self.proj(x)
    torch.manual_seed(0)
    m = get_peft_model(_M(), LoraConfig(r = 8, lora_alpha = 16, target_modules = ["proj"], use_dora = True, lora_dropout = 0.0))
    m = m.to("cuda", torch.bfloat16)
    lay = m.base_model.model.proj
    B = lay.lora_B["default"].weight
    with torch.no_grad():
        B.copy_(torch.randn_like(B) * 0.05)
    x = torch.randn(16, 256, device = "cuda", dtype = torch.bfloat16)

    def snap():
        return dict(getattr(kd, "STATS", {}))

    def delta(a, b):
        return {k: b.get(k, 0) - a.get(k, 0) for k in b}
    try:
        with torch.no_grad():
            s0 = snap()
            m(x)
            m(x)
            torch.cuda.synchronize()
            s1 = snap()
            out["warm"] = delta(s0, s1)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                m(x)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            s2 = snap()
            with torch.cuda.graph(g):
                y = m(x)
            s3 = snap()
            out["capture"] = delta(s2, s3)
            B.add_(torch.randn_like(B) * 0.05)  # bumps lora_B._version; a stale cached norm would survive in the graph
            g.replay()
            torch.cuda.synchronize()
            ref = m(x)
            torch.cuda.synchronize()
            out["replay_vs_eager_maxabs"] = float((y.float() - ref.float()).abs().max())
            out["eager_scale"] = float(ref.float().abs().max())
            out["ran"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:400]
        out["ran"] = False
    return out


def cell_g29_m1dora():
    """unsloth #20554 / #20710: cell_dora(bf16) with the norm cache on (m1dora) or off (m1dora_nc). Engagement =
    STATS["norm_cached"] hits during training (absent at BEFORE). Then the HIP graph capture staleness check."""
    cell_dora(False)
    st = res.get("dora_stats_train") if isinstance(res.get("dora_stats_train"), dict) else {}
    res["norm_cache_env"] = os.environ.get("UNSLOTH_DORA_NORM_CACHE")
    try:
        import unsloth.kernels.dora as kd
        res["norm_cache_on"] = getattr(kd, "_NORM_CACHE", "absent")
        res["norm_op_registered"] = getattr(kd, "_HAS_NORM_OP", "absent")
        res["has_uncacheable"] = hasattr(kd, "_uncacheable")
    except Exception as e:  # noqa: BLE001
        res["norm_cache_on"] = f"absent: {type(e).__name__}"
    res["norm_cached_hits"] = int(st.get("norm_cached", 0) or 0)
    res["norm_computed"] = int(st.get("norm", 0) or 0)
    stage("capture")
    res["capture"] = _g29m1_dora_capture()
    res["capture_inline_norms"] = int(((res["capture"] or {}).get("capture") or {}).get("norm", 0) or 0)
    res["engaged"] = res["norm_cached_hits"]


def cell_g29_m1refoff():
    """unsloth #20596 / #20668: tiny Qwen3 full finetuning GRPO, beta 0.04 (a frozen reference), 2 steps. With
    UNSLOTH_OFFLOAD_REF_MODEL=1 the reference lives in pinned host memory between scoring calls. Records the reference
    devices / pinning after init and after training, ref_offload.ENGAGED_COUNT, the printed decline reason (if any),
    bitwise equality of every captured reference logp vs a resident re-score, and a half-way load failure that must
    leave every parameter on the host copy (#20668)."""
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel
    versions()
    res["env"] = {"UNSLOTH_OFFLOAD_REF_MODEL": os.environ.get("UNSLOTH_OFFLOAD_REF_MODEL")}
    try:
        import unsloth.models.ref_offload as ro
        res["module"] = "present"
    except Exception as e:  # noqa: BLE001
        ro = None
        res["module"] = f"absent: {type(e).__name__}"
    e0 = int(getattr(ro, "ENGAGED_COUNT", 0) or 0) if ro is not None else 0
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(MODELS["grpo_txt"], max_seq_length = 256, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = True)
    tt = getattr(tok, "tokenizer", tok)
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    rows = [{"prompt": f"Question {i}: what is {i} plus {i}?"} for i in range(8)]

    def reward(completions, **kw):
        return [len(str(c)) / 100.0 + 1e-3 * i for i, c in enumerate(completions)]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_" + args.cell),
               per_device_train_batch_size = 4, max_steps = 2, learning_rate = 1e-5, logging_steps = 1, report_to = "none",
               save_strategy = "no", seed = 3407, bf16 = True, beta = 0.04, num_generations = 4,
               max_completion_length = 16, max_prompt_length = 64, use_vllm = False, temperature = 1.0)
    tee = _G27Tee(sys.stdout)
    sys.stdout = tee
    try:
        trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = Dataset.from_list(rows),
                              processing_class = tt)
    finally:
        sys.stdout = tee.inner
    res["trainer_class"] = type(trainer).__name__
    ref = trainer.ref_model
    res["has_ref_model"] = ref is not None
    res["decline_line"] = next((ln.strip()[:240] for ln in "".join(tee.buf).splitlines() if "UNSLOTH_OFFLOAD_REF_MODEL is set" in ln), None)
    if ref is not None:
        res["ref_devices_after_init"] = sorted({str(p.device) for p in ref.parameters()})
        res["ref_pinned_after_init"] = all(p.data.is_pinned() for p in ref.parameters() if p.device.type == "cpu") and \
            any(p.device.type == "cpu" for p in ref.parameters())
    cls = type(trainer)
    name = "_get_per_token_logps_and_entropies" if hasattr(cls, "_get_per_token_logps_and_entropies") else "_get_per_token_logps"
    scoring = getattr(cls, name)
    calls = []

    def spy(self, m, *a, **k):
        result = scoring(self, m, *a, **k)
        if ref is not None and m is self.ref_model and len(calls) < 6:
            keep = lambda x: x.detach().clone() if isinstance(x, torch.Tensor) else x  # noqa: E731
            r0 = result[0] if isinstance(result, (tuple, list)) else result
            calls.append(([keep(x) for x in a], {n: keep(v) for n, v in k.items()}, r0.detach().clone()))
        return result
    setattr(cls, name, spy)
    stage("train")
    try:
        trainer.train()
    finally:
        setattr(cls, name, scoring)
    res["ref_offload_engaged"] = (int(getattr(ro, "ENGAGED_COUNT", 0) or 0) - e0) if ro is not None else 0
    res["ref_calls_captured"] = len(calls)
    if ref is not None:
        res["ref_devices_after_train"] = sorted({str(p.device) for p in ref.parameters()})
    state = getattr(ref, "_unsloth_ref_offload_state", None) if ref is not None else None
    res["state_installed"] = state is not None
    stage("verify")
    if state is not None and calls:
        # #20668: a load failing after half the parameters must leave every parameter on its host copy.
        try:
            orig_load = state.load

            def half_load():
                for p, h in state.entries[: max(1, len(state.entries) // 2)]:
                    p.data = h.to(state.device, non_blocking = True, copy = True)
                raise RuntimeError("g29 injected load failure")
            state.load = half_load
            a, k, _ = calls[0]
            raised = False
            try:
                with torch.no_grad():
                    scoring(trainer, ref, *a, **k)
            except RuntimeError as e:
                raised = "g29 injected" in str(e)
            finally:
                state.load = orig_load
            res["rollback"] = {"raised": raised, "devices": sorted({str(p.device) for p in ref.parameters()}),
                               "resident_flag": bool(state.resident)}
        except Exception as e:  # noqa: BLE001
            res["rollback"] = {"error": f"{type(e).__name__}: {e}"[:300]}
        state.load()  # resident from here on: the wrapper passes straight through
    if ref is not None and calls:
        with torch.no_grad():
            eq = []
            for a, k, lp in calls:
                r = scoring(trainer, ref, *a, **k)
                r0 = r[0] if isinstance(r, (tuple, list)) else r
                eq.append(bool(torch.equal(r0, lp)))
        res["ref_logps_bitwise_resident"] = eq
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["kl"] = [h.get("kl") for h in logs]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["engaged"] = res["ref_offload_engaged"]


def cell_g29_m1gspo():
    """zoo #3104 on this GPU: grpo_compute_loss (fp32, cuda) vs two fp64 oracles: the k3 KL times the per-token ratio
    (TRL #8664, AFTER) and times the (B, 1) sequence ratio (BEFORE). Sequence level x {dapo, grpo} x 2 seeds must
    match the per-token oracle; token level (unchanged) is recorded for a bitwise base vs head compare.
    Engagement = sequence cases matching the per-token oracle and not the sequence-ratio one."""
    import torch
    versions()
    import unsloth_zoo.rl_replacements as rr
    stage("op")
    lo, hi, beta = 0.2, 0.28, 0.5

    def data(seed, rows = 6, cols = 9):
        g = torch.Generator().manual_seed(seed)
        new = -torch.rand(rows, cols, generator = g, dtype = torch.float64) * 3
        old = new + torch.randn(rows, cols, generator = g, dtype = torch.float64) * 0.3
        ref = new + torch.randn(rows, cols, generator = g, dtype = torch.float64) * 0.3
        mask = (torch.rand(rows, cols, generator = g) > 0.2).long()
        mask[1, 1:] = 0
        mask[2, 0] = 0
        adv = torch.randn(rows, generator = g, dtype = torch.float64)
        return ref, new, old, mask, adv

    def oracle(ref, new, old, mask, adv, level, per_token, loss_type):
        m = mask.double()
        new = new.double().clone().requires_grad_(True)
        lr = torch.where(m > 0, new - old.double(), torch.zeros_like(new))
        tok = lr.exp()
        if level == "sequence":
            lr = ((lr * m).sum(-1) / m.sum(-1).clamp(min = 1)).unsqueeze(-1)
        coef = lr.exp()
        a = adv.double().unsqueeze(1)
        pt = -torch.min(coef * a, coef.clamp(1 - lo, 1 + hi) * a)
        d = torch.where(m > 0, ref.double() - new, torch.zeros_like(new)).clamp(-20, 20)
        kl = (d.exp() - d - 1) * (tok if per_token else coef)
        pt = pt + beta * kl.clamp(-10, 10)
        pt = torch.where(m > 0, pt, torch.zeros_like(pt))
        loss = pt.sum() / m.sum().clamp(min = 1) if loss_type == "dapo" else (pt.sum(-1) / m.sum(-1).clamp(min = 1)).mean()
        loss.backward()
        return float(loss), new.grad

    cases, engaged, losses = {}, 0, []
    for level in ("token", "sequence"):
        for lt in ("dapo", "grpo"):
            for seed in (11, 12):
                ref, new, old, mask, adv = data(seed)
                n = new.float().cuda().requires_grad_(True)
                kw = dict(loss_type = lt, epsilon_low = lo, epsilon_high = hi, max_completion_length = mask.shape[1],
                          num_items_in_batch = mask.sum().cuda(), current_gradient_accumulation_steps = 1,
                          steps_per_generation = 1, num_processes = 1, importance_sampling_level = level,
                          use_vllm = False, use_bias_correction_kl = True)
                out = rr.grpo_compute_loss(ref.float().cuda(), n, old.float().cuda(), None, torch.zeros_like(mask).cuda(),
                                           mask.cuda(), beta, adv.float().cuda(), **kw)[0]
                out.backward()
                l = float(out)
                lp, gp = oracle(ref, new, old, mask, adv, level, True, lt)
                ls, gs = oracle(ref, new, old, mask, adv, level, False, lt)
                gn = n.grad.double().cpu()
                r = {"loss": l, "loss_rel_per_token": abs(l - lp) / max(abs(lp), 1e-30),
                     "loss_rel_seq_ratio": abs(l - ls) / max(abs(ls), 1e-30),
                     "grad_rel_per_token": float((gn - gp).norm() / max(float(gp.norm()), 1e-30)),
                     "grad_rel_seq_ratio": float((gn - gs).norm() / max(float(gs.norm()), 1e-30)),
                     "oracles_differ": abs(lp - ls) / max(abs(lp), 1e-30)}
                cases[f"{level}/{lt}/{seed}"] = r
                losses.append(l)
                if level == "sequence" and r["loss_rel_per_token"] < 1e-5 and r["grad_rel_per_token"] < 1e-4 \
                        and r["loss_rel_seq_ratio"] > 1e-4:
                    engaged += 1
    res["gspo"] = cases
    res["engaged"] = engaged
    finish_losses(losses)
    res["decreasing"] = None


def cell_g29_m1pgpad():
    """zoo #3097 + unsloth #20687: LoRA GRPO without vLLM, beta 0, pad_token = eos_token = <|im_end|>, ~1.2K-token chat
    prompts (each prompt's turn end shares the pad id: zoo's prompt_real_mask), 8 prompts x 4 generations, 2 steps.
    Spy on unsloth.utils.prefix_grouper.build_group_layout (attributes kept, so zoo still sees _unsloth_real_mask):
    calls, layouts, calls carrying real_mask. BEFORE: PrefixGrouper is switched off for these batches."""
    import functools
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel
    import unsloth.utils.prefix_grouper as pg
    versions()
    res["env"] = {"UNSLOTH_GRPO_PREFIX_GROUPER": os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER")}
    stage("load")
    calls = {"n": 0, "layouts": 0, "real_mask_calls": 0, "real_mask_layouts": 0}
    orig = pg.build_group_layout
    res["builder_takes_real_mask"] = bool(getattr(orig, "_unsloth_real_mask", False))

    @functools.wraps(orig)
    def spy(*a, **k):
        out = orig(*a, **k)
        calls["n"] += 1
        calls["layouts"] += int(out is not None)
        if k.get("real_mask") is not None:
            calls["real_mask_calls"] += 1
            calls["real_mask_layouts"] += int(out is not None)
        return out
    pg.build_group_layout = spy
    model, tok = FastLanguageModel.from_pretrained(MODELS["grpo_txt"], max_seq_length = 2048, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 0)
    tt = getattr(tok, "tokenizer", tok)
    tt.pad_token = tt.eos_token
    res["pad_eq_eos"] = [tt.pad_token_id, tt.eos_token_id, tt.pad_token, tt.pad_token_id == tt.eos_token_id]
    body = " ".join(DOCS * 38)
    prompts = [body + f" question {i}?" for i in range(8)]
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": q}]} for q in prompts])

    def reward(completions, **kw):
        return [float(len(str(c))) / 10.0 for c in completions]
    cfg = _cfg(GRPOConfig, output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_" + args.cell),
               per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 8, max_prompt_length = None,
               max_steps = 2, learning_rate = 5e-5, logging_steps = 1, report_to = "none", bf16 = True, seed = 0,
               save_strategy = "no", temperature = 1.0, use_vllm = False, beta = 0.0)
    trainer = GRPOTrainer(model = model, reward_funcs = [reward], args = cfg, train_dataset = ds, processing_class = tt)
    res["trainer_class"] = type(trainer).__name__
    stage("train")
    try:
        trainer.train()
    finally:
        pg.build_group_layout = orig
    res["pg_calls"] = dict(calls)
    res["pg_enabled"] = safe(lambda: bool(pg.prefix_grouper_enabled(trainer.model)))
    res["pg_compile_check_failed"] = safe(lambda: str(__import__("unsloth.utils.prefix_grouper_kernel", fromlist = ["x"]).compile_check_failed()))[:200]
    res["pg_flags"] = {k: str(_find_attr(trainer.model, k))[:160] for k in (
        "_unsloth_prefix_grouper_nograd_disabled", "_unsloth_prefix_grouper_nograd_verified",
        "_unsloth_prefix_grouper_nograd_unsafe", "_unsloth_prefix_grouper_grad_verified",
        "_unsloth_prefix_grouper_grad_unsafe")}
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["grad_norms"] = [h.get("grad_norm") for h in logs]
    res["rewards"] = [h.get("reward") for h in logs]
    finish_losses([float(h["loss"]) for h in logs])
    res["decreasing"] = None
    res["engaged"] = calls["real_mask_layouts"]


CELLS.update({"m1dora": cell_g29_m1dora, "m1dora_nc": cell_g29_m1dora, "m1refoff": cell_g29_m1refoff,
              "m1refoff_off": cell_g29_m1refoff, "m1gspo": cell_g29_m1gspo, "m1pgpad": cell_g29_m1pgpad,
              "m1pgpad_off": cell_g29_m1pgpad})


# ---- gate 29 group N1 (scripts/amdgate29/cells_N1.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 29 diagnostic group N1: zoo #3103 (native CPU stochastic rounding step built with MSVC on Windows). On the
# gfx1151 Windows boxes Visual Studio is found but the DLL fails to link ("LNK1120: 1 unresolved externals"), so
# zoo tests/test_cpu_bf16_stochastic_rounding.py::test_native_step_builds_with_msvc_on_windows fails at head.
#   n1srn  every _windows_commands() line with the full cl / link output, the torch lib directory, and the same
#          build against a CPU-only torch 2.11 wheel in a scratch venv (is the missing symbol ROCm-wheel specific?)
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({"n1srn": "zoo #3103 Windows native SR build diagnostic: full cl / link output on the ROCm torch wheel and on CPU torch 2.11"})


def _n1_run_cmds(native, env, cl, inc_paths, lib_dir, tag):
    import subprocess
    import tempfile
    out = []
    tmp = tempfile.mkdtemp(prefix = "n1srn_" + tag + "_")
    with open(os.path.join(tmp, "sr.cpp"), "w", encoding = "utf-8") as fh:
        fh.write(native._SOURCE)
    for cmd in native._windows_commands():
        cmd = [cl, *cmd[1:]]
        # swap the include / lib paths for the target torch (same flags otherwise)
        cmd = [c for c in cmd if not c.startswith("/I") and not c.startswith("/LIBPATH:")]
        i = cmd.index("/link")
        cmd = cmd[:i] + [f"/I{p}" for p in inc_paths] + cmd[i:i + 1] + [f"/LIBPATH:{lib_dir}"] + cmd[i + 1:]
        r = subprocess.run(cmd, capture_output = True, text = True, errors = "replace", env = env, cwd = tmp, timeout = 600)
        txt = r.stdout + r.stderr
        out.append({"rc": r.returncode, "std": cmd[1], "lnk": [l.strip()[:600] for l in txt.splitlines() if "LNK" in l or "unresolved" in l or "error" in l.lower()][:20],
                    "tail": txt[-3000:]})
        if r.returncode == 0:
            break
    return out


def cell_g29_n1srn():
    import glob
    import shutil
    import subprocess
    import torch
    versions()
    res["engaged"] = 0
    res["losses"], res["finite"] = None, True
    try:
        from unsloth_zoo.cpu import stochastic_rounding_native as native
    except Exception as e:  # noqa: BLE001
        res["module"] = f"absent: {type(e).__name__}: {e}"[:300]
        return
    if not hasattr(native, "_windows_commands") or os.name != "nt":
        res["module"] = "no Windows build path at this state / not Windows"
        return
    env = native._msvc_env()
    res["msvc"] = env is not None
    if env is None:
        return
    path = next((v for k, v in env.items() if k.upper() == "PATH"), None)
    cl = shutil.which("cl", path = path)
    res["cl"] = cl
    ver = subprocess.run([cl], capture_output = True, text = True, errors = "replace", env = env)
    res["cl_version"] = (ver.stdout + ver.stderr).strip().splitlines()[:2]
    from torch.utils import cpp_extension
    lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
    res["torch_libs"] = sorted(os.path.basename(p) for p in glob.glob(os.path.join(lib_dir, "*.lib")))
    res["rocm"] = _n1_run_cmds(native, env, cl, cpp_extension.include_paths(), lib_dir, "rocm")
    res["engaged"] = len(res["rocm"])
    # Same source + commands against a CPU-only torch 2.11 wheel (headers + import libs only, never imported here).
    try:
        venv = os.path.join(os.path.dirname(os.path.abspath(args.out)), "n1srn_cpu_venv")
        if not os.path.isdir(venv):
            subprocess.run([sys.executable, "-m", "venv", venv], check = True, timeout = 300)
        py = os.path.join(venv, "Scripts", "python.exe")
        r = subprocess.run([py, "-m", "pip", "install", "-q", "torch==" + torch.__version__.split("+")[0],
                            "--index-url", "https://download.pytorch.org/whl/cpu"], capture_output = True, text = True,
                           errors = "replace", timeout = 1200)
        res["cpu_pip_rc"] = r.returncode
        q = subprocess.run([py, "-c", "import json, os, torch; from torch.utils import cpp_extension as c; "
                                      "print(json.dumps([torch.__version__, c.include_paths(), os.path.join(os.path.dirname(torch.__file__), 'lib')]))"],
                           capture_output = True, text = True, errors = "replace", timeout = 300)
        import json as _json
        cver, cinc, clib = _json.loads(q.stdout.strip().splitlines()[-1])
        res["cpu_torch"] = cver
        res["cpu"] = _n1_run_cmds(native, env, cl, cinc, clib, "cpu")
    except Exception as e:  # noqa: BLE001
        res["cpu_error"] = f"{type(e).__name__}: {e}"[:600]


CELLS.update({"n1srn": cell_g29_n1srn})


# ---- gate 29 group N2 (scripts/amdgate29/cells_N2.py) ----
# ---------------------------------------------------------------------------------------------------------------
# Gate 29 diagnostic group N2: u2-lnx / g29sr-lnx head-only SIGABRT in a spawned gloo rank of
# tests/test_bf16_stochastic_rounding_ddp_gloo.py[cpu-adamw-float32-route] (and once
# tests/test_bf16_stochastic_rounding_cpu_native.py::test_dtensor_cpu_shards_step_through_zoo). Passes on CPU torch
# and B200 at both arms. This cell runs the two IDs 3 times each in a child pytest with -s and keeps the output.
# ---------------------------------------------------------------------------------------------------------------
MODELS.update({"n2srd": "SIGABRT diagnostic: the two CPU stochastic-rounding gloo IDs x3 in a child pytest -s, output kept"})


def cell_g29_n2srd():
    import subprocess
    import unsloth
    versions()
    res["losses"], res["finite"] = None, True
    root = os.path.dirname(os.path.dirname(os.path.abspath(unsloth.__file__)))
    ids = ["tests/test_bf16_stochastic_rounding_ddp_gloo.py::test_ddp_replicas_stay_synced_with_stochastic_rounding[cpu-adamw-float32-route]",
           "tests/test_bf16_stochastic_rounding_cpu_native.py::test_dtensor_cpu_shards_step_through_zoo"]
    runs = []
    for rep in range(3):
        for t in ids:
            env = dict(os.environ, PYTHONFAULTHANDLER = "1", TORCH_SHOW_CPP_STACKTRACES = "1")
            r = subprocess.run([sys.executable, "-X", "faulthandler", "-m", "pytest", "-x", "-s", "-q", "-p", "no:cacheprovider",
                                "-o", "addopts=", t], cwd = root, env = env, capture_output = True, text = True, errors = "replace", timeout = 900)
            txt = r.stdout + r.stderr
            keys = [l[:400] for l in txt.splitlines() if any(s in l for s in ("abort", "Abort", "terminate", "what()", "Error", "error", "Fatal", "SIG", "Assertion", "File \"", "unsloth"))]
            runs.append({"rep": rep, "id": t.split("::")[-1], "rc": r.returncode, "keys": keys[-60:], "tail": txt[-6000:]})
    res["runs"] = runs
    res["fails"] = sum(1 for r in runs if r["rc"] != 0)
    res["engaged"] = len(runs)


CELLS.update({"n2srd": cell_g29_n2srd})


def main():
    for _k, _v in _G21_ENV.get(args.cell, {}).items():  # gate 21 cells: env before any import
        if _v is None:
            os.environ.pop(_k, None)
        else:
            os.environ[_k] = _v
    if args.cell.endswith("_gk0"):
        os.environ["UNSLOTH_GC_KEEP_LAYERS"] = "0"  # unsloth #19766 opt-out of the default auto planner
    if args.cell in ("lmga", "lmga_off"):
        os.environ["UNSLOTH_OFFLOAD_LAYER_MAJOR"] = "1" if args.cell == "lmga" else "0"  # unsloth #19808 opt-in
    if args.cell == "grpo_sc":
        os.environ["UNSLOTH_GRPO_SCORE_CENTERING"] = "8"  # zoo score centering head size (loss_type reinforce)
        os.environ["UNSLOTH_GRPO_PREFIX_GROUPER"] = "0"  # isolate packing (PrefixGrouper never takes centering rows)
        os.environ.pop("UNSLOTH_GRPO_SEQ_PACKING", None)  # default on
    if args.cell in ("moe_auto", "moeimp"):
        os.environ.pop("UNSLOTH_MOE_BACKEND", None)
    if args.cell == "moe":
        os.environ["UNSLOTH_MOE_BACKEND"] = "grouped_mm"
    if args.cell == "cpp_qwen3":
        os.environ.pop("UNSLOTH_BLOCK_CPP_WRAPPER", None)  # auto: the gate alone decides (unsloth #19623)
        os.environ["UNSLOTH_BLOCK_CPP_WRAPPER_AFTER"] = "0"  # no call-count / steps-left deferral
    if args.cell == "vis_frozen_ks":
        os.environ["UNSLOTH_FROZEN_TOWER_INPUT_GRAD"] = "1"  # unsloth #19568 kill switch (read when the patch is applied at import)
    if args.cell == "rlgen_fold":
        os.environ["UNSLOTH_LORA_FOLD_GENERATE"] = "1"  # unsloth #19175: bf16 fold opt-in
    if args.cell == "rlaux_mixtral":
        # The float64 oracle cannot run torch._grouped_mm (fp32 / bf16 / fp16 only): both the train step and the
        # oracle take the native torch expert loop. #19058 changes only the checkpoint kwargs, not the MoE kernels.
        os.environ["UNSLOTH_MOE_BACKEND"] = "native_torch"
    if args.cell == "dora16_off" or args.cell.endswith("_g64"):
        os.environ["UNSLOTH_DORA_FACTORED_NORM"] = "0"  # unsloth #18515 kill switch (read at import)
    if args.cell == "flm16_a8on":
        os.environ["UNSLOTH_FLAT_ADAMW8BIT"] = "1"  # unsloth #18977 opt-in
    if args.cell == "ls_qwen3_off":
        os.environ["UNSLOTH_FUSED_LABEL_SMOOTHING"] = "0"  # unsloth #18495 kill switch
    if args.cell.endswith("_ef1"):
        os.environ["UNSLOTH_EVAL_EMPTY_CACHE"] = "1"  # unsloth #18494 eval-flush opt-out
    if args.cell.endswith("_sa0"):
        os.environ["UNSLOTH_GC_SAVE_ATTENTION"] = "0"  # zoo #2619 kill switch
    if args.cell.endswith("_px0"):
        os.environ["UNSLOTH_GC_PINNED_EXACT"] = "0"  # zoo #2620 kill switch
    if args.cell.endswith("_gcsave"):
        os.environ["UNSLOTH_GC_SAVE_ATTENTION"] = "1"  # before any import: zoo #2571 reads it at checkpoint time
    if args.cell.endswith("_nbc"):
        os.environ["UNSLOTH_BLOCK_COMPILE"] = "0"  # Gemma2 block compile crashes in Inductor on gfx1151 (both arms)
    if args.cell == "g2nr_flex":
        os.environ["UNSLOTH_BLOCK_COMPILE"] = "0"  # unsloth #18219: eager flex (block compile off)
    if args.cell.endswith("_nc"):
        os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"  # diagnostic twin: same cell, no Unsloth compile
    if args.cell.endswith("_zoff"):
        os.environ["UNSLOTH_GRPO_SKIP_ZERO_ADVANTAGE"] = "0"  # zoo #2577 kill switch
    if args.cell.endswith("_sroff"):
        os.environ["UNSLOTH_BF16_STOCHASTIC_ROUNDING"] = "0"  # unsloth #18192 kill switch
    if args.cell.endswith("_psforce"):  # unsloth #18273: force prefix sharing on every pair batch (verify on)
        os.environ.update(UNSLOTH_DPO_PREFIX_SHARE = "1", UNSLOTH_DPO_PREFIX_SHARE_TOKR = "1.0",
                          UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED = "0", UNSLOTH_DPO_PREFIX_SHARE_VERIFY = "1")
    if args.cell.startswith("lpadx") or args.cell.startswith("lpad_") or args.cell == "dsv4g":
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    if args.cell.endswith("_psoff"):
        os.environ["UNSLOTH_DPO_PREFIX_SHARE"] = "off"  # unsloth #18169 kill switch
    if args.cell in ("grpo_vl", "grpo_vl_dd0"):
        os.environ["UNSLOTH_GRPO_FUSED_WITHOUT_ENTROPY"] = "1"
    if args.cell.startswith("grpo_txt_ts1"):
        os.environ["UNSLOTH_GRPO_TRUNCATED_SUPPORT"] = "1"
    if args.cell.endswith("_kr0"):
        os.environ["UNSLOTH_GRPO_KEPT_SET_RECOMPUTE"] = "0"  # zoo #2595 kill switch
    if args.cell.endswith("_k0") and args.cell.startswith("vlmpack"):
        os.environ["UNSLOTH_VLM_MROPE_PACKING"] = "0"  # unsloth #18388 kill switch
    if args.cell.endswith("_ri0"):
        os.environ["UNSLOTH_QAT_ROUND_INPLACE"] = "0"  # unsloth #18339 kill switch
    if args.cell.endswith("_dd0"):
        os.environ["UNSLOTH_GRPO_IMAGE_DEDUP"] = "0"  # zoo #2590 kill switch
    t0 = time.time()
    if args.cell in ("build", "build_ct", "build_hd512"):
        try:
            {"build": built_llama, "build_ct": build_ct, "build_hd512": build_hd512}[args.cell]()  # before any `import unsloth`: plain transformers classes
            res["stage"], res["ok"] = "done", True
        except Exception as e:  # noqa: BLE001
            res["ok"], res["error"] = False, f"{type(e).__name__}: {e}"[:1500]
        dump()
        return 0
    try:
        if args.cell != "env":
            _t_imp = time.time()
            import unsloth  # noqa: F401  (before transformers / peft / trl)
            res["import_unsloth_s"] = round(time.time() - _t_imp, 2)
            if args.cell == "moeimp":
                res["probe_at_import"] = _moe_globals()
            _hook_gcskip()
        try:
            CELLS[args.cell]()
        finally:
            try:  # W19C A10: engagement of unsloth's Inductor Triton-decomposition fallback (absent at base)
                from unsloth import import_fixes as _uif
                res["triton_eager_vals_fallbacks"] = dict(getattr(_uif, "STATS_TRITON_EAGER_VALS", {"absent": True}))
            except Exception as _e:  # noqa: BLE001
                res["triton_eager_vals_fallbacks"] = repr(_e)[:200]
            try:  # zoo #2617 engagement: Inductor pointwise launch-config autotune flag after unsloth's patch_torch_compile
                import torch._inductor.config as _ic
                res["inductor_flags"] = {"triton.autotune_pointwise": _ic.triton.autotune_pointwise,
                                         "max_autotune_pointwise": _ic.max_autotune_pointwise,
                                         "max_autotune": _ic.max_autotune}
            except Exception as _e:  # noqa: BLE001
                res["inductor_flags"] = repr(_e)[:200]
        safe(_gcskip_final)
        res["dynamo"] = dynamo_counters()
        res["counters"] = res.get("counters") or module_counters()
        res["stage"] = "done"
        res["ok"] = True if args.cell in ("env",) else bool(res.get("finite"))
    except BaseException as e:  # noqa: BLE001
        res["ok"] = False
        res["error"] = f"{type(e).__name__}: {e}"[:1500]
        res["traceback"] = traceback.format_exc()[-4000:]
        try:
            res["dynamo"] = dynamo_counters()
        except Exception:  # noqa: BLE001
            pass
    res["seconds"] = round(time.time() - t0, 1)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
