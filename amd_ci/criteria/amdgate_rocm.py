#!/usr/bin/env python3
"""Criteria: tiny Unsloth training on gfx1151 (Linux / Windows), base vs head of one PR (or an unsloth + zoo pair).

Regression mode. Head is WORSE than base when any of:
  * a training cell finished with finite losses at the base and not at the head;
  * its losses were decreasing at the base and are not at the head;
  * both finished and a per-step loss differs beyond max(RTOL relative, 3 x the base A/A spread);
  * peak allocated memory (process-local) grew past 1.25 x base + 32 MiB;
  * layer gradient checkpointing ran at the base (calls > 0) and not at the head;
  * rl_decode: graphs matched eager after the optimizer step at the base and not at the head;
  * a test id fails / errors at the head that did not at the base (head-only files included).
Gates (non-vacuity): the environment built; every cell of each state imported unsloth and unsloth_zoo from that
state's checkouts and ran on a gfx1151 HIP device; the base flm16 cell trained to a verdict; selected tests ran.
"""
from __future__ import annotations

import os

TITLE = "Tiny Unsloth training (LoRA / QLoRA / vision / MoE grouped_mm + PR cells) on gfx1151, base vs head"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "multi_gpu", "windows"]
RTOL = 2e-2
MEM_RATIO, MEM_SLACK = 1.25, 32.0
TRAIN = ("flm16", "flm16_a8", "flm16_a8on", "ls_qwen3", "ls_qwen3_off", "mgsa_llama", "mgsa_qwen3", "mgsa_llama_sa0", "pk_qwen3", "flm4", "gcmem", "vision", "moe", "gemma4", "gemma4_gcrec", "qwen38", "dsv4", "mllama", "rl_decode", "ctnvfp4",
         "ctmxfp8", "mxfp4probe", "grpo_vl", "dpo_vl", "gcnr_qwen3", "gcdef_qwen3", "gcnr_gemma3", "gcdef_gemma3",
         "lora_noac", "st_minilm", "st_qwen3", "hd512_llama", "hd512_gemma4", "hd512_gemma4_nc", "bclens", "bswap", "dec_whisper", "dec_gemma3n", "dec_mistral", "moeaux_nr", "moeaux_gc_qwen3moe", "moeaux_gc_gptoss", "moesft_qwen3moe", "moesft_gptoss", "gkd", "granite_gc", "plelens", "padmix_qwen3", "padmix_gemma4", "padmix_gemma3", "padmix_gemma3_flex", "padmix_gemma3_flex_ones", "padmix_gemma4_ones", "grpo_txt", "grpo_padeos", "grpo_zadv", "grpo_zadv_zoff", "pfree_llama", "pfree_qwen3", "sftdef_steps", "sftdef_epoch", "dpo_txt", "orpo_txt", "orpo_txt_psoff", "orpo_txt_unwrap", "qwen38_long", "sft_eos", "aol_qwen25vl", "aol_gemma3_unsloth", "aol_gemma3_trl", "aol_qwen25vl_none", "aol_gemma3_none", "cp_ring_kernels", "gkd_proc_qwen35", "gkd_proc_gemma3", "vision_gemma3", "mrope_pack", "seqcls", "tok_save", "fsdp2_io", "fsdp2_gen", "pauto", "tphost", "atree", "grpo_pg", "fp32attn", "warm", "flm16_gcsave", "lpad", "lpadx", "moesft_qwen35moe", "dpo_txt_psforce", "fft16", "fft16_sroff", "grpo_pack", "g2nr_flex", "studiotok", "qvlmoe_aux", "grpo_vl_dd0", "qat_int4", "qat_int8", "qat_int4_ri0", "qat_int8_ri0", "grpo_txt_ts1", "grpo_txt_ts1_kr0", "keptset_scorer", "keptset_scorer_kr0", "vlmpack_parity", "vlmpack_parity_bf16", "vlmpack_parity_k0", "vlmpack_sft", "vlmpack_sft_k0", "vlmpack_pad", "grpo_pg_short", "grpo_pg_long", "grpo_pg_long_kl", "lpadx_gemma2", "lpadx_gemma2_nbc", "fpskip_uns", "fpskip_true", "dsv4g", "rpack_bf16", "rpack_fp32", "f32bf_llama", "f32na_llama", "rlaux_mixtral", "lmhlora_llama", "rlgen", "rlgen_fold", "rlgen_fp16", "gen_llama", "gen_llama_f32", "gen_mistral", "gen_gemma3", "plain_llama", "plain_qwen2", "plain_after", "grpo_padeos_ref", "grpo_padeos_refctl", "gen_llama_mlpbias", "sa8k_q06", "sa8k_q06_r", "sa2k_q06", "cmp_qwen3", "vis_frozen", "vis_frozen_ks", "vis_unfrozen", "aot_q06", "cpp_qwen3", "oom_ce", "qgal", "cthreads", "gcfit", "gcfit_gk0", "flm16_gk0", "loraround", "cputhr", "moe_auto", "rocmgate", "moeimp", "lmga", "lmga_off", "oomprobe", "grpo_sc", "fp8rw", "lmga_auto", "decg", "decg_fm", "int8env", "afit", "afit_off", "afit_auto", "ggufpk", "ggufpk_ref", "nf4gen", "nf4gen_r4", "nf4gen_r8", "srlora", "srlora_off", "mgsa_offl", "mgsa_aoff", "otf_nvfp4", "otf_mxfp4", "int8rec")
# Cells whose numbers the PR changes by design (the CT loader fixes the expert values; RL sampling / the fused GRPO
# route; the probe's numbers are errors, not losses): no per-step loss / memory equality, the rest still applies.
NO_LOSS_EQ = ("grpo_padeos", "grpo_padeos_ref", "rpack_bf16", "rpack_fp32", "vlmpack_parity", "vlmpack_parity_bf16", "vlmpack_parity_k0", "vlmpack_sft", "vlmpack_sft_k0", "keptset_scorer", "keptset_scorer_kr0", "grpo_vl_dd0", "moesft_qwen35moe", "moesft_qwen3moe", "moesft_gptoss", "ctnvfp4", "ctmxfp8", "mxfp4probe", "grpo_vl", "sftdef_epoch", "aol_qwen25vl", "aol_gemma3_unsloth", "aol_gemma3_trl", "aol_qwen25vl_none", "aol_gemma3_none", "sft_eos", "g2nr_flex", "cputhr", "rocmgate", "grpo_sc", "oomprobe", "fp8rw", "afit", "otf_nvfp4", "otf_mxfp4", "int8rec", "ggufpk", "ggufpk_ref", "decg_fm")
ENGAGED = {"flm16_a8on": "flat_engaged", "dpo_txt_psforce": "prefix_share_engaged", "mxfp4probe": "engaged", "grpo_vl": "grpo_fused_engaged", "grpo_vl_dd0": "grpo_fused_engaged", "dpo_vl": "dpo_chunked_engaged"}

# Why a PR's own new path does or does not engage on ROCm; rendered with the table.
NOTES = {
    'g19': "Gate 19 (BEFORE = gate 18 AFTER: unsloth 41e9a14091 + zoo 3dd11fcfc2; AFTER = unsloth a8fb477bf8 + zoo 31fab5c7bd): post-merge sweep, gate 16 to 18 cells kept. Zoo #2849 makes the grouped_mm training probe accept gfx1151 (moe / moe_auto: unsloth_triton at BEFORE, grouped_mm at AFTER, losses within tolerance), and zoo #2864 runs the eager loop for CPU tensors under unsloth_triton (the 31 gate 18 routing replay IDs).",
    'g18': "Gate 18 (BEFORE = gate 17 AFTER: unsloth c479c38bb6 + zoo 07901303dc; AFTER = unsloth 41e9a14091 + zoo 3dd11fcfc2): gate 16 / 17 cells kept. unsloth #19766 plans checkpoint_skip_layers='auto' by default on one GPU: where the head planner keeps layers un-checkpointed (gcskip record), fewer layer checkpoint calls and a higher peak are by design and only the losses are judged; _gk0 cells set UNSLOTH_GC_KEEP_LAYERS=0 (opt-out) and must keep checkpointing. loraround (#19764) measures the LoRA share kept by matmul_lora in the default order (bitwise base vs head) and inside vllm_lora_rounding() (head: within 0.05 of the vLLM-style rollout, order restored after). cputhr (zoo #2839) fakes 32 compute cores at 32 torch threads: head must cap at 16; the real fit must agree when the host has <= 16 cores. moe forces grouped_mm, moe_auto leaves the backend to the zoo (zoo #2840 training probe); losses within tolerance, backends reported. rocmgate (zoo #2841): on a ROCm torch the head must keep the GRPO / score-centering head in its own dtype (no fp32 copy).",
    'g17': "Gate 17 (BEFORE = gate 16 AFTER: unsloth 260c206c57 + zoo dba93c5446; AFTER = unsloth c479c38bb6 + zoo 07901303dc): gate 16 cells unchanged; cpp_qwen3 trains tiny Qwen3 LoRA with block compile, UNSLOTH_BLOCK_CPP_WRAPPER unset and UNSLOTH_BLOCK_CPP_WRAPPER_AFTER=0, so only unsloth #19623's gate decides: 0 C++ wrapper regions on ROCm, losses bitwise. oom_ce injects one OOM into zoo's compiled fused-CE chunk: at BEFORE the probe latches compile off (and resets Dynamo), at AFTER (zoo #2808) the next call runs compiled. qgal runs Q-GaLore 8-bit AdamW (unsloth #19700) on a 2-block MLP in 4 configs: final weights bitwise. cthreads reads compile_threads in a child pinned to 6 CPUs (zoo #2812: host count at BEFORE, 6 at AFTER) and compiles one fwd + bwd there.",
    'g16': "Gate 16 (BEFORE = gate 15 AFTER: unsloth 0d76f9495a + zoo c7761938a6; AFTER = unsloth 260c206c57 + zoo dba93c5446): vis_frozen trains tiny Qwen2.5-VL LoRA on the language layers only; unsloth #19568 drops the frozen vision tower's backward (tower_bwd > 0 at BEFORE, 0 at AFTER), vis_frozen_ks sets the kill switch UNSLOTH_FROZEN_TOWER_INPUT_GRAD=1 (backward back), vis_unfrozen keeps the tower trainable; losses and LoRA grad norms must be bitwise. aot_q06 runs Qwen3-0.6B LoRA compile in a cold then a warm process on one fresh Inductor cache dir; zoo #2802 lets the graph holding the fused LoRA Function use the AOTAutograd cache (bypass at BEFORE, hit at warm AFTER); losses bitwise cold vs warm and base vs head. grpo_txt (HF generate, no vLLM) must be unchanged by #19560 / zoo #2794.",
    'g15': "Gate 15 (BEFORE = gate 14 AFTER: unsloth 31c9556c83 + zoo 641c14e7b3; AFTER = unsloth 0d76f9495a + zoo c7761938a6): sa8k_q06 / sa8k_q06_r train Qwen3-0.6B LoRA at 8192 tokens with UNSLOTH_GC_SAVE_ATTENTION unset; zoo #2778 + unsloth #19508 turn automatic saved attention on for gfx1151 from 8192, so engagement 0/N at BEFORE and N/N at AFTER is expected, losses must be bitwise, and a peak-memory rise of up to 1.5 GB is by design when AFTER engaged. sa2k_q06 (2048 tokens, below the threshold) must be unchanged. cmp_qwen3: single-GPU compile on a non-EP model (unsloth #19556 / #19548): is_big_gpu(0) and losses unchanged. New / edited tests of both repos are copied from AFTER into BEFORE.",
    'g14': "Gate 14 (BEFORE = gate 13 AFTER, AFTER = unsloth 31c9556c83 + zoo 641c14e7b3): grpo_padeos_ref trains tiny Qwen3 GRPO with pad = eos = <|im_end|> (chat prompts whose turn ends share the pad id) at beta 0.04, num_iterations 2, so old / ref logps exist; unsloth #19516 + zoo #2782 lay rows out by the real-token mask there (losses may differ by design, finite + trained judged; logps_prompt_from_mask expected only at AFTER). grpo_padeos_refctl is the same run with the distinct pad <|endoftext|> (unchanged path, loss equality judged). gen_llama_mlpbias: Llama with random nonzero MLP biases through Unsloth generate vs plain transformers (unsloth #19510 prefill bias; tokens expected to differ at BEFORE). New / edited tests of both repos are copied from AFTER into BEFORE.",
    'u19334': "GRPO pad == eos (unsloth #19334 + zoo #2748 as one unit): grpo_padeos trains tiny Qwen3 GRPO with pad_token set to eos_token (prompts left-padded with the eos id, 16-token completions); the PRs change which rows count as EOS-terminated, so losses may differ by design (finite + trained judged, no equality). grpo_txt / grpo_pack (pad != eos) must match base. The PR tests of both repos run at both arms (new files copied from head into base).",
    'u19350': "GRPO distributed guards (unsloth #19350 + zoo #2747 as one unit): the guards engage only under world > 1 / ZeRO-3 / vLLM sleep, which one GPU cannot reach; grpo_txt and flm16 are no-regression cells, the zoo gloo test runs the collective forwards on CPU ranks.",
    'u19318': "Default packing for epoch runs: sftdef_epoch (num_train_epochs=1, packing unset) is the new path (head expected packing resolved on, base off; losses differ by design); sftdef_steps (max_steps) must be unchanged.",
    'u19277': "Expert parallel: EP needs 2+ ranks, unreachable on one GPU; flm16 / flm4 / moe are single-GPU no-regression cells; the EP gloo tests (CPU ranks) run on Linux.",
    'u19175': "Exact LoRA fold in RL rollouts: rlgen / rlgen_fold / rlgen_fp16 run tiny Qwen3 GRPO (2 steps, 160-token rollouts) in bf16 default (fold refused 'bf16'), bf16 with UNSLOTH_LORA_FOLD_GENERATE=1, and fp16 (fold on by default). Decode CUDA graphs are off on ROCm, so the eager 128-token threshold applies at both arms; rollout ids, losses and greedy decode logits must be bitwise base vs head. The PR's test runs at both arms.",
    'u19176': "Skinny linear on L4 + ROCm fallbacks / config isolation: on gfx1151 the ROCm skinny decode kernel (#18874) must engage with the same call count in rollouts and greedy decode (rlgen / rlgen_fold), and decode logits must be bitwise base vs head. The PR's test runs at both arms.",
    'u18610': "DoRA factored norm + Triton cross kernel: the kernel is gated on torch.version.cuda (None on ROCm), so on gfx1151 dora_triton_loaded must be False and the cross term keeps the torch path (with the PR's bit-masked hi / lo split of a float32 adapter). dora16 / dora4 / dora16_lr1 train DoRA at both arms; dora16_lr1_g64 is the fp64-row-norm gold trajectory (identical code at both arms). The PR's test runs at both arms.",
    'z2714': "MoE dequant chunk decision replayed under torch's non-reentrant checkpoint: autograd saved-tensor-hook bookkeeping (device-neutral); the PR's test (fake headroom on cuda:0) runs at both arms; flm16 / moe are the no-regression cells.",
    'z2717': "Chunked CE for a live LoRA lm_head: lmhlora_llama trains LoRA on the 7 projections + lm_head; head_chunked_calls counts zoo's chunked head path (absent at base). The PR's test runs at both arms.",
    'u19079': "Fused LoRA for float32 bases under bf16 autocast: f32bf_llama loads the built tiny Llama in float32 and trains LoRA with SFT bf16 = True; fp32_fused_bf16 counts fast_lora._autocast_master_dtype decisions that returned bfloat16 (absent at base, so base runs PEFT's forward). f32na_llama is the control: float32, no autocast, must stay on PEFT (count 0) and train as the base. HIP tensors report is_cuda, so the autocast device type is cuda on ROCm. The PR's tests run at both arms (new / edited files copied from head into base).",
    'u19086': "Llama / Mistral forward guards (Gemma2 reentrant replay kwargs, logits_to_keep with labels, shift-only fused CE, biased-head decode): device-neutral Python in the forward; flm16 / flm4 (fused CE, GC), dec_mistral (decode) and lpadx_gemma2 (Gemma2 FastLanguageModel) are the no-regression cells; the PR's tests are copied from head into base.",
    'u19109': "FSDP2 native fp16 GradScaler skip with a fused optimizer: world-1 FSDP2 only on this box; the PR's gloo test (CPU process group) and mixed-device GPU test run at both arms; fsdp2_io trains native FSDP2 world 1 on the GPU.",
    'u19111': 'GRPO autotune units / split count / PrefixGrouper token caps (unsloth #19111 + zoo #2711 as one unit): the zoo autotune now reads torch.cuda.mem_get_info + memory_reserved + per-process fraction, which HIP implements; grpo_txt / grpo_pg_long (PrefixGrouper must still build layouts) / grpo_pack train at both arms; the PR tests of both repos run at both arms (copied from head into base).',
    'u19112': "Saved attention fullgraph routing on every build (unsloth #19112 + zoo #2712): the ROCm branch is meant to be unchanged; mgsa_* (16k-token LoRA, GC unsloth, saved attention auto) and flm16 must match base, and the PR's tests of both repos run at both arms.",
    'u19069': "Gemma 3n / 4 reentrant wrapper accepts gradient_checkpointing_kwargs positionally: gemma4 / gemma4_gcrec train tiny Gemma-4 (wrapper installed, keyword call path); the positional call (TRL unwrap_model_for_generation) is covered by the PR's test, copied from head into base.",
    'u19058': "MoE router aux loss under the RL config's reentrant pin: rlaux_mixtral is the GPU port of the PR's CPU test (random tiny Mixtral, Unsloth SFTTrainer, gradient_checkpointing True, aux coef 0.5, fp32, lr 0, one step); router-gate gradient vs a float64 no-GC oracle with and without the aux loss. Base expected closer to the nll-only oracle (aux gradient dropped), head to match the full oracle.",
    'u18973': "Tied embeddings stay tied after add_new_tokens: device-neutral get_peft_model ordering; the PR's test (imports unsloth, so it needs a GPU host) runs at both arms; flm16 is the no-regression cell.",
    "u18271": "MoE VLM wrapper router aux coefficient on TRL 1.18: moesft_qwen35moe trains tiny Qwen3.5-MoE (VLM wrapper, "
              "text-only rows) through Unsloth's SFTTrainer at lr 0 with SFTConfig(router_aux_loss_coef 0.9) and the "
              "checkpoint coefficient left as shipped; step-1 loss vs nll + 0.9 aux (keeps_aux) and vs nll + checkpoint_coef aux. "
              "Base expected to train on the checkpoint coefficient, head on 0.9, config restored after. moesft_qwen3moe "
              "(text MoE, untouched path) is no-regression. The PR's CPU tests are copied from head into the base arm.",
    "u18433": "NF4 dequant cache: the PR's three new test files are copied from head into the base arm (dense-model host "
              "read, autocast on the compiled route, in-place scale invalidation); flm4 (QLoRA NF4) and flm16 (16-bit LoRA, "
              "the dense case the hook no longer installs on) train 5 steps.",
    "u18434": "QAT weight memo guards + re-round after reload: the PR's new tests are copied from head into base; qat_int4 / "
              "qat_int8 train tiny Qwen3 with QAT (torchao) at both states.",
    "u18435": "ROCm packed attention leaves the compiled block when varlen is refused: rpack_bf16 runs tiny Qwen2.5-VL "
              "padding_free packed vs per-document parity in bf16 and counts block_varlen_kwargs results (tuple = varlen in "
              "the compiled block, leave = eager wrapper) and eager-wrapper calls during the packed forward + backward. "
              "rpack_fp32 is the control (fp32 rows keep the route). The PR's new CPU test is copied from head into base.",
    "u18436": "VLM packing guards: the PR's tests (torch<2.6 refusal simulated via transformers' flag; spawn-worker pickling, "
              "which is the native default on Windows) are copied from head into base; vlmpack_pad / vlmpack_sft / "
              "vlmpack_parity train or check the packed path at both states (transformers 5.23, where the gate passes).",
    "u18437": "Gemma2 left-pad training masks: lpadx_gemma2 = tiny Gemma2 LoRA via FastLanguageModel, same rows right vs left "
              "padded; leak = max logit change at the pad positions + first real position when later tokens change (base > 0 "
              "expected on the Gemma2 sliding / global branch, head 0); real-token logits must match base. lpadx (Llama, "
              "shared branch, already fixed by #18272) must stay at leak 0. The PR's tests are copied from head into base.",
    "z2607": "Vision dedup: no rank-local self-check under sharded towers, fp32 duplicate grad sums, drop-path random. The "
             "zoo test file is copied from head into the base arm; grpo_vl / grpo_vl_dd0 train tiny Qwen2.5-VL GRPO with "
             "dedup on / off. ZeRO-3 / multi-rank FSDP2 hang not reachable on one GPU.",
    "u18442": "Frozen-prefix skip under gradient checkpointing: fpskip_uns / fpskip_true = tiny built Llama (4 layers), LoRA on "
              "the top 2 (finetune_last_n_layers=2), GC 'unsloth' / True; step-0 loss and every LoRA grad norm must match base "
              "(rel 1e-2, loss 1e-4), layer_calls_step0 counts frozen layer 0 vs trainable layer 3 forwards (head expected "
              "fewer layer-0 calls), frozen_prefix_stats_delta is the PR's engagement counter. Test copied from head into base.",
    "u18443": "DeepSeek-V4.1 hc_pre keeps only the bf16 stream for backward: dsv4g = tiny DeepSeek-V4.1 LoRA, step-0 logits / "
              "loss / every LoRA grad vs base (loss 1e-4, grad norm rel 1e-2, bitwise equality reported separately) and the "
              "bytes autograd saves during the forward (head expected lower, fp32 share lower); then 5 AdamW steps. The PR's "
              "test is copied from head into base.",
    "u18272": "Left-padded training, pad queries attend only themselves: lpadx = tiny Llama LoRA, same rows padded right and "
              "left with the first real label kept; right-padded loss / grad norm and real-token logits (lse + 8 logits per "
              "real position, both sides) must equal base; leak = max logit change at the pad positions + first real "
              "position when later tokens change (base > 0 when the SDPA mask unmasks the fully masked pad row, head 0). "
              "The PR's tests are copied from head into the base arm.",
    "u18273": "DPO prefix-share verify on a split-GPU model: gfx1151 has one GPU, so the split itself is not reachable (Kaggle "
              "2x T4 covers it). The PR's new test runs here with hidden states on the CPU (one GPU, no device spoof); "
              "dpo_txt_psforce forces prefix sharing (UNSLOTH_DPO_PREFIX_SHARE=1, "
              "TOKR 1.0, MIN_SAVED 0) so the changed verify runs on one device: engaged count and losses must match base.",
    "u17785": "Distributed FSDP2 / TP / PP for Qwen3.8 / DeepSeek-V4.1: multi-GPU paths unreachable on a one-GPU box. "
              "Linux runs with --spoof-devices (device_count 2, wiring only); the PR's gloo tests are CPU. Single-GPU "
              "training is real.",
    "m17817": "Gemma-4 large-head attention kernel: patch_large_head_attention returns False on ROCm "
              "(torch.version.hip gate), so the new kernel never engages here; the gemma4 cell proves Gemma-4 "
              "training is unchanged.",
    "u17826": "DCP cross-version optimizer checkpoint message: CPU-side logic, covered by its test; training cells are "
              "the no-regression check.",
    "p17827_2525": "Qwen3.8 packing / GDN (unsloth) + QSA / fla fp32 (zoo): qwen38 cell trains with packing=True "
                   "(varlen hit counters), fla runs through Triton on ROCm.",
    "u17828": "Decode CUDA graphs are default-off on ROCm (torch.version.hip gate); rl_decode forces them "
              "(UNSLOTH_DECODE_CUDA_GRAPHS=1) and checks graphs see the post-step weights.",
    "p17829_2526": "Block compile on transformers 5.23 + grouped MoE compile: Dynamo graph breaks / recompiles "
                   "recorded per cell; block CUDA graphs are off on ROCm.",
    "u18230": "SFT MoE router aux loss on TRL >= 1.18 (here 1.18.0, where the change engages): moesft_qwen3moe / moesft_gptoss "
              "train a tiny MoE through Unsloth's SFTTrainer at lr 0 with router_aux_loss_coef 0.9 and compare the step-1 loss "
              "with stock TRL (own process, no unsloth) and with an nll / nll + coef * aux oracle on the same batch. Base is "
              "expected to drop the aux loss (equals nll only), head to keep it (equals stock TRL); dense cells must be "
              "unchanged. The PR's CPU test is copied from head into the base arm.",
    "u18219": "Eager flex_attention under non-reentrant checkpointing: g2nr_flex trains tiny Gemma-2 (softcap -> flex) "
              "in fp32 with block compile off and non-reentrant GC; g2_grad_rel = LoRA grads with GC vs the same model with "
              "layer GC off (base defect: large or CheckpointError; head: ~0). fw_bw_graph_calls_under_hooks > 0 proves the "
              "eager flex trace ran inside the checkpoint hooks. The PR's GPU test is copied from head into the base arm.",
    "z2582": "transformers >= 5.23 per-class forward_with_checkpointing re-applied after zoo patches replace a "
             "GradientCheckpointingLayer forward (patch_function, Gemma-4 forced-float32 boundary). gfx1151 trains bf16, so "
             "the Gemma-4 forced-float32 boundary is not installed here; gemma4_gcrec counts decoder MLP forwards per step "
             "(2L = recomputed) with a GC-off control arm (L), and lists GradientCheckpointingLayer classes whose forward is no "
             "longer the 5.23 wrapper after unsloth's bf16 patches. The PR's CPU test is copied from head into base.",
    "z2581": "gpt-oss MXFP4 float32 experts output / residual when training in float16: engages only for fp16 training on "
             "MXFP4 gpt-oss, which no cell here runs (gfx1151 cells train bf16; moeaux_gc_gptoss is a bf16 tiny gpt-oss "
             "without MXFP4), so every cell is no-regression evidence only. The PR's CPU test is copied from head into base.",
    "u17701": "Studio fork veto (host-RAM / Block Swap): studiotok imports Studio's backend from each state's checkout, "
              "records the trainer's num_proc routing with the real host-memory reading (tiny model, so no veto is "
              "expected and the routed num_proc must equal base), the veto on synthetic oversize / Block Swap inputs "
              "(head only; absent at base), sha256 of the tokenized rows by the routed map, in process and via the online "
              "view, then 2 LoRA SFT steps on the routed rows. Rows, routing and losses must match base. On Windows "
              "dataset_map_num_proc returns None (no fork) at both states. The PR's CPU tests are copied from head into base.",
    "z2587_t457": "Qwen3-VL-MoE router logits on transformers 4.57.6 (the defect version): qvlmoe_aux loads tiny Qwen3-VL-MoE "
                  "through Unsloth (compiled), forward with output_router_logits=True (aux_loss finite, router_logits "
                  "attached), then 2 SFT steps at lr 0 with output_router_logits on. Base expected to fail the forward / "
                  "train; head to train. The PR's CPU test is copied from head into base.",
    "z2587_t5": "Qwen3-VL-MoE router logits on transformers 5.x: the new wrapper is a no-op there; qvlmoe_aux and the "
                "standard cells are no-regression evidence. The PR's CPU test is copied from head into base.",
    "u18299": "AsyncGRPO fast_inference decoding during the adapter save: CPU fake-engine tests (vLLM is not installed on "
              "the runners; skips are listed per test). The head's test_async_grpo_fast_inference.py replaces the base copy. "
              "Standard cells are no-regression evidence only (no async GRPO / vLLM decode on gfx1151 here).",
    "u18294": "Pipeline-parallel Gemma-4 per-layer inputs in the source table dtype under forced float32: the PP path needs "
              "2 ranks, covered by the gloo CPU test (2 processes) and the new CPU test (copied from head into base). gfx1151 "
              "cells train bf16 on one GPU, so the gemma4 and standard cells are no-regression evidence only.",
    "u17830": "FastLanguageModel layer GC on transformers 5.23: gc_calls counts the layer checkpoint function "
              "(0 = checkpointing dropped).",
    "z2522": "triton.use_block_ptr gated on Triton having block pointers: env cell records the inductor flag and "
             "whether this Triton has make_block_ptr.",
    "z2523": "Mllama vision layer accepts hidden_states=: mllama cell calls the patched layer both ways on the GPU.",
    "p17848_2529": "compressed-tensors NVFP4 / MXFP8 MoE experts packed for LoRA: ctnvfp4 / ctmxfp8 load a tiny CT "
                   "checkpoint through FastLanguageModel and train LoRA on attention + experts; engagement = packed "
                   "expert parameter types and zoo PACKED_EXPERT_STATS. Base losses differ by design (the fix changes "
                   "the loaded expert values).",
    "z2528": "MXFP4 fused grouped GEMM gated on Triton >= 3.1: mxfp4probe records the gate, availability, and a direct "
             "fwd + bwd against dequantize + matmul on gfx1151.",
    "p17850_2530": "Vision GRPO fused loss (zoo) + chunked VLM DPO head (unsloth): grpo_vl counts fused_linear_grpo_loss "
                   "calls, dpo_vl counts trainer._unsloth_dpo_chunked_calls (the chunked head needs TRL < 0.29, see the "
                   "_trl024 corner). Mllama block CUDA graphs: block CUDA graphs are off on ROCm, so that part does not "
                   "engage here.",
    "p17850_2530_trl024": "The TRL 0.24 / transformers 4.57.6 corner of #17850 + zoo #2530, where DPOTrainer still has "
                          "concatenated_forward and the chunked vision DPO head can engage.",
    "u17857": "Block compile with non-reentrant checkpointing: gcnr_* run LoRA with use_reentrant = False, gcdef_* the "
              "Unsloth default; block modes and every 'block compile failed' message per state.",
    "z2535": "Vanilla LoRA stays in the base dtype without autocast: lora_noac (FastModel bf16, no autocast) records the "
             "LoRA output dtype and that every LoRA tensor gets a non-zero gradient; flm16 / vision are the Trainer paths.",
    "u17858": "Tensor logits_to_keep: its test, plus the plain LoRA SFT cells.",
    "u17859": "FastSentenceTransformer: st_minilm (encoder: lean LoRA, prefetching loader) and st_qwen3 (decoder "
              "embedder; packing needs flash-attn, absent on ROCm, so it stays off) train 5 steps.",
    "u17864": "Block compile drops Inductor's SDPA 8-alignment guard: bclens trains one LoRA step at lengths 37/64/101/72 "
              "with block compile; losses must match base and recompile_logs must not rise.",
    "z2536": "Block swap inside the checkpoint (transformers 5.23): unsloth refuses offload_layers on gfx1151 (unified memory, "
             "see unsloth_offload_refusal), so bswap installs zoo BlockSwap directly: offload 2 vs 0 loss / grads, slot-pool growth.",
    "p17827_2525b": "Re-run at the new heads: #2525 skips the seq_idx GDN conv test on ROCm; qwen38 + GEN cells.",
    "p17871_2537": "Decode CUDA graphs for Whisper / CSM / shared-KV Gemma 3n: off on ROCm (_Cuda.available() needs "
                   "torch.version.hip None); dec_whisper / dec_gemma3n greedy-generate via unsloth_base_fast_generate with the "
                   "default env and UNSLOTH_DECODE_CUDA_GRAPHS=1, tokens must equal base.",
    "u17860": "head_dim 512 attention tiles: the kernel refuses ROCm (lh_patch=False), so hd512_llama / hd512_gemma4 "
              "(Gemma-4-style global_head_dim 512) LoRA steps must train identically at base and head.",
    "u17861": "DDP find_unused default for a LoRA sequence classifier: single-process Qwen3 seq-cls LoRA steps plus the "
              "default the head computes; the new unit test.",
    "u17862": "Tokenizer save under world > 1: its gloo test, plus a single-process LoRA save / reload (loss and tokenizer "
              "round trip).",
    "z2524": "DeepSeek-V4.1 FP4 experts through the fused MXFP4 grouped GEMM: needs an MXFP4 checkpoint and a "
             "native-FP4 GPU; gfx1151 has neither, so the route does not engage here (dsv4 cell trains bf16).",
}
NOTES["g14t"] = NOTES["g14"]
NOTES["g18t"] = NOTES["g18"]
NOTES["g19t"] = NOTES["g19"]
NOTES["g20"] = ("Gate 20 (BEFORE = gate 19 AFTER: unsloth a8fb477bf8 + zoo 31fab5c7bd; AFTER = unsloth 3f4a7e5fc5 + zoo c2b1a436e9): "
                "zoo #2882 moves the grouped_mm probe from import to model load (moeimp: probe globals None right after import at AFTER) and "
                "zoo #2879 makes auto pick unsloth_triton on gfx1151 (moe_auto backend grouped_mm at BEFORE, unsloth_triton at AFTER, by design); "
                "explicit UNSLOTH_MOE_BACKEND=grouped_mm (moe) keeps grouped_mm. The SR DDP file runs 4 times (3 byte-identical copies).")
NOTES["g20t"] = NOTES["g20"]
for _u in ("g21c1", "g21c2", "g21u1", "g21u2", "g21u3", "g21z1", "g21z2", "g21t"):
    NOTES[_u] = ("Gate 21 (BEFORE = gate 20 AFTER: unsloth 3f4a7e5fc5 + zoo c2b1a436e9; AFTER = unsloth 7d692c5761 + zoo 429e00f97f). "
                 "Unit " + _u + " of a split gate (c1 / c2 cells, u1-u3 unsloth tests, z1-z2 zoo tests).")
NOTES["g20z"] = NOTES["g20"]
NOTES["u20ephint"] = "unsloth #19941 follow-up: exception-safe _device_total_bytes in ep_native (Windows CPU-mesh ranks raised Invalid device id)."
NOTES["u20ep"] = "Rerun of tests/test_ep_expert_lists_gloo.py (main version) plus 2 copies, gate 20 BEFORE vs AFTER."
NOTES["u20lmga"] = "Test-only: unsloth main vs main + a fix that keeps tests/test_layer_major_ga.py (module loaded by path) from sizing windows against the host GPU."
NOTES["z20p"] = "Test-only: zoo main vs main + a test fix that keeps the real gfx1151 out of the faked-card matrix in test_moe_backend_pre_sm80_prefers_loop (zoo #2879 leak)."
NOTES["sr19"] = "Gate 19 SR DDP triage: tests/test_bf16_stochastic_rounding_ddp_gloo.py (AFTER-19 version) plus 3 byte-identical copies at both arms."
NOTES["sr19m"] = NOTES["sr19"]


def _norm(p):
    return os.path.normcase(os.path.normpath(str(p or "")))


def _cells(o):
    return (o or {}).get("cells") or {}


def _arch(o):
    for c in _cells(o).values():
        a = (c.get("versions") or {}).get("arch")
        if a:
            return str(a)
    return ""


def _trained(c):
    return bool(c) and c.get("stage") == "done" and c.get("finite") is True


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        env = o.get("env") or {}
        out.append((f"{name} environment built", not env.get("error") and bool((env.get("env") or {}).get("hip")),
                    str(env.get("error") or env.get("env"))[:300]))
        paths = o.get("paths") or {}
        bad = []
        for cname, c in _cells(o).items():
            for mod, key in (("unsloth", "unsloth_file"), ("zoo", "unsloth_zoo_file")):
                f = c.get(key)
                if f and paths.get(mod) and not _norm(f).startswith(_norm(paths[mod])):
                    bad.append(f"{cname}:{mod}={f}")
        files = sorted({str(c.get("unsloth_file")) for c in _cells(o).values() if c.get("unsloth_file")})
        out.append((f"{name} cells imported this state's unsloth + unsloth_zoo", bool(files) and not bad,
                    ("; ".join(bad) or ", ".join(files))[:300] or "no cell imported unsloth"))
        out.append((f"{name} ran on gfx1151 (HIP)", "gfx1151" in _arch(o), _arch(o) or "no device recorded"))
        for key in ("pytest", "pytest_companion"):
            p = o.get(key)
            if p is not None and name == "head":
                n = p.get("n_passed", 0) + p.get("n_failed", 0) + p.get("n_skipped", 0)
                out.append((f"head {key} collected tests", n > 0 or not p.get("selected"),
                            f"selected={p.get('selected')} passed={p.get('n_passed')} failed={p.get('n_failed')} "
                            f"skipped={p.get('n_skipped')} crashed={p.get('crashed_files')}"[:300]))
    hf = (obs.get("head") or {}).get("head_files")
    if hf is not None:
        out.append(("head file overrides applied (local fixes)", bool(hf) and not any(r.get("error") for r in hf),
                    "; ".join(f"{r['repo']}:{r['path']} {r.get('error') or 'ok'}" for r in hf)[:300]))
    hcell = _cells(obs.get("head")).get("flm16_a8on")
    if hcell is not None:  # unsloth #18977: the new fused 8-bit AdamW step must provably run at head
        out.append(("head flm16_a8on ran the fused 8-bit AdamW step", bool(hcell.get("flat_engaged")),
                    f"flat_engaged={hcell.get('flat_engaged')} optimizer={hcell.get('optimizer_class')} {hcell.get('flat_module') or ''}"[:300]))
    hcell = _cells(obs.get("head")).get("f32bf_llama")
    if hcell is not None:  # unsloth #19079: float32 bases under bf16 autocast must take the fused route at head
        out.append(("head f32bf_llama fused LoRA on float32 bases under bf16 autocast",
                    (hcell.get("fp32_fused_bf16") or 0) > 0,
                    f"fp32_fused_bf16={hcell.get('fp32_fused_bf16')} calls={hcell.get('fp32_fused_calls')} "
                    f"hook={hcell.get('fp32_fused_hook')} flagged={hcell.get('bf16_autocast_only_modules')}"[:300]))
    hcell = _cells(obs.get("head")).get("rlaux_mixtral")
    if hcell is not None:  # unsloth #19058: the cell measured the router gradient against the oracle
        out.append(("head rlaux_mixtral compared the router gradient with the fp64 oracle",
                    hcell.get("router_grad_rel_max") is not None and bool(hcell.get("aux_loss_enabled")),
                    f"aux_loss_enabled={hcell.get('aux_loss_enabled')} rel={hcell.get('router_grad_rel_max')} "
                    f"rel_nll_only={hcell.get('router_grad_rel_vs_nll_only_max')} error={str(hcell.get('error'))[:120]}"[:300]))
    hcell = _cells(obs.get("head")).get("lmhlora_llama")
    if hcell is not None:  # zoo #2717: the live LoRA head must be scored chunk by chunk at head
        out.append(("head lmhlora_llama scored the LoRA lm_head chunk by chunk",
                    isinstance(hcell.get("head_chunked_calls"), int) and hcell["head_chunked_calls"] > 0
                    and (hcell.get("lm_head_lora_tensors") or 0) > 0,
                    f"head_chunked_calls={hcell.get('head_chunked_calls')} lm_head_lora_tensors={hcell.get('lm_head_lora_tensors')} "
                    f"error={str(hcell.get('error'))[:120]}"[:300]))
    # Non-vacuity: the base actually trained something, so "no cell got worse" compared real runs. A cell that
    # fails at BOTH states is a finding reported in the table and the verdict text, not a gate.
    trained = sorted(n for n, c in _cells(obs.get("base")).items() if n in TRAIN and _trained(c))
    out.append(("base trained at least one cell (finite losses)", bool(trained), ", ".join(trained) or "none"))
    return out


def _gc_kept(c):
    g = (c or {}).get("gcskip") or {}
    return max([p.get("kept") or 0 for p in g.get("plans") or []] + [x for x in g.get("applies") or [] if isinstance(x, int)] + [0])


def _aa_spread(base, cell):
    a, b = (_cells(base).get(cell) or {}).get("losses"), (_cells(base).get(cell + "@aa") or {}).get("losses")
    if not a or not b or len(a) != len(b):
        return None
    return max(abs(x - y) / max(1.0, abs(x)) for x, y in zip(a, b))


def _loss_tol(base, cell):
    spreads = [s for s in (_aa_spread(base, c) for c in ("flm16", "moe", cell)) if s is not None]
    return max([RTOL] + [3 * s for s in spreads])


def _pyt(o):
    p = (o or {}).get("pytest") or {}
    q = (o or {}).get("pytest_companion") or {}
    fails = set(p.get("failed") or []) | set(p.get("errors") or []) | set(q.get("failed") or []) | set(q.get("errors") or [])
    passed = set(p.get("passed") or []) | set(q.get("passed") or [])
    crashed = set(p.get("crashed_files") or []) | {"companion:" + x for x in (q.get("crashed_files") or [])}
    return passed, fails, crashed


# Gate 21 feature cells (new at AFTER: BEFORE records them absent, so the head is judged on its own).
G21_REFUSE_OK = ("otf_nvfp4", "otf_mxfp4", "int8rec")


def _g21_head(base, head):
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell, h in hc.items():
        b = bc.get(cell) or {}
        if cell in G21_REFUSE_OK:
            if h.get("refused"):
                notes.append(f"{cell}: refused cleanly at head ({str(h.get('refusal'))[:160]})")
            elif not _trained(h):
                worse.append(f"{cell}: head neither trained nor refused cleanly ({str(h.get('error') or h.get('stage'))[:200]})")
            else:
                notes.append(f"{cell}: trained at head, losses {h.get('losses')}")
        if cell == "decg" and _trained(h):
            for k in ("graphs_eq_eager_before", "graphs_eq_eager_after"):
                if b.get(k) and not h.get(k):
                    worse.append(f"decg: {k} at base, not at head ({h.get('rows_differ_before')} / {h.get('rows_differ_after')} rows differ)")
        if cell == "decg_fm" and _trained(h):
            for k in ("default_eq_eager_before", "default_eq_eager_after"):
                if h.get(k) is not True and b.get(k) is not False:
                    worse.append(f"decg_fm: default decode != UNSLOTH_DECODE_GENERIC_GRAPHS=0 at head ({k}; stats {str(h.get('generic_stats_after'))[:160]})")
        if cell == "int8env" and (h.get("versions") or {}).get("hip"):
            if not _trained(h):
                worse.append(f"int8env: head did not train with UNSLOTH_LORA_BASE_INT8=1 ({str(h.get('error') or h.get('stage'))[:200]})")
            elif h.get("int8_engaged") or h.get("int8_run_msg") or not h.get("int8_ignored_msg"):
                worse.append(f"int8env: on ROCm the opt-in was not ignored with a reason (marker {h.get('fp8_lora_marker')}, messages {h.get('int8_messages')})"[:300])
            else:
                notes.append(f"int8env: ignored on ROCm ({str(h.get('int8_messages'))[:160]})")
        if cell == "afit":
            off = hc.get("afit_off") or {}
            if not _trained(h):
                worse.append(f"afit: head did not train ({str(h.get('error') or h.get('stage'))[:200]})")
            else:
                if not h.get("auto_fit_engaged"):
                    notes.append(f"afit: forced in_backward did not engage at head (optimizer {h.get('optimizer_class')}, messages {h.get('auto_fit_messages')})"[:300])
                lh, lo = h.get("losses") or [], off.get("losses") or []
                if lh and len(lh) == len(lo):
                    d = max(abs(x - y) / max(1.0, abs(y)) for x, y in zip(lh, lo))
                    h["_vs_off"] = d
                    if d > 2e-2:
                        worse.append(f"afit: head in-backward losses differ from head afit_off by {d:.3g} ({lh} vs {lo})")
        if cell in ("ggufpk", "ggufpk_ref"):
            if not _trained(h):
                worse.append(f"{cell}: head did not train ({str(h.get('error') or h.get('stage'))[:200]})")
            else:
                if not isinstance(h.get("loss_rel"), (int, float)) or h["loss_rel"] > 1e-3:
                    worse.append(f"{cell}: packed vs dense LoRA loss rel {h.get('loss_rel')} at head")
                if not isinstance(h.get("grad_max_rel"), (int, float)) or h["grad_max_rel"] > 2e-2 or not h.get("grad_keys_equal"):
                    worse.append(f"{cell}: packed vs dense LoRA grads max rel {h.get('grad_max_rel')} (keys equal {h.get('grad_keys_equal')}) at head")
                notes.append(f"{cell}: kernels {h.get('kernels')}, zoo calls {h.get('zoo_calls_total')}")
        if cell in ("nf4gen", "nf4gen_r4", "nf4gen_r8") and _trained(h):
            for n, eq in (h.get("gen_rows_equal") or {}).items():
                if not eq and (b.get("gen_rows_equal") or {}).get(n, True):
                    worse.append(f"{cell}: greedy decode of {n} identical rows differs from 1 row at head")
            for m, r in (h.get("gemv_rows") or {}).items():
                if r.get("error") and not ((b.get("gemv_rows") or {}).get(m) or {}).get("error"):
                    worse.append(f"{cell}: _gemv_rows({m} rows) errors at head: {r['error'][:160]}")
                if isinstance(r.get("max_abs"), (int, float)) and r["max_abs"] > 2e-2 * max(1.0, r.get("ref_max") or 0):
                    worse.append(f"{cell}: _gemv_rows({m} rows) vs dequantized matmul max abs {r['max_abs']} (ref max {r.get('ref_max')})")
    return worse, notes


def _g23_head(base, head):
    """Gate 23 feature cells, judged at the head (BEFORE lacks the feature) plus base-vs-head where both ran."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell, h in hc.items():
        b = bc.get(cell) or {}
        if cell in ("grpo_eot", "grpo_eot_off", "sr_ao8", "sr_ao8_off", "shim_a8", "shim_a8_ref", "qatlm", "ce_vocab", "sr_ao8_direct", "sr_ao8_direct_off"):
            if h.get("refused"):
                notes.append(f"{cell}: not judged at head ({str(h.get('refusal'))[:160]})")
                continue
            if not _trained(h):
                worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
                continue
        if cell == "grpo_eot":
            if not h.get("eot_added"):
                worse.append(f"grpo_eot: <|im_end|> not added to generation_config EOS at head ({h.get('gen_eos_after')}, messages {h.get('eot_messages')})"[:300])
            else:
                notes.append(f"grpo_eot: EOS {h.get('gen_eos_before')} -> {h.get('gen_eos_after')} at head (base {b.get('gen_eos_after')}); mean len {h.get('completion_mean_length')} vs base {b.get('completion_mean_length')}")
        if cell == "grpo_eot_off" and h.get("eot_added"):
            worse.append(f"grpo_eot_off: UNSLOTH_RL_END_OF_TURN_STOP=0 still added the end-of-turn id ({h.get('gen_eos_after')})")
        if cell == "sr_ao8" and h.get("torchao_sr_flag_type") not in (None, "bool", "NoneType"):
            notes.append(f"sr_ao8: HF Trainer built torchao with bf16_stochastic_round of type {h.get('torchao_sr_flag_type')} ({h.get('torchao_sr_flag')}); #20173 only adopts a bool, so SR stays off at both arms (base {b.get('torchao_sr_flag')}); not AMD-specific")
        elif cell == "sr_ao8":
            if h.get("torchao_sr_flag") is not True:
                worse.append(f"sr_ao8: torchao bf16_stochastic_round not set at head ({h.get('torchao_sr_flag')}, optimizer {h.get('optimizer_class')}, marks {h.get('sr_marks')})"[:300])
            else:
                notes.append(f"sr_ao8: torchao SR on at head (base {b.get('torchao_sr_flag')}), frac changed step1 {h.get('frac_changed_step1')} vs base {b.get('frac_changed_step1')}")
        if cell == "sr_ao8_direct":
            if h.get("flag_after") != "True" or not isinstance(h.get("sr_enabled_count"), int) or not h.get("sr_enabled_count"):
                worse.append(f"sr_ao8_direct: enable_bf16_stochastic_rounding did not adopt torchao AdamW8bit at head (count {h.get('sr_enabled_count')}, flag {h.get('flag_after')})")
            elif not all(h.get("cuda_rng_untouched_by_step") or [False]):
                worse.append(f"sr_ao8_direct: the SR step moved the caller's CUDA RNG at head ({h.get('cuda_rng_untouched_by_step')})")
            else:
                off = hc.get("sr_ao8_direct_off") or {}
                notes.append(f"sr_ao8_direct: SR on {h.get('sr_enabled_count')} weights at head (base count {b.get('sr_enabled_count')}, flag {b.get('flag_after')}); frac changed step1 {h.get('frac_changed_step1')} vs off {off.get('frac_changed_step1')}")
        if cell == "sr_ao8_off" and h.get("torchao_sr_flag") is True:
            worse.append("sr_ao8_off: UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 still set torchao bf16_stochastic_round at head")
        if cell == "shim_a8":
            ref = hc.get("shim_a8_ref") or {}
            if not h.get("bnb_is_shim"):
                worse.append("shim_a8: UNSLOTH_BNB_SHIM=1 but bitsandbytes is not the stand-in (new path did not run)")
            elif not h.get("state_uint8"):
                worse.append(f"shim_a8: no uint8 optimizer state at head ({h.get('state_dtypes')}, {h.get('optimizer_class')})"[:300])
            lh, lr = h.get("losses") or [], ref.get("losses") or []
            if lh and len(lh) == len(lr):
                d = max(abs(x - y) / max(1.0, abs(y)) for x, y in zip(lh, lr))
                h["_vs_ref"] = d
                if d > 5e-2:
                    worse.append(f"shim_a8: 8-bit AdamW losses differ from adamw_torch by {d:.3g} at head ({lh} vs {lr})")
                notes.append(f"shim_a8: state {h.get('state_dtypes')} (base {b.get('state_dtypes')}), losses vs fp32 ref max rel {d:.3g}"[:300])
        if cell == "qatlm":
            st = h.get("qat_lora_merged_stats")
            if not isinstance(st, dict) or not st.get("layers"):
                worse.append(f"qatlm: merged QAT-LoRA installed on no layer at head ({st})")
            else:
                notes.append(f"qatlm: merged stats {st}, losses {h.get('losses')}")
        if cell == "ce_vocab":
            if h.get("ce_errors"):
                worse.append(f"ce_vocab: launches failed at head {h.get('ce_errors')}: {str([(h.get('ce') or {}).get(k) for k in h['ce_errors']])[:240]}")
            for k, r in (h.get("ce") or {}).items():
                if "loss_rel" in r and (r["loss_rel"] > 1e-2 or r["grad_max_abs"] > 2e-2 * max(r["grad_ref_max"], 1e-6) + 1e-4):
                    br = ((b.get("ce") or {}).get(k) or {})
                    if not ("loss_rel" in br and br["loss_rel"] >= r["loss_rel"] * 0.9):
                        worse.append(f"ce_vocab {k}: loss rel {r['loss_rel']:.3g}, grad max abs {r['grad_max_abs']:.3g} at head (base {br})"[:300])
            notes.append(f"ce_vocab: max_num_warps {h.get('max_num_warps')} warp size {h.get('warp_size')} worst loss rel {h.get('ce_worst_loss_rel')}")
    return worse, notes


G22_REFUSE_OK = ("nf4shim", "prec_fp8bw", "prec_mxfp8g")


def _g22_head(base, head):
    """Gate 22 feature cells, judged at the head (BEFORE lacks the feature or the cell measures a head contract)."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell, h in hc.items():
        b = bc.get(cell) or {}
        if cell in G22_REFUSE_OK:
            if h.get("refused"):
                notes.append(f"{cell}: refused cleanly at head ({str(h.get('refusal'))[:160]})")
            elif not _trained(h):
                worse.append(f"{cell}: head neither trained nor refused cleanly ({str(h.get('error') or h.get('stage'))[:200]})")
            else:
                notes.append(f"{cell}: trained at head, losses {h.get('losses')}")
        if cell == "nf4shim" and _trained(h) and not h.get("bnb_is_shim"):
            worse.append("nf4shim: UNSLOTH_BNB_SHIM=1 but the imported bitsandbytes is not the stand-in (new path did not run)")
        if cell == "srlora":
            off = hc.get("srlora_off") or {}
            if not _trained(h):
                worse.append(f"srlora: head did not train ({str(h.get('error') or h.get('stage'))[:200]})")
            elif (h.get("trained_non_lora_bf16") or 0) > 0 and not h.get("sr_engaged"):
                worse.append(f"srlora: {h.get('trained_non_lora_bf16')} trained bf16 weights under LoRA, SR not engaged at head (marks {h.get('sr_marks')})")
            elif not (h.get("trained_non_lora_bf16") or 0):
                notes.append(f"srlora: VOID for #20133, no trained bf16 weights under LoRA ({h.get('trained_non_lora')})"[:300])
            else:
                notes.append(f"srlora: SR rounds {h.get('sr_marks')} at head (base {b.get('sr_marks')}); srlora_off marks {off.get('sr_marks')}")
            if _trained(off) and off.get("sr_engaged"):
                worse.append(f"srlora_off: UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 still engaged SR at head ({off.get('sr_marks')})")
        if cell == "mgsa_offl" and _trained(h) and _trained(b):
            hs, bs = h.get("saved_attention_stats") or {}, b.get("saved_attention_stats") or {}
            if isinstance(bs, dict) and isinstance(hs, dict) and (bs.get("offloaded_bytes") or 0) > 0 and not (hs.get("offloaded_bytes") or 0):
                worse.append(f"mgsa_offl: saved attention offloaded at base ({bs}), not at head ({hs})"[:300])
        if cell in ("mgsa_offl", "mgsa_aoff") and _trained(h):
            notes.append(f"{cell}: enabled {h.get('sa_enabled_device')} rocm_kept {h.get('sa_rocm_kept')} pool {h.get('sa_host_pool_bytes')} stats {str(h.get('saved_attention_stats'))[:200]}")
        if cell == "ggufpk_fi":
            if h.get("refused_named"):
                notes.append(f"ggufpk_fi: named refusal at head ({str(h.get('refusal'))[:120]})")
            else:
                worse.append(f"ggufpk_fi: gguf_file + fast_inference not refused with the named message at head ({str(h.get('refusal') or h.get('loaded_class') or h.get('error'))[:200]})")
    return worse, notes


G24A_CELLS = ("srmt", "srmt_off", "osrng", "osrng_off", "osres", "lorabf16", "lorabf16_fp16")


def _g24a_hip(c):
    return bool((c.get("versions") or {}).get("hip"))


def _g24a_head(base, head):
    """Gate 24 group A (optimizer merges), judged at the head; BEFORE lacks every feature (engagement 0 there).
    In-process A/B (`ab`) runs the same synthetic weights + gradients with the new path on and off: a bit difference
    is a regression. Cross-process trained-weight hashes vs the kill twin are notes only (GPU backward atomics)."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G24A_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if not _trained(h):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        eng, beng = h.get("engaged"), b.get("engaged")
        ab = h.get("ab") or {}
        if ab and ab.get("bitwise_equal") is not True:
            worse.append(f"{cell}: in-process A/B (new path on vs off) not bitwise equal at head: "
                         f"{[(r.get('w'), r.get('state'), r.get('error')) for r in ab.get('runs', [])]}"[:300])
        if h.get("probe_unavailable"):
            notes.append(f"{cell}: head printed {h['probe_unavailable'][:2]}"[:300])
        if cell == "srmt":
            if not isinstance(eng, int) or eng <= 0:
                worse.append(f"srmt: multi-tensor SR AdamW never launched at head (launches {eng}, probe {h.get('probe')}, "
                             f"messages {h.get('probe_unavailable')})"[:300])
            else:
                notes.append(f"srmt: {eng} multi-tensor launches at head (base {beng}), probe {(h.get('probe') or {}).get('multi_ok')}, "
                             f"A/B launches {h.get('ab_multi_launches')} bitwise {ab.get('bitwise_equal')}")
            off = hc.get("srmt_off") or {}
            if off.get("weights_hash") and off.get("weights_hash") != h.get("weights_hash"):
                notes.append(f"srmt: trained weights differ from srmt_off across processes ({h.get('weights_hash')} vs {off.get('weights_hash')}); in-process A/B is the bitwise check")
        if cell in ("srmt_off", "osrng_off") and isinstance(eng, int) and eng > 0:
            worse.append(f"{cell}: kill switch set but the new path engaged {eng} times at head")
        if cell == "osrng":
            if isinstance(eng, int) and eng > 0:
                notes.append(f"osrng: {eng} element-range steps at head (base {beng}), A/B {h.get('ab_segmented_steps')} bitwise {ab.get('bitwise_equal')}")
            elif _g24a_hip(h):
                notes.append("osrng: element ranges not engaged on ROCm by design (unsloth/optimizers/state_offload.py "
                             "_ring_tensors returns None when torch.version.hip: the serial path runs, so no ranges); "
                             f"A/B bitwise {ab.get('bitwise_equal')}")
            else:
                worse.append(f"osrng: no element-range step at head on CUDA (segmented {eng}, A/B {h.get('ab_segmented_steps')})")
        if cell == "osres":
            if not isinstance(eng, int) or eng <= 0:
                worse.append(f"osres: UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT=0.25 kept no weight's state on the GPU at head "
                             f"({h.get('counters_sr')}, A/B {h.get('ab_resident_weights')})"[:300])
            else:
                notes.append(f"osres: {eng} weights' state resident at head (base {beng}), A/B {h.get('ab_resident_weights')} bitwise {ab.get('bitwise_equal')}")
        if cell == "lorabf16":
            if not h.get("lora_dtype_accepted") or not isinstance(eng, int) or eng <= 0:
                worse.append(f"lorabf16: lora_dtype = torch.bfloat16 gave no bf16 adapters at head (accepted {h.get('lora_dtype_accepted')}, {h.get('adapter_dtypes')})")
            elif (h.get("sr_covered") or 0) < eng:
                worse.append(f"lorabf16: SR covers {h.get('sr_covered')} of {eng} bf16 adapters at head")
            else:
                notes.append(f"lorabf16: {eng} bf16 adapters, SR covered {h.get('sr_covered')}, fused steps {(h.get('counters_sr') or {}).get('_unsloth_sr_fused_steps')} "
                             f"(base accepted {b.get('lora_dtype_accepted')}, {b.get('adapter_dtypes')})")
        if cell == "lorabf16_fp16":
            if eng != 1:
                worse.append(f"lorabf16_fp16: float16 model did not keep float32 adapters with the reason at head "
                             f"(accepted {h.get('lora_dtype_accepted')}, {h.get('adapter_dtypes')}, message {h.get('kept_fp32_message')})")
            else:
                notes.append(f"lorabf16_fp16: adapters stay {h.get('adapter_dtypes')} on the float16 model at head (base accepted {b.get('lora_dtype_accepted')})")
    return worse, notes


G24B_CELLS = ("decst", "decst_off", "decrc", "decrc_off", "opdf", "opdf_off", "qatf8", "qatf8_off")


def _g24b_head(base, head):
    """Gate 24 group B cells (decode graphs streams #20220, row compaction #20211, OPD fused scoring #20212, fp8 QAT
    STE #20234), judged at the head (BEFORE lacks the features) plus head vs its kill-switch twin."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G24B_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: not judged at head ({str(h.get('refusal'))[:160]})")
            continue
        # qatf8_off is torchao's own fp8 backward: NaN / diverging losses there are the bug #20234 fixes, not a failure.
        ran = (h.get("stage") == "done") if cell == "qatf8_off" else _trained(h)
        if not ran:
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        eng, beng = h.get("engaged"), b.get("engaged")
        off = hc.get(cell + "_off") or {}
        if cell == "decst":
            if not h.get("tokens_eq_eager"):
                worse.append(f"decst: b64 replay after b16 drop + empty_cache differs from eager at head (stats {h.get('stats')})"[:300])
            if not isinstance(eng, int) or eng <= 0:
                worse.append(f"decst: no per-step capture stream claims at head ({h.get('stream_claims')})")
            elif h.get("capture_stream_overlap"):
                worse.append(f"decst: b16 and b64 steps shared {h.get('capture_stream_overlap')} capture stream(s) at head")
            else:
                notes.append(f"decst: claims {eng} at head (base {b.get('stream_claims')}), stream overlap {h.get('capture_stream_overlap')} vs base {b.get('capture_stream_overlap')}, replays {h.get('replays_before_last')} -> {h.get('replays_after_last')}")
            if off and off.get("tokens_hash") is not None and off.get("tokens_hash") != h.get("tokens_hash"):
                worse.append("decst: graphed tokens differ from the UNSLOTH_DECODE_CUDA_GRAPHS=0 twin at head")
        if cell == "decst_off" and not h.get("tokens_eq_eager"):
            worse.append("decst_off: eager generate not reproducible within the cell at head")
        if cell == "decrc":
            if not h.get("tokens_eq_eager"):
                worse.append(f"decrc: graphed decode differs from eager at head ({h.get('rows_differ')} rows, stats {h.get('compaction_stats')})"[:300])
            if h.get("generic_available") is False:
                notes.append(f"decrc: generic decode graphs refused on HIP by design (_generic_decode_graphs.py _Cuda.available / wanted), compactions {eng}; eager tokens equal")
            elif not isinstance(eng, int) or eng <= 0:
                worse.append(f"decrc: no row compaction at head ({h.get('compaction_stats')}, stops {h.get('stop_steps')})"[:300])
            else:
                notes.append(f"decrc: compactions {eng} at head (base {b.get('compaction_stats')})")
            if off and off.get("tokens_hash") is not None and off.get("tokens_hash") != h.get("tokens_hash"):
                worse.append("decrc: tokens differ from the UNSLOTH_DECODE_COMPACT_ROWS=0 twin at head")
        if cell == "decrc_off" and isinstance(eng, int) and eng > 0:
            worse.append(f"decrc_off: UNSLOTH_DECODE_COMPACT_ROWS=0 still compacted ({eng})")
        if cell == "opdf":
            d, scale = h.get("score_max_abs_vs_logits"), h.get("score_mean_abs") or 1.0
            if not h.get("score_finite"):
                worse.append("opdf: hidden-state teacher scores not finite at head")
            if not isinstance(eng, int) or eng <= 0:
                worse.append(f"opdf: hidden-state scoring never ran at head (routes {h.get('routes_end')})")
            else:
                notes.append(f"opdf: hidden-state chunks {eng} at head (base routes {b.get('routes_end')}), max |dlogp| vs logits route {d} (mean |logp| {scale:.3g})")
            if isinstance(d, (int, float)) and d > 5e-2 * max(1.0, scale):
                worse.append(f"opdf: hidden-state scores differ from the logits route by {d:.3g} at head")
        if cell == "opdf_off" and isinstance(eng, int) and eng > 0:
            worse.append(f"opdf_off: UNSLOTH_OPD_FUSED_SCORING=0 still scored from hidden states ({eng})")
        if cell == "qatf8":
            if not isinstance(eng, int) or eng <= 0:
                worse.append(f"qatf8: Unsloth's fp8 STE forward not installed at head ({h.get('ste_forward_installed')}, quantizers {h.get('fp8_quantizers')})")
            elif (h.get("ste_zero_frac") or 0) > 0.05 or (h.get("ste_nan_frac") or 0) > 0:
                worse.append(f"qatf8: STE backward still drops gradients at head (zero {h.get('ste_zero_frac')}, nan {h.get('ste_nan_frac')})")
            else:
                notes.append(f"qatf8: STE on {eng} quantizers at head; input-grad zero frac {h.get('ste_zero_frac')} vs base {b.get('ste_zero_frac')} / off {off.get('ste_zero_frac')}; losses {h.get('losses')}"[:300])
        if cell == "qatf8_off" and isinstance(eng, int) and eng > 0:
            worse.append(f"qatf8_off: UNSLOTH_QAT_FP8_STE=0 still installed the STE ({eng})")
    return worse, notes


G24C_CELLS = ("lmmoe", "lmmoe_off", "lmdrop", "lmdrop_off", "moegc", "moegc_aux", "moeload", "moeload_off", "bshuf", "bshuf_v1",
              "flapr", "flapr_off", "mx4mse", "mx4rtn", "mimal", "mimal_off")


def _g24c_rocm(c):
    return bool((c.get("versions") or {}).get("hip")) or bool(c.get("torch_version_hip"))


def _g24c_head(base, head):
    """Gate 24 group C cells (layer-major for every model, MoE GC / load logger, block swap Huffman codec, fla
    autotune prune, MXFP4 mse, Windows mimalloc), judged at the head plus head-vs-twin and head-vs-base."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    eng = lambda c: c.get("g24_engaged") if isinstance(c.get("g24_engaged"), int) else 0  # noqa: E731
    for cell in G24C_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if not _trained(h):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        if cell in ("lmmoe", "lmdrop"):
            off = hc.get(cell + "_off") or {}
            via = str(h.get("offload_via"))[:120]
            if eng(h) <= 0:
                worse.append(f"{cell}: no layer-major window at head (aborts {h.get('lm_aborts')}, last {str(h.get('lm_last_abort'))[:120]}, ineligible {str(h.get('layer_major_ineligible'))[:160]}, via {via})")
            if _trained(off) and (h.get("losses") != off.get("losses") or h.get("weight_sha") != off.get("weight_sha")):
                worse.append(f"{cell}: layer-major not bitwise the standard step at head (losses {h.get('losses')} vs {off.get('losses')}, sha {h.get('weight_sha')} vs {off.get('weight_sha')})"[:300])
            notes.append(f"{cell}: windows {eng(h)} at head vs base {b.get('lm_windows')} (base ineligible {str(b.get('layer_major_ineligible'))[:100]}); UMA refused offload_layers: {h.get('uma_refused', False)}; via {via}")
        if cell == "moegc":
            if eng(h) <= 0:
                worse.append(f"moegc: the reentrant 'unsloth' checkpoint never ran at head (switched to non-reentrant) ({h.get('unsloth_ckpt_calls')}, non-reentrant installed {h.get('torch_checkpoint_non_reentrant_installed')})")
            notes.append(f"moegc: reentrant checkpoint calls {eng(h)} at head vs {b.get('g24_engaged', b.get('unsloth_ckpt_calls'))} at base; non-reentrant at load head {h.get('torch_checkpoint_non_reentrant_installed')} / base {b.get('torch_checkpoint_non_reentrant_installed')}")
        if cell == "moegc_aux" and not h.get("torch_checkpoint_non_reentrant_installed"):
            worse.append("moegc_aux: output_router_logits True did not install the non-reentrant checkpoint at head")
        if cell == "moeload":
            if eng(h) <= 0 or not h.get("dump_lines"):
                worse.append(f"moeload: no moe_ep2_rank_max_mean / dump at head (keys {h.get('moe_keys')}, dump lines {h.get('dump_lines')})"[:300])
            notes.append(f"moeload: {eng(h)} logged steps with ep keys, {h.get('dump_lines')} dump lines at head vs {eng(b)} / {b.get('dump_lines')} at base")
        if cell == "moeload_off" and h.get("moe_keys"):
            worse.append(f"moeload_off: moe_* keys logged without UNSLOTH_LOG_MOE_LOAD ({h.get('moe_keys')})"[:300])
        if cell in ("bshuf", "bshuf_v1"):
            if h.get("mismatch"):
                worse.append(f"{cell}: block swap region did not round trip on the card at head ({h.get('mismatch')}: {str(h.get('regions'))[:200]})")
            sc = h.get("self_check")
            if cell == "bshuf":
                if eng(h) <= 0:
                    worse.append(f"bshuf: no Huffman region decoded on the card at head (self_check {sc}, huff_broken {h.get('huff_broken')}, regions {str(h.get('regions'))[:200]})"[:300])
                notes.append(f"bshuf: {eng(h)} Huffman regions exact on the card at head (base {eng(b)}); self_check {sc}; "
                             + ", ".join(f"{k} {r.get('kind')} {r.get('ratio')} triton {r.get('use_triton')}" for k, r in (h.get("regions") or {}).items() if isinstance(r, dict))[:240])
            elif eng(h) > 0:
                worse.append(f"bshuf_v1: UNSLOTH_BLOCK_SWAP_CODEC=v1 still produced {eng(h)} Huffman regions at head")
        if cell in ("flapr", "flapr_off"):
            if not h.get("finite"):
                worse.append(f"{cell}: fla kernels not finite at head ({h.get('dqkwg_finite')}, {h.get('gdn_finite')}, {str(h.get('gdn_error'))[:160]})")
            if cell == "flapr":
                if _g24c_rocm(h):
                    if eng(h) != 0:
                        worse.append(f"flapr: the prune dropped {eng(h)} configs on ROCm at head (the PR leaves ROCm untouched)")
                    else:
                        notes.append(f"flapr: ROCm, no config dropped at head (by design: _drop_never_win returns on torch.version.hip); kernels finite; prune calls {(h.get('prune_stats') or {}).get('prune_calls')}")
                elif eng(h) <= 0:
                    worse.append(f"flapr: no never-win config dropped at head on a CUDA card ({h.get('prune_stats')})"[:300])
                else:
                    notes.append(f"flapr: dropped {eng(h)} configs at head vs {eng(b)} at base")
            elif eng(h) != 0:
                worse.append(f"flapr_off: UNSLOTH_FLA_AUTOTUNE_PRUNE=0 still dropped {eng(h)} configs at head")
        if cell == "mx4mse":
            rtn = hc.get("mx4rtn") or {}
            if eng(h) <= 0:
                worse.append(f"mx4mse: mse raised no block exponent at head ({h.get('mxfp4_method')}, fn {h.get('mse_function')})")
            if _trained(rtn) and rtn.get("packed_sha") == h.get("packed_sha"):
                worse.append("mx4mse: packed MXFP4 bytes equal to UNSLOTH_MXFP4_WEIGHT_QUANT=rtn at head")
            notes.append(f"mx4mse: {eng(h)} blocks raised at head (base {eng(b)}); sha mse {h.get('packed_sha')} vs rtn {rtn.get('packed_sha')}; base mse/rtn equal {b.get('packed_sha') == (bc.get('mx4rtn') or {}).get('packed_sha')}")
        if cell == "mx4rtn":
            if eng(h) != 0:
                worse.append(f"mx4rtn: rtn raised {eng(h)} block exponents at head")
            if b.get("packed_sha") and b.get("packed_sha") != h.get("packed_sha"):
                worse.append(f"mx4rtn: rtn bytes differ from BEFORE's ({h.get('packed_sha')} vs {b.get('packed_sha')})")
        if cell in ("mimal", "mimal_off"):
            win = str(h.get("platform")) == "Windows"
            if cell == "mimal" and win and eng(h) != 1:
                worse.append(f"mimal: MIMALLOC_PURGE_DELAY not set by import unsloth on Windows at head ({h.get('mimalloc_purge_delay')})")
            if (cell == "mimal_off" or not win) and eng(h) != 0:
                worse.append(f"{cell}: MIMALLOC_PURGE_DELAY set where it must not be ({h.get('platform')}, {h.get('mimalloc_purge_delay')})")
            if cell == "mimal":
                notes.append(f"mimal: {h.get('platform')}: MIMALLOC_PURGE_DELAY {h.get('mimalloc_purge_delay')} at head vs {b.get('mimalloc_purge_delay')} at base"
                             + ("" if win else " (no-op off Windows by design)"))
    return worse, notes



G25D_CELLS = ("qatdef", "qatdef_base", "qatdist", "qatmoe", "qatmoe_base")


def _g25d_head(base, head):
    """Gate 25 group D cells (merged QAT-LoRA default #20218, base-only export warning #20247, QAT distillation
    #20151, merged QAT-LoRA on MoE expert stacks #20238 + zoo #2992, rounded-stack export #20232 + zoo #2988),
    judged at the head (BEFORE lacks the features) plus head vs its base-only twin."""
    import math
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G25D_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: not judged at head ({str(h.get('refusal'))[:160]})")
            continue
        if not _trained(h):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        eng, beng = h.get("engaged"), b.get("engaged")
        ok_eng = isinstance(eng, int) and eng > 0
        if cell == "qatdef":
            if not ok_eng:
                worse.append(f"qatdef: merged QAT-LoRA is not the default at head (merged layers {h.get('merged_layers')}, stats {h.get('g25d_stats')})"[:300])
            elif h.get("base_only_layers"):
                worse.append(f"qatdef: {h.get('base_only_layers')} layers still base-only under the merged default at head")
            else:
                notes.append(f"qatdef: merged QAT-LoRA by default on {eng} layers at head (base {beng}), {h.get('merged_calls')} calls; losses {h.get('losses')}"[:300])
        if cell == "qatdef_base":
            if h.get("merged_layers"):
                worse.append(f"qatdef_base: UNSLOTH_QAT_LORA_MODE=base still merged {h.get('merged_layers')} layers at head")
            if not ok_eng or not h.get("base_only_warn"):
                worse.append(f"qatdef_base: base-only export warning absent at head (layers {h.get('base_only_layers')}, warn {h.get('base_only_warn')})"[:300])
            else:
                notes.append(f"qatdef_base: base-only export warning on {eng} layers at head (base {b.get('base_only_warn')})"[:300])
        if cell == "qatdist":
            kd = h.get("distill_last_kd")
            if not ok_eng:
                worse.append(f"qatdist: QAT distillation never ran at head (steps {h.get('distill_steps')})")
            elif not isinstance(kd, (int, float)) or not math.isfinite(kd):
                worse.append(f"qatdist: distillation KD not finite at head ({kd})")
            else:
                notes.append(f"qatdist: {eng} distillation steps ({h.get('distill_fused')} fused) at head (base {beng}), last KD {kd:.3g}; losses {h.get('losses')}"[:300])
        if cell in ("qatmoe", "qatmoe_base"):
            key = "vs_q_of_merge" if cell == "qatmoe" else "vs_live_plus_delta"
            exp = h.get("export") or {}
            bad = {n: (d.get("error") or d.get(key)) for n, d in exp.items()
                   if not isinstance(d.get(key), (int, float)) or d.get(key) > 1e-5 or not d.get("finite")}
            if not ok_eng:
                worse.append(f"{cell}: experts export hook never ran at head (hooks {h.get('hooks_present')}, calls {h.get('hook_calls')})"[:300])
            if cell == "qatmoe" and not h.get("merged_stacks"):
                worse.append(f"qatmoe: no merged QAT-LoRA expert stack at head ({h.get('stats_after_train')})"[:300])
            if cell == "qatmoe_base" and h.get("merged_stacks"):
                worse.append(f"qatmoe_base: base-only QAT still merged {h.get('merged_stacks')} stacks at head")
            if not exp or bad:
                worse.append(f"{cell}: exported stacks differ from what training computed at head ({key}: {bad or 'no export'})"[:300])
            elif ok_eng:
                notes.append(f"{cell}: export hook ran {eng}x at head (base {beng}); max |export - trained| {max(d.get(key) for d in exp.values()):.3g}; base arm vs plain merge {[d.get('vs_plain_merge') for d in (b.get('export') or {}).values()]}"[:300])
    return worse, notes


G25E_CELLS = ("shimrows", "shimrows_off", "l8int8", "skinny", "gkdfg", "gkdfg_off", "gcnr")


def _g25e_hip(c):
    v = (c or {}).get("versions") or {}
    return bool(c.get("hip") or v.get("hip") or "gfx" in str(v.get("arch") or ""))


def _g25e_head(base, head):
    """Gate 25 group E cells (bnb stand-in rows #20207, load_in_8bit 'int8' #20095, skinny decode #20243, GKD fast
    generate #20242, GC keep-layers non-reentrant / DDP default #20255), judged at the head (BEFORE lacks the
    features) plus head vs its kill-switch twin; skinny is judged head vs base (ROCm route must not change)."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G25E_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        eng = h.get("engaged")
        off = hc.get(cell + "_off") or {}
        if cell == "l8int8":
            if eng != 1:
                worse.append(f"l8int8: load_in_8bit = 'int8' not resolved to the int8 LoRA base at head ({h.get('int8_resolves')})")
            if _g25e_hip(h) and h.get("true_resolves") == "int8":
                worse.append("l8int8: load_in_8bit = True picked the int8 base on ROCm")
            if h.get("refused"):
                if _g25e_hip(h):
                    notes.append(f"l8int8: 'int8' resolved (engaged {eng}, base {b.get('engaged')}), load refused on ROCm by design ({str(h.get('refusal'))[:160]}); True -> {h.get('true_resolves')}")
                else:
                    worse.append(f"l8int8: refused off ROCm at head ({str(h.get('refusal'))[:200]})")
                continue
            if not _trained(h):
                worse.append(f"l8int8: head did not train ({str(h.get('error') or h.get('stage'))[:240]})")
            else:
                notes.append(f"l8int8: int8 base {h.get('fp8_lora_marker')} trains {h.get('losses')}; True -> {h.get('true_resolves')} ({str(h.get('true_device_reason'))[:100]}); base: {str(b.get('refusal'))[:100]}"[:400])
            continue
        if h.get("refused"):
            notes.append(f"{cell}: not judged at head ({str(h.get('refusal'))[:160]})")
            continue
        if not _trained(h):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        if cell == "shimrows":
            errs = h.get("rows_rel_err") or {}
            bad = {k: v for k, v in errs.items() if not isinstance(v, (int, float)) or v > 2e-2}
            if bad:
                worse.append(f"shimrows: Linear4bit rows output off the dequantized reference at head {bad}")
            if _g25e_hip(h):
                if h.get("shim_rows_flag") is not False or eng:
                    worse.append(f"shimrows: stand-in rows path on ROCm (flag {h.get('shim_rows_flag')}, calls {h.get('stats_end')}); the PR keeps it CUDA only")
                else:
                    notes.append(f"shimrows: off on ROCm by design (utils._SHIM_ROWS needs a CUDA build), calls {h.get('stats_end')}; rows rel err {errs} (base {b.get('rows_rel_err')})")
            elif not isinstance(eng, int) or eng <= 0:
                worse.append(f"shimrows: rows kernels never ran at head (flag {h.get('shim_rows_flag')}, stats {h.get('stats_end')})")
            else:
                notes.append(f"shimrows: rows kernels {h.get('stats_end')} at head (base {b.get('stats_end')}), rel err {errs}")
            if off and off.get("tokens_hash") is not None and off.get("tokens_hash") != h.get("tokens_hash"):
                notes.append("shimrows: batch-4 tokens differ from the UNSLOTH_SHIM_ROWS=0 twin (rows kernel vs dequantize rounding)")
        if cell == "shimrows_off" and isinstance(eng, int) and eng > 0:
            worse.append(f"shimrows_off: UNSLOTH_SHIM_ROWS=0 still took the rows kernels ({h.get('stats_end')})")
        if cell == "skinny":
            if not b:
                notes.append("skinny: no base record, not judged")
                continue
            for k in ("archs", "route_enabled", "supported_here", "direct_sha", "tokens_hash", "calls_end", "direct_calls"):
                if h.get(k) != b.get(k):
                    worse.append(f"skinny: {k} changed base {b.get(k)} -> head {h.get(k)}"[:300])
            fd_h, fd_b = h.get("fake_decisions"), b.get("fake_decisions")
            if not isinstance(fd_h, dict) or not isinstance(fd_b, dict):
                worse.append(f"skinny: faked arch decisions missing ({str(fd_b)[:80]} / {str(fd_h)[:80]})")
            else:
                flips = {k: (fd_b.get(k), fd_h.get(k)) for k in fd_h if fd_h.get(k) != fd_b.get(k)}
                if set(flips) - {"cuda:sm80"}:
                    worse.append(f"skinny: route decision changed outside sm80 {flips}")
                if fd_h.get("cuda:sm80") is not True:
                    worse.append(f"skinny: sm80 not on by default at head ({fd_h.get('cuda:sm80')})")
            if _g25e_hip(h) and h.get("supported_here") and not h.get("calls_end"):
                worse.append("skinny: gfx1151 supported but the skinny route never ran at head")
            notes.append(f"skinny: ROCm route unchanged (supported {h.get('supported_here')}, calls {b.get('calls_end')} -> {h.get('calls_end')}, direct sha / tokens equal); only cuda:sm80 flips")
        if cell == "gkdfg":
            if not isinstance(eng, int) or eng <= 0:
                worse.append(f"gkdfg: no rollout through Unsloth's experimental unwrap at head ({h.get('rollout_contexts')}, {h.get('unwrap_by_module')})"[:300])
            elif h.get("use_cache") is not True:
                worse.append(f"gkdfg: rollouts keep use_cache {h.get('use_cache')} under checkpointing at head")
            else:
                notes.append(f"gkdfg: {eng} of {h.get('rollouts')} rollouts through Unsloth's unwrap, use_cache True (base {b.get('rollout_contexts')}, use_cache {b.get('use_cache')}); losses {h.get('losses')} vs off {off.get('losses')}"[:400])
        if cell == "gkdfg_off" and isinstance(eng, int) and eng > 0:
            worse.append(f"gkdfg_off: UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE=0 still rolled out through Unsloth's unwrap ({eng})")
        if cell == "gcnr":
            d = h.get("decisions") or {}
            if d.get("ddp_default") is not True or d.get("ddp_kill_switch") is not False or d.get("ddp_single_caller") is not False:
                worse.append(f"gcnr: distributed default decision wrong at head {d}")
            if h.get("non_reentrant") is not True or not h.get("layer_bytes"):
                worse.append(f"gcnr: planner did not measure under non-reentrant checkpointing at head (non_reentrant {h.get('non_reentrant')}, layer_bytes {h.get('layer_bytes')})")
            if not (h.get("loss_bitwise") and h.get("grads_bitwise")):
                worse.append(f"gcnr: losses / grads differ from fully checkpointed at head (loss {h.get('loss_bitwise')}, grads {h.get('grads_bitwise')})")
            if not worse or not worse[-1].startswith("gcnr"):
                notes.append(f"gcnr: non-reentrant plan kept {h.get('kept')} (base {b.get('kept')}), bitwise; DDP default {d.get('ddp_default')}, kill switch {d.get('ddp_kill_switch')}")
    return worse, notes


G25F_CELLS = ("bsauto", "bsauto_off", "bsvram", "bsvram_off", "cpusr", "cpusr_off", "cpuld", "lcppui")


def _g25f_head(base, head):
    """Gate 25 group F cells (zoo #2991 auto RAM-tier compression, #2982 VRAM codec, #2993 CPU bf16 SR, #2994 CPU
    lora_dtype, #2996 llama.cpp no-UI retry), judged at the head plus head-vs-twin and head-vs-base."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    eng = lambda c: c.get("engaged") if isinstance(c.get("engaged"), int) else 0  # noqa: E731
    for cell in G25F_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if not _trained(h):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]}; bitwise {h.get('bitwise_vs_noswap')})")
            continue
        if cell == "bsauto":
            if eng(h) <= 0:
                # The switch needs host registration and the Triton decode; without them auto stays raw by design.
                if h.get("can_register") is not True or h.get("triton_decode_available") is not True:
                    notes.append(f"bsauto: auto compression not reachable on this host (can_register {h.get('can_register')}, triton decode {h.get('triton_decode_available')}); raw swap bitwise; last {str(h.get('last'))[:160]}")
                else:
                    worse.append(f"bsauto: auto never encoded the host layers at head (last {str(h.get('last'))[:200]})")
            else:
                notes.append(f"bsauto: {eng(h)} host layers encoded by auto at head (base {eng(b)}, base mode {b.get('compress_mode')}); stall share {h.get('auto_stall_share')}; per step {h.get('per_step_enabled')}; bitwise vs no swap")
        if cell == "bsauto_off" and eng(h) > 0:
            worse.append(f"bsauto_off: UNSLOTH_BLOCK_SWAP_COMPRESS=0 still encoded {eng(h)} layers at head")
        if cell == "bsvram":
            vc = h.get("vram_codec") if isinstance(h.get("vram_codec"), dict) else {}
            if eng(h) <= 0:
                sc = h.get("self_check")
                if h.get("triton_decode_available") is not True or not (isinstance(sc, list) and len(sc) > 1 and sc[1]):
                    notes.append(f"bsvram: VRAM tier refused on this host (no exact Triton decode: available {h.get('triton_decode_available')}, self_check {sc}); host tier used, bitwise")
                else:
                    worse.append(f"bsvram: UNSLOTH_OFFLOAD_VRAM_CODEC=1 kept no layer on the card at head ({str(vc)[:200]})")
            else:
                if not h.get("vram_fetches"):
                    worse.append(f"bsvram: {eng(h)} VRAM-tier layers but no decoded fetch at head ({vc})")
                if (h.get("ram_bytes") or 0) > 0:
                    notes.append(f"bsvram: host RAM bytes {h.get('ram_bytes')} with every swapped layer on the card")
                notes.append(f"bsvram: {eng(h)} layers encoded on the card at head (base {b.get('vram_codec')}), fetches {h.get('vram_fetches')}, stored/raw {vc.get('stored_bytes')}/{vc.get('raw_bytes')}, host RAM {h.get('ram_bytes')}; bitwise vs no swap")
        if cell == "bsvram_off" and eng(h) > 0:
            worse.append(f"bsvram_off: VRAM tier engaged without UNSLOTH_OFFLOAD_VRAM_CODEC ({eng(h)})")
        if cell == "cpusr":
            if eng(h) <= 0:
                worse.append(f"cpusr: CPU bf16 SR never stepped at head (installed {h.get('sr_patch_installed')}, optimizer {h.get('optimizer_class')})")
            elif not h.get("norm_moved"):
                worse.append(f"cpusr: SR stepped {eng(h)} times but no norm weight moved at head")
            notes.append(f"cpusr: SR steps {eng(h)} ({h.get('sr_weights')} weights) at head vs {eng(b)} base; norm moved {h.get('norm_moved')}/{h.get('norm_total')} vs base {b.get('norm_moved')}; device {h.get('model_device')}")
        if cell == "cpusr_off":
            if eng(h) > 0:
                worse.append(f"cpusr_off: UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 still stepped SR ({eng(h)})")
            if h.get("norm_moved"):
                worse.append(f"cpusr_off: round to nearest moved {h.get('norm_moved')} norm weights at head")
        if cell == "cpuld":
            if eng(h) < 3:
                worse.append(f"cpuld: lora_dtype outcomes at head {eng(h)}/3 ({str(h.get('outcomes'))[:220]})")
            notes.append(f"cpuld: {eng(h)}/3 lora_dtype outcomes as intended at head vs {eng(b)} base (base: {str((b.get('outcomes') or {}).get('float32'))[:100]})")
        if cell == "lcppui":
            sc = h.get("scenarios") or {}
            if eng(h) < 2:
                worse.append(f"lcppui: UI asset failure not retried without the UI at head ({str(sc)[:220]})")
            if h.get("compile_retried") or (sc.get("linux_compile") or {}).get("error") is None:
                worse.append(f"lcppui: a compile failure was retried or swallowed at head ({sc.get('linux_compile')})")
            if any((sc.get(k) or {}).get("first_has_no_ui") for k in sc):
                worse.append("lcppui: the first configure already dropped the UI at head (default build must keep it)")
            notes.append(f"lcppui: {eng(h)}/2 UI failures built on the no-UI retry at head vs {eng(b)} base; compile failure retried {h.get('compile_retried')}")
    return worse, notes


G25G_CELLS = ("qatfz", "qatfz_off")


def _g25g_head(base, head):
    """Gate 25 group G (#20251 fused int4 QAT-LoRA residual): on ROCm the head must take the eager fallback
    (fallbacks > 0, 0 kernel calls) with losses bitwise the parent and the UNSLOTH_QAT_LORA_FUSED=0 twin; on CUDA
    the kernel must run with losses bitwise the parent."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    h, b, off = hc.get("qatfz"), bc.get("qatfz") or {}, hc.get("qatfz_off") or {}
    if h is None:
        return worse, notes
    if not _trained(h):
        return [f"qatfz: head did not run ({str(h.get('error') or h.get('stage'))[:240]})"], notes
    hip = bool(((h.get("versions") or {}).get("hip")))
    calls, fb = h.get("fused_calls"), h.get("fused_fallbacks")
    if not isinstance(h.get("fused_stats"), dict):
        worse.append(f"qatfz: fused_stats absent at head ({h.get('fused_stats')})")
    elif hip and (calls or not fb):
        worse.append(f"qatfz: ROCm did not take the eager fallback at head (calls {calls}, fallbacks {fb})")
    elif not hip and not calls:
        worse.append(f"qatfz: the fused kernel never ran at head on CUDA ({h.get('fused_stats')})")
    if b.get("losses") is not None and h.get("losses") != b.get("losses"):
        worse.append(f"qatfz: losses not bitwise the parent ({b.get('losses')} vs {h.get('losses')})"[:300])
    if off.get("losses") is not None and off.get("losses") != h.get("losses"):
        worse.append("qatfz: losses differ from the UNSLOTH_QAT_LORA_FUSED=0 twin")
    if isinstance(off.get("fused_calls"), int) and off.get("fused_calls"):
        worse.append(f"qatfz_off: UNSLOTH_QAT_LORA_FUSED=0 still ran the kernel ({off.get('fused_calls')})")
    if not worse:
        notes.append(f"qatfz: {'ROCm eager fallback' if hip else 'fused kernel'} at head (calls {calls}, fallbacks {fb}, base stats {b.get('fused_stats')}); losses bitwise the parent and the off twin {h.get('losses')}"[:300])
    return worse, notes


G26H_CELLS = ("dpofr", "dpofr_k", "dpofr_c0", "bcpk")


def _g26h_head(base, head):
    """Gate 26 group H (block compile eager bf16 casts #20281, fresh-adapter DPO ref #20260, fast disable_adapter
    #20265, packed replay trial / RoPE marks #20280), judged at the head plus head vs its kill-switch twins."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G26H_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: not judged at head ({str(h.get('refusal'))[:160]})")
            continue
        if cell == "bcpk":
            if h.get("stage") != "done":
                worse.append(f"bcpk: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
                continue
            eng = h.get("engaged")
            if not isinstance(eng, int) or eng <= 0:
                worse.append(f"bcpk: no packed trial recorded at head ({h.get('packed_trials')})")
            if h.get("midrun_frames"):
                worse.append(f"bcpk: {h.get('midrun_frames')} mid-run frame(s) at head (replay {h.get('replay_frames')}, later {h.get('later_frames')}, rope {h.get('rope_frames')})")
            else:
                notes.append(f"bcpk: mid-run frames 0 at head (replay {h.get('replay_frames')}, later {h.get('later_frames')}, rope {h.get('rope_frames')}) vs base {b.get('midrun_frames')} (replay {b.get('replay_frames')}, later {b.get('later_frames')}, rope {b.get('rope_frames')}); packed trials {h.get('packed_trials')} (base {b.get('packed_trials')})")
            continue
        if not _trained(h):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        blk = h.get("block") or {}
        dev = h.get("log2_max_dev")
        if cell == "dpofr":
            if blk.get("emulate_supported") is True and blk.get("emulate_precision_casts") is not True:
                worse.append(f"dpofr: emulate_precision_casts not set at head ({blk})"[:300])
            if not isinstance(dev, (int, float)) or dev > 1e-6:
                worse.append(f"dpofr: fresh-adapter DPO loss is not log 2 at head (max |loss - log 2| {dev}, losses {h.get('losses')}, block {blk.get('block_compiled_classes')})"[:300])
            if h.get("ref_adapter_copy"):
                worse.append(f"dpofr: TRL's \"ref\" adapter copy still made at head ({h.get('adapters_after_init')})")
            if not h.get("fast_disable_calls"):
                worse.append(f"dpofr: fast disable_adapter never ran at head ({h.get('fast_disable_stats')})")
            if not worse:
                notes.append(f"dpofr: max |loss - log 2| {dev} at head vs {b.get('log2_max_dev')} at base; block compiled {blk.get('block_compiled_classes')}, emulate {blk.get('emulate_precision_casts')}; ref copy {h.get('ref_adapter_copy')} (base {b.get('ref_adapter_copy')}); fast disable {h.get('fast_disable_stats')} (base {b.get('fast_disable_stats')})"[:400])
            k = hc.get("dpofr_k") or {}
            if k.get("losses") is not None and k.get("losses") != h.get("losses"):
                worse.append(f"dpofr: losses differ from the ref-copy + slow disable_adapter twin ({h.get('losses')} vs {k.get('losses')})"[:300])
        if cell == "dpofr_k":
            if not h.get("ref_adapter_copy"):
                notes.append(f"dpofr_k: UNSLOTH_DPO_REF_ADAPTER_COPY=1 made no \"ref\" copy at head ({h.get('adapters_after_init')})")
            if h.get("fast_disable_calls"):
                worse.append(f"dpofr_k: UNSLOTH_FAST_DISABLE_ADAPTER=0 still replayed ({h.get('fast_disable_stats')})")
        if cell == "dpofr_c0":
            if blk.get("emulate_precision_casts"):
                worse.append("dpofr_c0: UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS=0 still set emulate_precision_casts")
            notes.append(f"dpofr_c0: casts off at head, max |loss - log 2| {dev}")
    return worse, notes


G26I_CELLS = ("grpozc", "pgwarm", "pgwarm_off", "grpo1row", "cpusrn", "cpusrn_eager")


def _g26i_head(base, head):
    """Gate 26 group I cells (zoo #3005 zero-advantage loss graph, #3006 PrefixGrouper early compile, #3002 one-row
    padded loop, #3001 CPU native SR), judged at the head (BEFORE lacks the features) plus head vs its twin. The
    frame census (frames_after_step1) is judged at the head and reported against BEFORE."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G26I_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: not judged at head ({str(h.get('refusal'))[:160]})")
            continue
        if h.get("stage") != "done" or (h.get("finite") is False):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        eng = h.get("engaged")
        ok_eng = isinstance(eng, int) and eng > 0
        fr, bfr = h.get("frames_after_step1"), b.get("frames_after_step1")
        if cell == "grpozc":
            if not ok_eng:
                worse.append(f"grpozc: all-zero steps still keep one row at head (rows {h.get('rows_kept')})")
            if fr != 0:
                worse.append(f"grpozc: GRPO loss compiled {fr} more frame(s) after step 1 at head (per step {h.get('frames_per_step')})")
            if h.get("offset_frames_after_step1"):
                worse.append(f"grpozc: sliced old-logps offsets recompiled the loss at head ({h.get('offset_frames_per_step')})")
            if b.get("losses") is not None and h.get("losses") is not None:
                d = max(abs(x - y) for x, y in zip(b["losses"], h["losses"]))
                if d > 1e-5:
                    worse.append(f"grpozc: loss values moved vs base by {d:.3g} (extra zero rows must not change it)")
            if not worse or not any(w.startswith("grpozc") for w in worse):
                notes.append(f"grpozc: zero steps keep {h.get('zero_step_rows')} rows at head (base {b.get('zero_step_rows')}); frames after step 1 {fr} vs base {bfr} (per step {h.get('frames_per_step')} vs {b.get('frames_per_step')}); offset recompiles {h.get('offset_frames_after_step1')} vs {b.get('offset_frames_after_step1')}")
        if cell == "pgwarm":
            if not ok_eng:
                worse.append(f"pgwarm: no early PrefixGrouper forward at head (block has warm-up {h.get('block_has_warmup')}, calls {h.get('pg_calls')})"[:300])
            elif fr != 0:
                worse.append(f"pgwarm: the later PrefixGrouper forward still compiled {fr} frame(s) at head")
            else:
                notes.append(f"pgwarm: {eng} no-grad warm forward on step 1 at head (base 0); frames at the later first use {fr} vs base {bfr}; grad-mode recompile {h.get('grad_forward_frames')} at head (also at base: {b.get('grad_forward_frames')})")
        if cell == "pgwarm_off" and ok_eng:
            worse.append(f"pgwarm_off: UNSLOTH_GRPO_PREFIX_GROUPER_WARMUP=0 still warmed ({eng})")
        if cell == "grpo1row":
            if not ok_eng:
                worse.append(f"grpo1row: a one-row batch after trusted packing did not stay padded at head (paths {h.get('paths')})")
            elif fr != 0:
                worse.append(f"grpo1row: the one-row step compiled {fr} frame(s) at head")
            else:
                notes.append(f"grpo1row: paths {h.get('paths')} at head vs base {b.get('paths')}; one-row step frames {fr} vs base {bfr}")
        if cell == "cpusrn":
            tw = hc.get("cpusrn_eager") or {}
            if h.get("native_available") and not ok_eng:
                worse.append(f"cpusrn: native SR available but never called at head ({h.get('native_calls')})")
            elif not h.get("native_available"):
                notes.append(f"cpusrn: native SR build not available on this host at head (eager path, {h.get('native_module')}); weights sha {h.get('weight_sha')}")
            if tw.get("weight_sha") and h.get("weight_sha") != tw.get("weight_sha"):
                worse.append("cpusrn: native weights differ from the UNSLOTH_CPU_SR_NATIVE=0 twin (not bit-identical)")
            if b.get("weight_sha") and h.get("weight_sha") != b.get("weight_sha"):
                worse.append("cpusrn: weights differ from BEFORE's eager SR (not bit-identical)")
            if ok_eng and not [w for w in worse if w.startswith("cpusrn")]:
                notes.append(f"cpusrn: {eng} native SR calls over {h.get('sr_steps')} steps at head (base 0); weights bitwise the eager twin and BEFORE")
        if cell == "cpusrn_eager" and ok_eng:
            worse.append(f"cpusrn_eager: UNSLOTH_CPU_SR_NATIVE=0 still ran the native pass ({eng})")
    return worse, notes


G27J1_CELLS = ("ktofr", "ktofr_c0", "grpokl0", "grpokl0_c0", "dposm", "grpoent", "rmbatch", "rmbatch_off")


def _g27j1_maxdiff(a, b):
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
        return None
    out = 0.0
    for x, y in zip(a, b):
        if isinstance(x, list) or isinstance(y, list):
            d = _g27j1_maxdiff(x, y)
            if d is None:
                return None
            out = max(out, d)
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
            out = max(out, abs(float(x) - float(y)))
        elif x != y:
            return None
    return out


def _g27j1_head(base, head):
    """Gate 27 group J1 (RL): #20281 follow-ups (fresh-adapter KTO = 0.5, GRPO KL = 0; both arms carry #20281, so
    judged at the head and against the base), #20287 DPO sigmoid label_smoothing warning, #20288 + zoo #3008 GRPO
    entropy metric, #20308 length-sorted reward-model micro-batches (head vs its off twin)."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G27J1_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: not judged at head ({str(h.get('refusal'))[:160]})")
            continue
        if not _trained(h):
            if _trained(b):
                worse.append(f"{cell}: trained at base, not at head ({str(h.get('error') or h.get('stage'))[:240]})")
            else:
                notes.append(f"{cell}: did not run at either arm ({str(h.get('error') or h.get('stage'))[:200]})")
            continue
        blk = h.get("block") or {}
        if cell in ("ktofr", "grpokl0"):
            key, tol = ("half_max_dev", 1e-6) if cell == "ktofr" else ("kl_max_abs", 1e-6)
            dev, bdev = h.get(key), b.get(key)
            if blk.get("emulate_supported") is True and blk.get("emulate_precision_casts") is not True:
                worse.append(f"{cell}: emulate_precision_casts not set at head ({blk})"[:300])
            if not isinstance(dev, (int, float)) or dev > tol:
                if isinstance(bdev, (int, float)) and bdev <= tol:
                    worse.append(f"{cell}: fresh-adapter {key} {dev} at head > {tol} (base {bdev}; losses {h.get('losses')}, kl {h.get('kl')})"[:300])
                else:
                    notes.append(f"{cell}: {key} {dev} at head, {bdev} at base (both above {tol}: unchanged)")
            else:
                notes.append(f"{cell}: {key} {dev} at head vs {bdev} at base; block compiled {blk.get('block_compiled_classes')}, emulate {blk.get('emulate_precision_casts')}")
            c0 = hc.get(cell + "_c0") or {}
            if _trained(c0):
                notes.append(f"{cell}_c0: casts off at head, {key} {c0.get(key)} (emulate {(c0.get('block') or {}).get('emulate_precision_casts')})")
            continue
        if cell in ("ktofr_c0", "grpokl0_c0"):
            if blk.get("emulate_precision_casts"):
                worse.append(f"{cell}: UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS=0 still set emulate_precision_casts")
            continue
        if cell == "dposm":
            if h.get("warn_count") != 1:
                worse.append(f"dposm: {h.get('warn_count')} label_smoothing warning(s) at head over 2 trainers, want exactly 1 (base {b.get('warn_count')}, helper {h.get('warn_helper')})")
            if _trained(b) and b.get("losses") != h.get("losses"):
                worse.append(f"dposm: losses not bitwise base vs head ({b.get('losses')} vs {h.get('losses')})"[:300])
            if not worse or not any(w.startswith("dposm") for w in worse):
                notes.append(f"dposm: warnings {h.get('warn_count')} at head vs {b.get('warn_count')} at base; losses bitwise {b.get('losses') == h.get('losses')}")
            continue
        if cell == "grpoent":
            n = len(h.get("losses") or [])
            if h.get("engaged") != n or not n:
                worse.append(f"grpoent: entropy metric logged on {h.get('engaged')} of {n} steps at head ({h.get('entropy')}; base {b.get('entropy')})"[:300])
            d = _g27j1_maxdiff(b.get("losses"), h.get("losses")) if _trained(b) else 0.0
            if d is None or d > 1e-6:
                worse.append(f"grpoent: losses differ base vs head by {d} ({b.get('losses')} vs {h.get('losses')})"[:300])
            if not any(w.startswith("grpoent") for w in worse):
                notes.append(f"grpoent: entropy {h.get('entropy')} at head vs {b.get('entropy')} at base; loss diff {d}")
            continue
        if cell == "rmbatch":
            off = hc.get("rmbatch_off") or {}
            if not h.get("wrapped") or not h.get("engaged"):
                worse.append(f"rmbatch: length-sorted reward scoring did not run at head (wrapped {h.get('wrapped')}, counts {h.get('counts')}; base {b.get('counts')})")
            if _trained(off):
                if off.get("engaged"):
                    worse.append(f"rmbatch_off: UNSLOTH_REWARD_MODEL_BATCH_TOKENS=0 still chunked ({off.get('counts')})")
                d = _g27j1_maxdiff(h.get("scores"), off.get("scores"))
                if d is None or d > 1e-4:
                    worse.append(f"rmbatch: reward scores differ from the off twin by {d} (shapes {h.get('score_shapes')} vs {off.get('score_shapes')})"[:300])
                dl = _g27j1_maxdiff(h.get("losses"), off.get("losses"))
                if dl is None or dl > 1e-5:
                    worse.append(f"rmbatch: losses differ from the off twin by {dl} ({h.get('losses')} vs {off.get('losses')})"[:300])
                if not any(w.startswith("rmbatch") for w in worse):
                    notes.append(f"rmbatch: {h.get('counts')} at head (base {b.get('counts')}); scores vs off twin max diff {d}, losses {dl}")
            else:
                worse.append(f"rmbatch: no off twin at head to compare ({str(off.get('error') or off.get('stage'))[:160]})")
            continue
    return worse, notes


G27J2_CELLS = ("rocmg", "rmsso", "gcplan", "srcpu")
# What #20296's gates must decide on a ROCm torch (they only differ from BEFORE on a +rocm build with hip unset).
_G27J2_ROCM = {"kernels.utils._SHIM_ROWS": False, "kernels.utils.norm_num_warps(arch table)": 4, "kernels.utils._gemv_rows_cap": 1,
               "adam8bit_blockwise._EXACT": False, "nf4_gemm_rows_supported": False, "qat_int4.supported": False,
               "onthefly._int8_auto_device_reason": "not an NVIDIA GPU", "bnb_shim.optim._bf16_triton_ok": True,
               "generic_decode_graphs._Cuda.available": False, "parallel_capabilities._sm(model)": None}


def _g27j2_head(base, head):
    """Gate 27 group J2 (unsloth #20296 ROCm gates + RMSNorm save-output guard, #20298 GC margin / re-plan,
    #20303 CPU-resident bf16 SR step), judged at the head plus head vs base."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G27J2_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: not judged at head ({str(h.get('refusal'))[:160]})")
            continue
        if h.get("stage") != "done" or not h.get("finite"):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        if cell == "rocmg":
            hg, bg = h.get("gates") or {}, b.get("gates") or {}
            rocm = h.get("is_rocm_torch") is True
            if h.get("gate_errors"):
                worse.append(f"rocmg: gate reads raised at head {h.get('gate_errors')}")
            if rocm:
                bad = {k: hg.get(k) for k, v in _G27J2_ROCM.items() if k in hg and hg.get(k) != v}
                if bad:
                    worse.append(f"rocmg: ROCm head takes a CUDA-only route {bad}"[:300])
            if h.get("version_hip"):
                diff = {k: (bg.get(k), hg.get(k)) for k in hg if k in bg and bg.get(k) != hg.get(k)}
                if diff:
                    worse.append(f"rocmg: gate decisions changed base -> head with torch.version.hip set {diff}"[:300])
            if not [w for w in worse if w.startswith("rocmg")]:
                notes.append(f"rocmg: hip {h.get('version_hip')}, is_rocm_torch {h.get('is_rocm_torch')}; {len(hg)} gates, base == head where both read ({sum(1 for k in hg if k in bg)})")
        if cell == "rmsso":
            g, gb = h.get("guard") or {}, b.get("guard") or {}
            if g.get("version_bumped") is False and g.get("after_step") is not False:
                worse.append(f"rmsso: save-output guard kept its stale True after an optimizer step at head ({g})"[:300])
            if not h.get("save_output_flag"):
                worse.append("rmsso: UNSLOTH_RMSNORM_SAVE_OUTPUT=1 did not set _SAVE_OUTPUT at head")
            st, sb = h.get("save_output_stats") or {}, b.get("save_output_stats") or {}
            if not st.get("true"):
                worse.append(f"rmsso: RMSNorm never saved its output in training at head ({st})")
            if b.get("losses") and h.get("losses") != b.get("losses") and st.get("true") == sb.get("true"):
                worse.append(f"rmsso: losses not bitwise base vs head with the same save-output decisions ({b.get('losses')} vs {h.get('losses')})"[:300])
            if not [w for w in worse if w.startswith("rmsso")]:
                notes.append(f"rmsso: guard after the step {g.get('after_step')} at head vs {gb.get('after_step')} at base; saved-output norms {st} (base {sb}); losses bitwise base")
        if cell == "gcplan":
            fit = h.get("fit") or {}
            margins = [m for m in (h.get("sizing_margin") or []) if m is not None]
            if h.get("fit_to_peak") != "present" or not fit.get("calls"):
                worse.append(f"gcplan: _fit_to_peak absent / never called at head ({h.get('fit_to_peak')}, {fit})")
            if not margins or any(m != h.get("expected_margin") for m in margins):
                worse.append(f"gcplan: planner margin {margins} at head, want max(MARGIN, total // 20) = {h.get('expected_margin')}")
            if not [w for w in worse if w.startswith("gcplan")]:
                notes.append(f"gcplan: margin {margins} (card {h.get('card_total')}), _fit_to_peak {fit.get('calls')} calls, re-plans {fit.get('replans')}; planned {h.get('planned')} kept {h.get('kept')} vs base {b.get('planned')} / {b.get('kept')}; base margin {b.get('sizing_margin')}"[:400])
        if cell == "srcpu":
            if not h.get("engaged"):
                worse.append(f"srcpu: CPU SR step never ran at head ({(h.get('runs') or {}).get('unsloth', {}).get('counters')})"[:300])
            if h.get("native_available") is True and not h.get("native_weights"):
                worse.append("srcpu: native CPU SR available but the eager step ran at head")
            if not h.get("eq_zoo"):
                worse.append("srcpu: bf16 weights differ from zoo's enable_cpu_bf16_stochastic_rounding reference at head")
            if not h.get("eq_eager_twin"):
                worse.append("srcpu: native weights differ from the UNSLOTH_CPU_SR_NATIVE=0 twin at head")
            if h.get("native_weights") and not h.get("eager_twin_eager_weights"):
                worse.append("srcpu: UNSLOTH_CPU_SR_NATIVE=0 twin did not take the eager step")
            if not [w for w in worse if w.startswith("srcpu")]:
                notes.append(f"srcpu: native {h.get('native_weights')} / eager {h.get('eager_weights')} weight steps at head (native available {h.get('native_available')}), bitwise zoo + eager twin; base engaged {b.get('engaged')}, base eq zoo {b.get('eq_zoo')}")
    return worse, notes


G27K_CELLS = ("zceign0", "zgnorm", "zroutes")


def _g27k_head(base, head):
    """Gate 27 group K (zoo #3013 zero-items custom ignore_index CE, #3012 public get_total_norm patch, #3009 /
    #3010 / #3015 / #3016 route decisions), judged at the head; shared route decisions must equal BEFORE."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G27K_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: not judged at head ({str(h.get('refusal'))[:160]})")
            continue
        if h.get("stage") != "done" or h.get("finite") is not True:
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        if cell == "zceign0":
            cases = h.get("cases") or {}
            bad = {k: v for k, v in cases.items() if not v.get("zero")}
            if len(cases) != 2 or bad:
                worse.append(f"zceign0: all-ignored custom ignore_index window is not loss 0 / zero grads at head {bad or cases}"[:300])
            d = h.get("nonzero_abs_diff")
            if not isinstance(d, (int, float)) or d > 1e-4 * max(1.0, abs(h.get("nonzero_ref") or 0.0)):
                worse.append(f"zceign0: nonzero window differs from F.cross_entropy by {d} at head")
            if "unsloth_zoo" not in str(h.get("loss_fn")):
                worse.append(f"zceign0: ForCausalLM loss is not the zoo's at head ({h.get('loss_fn')})")
            if b.get("nonzero_loss") is not None and b.get("nonzero_loss") != h.get("nonzero_loss"):
                worse.append(f"zceign0: nonzero window loss moved base {b.get('nonzero_loss')} vs head {h.get('nonzero_loss')}")
            if not any(w.startswith("zceign0") for w in worse):
                hz = {k: v.get("loss") for k, v in cases.items()}
                bz = {k: v.get("loss") for k, v in (b.get("cases") or {}).items()}
                notes.append(f"zceign0: zero windows at head {hz} vs base {bz}; nonzero window equal to base")
        if cell == "zgnorm":
            ep = h.get("entry_points") or {}
            pub, clip = ep.get("public") or {}, ep.get("clip_grad_norm_") or {}
            if not h.get("public_is_zoo") or not pub.get("rowwise_calls"):
                worse.append(f"zgnorm: torch.nn.utils.get_total_norm is not the zoo's row-wise norm at head ({pub})")
            if not clip.get("rowwise_calls"):
                worse.append(f"zgnorm: clip_grad_norm_ no longer reaches the zoo norm at head ({clip})")
            for k, d in ep.items():
                e = d.get("rel_err_vs_fp64")
                if not isinstance(e, (int, float)) or e > 1e-6:
                    worse.append(f"zgnorm: {k} norm off the float64 reference by {e} at head")
            bclip = ((b.get("entry_points") or {}).get("clip_grad_norm_") or {}).get("norm")
            if bclip is not None and bclip != clip.get("norm"):
                worse.append(f"zgnorm: clip_grad_norm_ value moved base {bclip} vs head {clip.get('norm')}")
            if not any(w.startswith("zgnorm") for w in worse):
                bp = (b.get("entry_points") or {}).get("public") or {}
                notes.append(f"zgnorm: public get_total_norm row-wise calls {pub.get('rowwise_calls')} at head (base {bp.get('rowwise_calls')}), rel err {pub.get('rel_err_vs_fp64'):.3g} (base {bp.get('rel_err_vs_fp64')}); clip_grad_norm_ bitwise base")
        if cell == "zroutes":
            hr, br = h.get("routes") or {}, b.get("routes") or {}
            for k in ("rocm_prefers_unsloth_triton", "unsloth_triton_beats_loop", "backend", "triton_rows", "triton_capability"):
                if br and br.get(k) != hr.get(k):
                    worse.append(f"zroutes: {k} {br.get(k)} at base, {hr.get(k)} at head")
            hg, bg = hr.get("gguf") or {}, br.get("gguf") or {}
            if bg and bg.get("fused_max_rows") != hg.get("fused_max_rows"):
                worse.append(f"zroutes: GGUF fused row caps {bg.get('fused_max_rows')} at base, {hg.get('fused_max_rows')} at head")
            if (h.get("versions") or {}).get("hip"):
                if hg.get("fma_dot") is not False:
                    worse.append(f"zroutes: GGUF takes the pre-sm80 FMA route on ROCm at head ({hg.get('fma_dot')})")
                if (hr.get("vllm_nf4") or {}).get("route") != "None":
                    worse.append(f"zroutes: vLLM NF4 route on ROCm at head is {(hr.get('vllm_nf4') or {}).get('route')} (A100 only)")
                if not h.get("engaged"):
                    worse.append(f"zroutes: _moe_home_index never read on ROCm at head ({hr.get('home_index')})")
            if hr.get("home_index") not in (0, "absent"):
                worse.append(f"zroutes: home index {hr.get('home_index')} on a one-card host")
            if not any(w.startswith("zroutes") for w in worse):
                notes.append(f"zroutes: backend {hr.get('backend')} (base {br.get('backend')}), prefers unsloth_triton {hr.get('rocm_prefers_unsloth_triton')}, home index reads {hr.get('home_index_calls')} (base {br.get('home_index_calls')}), triton rows {hr.get('triton_rows')}, sm75 LoRA table {hr.get('sm75_lora_table')} (base {br.get('sm75_lora_table')}, CUDA-only), GGUF fma {hg.get('fma_dot')} rows {hg.get('fused_max_rows')}, vLLM NF4 route {(hr.get('vllm_nf4') or {}).get('route')}"[:500])
    return worse, notes


G28L1_CELLS = ("l1mbs", "l1mbs_off", "l1jsdk", "l1qdk", "l1qdoff", "l1cpus", "l1cpus_off")


def _g28l1_head(base, head):
    """Gate 28 group L1 (unsloth #20332 GRPO micro-batch scoring, zoo #3027 + unsloth #20347 candidate-set KD,
    unsloth #20338 / #20315 CPU AdamW step under GA), judged at the head plus head vs base / the head's off twins."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G28L1_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: NOT APPLICABLE at head ({str(h.get('refusal'))[:160]})")
            continue
        if h.get("stage") != "done" or not h.get("finite"):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        if cell == "l1mbs":
            if not h.get("micro_batch_scored"):
                worse.append(f"l1mbs: micro-batch scoring never ran at head (steps_per_generation {h.get('steps_per_generation')})")
            if h.get("kl_max_abs") != 0.0:
                worse.append(f"l1mbs: fresh-adapter lr-0 KL not exactly 0 at head ({h.get('kl')})"[:300])
            if not any(w.startswith("l1mbs:") for w in worse):
                off = hc.get("l1mbs_off") or {}
                notes.append(f"l1mbs: {h.get('micro_batch_scored')} micro-batch scoring passes, KL {h.get('kl')} at head; "
                             f"kill-switch twin {off.get('micro_batch_scored')} passes KL {off.get('kl')}; base passes "
                             f"{b.get('micro_batch_scored')} KL {b.get('kl')}"[:400])
        if cell == "l1mbs_off":
            if h.get("micro_batch_scored"):
                worse.append(f"l1mbs_off: UNSLOTH_GRPO_MICRO_BATCH_SCORING=0 still scored by micro-batch ({h.get('micro_batch_scored')})")
        if cell == "l1jsdk":
            j = h.get("jsd") or {}
            if not h.get("candidate_api") or not h.get("engaged"):
                worse.append(f"l1jsdk: fused_linear_jsd candidate_k absent / never ran at head (api {h.get('candidate_api')}, calls {h.get('engaged')})")
            else:
                if any(j.get("default_call_candidate_delta") or []):
                    worse.append(f"l1jsdk: the default call touched the candidate op {j.get('default_call_candidate_delta')}")
                for b_, r in (j.get("k_eq_v") or {}).items():
                    if r.get("calls") != 1 or r["loss_rel"] > 1e-5 or r["dh_rel"] > 1e-4 or r["dw_rel"] > 1e-4:
                        worse.append(f"l1jsdk: K = V differs from the full op at beta {b_} ({r})"[:300])
                for b_, r in (j.get("k8") or {}).items():
                    if r.get("calls") != 1 or r["loss_rel"] > 1e-4 or r["dh_rel"] > 1e-3 or r["dw_rel"] > 1e-3 or not r.get("differs_from_full"):
                        worse.append(f"l1jsdk: K = 8 off the fp64 oracle at beta {b_} ({r})"[:300])
                bfl, hfl = (b.get("jsd") or {}).get("full_loss"), j.get("full_loss")
                if bfl and hfl and bfl != hfl:
                    worse.append(f"l1jsdk: default full-vocabulary JSD moved base {bfl} vs head {hfl}")
            if not any(w.startswith("l1jsdk") for w in worse):
                kv = {k: (f"{v['loss_rel']:.1e}", f"{v['dh_rel']:.1e}", f"{v['dw_rel']:.1e}") for k, v in (j.get("k_eq_v") or {}).items()}
                k8 = {k: (f"{v['loss_rel']:.1e}", f"{v['dh_rel']:.1e}", f"{v['dw_rel']:.1e}") for k, v in (j.get("k8") or {}).items()}
                notes.append(f"l1jsdk: {h.get('engaged')} candidate calls (default call 0); K=V vs full rel (loss, dX, dW) {kv}; "
                             f"K=8 vs fp64 {k8}; full loss base == head (base api {b.get('candidate_api')})"[:400])
        if cell == "l1qdk":
            if not h.get("candidate_configured") or not h.get("engaged"):
                worse.append(f"l1qdk: candidate_k KD never ran at head (config {h.get('distill_config')}, zoo calls {h.get('jsd_candidate_calls')}, steps {h.get('distill_steps')})"[:300])
            off = hc.get("l1qdoff") or {}
            hl, ol = h.get("losses") or [], off.get("losses") or []
            if hl and ol and len(hl) == len(ol):
                d = max(abs(x - y) for x, y in zip(hl, ol))
                if d > 1e-2 * max(1.0, max(abs(y) for y in ol)):
                    worse.append(f"l1qdk: candidate_k = V losses drift from the full-KD twin by {d:.3g} ({hl} vs {ol})"[:300])
            if not any(w.startswith("l1qdk") for w in worse):
                notes.append(f"l1qdk: candidate_k {(h.get('distill_config') or {}).get('candidate_k') if isinstance(h.get('distill_config'), dict) else None}, "
                             f"{h.get('jsd_candidate_calls')} zoo candidate calls / {h.get('distill_steps')} distill steps "
                             f"({h.get('distill_fused')} fused); losses {hl} vs full-KD twin {ol}; base stage {b.get('stage')}"[:400])
        if cell == "l1qdoff":
            if not h.get("distill_steps"):
                worse.append(f"l1qdoff: QAT distillation never stepped at head ({h.get('g25d_stats')})"[:300])
            if h.get("jsd_candidate_calls"):
                worse.append(f"l1qdoff: the full-KD path called the candidate op ({h.get('jsd_candidate_calls')})")
            if b.get("losses") and b.get("stage") == "done" and h.get("losses") != b.get("losses"):
                worse.append(f"l1qdoff: full-KD losses not bitwise base vs head ({b.get('losses')} vs {h.get('losses')})"[:300])
        if cell == "l1cpus":
            st = h.get("cpu_step") or {}
            off = hc.get("l1cpus_off") or {}
            if h.get("rocm_refused_by_design"):
                if h.get("wrapper") and st.get("steps"):
                    worse.append(f"l1cpus: CPU step engaged on ROCm, which it refuses by design ({st})")
                if not h.get("refusal_line"):
                    worse.append("l1cpus: no refusal line on ROCm (the env was ignored silently)")
                if off.get("losses") and h.get("losses") != off.get("losses"):
                    worse.append(f"l1cpus: refused CPU step changed the losses vs the off twin ({h.get('losses')} vs {off.get('losses')})"[:300])
                if not any(w.startswith("l1cpus") for w in worse):
                    notes.append(f"l1cpus: NOT APPLICABLE on ROCm (refused by design: {h.get('refusal_line')}); losses bitwise the off twin")
            else:
                held = h.get("gpu_grads_held_per_micro_batch") or []
                if not st.get("steps") or not st.get("acc_adds"):
                    worse.append(f"l1cpus: CPU step / GA host accumulation never ran at head ({st}, refusal {h.get('refusal_line')})"[:300])
                if held[0::2] and any(held[0::2]):
                    worse.append(f"l1cpus: owned weights kept GPU gradients after a non-final micro-batch {held}")
                if not any(w.startswith("l1cpus") for w in worse):
                    notes.append(f"l1cpus: {st}; GPU grads held per micro-batch {held}; losses {h.get('losses')} vs off {off.get('losses')}"[:400])
        if cell == "l1cpus_off":
            if h.get("wrapper"):
                worse.append("l1cpus_off: UNSLOTH_CPU_OPTIMIZER_STEP=0 still installed the CPU step")
            if b.get("losses") and b.get("stage") == "done" and h.get("losses") != b.get("losses"):
                worse.append(f"l1cpus_off: losses not bitwise base vs head ({b.get('losses')} vs {h.get('losses')})"[:300])
    return worse, notes


G28L2_CELLS = ("l2sort", "l2zc", "l2hg", "l2lm", "l2frac")


def _g28l2_head(base, head):
    """Gate 28 group L2 (unsloth #20346 sorted expert combine, #20348 zero-copy offload step (off on ROCm),
    #20340 FSDP2 half gather, #20329 + zoo #3022 FSDP2 layer-major windows, #20344 fraction-capped margin),
    judged at the head plus head vs base. A path one GPU cannot reach is a note (NOT APPLICABLE), not a failure."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G28L2_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: NOT APPLICABLE ({str(h.get('refusal'))[:160]})")
            continue
        if h.get("stage") != "done" or not h.get("finite"):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        hip = (h.get("versions") or {}).get("hip")
        if cell == "l2sort":
            cmb, bcmb = h.get("combine") or {}, b.get("combine") or {}
            if not h.get("rows_helpers"):
                worse.append("l2sort: tp_native._rows_sum / _rows_gather absent at head")
            for name in ("tp", "ep"):
                c, cb = cmb.get(name) or {}, bcmb.get(name) or {}
                calls = c.get("calls") or {}
                if not calls.get("rows_sum") or not calls.get("rows_gather"):
                    worse.append(f"l2sort: {name} combine did not go through the sorted helpers at head ({calls})")
                if not (c.get("y_repeatable") and c.get("grad_repeatable")):
                    worse.append(f"l2sort: {name} combine not bitwise repeatable over 6 calls at head (y {c.get('y_repeatable')}, grad {c.get('grad_repeatable')})")
                err, berr, scale = c.get("y_err_vs_fp64"), cb.get("y_err_vs_fp64"), c.get("y_scale") or 1.0
                if not isinstance(err, (int, float)) or err > max(1e-4 * scale, 4 * (berr or 0.0)):
                    worse.append(f"l2sort: {name} fp32 combine error vs fp64 {err} at head (base {berr}, scale {scale})")
            if not [w for w in worse if w.startswith("l2sort")]:
                notes.append("l2sort: " + "; ".join(
                    f"{n} calls {(cmb.get(n) or {}).get('calls')}, repeatable head {(cmb.get(n) or {}).get('y_repeatable')}/{(cmb.get(n) or {}).get('grad_repeatable')} "
                    f"vs base {(bcmb.get(n) or {}).get('y_repeatable')}/{(bcmb.get(n) or {}).get('grad_repeatable')}, err vs fp64 {(cmb.get(n) or {}).get('y_err_vs_fp64'):.3g} "
                    f"(base {(bcmb.get(n) or {}).get('y_err_vs_fp64')})" for n in ("tp", "ep"))[:500])
        if cell == "l2zc":
            on, off = h.get("zc_on") or {}, h.get("zc_off") or {}
            zs = on.get("zero_copy_steps")
            if not isinstance(zs, int) or isinstance(zs, bool):
                worse.append(f"l2zc: offloader has no zero_copy_steps counter at head ({zs})")
            elif hip and zs != 0:
                worse.append(f"l2zc: zero-copy step ran {zs} times on ROCm (hip {hip}); it must stay off by design")
            elif not hip and zs == 0:
                worse.append("l2zc: UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY=1 never took the zero-copy step on CUDA at head")
            if off.get("zero_copy_steps") not in (0, "absent"):
                worse.append(f"l2zc: zero-copy step ran with the env 0 ({off.get('zero_copy_steps')})")
            if not (h.get("losses_bitwise_twin") and h.get("weights_bitwise_twin")):
                worse.append(f"l2zc: zero-copy env 1 vs 0 not bitwise at head (losses {h.get('losses_bitwise_twin')}, weights {h.get('weights_bitwise_twin')})")
            if not (on.get("state_on_host") and off.get("state_on_host")):
                worse.append("l2zc: optimizer state left the host between steps at head")
            if b.get("losses") and b.get("losses") != h.get("losses"):
                worse.append(f"l2zc: offloaded losses moved base -> head ({b.get('losses')} vs {h.get('losses')})"[:300])
            if not [w for w in worse if w.startswith("l2zc")]:
                notes.append(f"l2zc: {h.get('decision')}; zero-copy steps {zs} (env 1) / {off.get('zero_copy_steps')} (env 0), alias probe {h.get('alias_probe')}; twins bitwise, losses bitwise base")
        if cell == "l2hg":
            on, off = h.get("hg_on") or {}, h.get("hg_off") or {}
            g2 = h.get("gloo2") or {}
            g_on, g_off = g2.get("on") or {}, g2.get("off") or {}
            if not h.get("module"):
                worse.append("l2hg: fsdp2_half_gather.py absent at head")
            else:
                if not on.get("marked"):
                    worse.append(f"l2hg: no float32 decoder Linear marked on this device at head ({h.get('mesh')})")
                if not g2.get("ok"):
                    worse.append(f"l2hg: 2-rank gloo half-gather run failed at head ({str(g_on.get('tail') or g_off.get('tail'))[-300:]})")
                elif not g_on.get("half_gathers"):
                    worse.append(f"l2hg: half gather never engaged on 2 gloo ranks at head ({g_on})"[:300])
                if g_off.get("half_gathers"):
                    worse.append(f"l2hg: UNSLOTH_FSDP2_HALF_GATHER=0 still half-gathered on 2 ranks ({g_off.get('half_gathers')})")
                if g2.get("ok") and not (g2.get("losses_bitwise") and g2.get("weights_bitwise")):
                    worse.append(f"l2hg: 2-rank half gather vs float32 gather not bitwise at head (losses {g2.get('losses_bitwise')}, weights {g2.get('weights_bitwise')})")
            if isinstance(off.get("marked"), int) and (off.get("marked") or off.get("half_gathers")):
                worse.append(f"l2hg: UNSLOTH_FSDP2_HALF_GATHER=0 still marked / half-gathered on this device ({off.get('marked')}, {off.get('half_gathers')})")
            if not (h.get("losses_bitwise_twin") and h.get("weights_bitwise_twin")):
                worse.append(f"l2hg: on-device twins not bitwise at head (losses {h.get('losses_bitwise_twin')}, weights {h.get('weights_bitwise_twin')})")
            if not [w for w in worse if w.startswith("l2hg")]:
                bl, hl = (b.get("hg_off") or {}).get("losses"), on.get("losses")
                vs = "bitwise" if bl == hl else f"differ {bl} vs {hl}"
                notes.append(f"l2hg: {h.get('mesh')}: {on.get('marked')} Linears marked, {on.get('half_gathers')} half gathers ({h.get('world1_note') or 'engaged'}); "
                             f"2 gloo ranks: {g_on.get('half_gathers')} half gathers vs {g_off.get('half_gathers')} with the kill switch, bitwise; device losses vs base {vs}"[:450])
        if cell == "l2lm":
            g = h.get("gates") or {}
            modes = g.get("modes") or {}
            if g.get("fsdp2_mode") == "absent" or not modes:
                worse.append("l2lm: FSDP2 layer-major gates absent at head")
            else:
                if modes.get("0") != "off" or modes.get("unset") != "auto" or modes.get("1") != "on":
                    worse.append(f"l2lm: UNSLOTH_FSDP2_LAYER_MAJOR modes wrong at head {modes}")
                if g.get("engine_provider") is not True:
                    worse.append(f"l2lm: zoo run_layer_major has no provider hook at head (zoo #3022) ({g.get('engine_provider')})")
                if "2+ ranks" not in str(g.get("refusal_one_rank")):
                    worse.append(f"l2lm: one-rank FSDP2 window not refused at head ({g.get('refusal_one_rank')})")
            if h.get("worker_refused"):
                notes.append(f"l2lm: 2-rank engine worker NOT APPLICABLE here ({h.get('worker_refused')})")
            else:
                arms = h.get("worker_arms") or {}
                if h.get("worker_rc") != 0 or not arms:
                    worse.append(f"l2lm: 2-rank gloo engine worker failed at head (rc {h.get('worker_rc')}): {str(h.get('worker_tail'))[-300:]}")
                for k, a in arms.items():
                    if k.startswith(("skip", "prefetch2", "dropout", "moe", "full_mixed")):
                        if a.get("windows") != 1 or a.get("aborts") != 0 or not (a.get("losses_equal") and a.get("grads_bitwise") and a.get("weights_bitwise")):
                            worse.append(f"l2lm: {k} window not bitwise standard ({a})"[:300])
                        hg = a.get("head_gathers") or []
                        if len(hg) < 2 or hg[1] != 2 * (a.get("unit_reduces") or -1):
                            worse.append(f"l2lm: {k} gathers per window step {hg} != 2 x units ({a.get('unit_reduces')})"[:300])
                if not [w for w in worse if w.startswith("l2lm")]:
                    s = arms.get("skip_r0") or {}
                    notes.append(f"l2lm: {h.get('engaged')} windows over the arms, skip arm gathers base {s.get('base_gathers')} -> head {s.get('head_gathers')}, "
                                 f"{s.get('unit_reduces')} unit reduces, bitwise standard")
            if not [w for w in worse if w.startswith("l2lm")]:
                notes.append(f"l2lm: modes {modes}, provider {g.get('engine_provider')}, one rank refused: {str(g.get('refusal_one_rank'))[:80]}; base worker present {b.get('worker_present')}, base gates {(b.get('gates') or {}).get('fsdp2_mode', 'present')}")
        if cell == "l2frac":
            if not h.get("fraction_limit_fn"):
                worse.append("l2frac: _AutoCheckpointSkip._fraction_limit absent at head")
            elif not h.get("has_get_fraction"):
                notes.append("l2frac: NOT APPLICABLE: this torch has no get_per_process_memory_fraction, the margin falls back to the card")
            else:
                m = h.get("margins") or {}
                m25 = (m.get("0.25") or {}).get("margin")
                if m25 != h.get("expected_capped"):
                    worse.append(f"l2frac: capped margin {m25} at head, want max(MARGIN, min(card - foreign, card / 4) // 20) = {h.get('expected_capped')}")
                total, foreign = h.get("card_total") or 0, (m.get("0.25") or {}).get("foreign") or 0
                cap_binds = total // 4 < total - foreign and total // 4 // 20 > (h.get("MARGIN") or 0)
                if cap_binds and not h.get("engaged"):
                    worse.append(f"l2frac: margin did not shrink under the 0.25 cap at head ({m})")
                if not [w for w in worse if w.startswith("l2frac")]:
                    bm = b.get("margins") or {}
                    notes.append(f"l2frac: card {h.get('card_total')} (foreign {foreign}, cap binds {cap_binds}), margin 0.25 cap {m25} / uncapped {(m.get('1.0') or {}).get('margin')} at head vs "
                                 f"{(bm.get('0.25') or {}).get('margin')} / {(bm.get('1.0') or {}).get('margin')} at base")
    return worse, notes


G28L3_CELLS = ("l3ckw", "l3ckwm", "l3sdpa", "l3trim")


def _g28l3_head(base, head):
    """Gate 28 group L3 (zoo #3028 / unsloth #20355 MatMul4Bit checkpoint weight, zoo #3023 CPU SDPA is_causal on
    right-padded batches, zoo #3029 CPU heap trim after train()), judged at the head plus head vs base."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G28L3_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: NOT APPLICABLE at head ({str(h.get('refusal'))[:160]})")
            continue
        if h.get("stage") != "done" or not h.get("finite"):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        if cell == "l3ckw":
            cases = h.get("cases") or {}
            bad = {k: v for k, v in cases.items() if "error" in v or not v.get("equal") or not v.get("saves")}
            if not cases or bad:
                worse.append(f"l3ckw: checkpointed dX not equal to the unmoved run / weight not saved at head {bad or cases}"[:300])
            leak = {k: v.get("plain_saves") for k, v in cases.items() if v.get("plain_saves")}
            if leak:
                worse.append(f"l3ckw: checkpoint-weight save engaged outside a checkpoint at head {leak}")
            if not any(w.startswith("l3ckw:") for w in worse):
                bcases = b.get("cases") or {}
                notes.append(f"l3ckw: shim {h.get('bnb_is_shim')}, saves {h.get('engaged')} (base {b.get('engaged', 0)}); dX bitwise the unmoved run "
                             f"({', '.join(sorted(cases))}) vs base max abs {[round(v.get('max_abs_diff', -1), 4) for v in bcases.values()]}"[:400])
        if cell == "l3ckwm":
            sw, ref = h.get("swap") or {}, h.get("ref") or {}
            mr = h.get("grad_max_rel")
            if not h.get("grads_compared") or mr is None or mr > 1e-2:
                worse.append(f"l3ckwm: offload 2 LoRA grads differ from offload 0 at head (max rel {mr}, worst {h.get('grad_worst')})"[:300])
            if sw.get("loss") != ref.get("loss"):
                notes.append(f"l3ckwm: loss offload 2 {sw.get('loss')} vs 0 {ref.get('loss')}")
            if b.get("grad_max_rel") is not None and mr is not None and mr > max(1e-6, 2 * b["grad_max_rel"]):
                worse.append(f"l3ckwm: offload grad gap grew base {b['grad_max_rel']} -> head {mr}")
            if not any(w.startswith("l3ckwm") for w in worse):
                eng = "engaged" if h.get("engaged") else "NOT engaged on this model path (the 4-bit linears never reach MatMul4Bit under a checkpoint here)"
                notes.append(f"l3ckwm: checkpoint-weight saves {h.get('engaged')} (base {b.get('engaged', 0)}), {eng}; offload 2 vs 0 grads max rel {mr} "
                             f"({h.get('grads_bitwise')}/{h.get('grads_compared')} bitwise), base max rel {b.get('grad_max_rel')}"[:400])
        if cell == "l3sdpa":
            if h.get("patched") is not True or not h.get("engaged") or not h.get("causal_calls"):
                worse.append(f"l3sdpa: right-padded CPU batch not run as is_causal at head (patched {h.get('patched')}, engaged {h.get('engaged')}, calls {h.get('calls_patched')})")
            la = h.get("logits_max_abs")
            if not isinstance(la, (int, float)) or la > 1e-5 * max(1.0, h.get("logits_absmax") or 1.0):
                worse.append(f"l3sdpa: logits on real tokens differ from the masked call by {la} at head")
            if (h.get("loss_abs_diff") or 0) > 1e-5 or (h.get("grad_max_rel") or 0) > 1e-4:
                worse.append(f"l3sdpa: loss / grads differ from the masked call at head (loss diff {h.get('loss_abs_diff')}, grad rel {h.get('grad_max_rel')})")
            if b.get("loss") and h.get("loss") and b["loss"][0] != h["loss"][0]:
                worse.append(f"l3sdpa: reference (masked) loss moved base {b['loss'][0]} vs head {h['loss'][0]}")
            if not any(w.startswith("l3sdpa") for w in worse):
                notes.append(f"l3sdpa: is_causal engaged {h.get('engaged')} (base {b.get('engaged', 0)}), {h.get('causal_calls')} causal sdpa calls; "
                             f"logits equal {h.get('logits_equal')} (max abs {la}), loss diff {h.get('loss_abs_diff')}, grad rel {h.get('grad_max_rel')}"[:400])
        if cell == "l3trim":
            elig = h.get("eligible")
            af = h.get("after_free") or {}
            if elig != "glibc heap reuse":
                if af.get("malloc_trim"):
                    worse.append(f"l3trim: malloc_trim ran though heap reuse is not eligible ({elig})")
                else:
                    notes.append(f"l3trim: NOT APPLICABLE on this host ({elig}): no registration / trim by design (registered {af.get('registered')})")
                continue
            if not h.get("trim_api_present") or not af.get("registered") or not af.get("trim_if_idle") or not af.get("malloc_trim"):
                worse.append(f"l3trim: freed trainer / optimizer not trimmed at head (after train {h.get('after_train')}, after free {af})"[:300])
            if b.get("losses") and h.get("losses") != b.get("losses"):
                worse.append(f"l3trim: optimizer result moved base {b.get('losses')} vs head {h.get('losses')}")
            if not any(w.startswith("l3trim") for w in worse):
                notes.append(f"l3trim: registered {af.get('registered')}, trims after free {af.get('trim_if_idle')} (malloc_trim {af.get('malloc_trim')}, "
                             f"after train {h.get('after_train')}); base trim API {b.get('trim_api_present')}, base after free {b.get('after_free')}"[:400])
    return worse, notes


G29M2_CELLS = ("m2pin", "m2pg", "m2lmr", "m2lmr_off", "m2bcs", "m2ack", "m2ack_off")


def _g29m2_head(base, head):
    """Gate 29 group M2 (unsloth #20707 pin fallback, #20703 + #20589 FSDP2 pageable / partial CPU offload, zoo #3084
    layer-major windows over bf16-stored checkpoint inputs, #20666 block compile stats, #20584 async checkpoints),
    judged at the head plus head vs base / the head's off twins. A path this host cannot reach is a note."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G29M2_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: NOT APPLICABLE at head ({str(h.get('refusal'))[:180]})")
            continue
        if h.get("stage") != "done" or not h.get("finite"):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        if cell == "m2pin":
            r, i = h.get("ref") or {}, h.get("inj") or {}
            if not h.get("pin_api") or not h.get("engaged"):
                worse.append(f"m2pin: pin fallback never engaged at head (api {h.get('pin_api')}, injected {i.get('injected')}, "
                             f"pin_failures {i.get('pin_failures')}, pageable left {i.get('pageable_left')})")
            else:
                if i.get("pin_failures") != 1 or i.get("injected") != 1:
                    worse.append(f"m2pin: injected {i.get('injected')} failures, counted {i.get('pin_failures')} at head")
                if i.get("pin_memory_flag") is not True:
                    worse.append(f"m2pin: one failed pin turned the offloader pageable at head (pin_memory {i.get('pin_memory_flag')})")
                if i.get("buffers_pinned") != i.get("buffers"):
                    worse.append(f"m2pin: {i.get('buffers_pinned')} of {i.get('buffers')} host buffers pinned after the retry at head")
                if isinstance(r.get("overlapped_steps"), int) and isinstance(i.get("overlapped_steps"), int) and r["overlapped_steps"] - i["overlapped_steps"] > 1:
                    worse.append(f"m2pin: ring overlap did not come back after the failure (overlapped {i['overlapped_steps']} vs {r['overlapped_steps']} without)")
            if not (h.get("losses_bitwise_twin") and h.get("weights_bitwise_twin")):
                worse.append(f"m2pin: injected-failure run not bitwise the no-failure run at head (losses {h.get('losses_bitwise_twin')}, weights {h.get('weights_bitwise_twin')})")
            if not (r.get("state_on_host") and i.get("state_on_host")):
                worse.append("m2pin: optimizer state left the host between steps at head")
            if not [w for w in worse if w.startswith("m2pin")]:
                bi = b.get("inj") or {}
                notes.append(f"m2pin: {i.get('pin_failures')} pin failure retried, pageable left {i.get('pageable_left')}, {i.get('buffers_pinned')}/{i.get('buffers')} "
                             f"buffers pinned, overlapped {i.get('overlapped_steps')} (no-failure {r.get('overlapped_steps')}), twins bitwise; base: pin_memory "
                             f"{bi.get('pin_memory_flag')} after the failure, {bi.get('buffers_pinned')}/{bi.get('buffers')} pinned")
        if cell == "m2pg":
            p, g, u = h.get("pinned_run") or {}, h.get("pageable_run") or {}, h.get("partial_run") or {}
            parts = h.get("engaged_parts") or {}
            if not p.get("on_cpu") or p.get("pinned") != p.get("on_cpu"):
                worse.append(f"m2pg: default cpu_offload not all pinned on the GPU mesh at head ({p.get('pinned')}/{p.get('on_cpu')} of {p.get('params')})")
            if not parts.get("pageable"):
                worse.append(f"m2pg: UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY=0 left shards pinned at head ({g.get('pinned')}/{g.get('on_cpu')}, config {g.get('config_pin')})")
            if not parts.get("partial"):
                worse.append(f"m2pg: UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS=1 did not offload a subset at head ({u.get('on_cpu')} vs {p.get('on_cpu')} on host)")
            if not (h.get("pageable_losses_bitwise") and h.get("pageable_weights_bitwise")):
                worse.append(f"m2pg: pageable shards not bitwise the pinned run at head (losses {p.get('losses')} vs {g.get('losses')}, weights {h.get('pageable_weights_bitwise')})"[:300])
            if (h.get("partial_max_loss_rel") or 0) > 1e-3:
                worse.append(f"m2pg: partial offload losses off the full offload by {h.get('partial_max_loss_rel'):.3g} at head ({u.get('losses')} vs {p.get('losses')})"[:300])
            if not [w for w in worse if w.startswith("m2pg")]:
                bg, bu = b.get("pageable_run") or {}, b.get("partial_run") or {}
                notes.append(f"m2pg: host shards pinned {p.get('pinned')}/{p.get('on_cpu')} default, {g.get('pinned')}/{g.get('on_cpu')} pageable (bitwise), "
                             f"partial units=1 {u.get('on_cpu')} on host (loss rel {h.get('partial_max_loss_rel'):.2g}, weights max abs {h.get('partial_max_weight_abs'):.2g}); "
                             f"base pageable {bg.get('pinned')}/{bg.get('on_cpu')}, partial {bu.get('on_cpu')}")
        if cell == "m2lmr":
            off = hc.get("m2lmr_off") or {}
            rd = h.get("rounding") or {}
            if not h.get("rounding_api"):
                worse.append("m2lmr: gradient_checkpointing._offload_rounding absent at head (zoo #3084)")
            elif not h.get("engaged"):
                worse.append(f"m2lmr: no layer-major window over bf16-stored inputs at head (windows {h.get('lm_windows')}, aborts {h.get('lm_aborts')}, "
                             f"last {str(h.get('lm_last_abort'))[:140]}, rounded {rd.get('rounded')}, problems {str(rd.get('problems'))[:140]})")
            if h.get("lm_aborts"):
                worse.append(f"m2lmr: {h.get('lm_aborts')} window aborts at head ({str(h.get('lm_last_abort'))[:160]})")
            if _trained(off):
                if off.get("lm_windows"):
                    worse.append(f"m2lmr_off: UNSLOTH_OFFLOAD_LAYER_MAJOR=0 still ran {off.get('lm_windows')} windows")
                if h.get("losses") != off.get("losses") or h.get("weight_sha") != off.get("weight_sha"):
                    worse.append(f"m2lmr: windows not bitwise standard accumulation at head (losses {h.get('losses')} vs {off.get('losses')}, "
                                 f"sha {h.get('weight_sha')} vs {off.get('weight_sha')})"[:300])
            if not [w for w in worse if w.startswith("m2lmr")]:
                notes.append(f"m2lmr: {h.get('lm_windows')} windows, {rd.get('rounded')} of {rd.get('calls')} recompute inputs stored bf16, 0 aborts, bitwise the "
                             f"standard twin; base windows {b.get('lm_windows')} (last abort {str(b.get('lm_last_abort'))[:90]}); via {str(h.get('offload_via'))[:80]}")
        if cell == "m2bcs":
            if not h.get("stats_api"):
                worse.append("m2bcs: get_block_compile_stats absent at head (unsloth #20666)")
            elif not h.get("compiled"):
                worse.append(f"m2bcs: no layer ran the compiled block at head ({h.get('block_stats')})"[:300])
            if h.get("fallback"):
                worse.append(f"m2bcs: {h.get('fallback')} layers fell back to eager after a failed compile at head ({h.get('block_stats')})"[:400])
            if h.get("recompile_limit"):
                worse.append(f"m2bcs: recompile limit hit {h.get('recompile_limit')} times at head ({h.get('block_stats')})"[:300])
            if not [w for w in worse if w.startswith("m2bcs")]:
                notes.append(f"m2bcs: {h.get('compiled')} compiled layers, 0 fallback, 0 recompile limit ({str(h.get('block_stats'))[:160]}); "
                             f"base classes {(b.get('block') or {}).get('block_compiled_classes')}")
        if cell == "m2ack":
            off = hc.get("m2ack_off") or {}
            st = h.get("async_stats") or {}
            if h.get("module") != "present" or not h.get("installed") or not h.get("engaged"):
                worse.append(f"m2ack: async checkpoint never deferred a save at head (module {h.get('module')}, installed {h.get('installed')}, stats {st})"[:300])
            if h.get("tmp_left"):
                worse.append(f"m2ack: .unsloth-tmp files left after train() at head {h.get('tmp_left')}"[:300])
            if _trained(off):
                if (off.get("async_stats") or {}).get("deferred_saves"):
                    worse.append(f"m2ack_off: a save was deferred without UNSLOTH_ASYNC_CHECKPOINT ({off.get('async_stats')})")
                if h.get("checkpoints") != off.get("checkpoints"):
                    worse.append(f"m2ack: checkpoint dirs differ from the sync twin ({h.get('checkpoints')} vs {off.get('checkpoints')})")
                diff = sorted(k for k in set(h.get("ckpt_files") or {}) | set(off.get("ckpt_files") or {})
                              if (h.get("ckpt_files") or {}).get(k) != (off.get("ckpt_files") or {}).get(k))
                if diff:
                    worse.append(f"m2ack: checkpoint bytes differ from the sync twin at head: {diff[:6]}")
                if h.get("losses") != off.get("losses"):
                    worse.append(f"m2ack: losses differ from the sync twin at head ({h.get('losses')} vs {off.get('losses')})")
            if not [w for w in worse if w.startswith("m2ack")]:
                notes.append(f"m2ack: {st.get('deferred_saves')} deferred saves ({st.get('deferred_files')} files, {st.get('sync_files')} sync), "
                             f"{len(h.get('ckpt_files') or {})} checkpoint files bitwise the sync twin, no tmp left; base module {b.get('module')}")
    return worse, notes


G29M3_CELLS = ("m3sdpa", "m3blas", "m3blas_rb", "m3dg", "m3fp8", "m3fce", "m3srn")


def _g29m3_head(base, head):
    """Gate 29 group M3 (unsloth #20718 ROCm contiguous GQA SDPA, zoo #3030 ROCm BLAS route, unsloth #20712 decode
    graph core route switch, zoo #3101 block-FP8 software decode gate, zoo #3067 fused CE head grad into .grad, zoo
    #3103 native CPU SR step / MSVC), judged at the head plus head vs base / the head's twins."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G29M3_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: NOT APPLICABLE at head ({str(h.get('refusal'))[:200]})")
            continue
        if h.get("stage") != "done" or not h.get("finite"):
            if b and (b.get("stage") != "done" or not b.get("finite")) and b.get("stage") == h.get("stage"):
                notes.append(f"{cell}: did not run at EITHER arm (stage {h.get('stage')}): head {str(h.get('error'))[:160]} / base {str(b.get('error'))[:160]}")
            else:
                worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        if cell == "m3sdpa":
            c = h.get("counter") or {}
            rocm = bool(h.get("rocm_guard"))
            if not h.get("helper_present"):
                worse.append("m3sdpa: _rocm_training_contiguous absent at head")
            elif not c.get("calls"):
                worse.append(f"m3sdpa: the GQA SDPA helper was never called at head (no enable_gqa SDPA route) {c}")
            elif c.get("copy_on_nograd"):
                worse.append(f"m3sdpa: no-grad SDPA calls were copied at head ({c})")
            elif rocm and (not h.get("engaged") or c.get("grad_strided_out")):
                worse.append(f"m3sdpa: ROCm grad SDPA calls not made contiguous at head ({c})")
            elif not rocm and h.get("engaged"):
                worse.append(f"m3sdpa: copies made off ROCm ({c})")
            mr = h.get("losses_max_rel_views")
            if mr is None or mr > 1e-3:
                worse.append(f"m3sdpa: losses with contiguous copies vs views differ at head (max rel {mr}; {h.get('losses')} vs {h.get('losses_views')})"[:300])
            if not any(w.startswith("m3sdpa") for w in worse):
                gate = "ROCm" if rocm else "NOT ROCm (helper passes the views through by design)"
                notes.append(f"m3sdpa: {gate}; helper calls {c.get('calls')} (grad {c.get('grad_calls')}, no-grad {c.get('nograd_calls')}, "
                             f"strided in {c.get('strided_in')}), copies {c.get('copies')} (on no-grad {c.get('copy_on_nograd')}); "
                             f"losses copy vs views bitwise {h.get('losses_bitwise_views')} (max rel {mr}); base helper {b.get('helper_present')}"[:400])
        if cell in ("m3blas", "m3blas_rb"):
            bl = h.get("blas") or {}
            g = h.get("rocm_gate") or {}
            if h.get("module") != "present":
                worse.append(f"{cell}: unsloth_zoo.rocm_blas absent at head ({h.get('module')})")
            elif cell == "m3blas" and h.get("expect_hipblaslt"):
                if not h.get("engaged"):
                    worse.append(f"m3blas: gfx1151 Linux HIP >= 7.13 16-bit LoRA did not switch to hipBLASLt at head (blas {bl}, state {h.get('state_prepare')})"[:300])
            elif cell == "m3blas_rb" and h.get("rdna"):
                if not h.get("engaged"):
                    worse.append(f"m3blas_rb: UNSLOTH_ROCM_PREFER_ROCBLAS=1 not honoured at head (blas {bl})")
            elif cell == "m3blas" and h.get("rdna") and str(bl.get("prepare")).lower() == "cublaslt":
                worse.append(f"m3blas: hipBLASLt selected outside the measured scope at head (gate {g}, blas {bl})")
            if cell == "m3blas":
                rb = hc.get("m3blas_rb") or {}
                hl, rl = h.get("losses") or [], rb.get("losses") or []
                d = max((abs(x - y) / max(abs(y), 1e-12) for x, y in zip(hl, rl)), default = None) if hl and rl and len(hl) == len(rl) else None
                if d is not None and d > 2e-2:
                    worse.append(f"m3blas: hipBLASLt-route losses off the rocBLAS twin by rel {d:.3g} ({hl} vs {rl})"[:300])
                if not any(w.startswith("m3blas:") for w in worse):
                    scope = "IN SCOPE (gfx1151 Linux HIP >= 7.13)" if h.get("expect_hipblaslt") else f"NOT APPLICABLE ({g}): rocBLAS / torch default kept by design"
                    notes.append(f"m3blas: {scope}; engaged {h.get('engaged')} (base {b.get('engaged', 0)}); blas {bl}; base blas {b.get('blas')}; "
                                 f"losses vs =1 twin max rel {d}"[:400])
            elif not any(w.startswith("m3blas_rb") for w in worse):
                notes.append(f"m3blas_rb: rdna {h.get('rdna')} engaged {h.get('engaged')} blas {bl} (base {b.get('blas')})"[:300])
        if cell == "m3dg":
            c = h.get("counter") or {}
            if not h.get("bind_core_present"):
                worse.append("m3dg: _bind_core absent at head")
            elif not h.get("grouped_calls_long") or not c.get("persistent") or not h.get("reused_step"):
                notes.append(f"m3dg: route switch NOT reproduced on this host (grouped calls long {h.get('grouped_calls_long')}, persistent binds "
                             f"{c.get('persistent')}, reused {h.get('reused_step')}, stats {h.get('stats_after_short')}): INCONCLUSIVE for #20712"[:400])
                if not h.get("tokens_equal"):
                    worse.append(f"m3dg: graph decode tokens differ from eager at head ({h.get('tokens_differ')} tokens)")
            else:
                if not h.get("engaged"):
                    worse.append(f"m3dg: reused step never copied a switched core output at head ({c})")
                if not h.get("tokens_equal") or not h.get("logits_equal"):
                    worse.append(f"m3dg: reused segmented step not bitwise eager at head (tokens differ {h.get('tokens_differ')}, logits max abs {h.get('logits_max_abs')})")
                if not any(w.startswith("m3dg") for w in worse):
                    notes.append(f"m3dg: {h.get('engaged')} route-switch copies ({c}), grouped calls long {h.get('grouped_calls_long')} / short "
                                 f"{h.get('grouped_calls_short')}, tokens + logits bitwise eager; base tokens equal {b.get('tokens_equal')} "
                                 f"(differ {b.get('tokens_differ')}), logits max abs {b.get('logits_max_abs')}"[:400])
        if cell == "m3fp8":
            cases = h.get("cases") or {}
            for k, r in cases.items():
                if isinstance(r, dict) and "fwd_rel" in r:
                    if r["fwd_rel"] > 3e-2 or r["dx_rel"] > 3e-2 or not r.get("finite"):
                        worse.append(f"m3fp8: {k} fused grouped GEMM off the fp32 oracle at head ({r})"[:300])
                elif isinstance(r, dict) and r.get("fused_enabled") is True:
                    worse.append(f"m3fp8: {k} fused path errored at head ({r})"[:300])
                elif isinstance(r, str):
                    worse.append(f"m3fp8: {k} errored at head ({r})"[:300])
            sm = cases.get("sm80") or {}
            if sm.get("fused_enabled") is not True:
                worse.append(f"m3fp8: forced sm80 not admitted to the fused kernel at head ({sm})"[:300])
            elif not h.get("engaged"):
                worse.append(f"m3fp8: forced sm80 software decode never launched at head ({sm.get('stats')})")
            if not any(w.startswith("m3fp8") for w in worse):
                notes.append(f"m3fp8: gate {h.get('fused_enabled')} at cap {h.get('capability')}; sm80 software decode launches {h.get('engaged')} "
                             f"(base sm80 admitted {((b.get('cases') or {}).get('sm80') or {}).get('fused_enabled')}); "
                             f"{ {k: (round(v.get('fwd_rel', -1), 5), round(v.get('dx_rel', -1), 5)) for k, v in cases.items() if isinstance(v, dict) and 'fwd_rel' in v} }"[:400])
        if cell == "m3fce":
            cases = h.get("cases") or {}
            expect = {"factor_changes": "ce_head_repair", "grad_set_to_none": "ce_head_repair", "forward_without_backward": "ce_head_undo"}
            if not h.get("inplace_api"):
                worse.append("m3fce: fused CE head-grad in-place path absent at head")
            for k, r in cases.items():
                if "error" in r:
                    worse.append(f"m3fce: {k} errored at head ({r['error']})"[:300])
                    continue
                tol = 2e-2 if r.get("half") else 1e-5
                if not r.get("dx_bitwise"):
                    worse.append(f"m3fce: {k} dX not bitwise the stock op at head")
                for key in ("dw_rel", "dw0_rel"):
                    v = r.get(key)
                    if v is not None and not v <= tol:
                        worse.append(f"m3fce: {k} {key} {v} > {tol} vs the stock op at head")
                eng = r.get("eng") or {}
                if eng.get("ce_head_inplace", 0) < 7:
                    worse.append(f"m3fce: {k} in-place head grad engaged {eng.get('ce_head_inplace')} < 2 x GA - 1 at head")
                if (r.get("ref_eng") or {}).get("ce_head_inplace"):
                    worse.append(f"m3fce: {k} stock arm took the in-place path at head")
                if k in expect and not eng.get(expect[k]):
                    worse.append(f"m3fce: {k} expected {expect[k]} >= 1 at head ({eng})")
            if not any(w.startswith("m3fce") for w in worse):
                notes.append(f"m3fce: in-place head grad {h.get('engaged')} calls (base {b.get('engaged', 0)}), dX bitwise, dW rel "
                             f"{ {k: (r.get('dw_rel'), (r.get('eng') or {})) for k, r in cases.items()} }"[:400])
        if cell == "m3srn":
            calls = h.get("native_calls") or {}
            if h.get("native_available") is True:
                if not calls.get("native_arm") or calls.get("eager_arm"):
                    worse.append(f"m3srn: native step not engaged / eager arm took it at head ({calls})")
                if not h.get("weights_bitwise") or not h.get("moments_bitwise"):
                    worse.append(f"m3srn: native step not bitwise the eager step at head (weights {h.get('weights_bitwise')}, moments {h.get('moments_bitwise')})")
                if not any(w.startswith("m3srn") for w in worse):
                    notes.append(f"m3srn: {h.get('platform')} native available (build {h.get('build_s')} s, msvc {h.get('msvc_found', 'n/a')}), "
                                 f"{calls.get('native_arm')} native calls, bitwise eager; base available {b.get('native_available')} calls {b.get('native_calls')}"[:400])
            elif h.get("platform") == "win32" and h.get("msvc_found") is False:
                notes.append(f"m3srn: NOT APPLICABLE on this Windows runner: no Visual Studio found, eager step by design (zoo #3103); base available {b.get('native_available')}")
            elif b.get("native_available") is True:
                worse.append(f"m3srn: native CPU SR step available at base but not at head ({h.get('native_available')})")
            else:
                notes.append(f"m3srn: native step unavailable at both arms on {h.get('platform')} (head {h.get('native_available')}): host has no working compiler")
    return worse, notes


G29M1_CELLS = ("m1dora", "m1dora_nc", "m1refoff", "m1refoff_off", "m1gspo", "m1pgpad", "m1pgpad_off")


def _g29m1_rel(a, b):
    try:
        return max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(a, b)) if a and b and len(a) == len(b) else None
    except TypeError:
        return None


def _g29m1_head(base, head):
    """Gate 29 group M1 (unsloth #20554 / #20710 DoRA norm cache, #20596 / #20668 host-resident GRPO reference,
    zoo #3104 sequence-level bias-corrected KL, zoo #3097 + unsloth #20687 PrefixGrouper with pad = a real token),
    judged at the head plus head vs base / the head's off twins. Engaged 0 at head = the new path never ran = worse,
    unless the cell recorded a by-design decline (NOT APPLICABLE note with the reason)."""
    worse, notes = [], []
    bc, hc = _cells(base), _cells(head)
    for cell in G29M1_CELLS:
        h = hc.get(cell)
        if h is None:
            continue
        b = bc.get(cell) or {}
        if h.get("refused"):
            notes.append(f"{cell}: NOT APPLICABLE at head ({str(h.get('refusal'))[:160]})")
            continue
        if h.get("stage") != "done" or not h.get("finite"):
            worse.append(f"{cell}: head did not run ({str(h.get('error') or h.get('stage'))[:240]})")
            continue
        if cell == "m1dora":
            nc = hc.get("m1dora_nc") or {}
            if not h.get("engaged"):
                worse.append(f"m1dora: DoRA norm cache never hit at head (cache on {h.get('norm_cache_on')}, stats {h.get('dora_stats_train')})"[:300])
            # Reference trajectory = the same cell at base (no cache there). The m1dora vs m1dora_nc pair differs by
            # ~4e-3 at step 5 even at base (no cache at either), so that twin spread is A/A noise, judged loosely.
            r = _g29m1_rel(h.get("losses"), b.get("losses")) if b.get("stage") == "done" else None
            if r is not None and r > 2e-3:
                worse.append(f"m1dora: cached-norm losses drift from base's uncached run (max rel {r:.3g}: {h.get('losses')} vs {b.get('losses')})"[:300])
            r2 = _g29m1_rel(h.get("losses"), nc.get("losses"))
            if r2 is not None and r2 > 2e-2:
                worse.append(f"m1dora: cached-norm losses far from the UNSLOTH_DORA_NORM_CACHE=0 twin (max rel {r2:.3g})")
            cap = h.get("capture") or {}
            if cap.get("ran"):
                err, sc = cap.get("replay_vs_eager_maxabs"), cap.get("eager_scale") or 1.0
                if not isinstance(err, (int, float)) or err > 2e-2 * max(sc, 1.0):
                    worse.append(f"m1dora: graph replay after an adapter update served a stale norm at head (max abs {err}, scale {sc}, capture stats {cap.get('capture')})"[:300])
                if not h.get("capture_inline_norms"):
                    worse.append(f"m1dora: graph capture did not compute the norm in line at head ({cap.get('capture')})")
            if not any(w.startswith("m1dora:") for w in worse):
                notes.append(f"m1dora: {h.get('engaged')} cached norm hits / {h.get('norm_computed')} computed in training "
                             f"(nc twin hits {nc.get('norm_cached_hits')}); losses vs base max rel {r}, vs nc twin {r2}; "
                             f"graph capture {'ran: ' + str(cap.get('capture')) + ' inline, replay err ' + str(cap.get('replay_vs_eager_maxabs')) if cap.get('ran') else 'not run (' + str(cap.get('error'))[:120] + ')'}; "
                             f"base capture {(b.get('capture') or {}).get('replay_vs_eager_maxabs')}"[:500])
        if cell == "m1dora_nc":
            if h.get("norm_cached_hits"):
                worse.append(f"m1dora_nc: UNSLOTH_DORA_NORM_CACHE=0 still served cached norms ({h.get('norm_cached_hits')})")
            if b.get("losses") and b.get("stage") == "done":
                r = _g29m1_rel(h.get("losses"), b.get("losses"))
                if r is not None and r > 2e-3:
                    worse.append(f"m1dora_nc: uncached DoRA losses moved base vs head (max rel {r:.3g})")
        if cell == "m1refoff":
            off = hc.get("m1refoff_off") or {}
            if h.get("decline_line") and not h.get("engaged"):
                notes.append(f"m1refoff: NOT APPLICABLE (declined by design: {h.get('decline_line')})")
            else:
                if not h.get("engaged") or not h.get("state_installed"):
                    worse.append(f"m1refoff: host-resident reference never engaged at head (count {h.get('engaged')}, installed {h.get('state_installed')}, devices {h.get('ref_devices_after_init')})"[:300])
                if h.get("ref_devices_after_init") != ["cpu"] or h.get("ref_devices_after_train") != ["cpu"]:
                    worse.append(f"m1refoff: reference not on the host between calls (init {h.get('ref_devices_after_init')}, after train {h.get('ref_devices_after_train')})")
                eq = h.get("ref_logps_bitwise_resident") or []
                if not eq or not all(eq):
                    worse.append(f"m1refoff: offloaded reference logps not bitwise a resident reference's ({eq})")
                rb = h.get("rollback") or {}
                if not (rb.get("raised") and rb.get("devices") == ["cpu"] and rb.get("resident_flag") is False):
                    worse.append(f"m1refoff: a half-way load failure left the reference partly on the GPU ({rb})"[:300])
                r = _g29m1_rel(h.get("losses"), off.get("losses"))
                if r is not None and r > 1e-3:
                    worse.append(f"m1refoff: losses drift from the resident twin (max rel {r:.3g}: {h.get('losses')} vs {off.get('losses')})"[:300])
                if not any(w.startswith("m1refoff:") for w in worse):
                    notes.append(f"m1refoff: {h.get('engaged')} reference scorings served from pinned host memory (pinned {h.get('ref_pinned_after_init')}), "
                                 f"logps bitwise resident {eq}, rollback {rb.get('devices')}; losses {'bitwise' if h.get('losses') == off.get('losses') else 'within 1e-3 of'} "
                                 f"the resident twin, KL {h.get('kl')} vs {off.get('kl')}; base module {b.get('module')}"[:500])
        if cell == "m1refoff_off":
            if h.get("engaged") or h.get("state_installed"):
                worse.append(f"m1refoff_off: unset env still offloaded the reference ({h.get('engaged')})")
        if cell == "m1gspo":
            cases = h.get("gspo") or {}
            seq = {k: v for k, v in cases.items() if k.startswith("sequence/")}
            if not seq or h.get("engaged") != len(seq):
                worse.append(f"m1gspo: sequence-level bias-corrected KL does not take the per-token ratio at head ({h.get('engaged')}/{len(seq)}: "
                             + str({k: (f"{v['loss_rel_per_token']:.1e}", f"{v['loss_rel_seq_ratio']:.1e}") for k, v in seq.items()}) + ")")
            for k, v in cases.items():
                if k.startswith("token/") and (v["loss_rel_per_token"] > 1e-5 or v["grad_rel_per_token"] > 1e-4):
                    worse.append(f"m1gspo: token level off the fp64 oracle at head ({k}: {v})"[:300])
                bv = (b.get("gspo") or {}).get(k)
                if k.startswith("token/") and bv and bv.get("loss") != v.get("loss"):
                    worse.append(f"m1gspo: token-level loss not bitwise base vs head ({k}: {bv.get('loss')} vs {v.get('loss')})")
            if not any(w.startswith("m1gspo") for w in worse):
                notes.append(f"m1gspo: {h.get('engaged')}/{len(seq)} sequence cases on the per-token oracle (rel loss, grad) "
                             + str({k: (f"{v['loss_rel_per_token']:.1e}", f"{v['grad_rel_per_token']:.1e}") for k, v in seq.items()})
                             + f"; base matched the sequence-ratio oracle in {sum(1 for k, v in (b.get('gspo') or {}).items() if k.startswith('sequence/') and v.get('loss_rel_seq_ratio', 1) < 1e-5)}; token level bitwise base == head"[:500])
        if cell == "m1pgpad":
            pc = h.get("pg_calls") or {}
            fl = h.get("pg_flags") or {}
            off = hc.get("m1pgpad_off") or {}
            if not (h.get("pad_eq_eos") or [None, None, None, False])[3]:
                worse.append(f"m1pgpad: harness did not set pad = eos ({h.get('pad_eq_eos')})")
            if not h.get("engaged") and h.get("pg_enabled") is False and not pc.get("n"):
                notes.append(f"m1pgpad: NOT APPLICABLE (PrefixGrouper off on this host: compile check {h.get('pg_compile_check_failed')}, torch {(h.get('versions') or {}).get('torch')})"[:300])
                continue
            if not h.get("engaged"):
                worse.append(f"m1pgpad: PrefixGrouper built no real_mask layout at head ({pc}, builder flag {h.get('builder_takes_real_mask')})")
            if any(str(fl.get(k)) == "True" for k in ("_unsloth_prefix_grouper_nograd_unsafe", "_unsloth_prefix_grouper_grad_unsafe")):
                worse.append(f"m1pgpad: PrefixGrouper self-verify marked the real_mask layout unsafe at head ({fl})"[:300])
            r = _g29m1_rel(h.get("grad_norms"), off.get("grad_norms"))
            if r is not None and r > 0.1:
                worse.append(f"m1pgpad: grad norms off the PrefixGrouper-off twin by {r:.3g} ({h.get('grad_norms')} vs {off.get('grad_norms')})"[:300])
            if not any(w.startswith("m1pgpad:") for w in worse):
                notes.append(f"m1pgpad: {pc} (base {b.get('pg_calls')}); flags {fl}; grad norms {h.get('grad_norms')} vs off twin {off.get('grad_norms')}"[:500])
        if cell == "m1pgpad_off":
            if ((h.get("pg_calls") or {}).get("layouts") or 0) > 0:
                worse.append(f"m1pgpad_off: UNSLOTH_GRPO_PREFIX_GROUPER=0 still built layouts ({h.get('pg_calls')})")
    return worse, notes


def _g29n1_head(base, head):
    """Gate 29 diagnostic N1 (zoo #3103 Windows native SR link): observation only, never judged."""
    return [], []


def _g29n2_head(base, head):
    """Gate 29 diagnostic N2 (CPU SR gloo SIGABRT): observation only, never judged."""
    return [], []


def head_is_worse(base, head):
    worse, fixed, both = [], [], []
    bc, hc = _cells(base), _cells(head)
    for cell in TRAIN:
        b, h = bc.get(cell), hc.get(cell)
        if b is None and h is None:
            continue
        if _trained(b) and not _trained(h):
            worse.append(f"{cell}: trained at base, not at head ({(h or {}).get('error') or (h or {}).get('stage')})"[:300])
            continue
        if not _trained(b) and _trained(h):
            fixed.append(cell)
            continue
        if not _trained(b) and not _trained(h):
            both.append(f"{cell} ({str((h or {}).get('error') or (h or {}).get('stage'))[:120]})")
            continue
        if b.get("decreasing") and h.get("decreasing") is False:
            worse.append(f"{cell}: loss decreasing at base, not at head {h.get('losses')}")
        lb, lh = b.get("losses") or [], h.get("losses") or []
        tol = _loss_tol(base, cell)
        if cell in NO_LOSS_EQ:
            lb = lh = []
        if len(lb) == len(lh) and lb:
            d = max(abs(x - y) / max(1.0, abs(x)) for x, y in zip(lb, lh))
            if d > tol:
                worse.append(f"{cell}: per-step loss differs by {d:.3g} > tol {tol:.3g}")
        elif lb or lh:
            worse.append(f"{cell}: {len(lb)} base vs {len(lh)} head loss steps")
        pb, ph = b.get("peak_alloc_mb"), h.get("peak_alloc_mb")
        if cell in ENGAGED and b.get(ENGAGED[cell]) and not h.get(ENGAGED[cell]):
            worse.append(f"{cell}: engaged at base, not at head")
        if cell.startswith("sa") and lb and lb != lh:
            worse.append(f"{cell}: losses not bitwise base vs head ({lb} vs {lh})"[:300])
        sa_ok = (cell.startswith("sa8k") and isinstance(pb, (int, float)) and isinstance(ph, (int, float))
                 and (h.get("sa_engaged_steps") or 0) > (b.get("sa_engaged_steps") or 0) and ph - pb <= 1536)
        if (cell.startswith("vis_") or cell == "aot_q06") and lb and (lb != lh or b.get("grad_norms") != h.get("grad_norms")):
            worse.append(f"{cell}: losses / grad norms not bitwise base vs head ({lb} vs {lh})"[:300])
        if cell == "aot_q06" and b.get("cold_eq_warm") and not h.get("cold_eq_warm"):
            worse.append(f"aot_q06: cold and warm processes bitwise at base, not at head ({h.get('runs', {}).get('warm', {}).get('losses')})"[:300])
        if cell == "vis_frozen" and _trained(hc.get("vis_frozen_ks")) and (hc.get("vis_frozen_ks") or {}).get("losses") != h.get("losses"):
            worse.append("vis_frozen: head losses differ from the head kill-switch run (UNSLOTH_FROZEN_TOWER_INPUT_GRAD=1)")
        if cell in ("cpp_qwen3", "qgal", "cthreads") and lb and (lb != lh or b.get("grad_norms") != h.get("grad_norms")):
            worse.append(f"{cell}: losses / grad norms (qgal: final weight sha) not bitwise base vs head ({lb} vs {lh}; {b.get('grad_norms')} vs {h.get('grad_norms')})"[:300])
        if cell == "cpp_qwen3" and (not isinstance(h.get("cpp_stats"), dict) or h.get("cpp_regions") != 0):
            worse.append(f"cpp_qwen3: C++ wrapper regions at head {h.get('cpp_stats')} (must be 0 on ROCm; reason {h.get('cpp_reason')})"[:300])
        if cell == "oom_ce" and (h.get("latched_after_oom") is not False or not h.get("next_call_compiled") or (h.get("resets") or 0) > 0):
            worse.append(f"oom_ce: head latched / reset after one injected OOM (latched {h.get('latched_after_oom')}, next compiled {h.get('next_call_compiled')}, resets {h.get('resets')})")
        if cell == "qgal":
            shares = {k: v.get("saved_shares_storage") for k, v in (h.get("configs") or {}).items() if k.endswith("wq0")}
            if not shares or not all(x and all(x) for x in shares.values()):
                worse.append(f"qgal: head saved weight not held by reference (unsloth #19700) {shares}"[:300])
        if cell == "cthreads":
            pin = (h.get("runs") or {}).get("pinned6") or {}
            if not pin.get("_skipped") and pin.get("compile_threads") != max(4, pin.get("affinity") or 0):
                worse.append(f"cthreads: pinned child compile_threads {pin.get('compile_threads')} at head for affinity {pin.get('affinity')} (zoo #2812)")
        if cell == "cmp_qwen3" and b.get("is_big_gpu_0") != h.get("is_big_gpu_0"):
            worse.append(f"cmp_qwen3: is_big_gpu(0) {b.get('is_big_gpu_0')} at base, {h.get('is_big_gpu_0')} at head")
        gk_b, gk_h = _gc_kept(b), _gc_kept(h)
        gk_design = gk_h > gk_b  # unsloth #19766: the default auto planner keeps layers un-checkpointed at head
        if gk_design:
            h["_gcskip_by_design"] = f"head kept {gk_h} layer(s) un-checkpointed (base {gk_b}); gc calls / peak not judged"
        if cell.endswith("_gk0") and (gk_h > 0 or not (h.get("gc_calls") or 0) > 0):
            worse.append(f"{cell}: UNSLOTH_GC_KEEP_LAYERS=0 at head still kept {gk_h} layer(s) or ran no checkpointing ({h.get('gc_calls')} calls)")
        if cell == "loraround":
            if b.get("sha_default") and b.get("sha_default") != h.get("sha_default"):
                worse.append(f"loraround: default-order output not bitwise base vs head ({b.get('sha_default')} vs {h.get('sha_default')})")
            if not h.get("has_vllm_lora_rounding") or h.get("lora_fused_passes_after") != h.get("lora_fused_passes_initial") or not isinstance(h.get("vllm_order_gap_vs_rollout"), (int, float)) or h["vllm_order_gap_vs_rollout"] > 0.05:
                worse.append(f"loraround: head vllm_lora_rounding kept {h.get('kept_vllm_order')} vs rollout {h.get('kept_rollout')}, order after {h.get('lora_fused_passes_after')} (initial {h.get('lora_fused_passes_initial')})")
        if str((base or {}).get("unit")).startswith("z2882") and cell in ("moe", "moe_auto", "moeimp") and b.get("moe_backend") != h.get("moe_backend"):
            worse.append(f"{cell}: MoE backend {b.get('moe_backend')} at base, {h.get('moe_backend')} at head")
        if cell == "cputhr":
            if h.get("fake32_threads") != 16:
                worse.append(f"cputhr: head fit with 32 faked cores gives {h.get('fit_fake32')} (zoo #2839 cap 16)")
            if isinstance(h.get("cores"), int) and h["cores"] <= 16 and b.get("fit_real") != h.get("fit_real"):
                worse.append(f"cputhr: real fit differs base {b.get('fit_real')} vs head {h.get('fit_real')} on a {h.get('cores')}-core host")
        if cell == "rocmgate":
            if h.get("is_rocm_torch") is True and (h.get("grpo_fp32_lm_head_default") is not False or h.get("score_centering_mode") not in ("plain",) or h.get("truncated_support_auto") is not False):
                worse.append(f"rocmgate: ROCm head still takes a CUDA-only default (fp32 head {h.get('grpo_fp32_lm_head_default')}, score centering {h.get('score_centering_mode')}, truncated {h.get('truncated_support_auto')})")
            mb, mh = b.get("logprob_maxabs_vs_fp64"), h.get("logprob_maxabs_vs_fp64")
            if isinstance(mb, (int, float)) and isinstance(mh, (int, float)) and mh > max(5e-2, 2 * mb):
                worse.append(f"rocmgate: GRPO logprobs vs fp64 max abs {mh} at head vs {mb} at base")
        if cell == "lmga":
            why = h.get("layer_major_ineligible") or h.get("window_blocker")
            legit = isinstance(why, str) and why not in ("absent",) and not why.startswith("ERR") and not why.startswith("unsloth_zoo is too old")
            if not (isinstance(h.get("lm_windows"), int) and h["lm_windows"] > 0) and not legit:
                worse.append(f"lmga: head ran no layer-major window ({h.get('layer_major_stats')}) and recorded no ineligibility ({why})"[:300])
            off = hc.get("lmga_off")
            if _trained(off) and (off.get("losses") != h.get("losses") or off.get("grad_norms") != h.get("grad_norms")):
                worse.append(f"lmga: head losses / LoRA sha not bitwise equal to head lmga_off ({h.get('losses')} vs {off.get('losses')}; {h.get('grad_norms')} vs {off.get('grad_norms')})"[:300])
        if cell == "oomprobe":
            for name, p in (h.get("probes") or {}).items():
                if p.get("error"):
                    worse.append(f"oomprobe {name}: probe errored at head ({p.get('error')})"[:300])
                elif p.get("oom_raised") and (p.get("latched") or p.get("cached_after_oom") not in ("none", None)
                                             or (p.get("retry_op_errors") == 0 and p.get("cached_after_retry") in ("none", None))):
                    worse.append(f"oomprobe {name}: head latched after one OOM or recorded no verdict on retry (after oom {p.get('verdict_after_oom')} cached {p.get('cached_after_oom')}, retry {p.get('verdict_after_retry')} cached {p.get('cached_after_retry')}, retry ops {p.get('ops_on_retry')})"[:300])
        if cell == "grpo_sc" and not (h.get("sc_engaged") and h.get("packing_engaged")):
            worse.append(f"grpo_sc: head score centering {h.get('sc_engaged')} / sequence packing {h.get('packing_engaged')} (packed forwards {h.get('packed_forwards')}, zoo #2898 keeps packing on)")
        lm_design = cell == "lmga" and isinstance(h.get("lm_windows"), int) and h["lm_windows"] > 0  # layer-major windows hold every micro-batch's layer inputs
        if not gk_design and not sa_ok and not lm_design and cell not in NO_LOSS_EQ and isinstance(pb, (int, float)) and isinstance(ph, (int, float)) and ph > pb * MEM_RATIO + MEM_SLACK:
            worse.append(f"{cell}: peak allocated {ph} MiB vs base {pb} MiB")
        if not gk_design and (b.get("gc_calls") or 0) > 0 and not (h.get("gc_calls") or 0) > 0:
            worse.append(f"{cell}: layer gradient checkpointing ran at base ({b.get('gc_calls')} calls), 0 at head")
        if cell == "gemma4_gcrec" and b.get("recomputed") and not h.get("recomputed"):
            worse.append(f"gemma4_gcrec: decoder layers recomputed at base, not at head ({h.get('recompute_summary')})")
        if cell == "gemma4_gcrec" and len(((h.get("lost_checkpointing") or {}).get("lost") or [])) > len(((b.get("lost_checkpointing") or {}).get("lost") or [])):
            worse.append(f"gemma4_gcrec: more layer classes lost checkpointing at head {(h.get('lost_checkpointing') or {}).get('lost')}"[:300])
        if cell.startswith("moeaux_gc") and b.get("aux_gc_ok") and not h.get("aux_gc_ok"):
            worse.append(f"{cell}: aux-loss grad norm GC vs no GC within 2e-2 at base, not at head ({h.get('aux_gc_rel')})")
        if cell.startswith("moesft") and b.get("moesft_matches_stock") and not h.get("moesft_matches_stock"):
            worse.append(f"{cell}: step-1 SFT loss matched stock TRL at base, not at head (rel {h.get('rel_vs_stock')})")
        if cell.startswith("moesft") and b.get("moesft_keeps_aux") and not h.get("moesft_keeps_aux"):
            worse.append(f"{cell}: router aux loss kept at base, not at head ({h.get('step1_loss')} vs oracle {h.get('oracle_nll_plus_aux')})")
        if cell.startswith("lpadx"):
            def _mx(k):
                a, c = b.get(k), h.get(k)
                if not a or not c or len(a) != len(c):
                    return None
                fa = [x for r in a for x in (r if isinstance(r, list) else [r])]
                fc = [x for r in c for x in (r if isinstance(r, list) else [r])]
                return max(abs(x - y) for x, y in zip(fa, fc)) if len(fa) == len(fc) else None
            for k in ("real_lse_right", "real_logits8_right", "real_lse_left", "real_logits8_left"):
                d = _mx(k)
                h[f"_d_{k}"] = d
                if d is None or d > 5e-2:
                    worse.append(f"{cell}: {k} base vs head max abs diff {d}")
            for k in ("loss_right", "gnorm_right"):
                if isinstance(b.get(k), (int, float)) and isinstance(h.get(k), (int, float)):
                    d = abs(b[k] - h[k]) / max(1e-6, abs(b[k]))
                    h[f"_d_{k}"] = d
                    if d > 2e-3:
                        worse.append(f"{cell}: {k} differs base {b[k]} head {h[k]} (rel {d:.3g})")
            if isinstance(h.get("leak"), (int, float)) and h["leak"] > 1e-3:
                worse.append(f"{cell}: pad / first-real logits still move with later tokens at head (leak {h['leak']})")
        if cell.startswith("fpskip") or cell == "dsv4g":
            lb0, lh0 = b.get("step0_loss"), h.get("step0_loss")
            if isinstance(lb0, float) and isinstance(lh0, float) and abs(lb0 - lh0) > 1e-4 * max(1.0, abs(lb0)):
                worse.append(f"{cell}: step-0 loss {lh0} at head vs {lb0} at base")
            gb, gh = b.get("step0_grads") or {}, h.get("step0_grads") or {}
            if set(gb) != set(gh):
                worse.append(f"{cell}: LoRA tensor set differs ({len(gb)} base vs {len(gh)} head)")
            mx = 0.0
            for k in gb:
                vb, vh = gb.get(k), gh.get(k)
                if (vb is None) != (vh is None):
                    worse.append(f"{cell}: {k} grad None at one state only")
                    continue
                if vb and vh:
                    mx = max(mx, abs(vb[0] - vh[0]) / max(1e-6, abs(vb[0])))
            h["_grad_norm_max_rel"] = mx
            if mx > 1e-2:
                worse.append(f"{cell}: LoRA grad norm differs base vs head (max rel {mx:.3g})")
        if cell.startswith("rpack"):
            for k, floor in (("max_logit_maxabs", 5e-2), ("grad_max_rel", 2e-2), ("leak_others_maxabs", 1e-6)):
                vb, vh = b.get(k), h.get(k)
                if isinstance(vh, (int, float)) and vh > max(floor, 2 * (vb if isinstance(vb, (int, float)) else 0)):
                    worse.append(f"{cell}: packed vs per-document {k} {vh} at head vs {vb} at base")
        if cell.startswith("rlgen"):
            if b.get("rollout_shas") and b.get("rollout_shas") != h.get("rollout_shas"):
                worse.append(f"{cell}: rollout token ids differ base vs head ({b.get('rollout_shas')} vs {h.get('rollout_shas')})"[:300])
            if b.get("greedy_logits_sha") and b.get("greedy_logits_sha") != h.get("greedy_logits_sha"):
                worse.append(f"{cell}: greedy decode logits not bitwise base vs head")
            for k in ("skinny_calls_train", "skinny_calls_greedy"):
                if isinstance(b.get(k), int) and b[k] > 0 and h.get(k) != b[k]:
                    worse.append(f"{cell}: {k} {b[k]} at base, {h.get(k)} at head")
            fb_, fh_ = b.get("fold_stats") or {}, h.get("fold_stats") or {}
            if isinstance(fb_, dict) and isinstance(fh_, dict) and (fb_.get("engaged") or 0) > 0 and not (fh_.get("engaged") or 0) > 0:
                worse.append(f"{cell}: LoRA fold engaged at base, not at head ({fh_.get('refused')})")
        if cell == "f32na_llama" and (h.get("fp32_fused_bf16") or 0) > 0:
            worse.append(f"f32na_llama: float32 training without autocast took the bf16 fused route at head ({h.get('fp32_fused_bf16')})")
        if cell == "rlaux_mixtral" and b.get("rlaux_ok") and not h.get("rlaux_ok"):
            worse.append(f"rlaux_mixtral: router gradient matched the fp64 oracle at base, not at head ({h.get('router_grad_rel_max')})")
        if cell == "moesft_qwen35moe" and h.get("config_restored") is False:
            worse.append(f"moesft_qwen35moe: text_config coef not restored after training ({h.get('coef_after_train')})")
        if cell == "gkd" and (h.get("teacher_trainable") or 0) > (b.get("teacher_trainable") or 0):
            worse.append(f"gkd: teacher trainable params {b.get('teacher_trainable')} at base, {h.get('teacher_trainable')} at head")
        if cell == "gkd" and b.get("teacher_device") and h.get("teacher_device") != b.get("teacher_device"):
            worse.append(f"gkd: teacher on {h.get('teacher_device')} at head, {b.get('teacher_device')} at base")
        if cell.startswith("dec_"):
            for tag in ("default", "forced"):
                rb, rh = (b.get("decode_runs") or {}).get(tag), (h.get("decode_runs") or {}).get(tag)
                if rb and rh and rb.get("tokens") != rh.get("tokens"):
                    worse.append(f"{cell}: {tag} generate tokens differ base {rb.get('tokens')} vs head {rh.get('tokens')}"[:300])
        if cell.startswith("gen_"):  # unsloth #19420 / zoo #2757: tokens may change by design (the base drops the cache on 5.24)
            if b.get("cache_used") and not h.get("cache_used"):
                worse.append(f"{cell}: generate used the KV cache at base, not at head (input lens {h.get('input_lens')})"[:300])
            if b.get("tokens_eq_hf") and h.get("tokens_eq_hf") is False:
                worse.append(f"{cell}: tokens matched plain transformers at base, not at head ({h.get('first_diff_vs_hf')})")
        if cell.startswith("plain_"):  # unsloth #19464 / zoo #2768: plain transformers models after `import unsloth`
            if cell == "plain_after" and b.get("unsloth_fused") and not h.get("unsloth_fused"):
                worse.append(f"plain_after: the Unsloth model's logits were empty (fused lm_head + CE) at base, not at head {h.get('unsloth_logits_numels')}")
            for m, pb_ in (b.get("plain") or {}).items():
                ph_ = (h.get("plain") or {}).get(m) or {}
                if pb_.get("labels_logits_present") and not ph_.get("labels_logits_present"):
                    worse.append(f"{cell}/{m}: plain model kept its logits with labels at base, not at head ({ph_.get('labels_logits_type')})")
                for k in ("max_logit_diff", "loss_diff"):
                    xb, xh = pb_.get(k), ph_.get(k)
                    if isinstance(xb, (int, float)) and (not isinstance(xh, (int, float)) or xh > xb + 1e-6):
                        worse.append(f"{cell}/{m}: {k} vs a fresh process {xb} at base, {xh} at head")
                if pb_.get("gen_eq_ref") and not ph_.get("gen_eq_ref"):
                    worse.append(f"{cell}/{m}: greedy tokens equalled a fresh process at base, not at head")
        if cell == "bswap" and b.get("bswap_equal") and not h.get("bswap_equal"):
            worse.append(f"bswap: offload 2 equal to offload 0 at base, not at head (grad maxdiff "
                         f"{h.get('bswap_grad_maxdiff')}, losses {h.get('bswap_loss_ref_vs_swap')})")
        if cell == "bswap" and not any((b.get("bswap_grew") or {}).values()) and any((h.get("bswap_grew") or {}).values()):
            worse.append("bswap: slot pool grows at head, not at base")
        if cell.startswith("padmix"):
            gb_, gh_ = b.get("unique_graphs_per_step") or [], h.get("unique_graphs_per_step") or []
            if gb_ and gh_ and gh_[-1] > gb_[-1]:
                worse.append(f"{cell}: more compiled graphs at head {gh_} than base {gb_}")
        if cell in ("grpo_pg_long", "grpo_pg_long_kl") and not (h.get("pg_layouts") or 0) > 0:
            worse.append(f"grpo_pg_long: PrefixGrouper built no layout at head ({h.get('pg_layouts')}/{h.get('pg_build_calls')})")
        if cell == "grpo_pg_short" and (h.get("pg_layouts") or 0) > 0:
            worse.append(f"grpo_pg_short: saved-token gate did not decline at head ({h.get('pg_layouts')} layouts)")
        if cell == "grpo_txt" and b.get("seq_packing_grad_ok") == "True" and h.get("seq_packing_grad_ok") != "True":
            worse.append(f"grpo_txt: sequence packing on at base, {h.get('seq_packing_grad_ok')} at head")
        if cell == "sftdef_steps" and h.get("resolved_packing") and not b.get("resolved_packing"):
            worse.append("sftdef_steps: a max_steps run turned packing on at head")
        if cell == "fp32attn" and isinstance(h.get("max_abs_logprob_diff_vs_hf_fp32_eager"), (int, float)) \
                and h["max_abs_logprob_diff_vs_hf_fp32_eager"] > max(1e-3, 2 * (b.get("max_abs_logprob_diff_vs_hf_fp32_eager") or 0)):
            worse.append(f"fp32attn: head logprobs drift {h['max_abs_logprob_diff_vs_hf_fp32_eager']} from HF fp32 eager")
        if cell == "tphost" and h.get("engaged_on") and isinstance(h.get("max_loss_diff_on_vs_off"), (int, float)) \
                and (h["max_loss_diff_on_vs_off"] > 1e-5 or (h.get("max_grad_diff_on_vs_off") or 0) > 1e-5):
            worse.append(f"tphost: host embedding changes loss / grads at head ({h['max_loss_diff_on_vs_off']}, {h.get('max_grad_diff_on_vs_off')})")
        if cell == "fsdp2_gen" and isinstance(h.get("gen_modes"), dict):
            for mode, r in h["gen_modes"].items():
                if r.get("tokens_equal") is False or r.get("error"):
                    b_r = (b.get("gen_modes") or {}).get(mode) or {}
                    if b_r.get("tokens_equal") is True:
                        worse.append(f"fsdp2_gen: generate {mode} at head {r}")
        if cell == "fsdp2_io" and isinstance(h.get("max_loss_diff_vs_unsharded"), (int, float)) \
                and h["max_loss_diff_vs_unsharded"] > max(1e-4, 2 * (b.get("max_loss_diff_vs_unsharded") or 0)):
            worse.append(f"fsdp2_io: FSDP2 loss differs from the unsharded model by {h['max_loss_diff_vs_unsharded']} at head")
        if cell == "mrope_pack" and isinstance(b.get("leak"), (int, float)) and isinstance(h.get("leak"), (int, float)) \
                and h["leak"] > max(1e-3, b["leak"]):
            worse.append(f"mrope_pack: cross-document leak {h['leak']} at head vs {b['leak']} at base")
        if cell == "cp_ring_kernels":
            for dt, st in (b.get("ring_pinned_runs") or {}).items():
                if st == "ok" and (h.get("ring_pinned_runs") or {}).get(dt) != "ok":
                    worse.append(f"cp_ring_kernels: {dt} ran at base under the ring kernel list, refused at head")
        if cell.startswith("aol_") and b.get("assistant_only") and not h.get("assistant_only"):
            worse.append(f"{cell}: assistant-only labels at base, not at head")
        if cell == "plelens":
            gb_, gh_ = b.get("unique_graphs_per_step") or [], h.get("unique_graphs_per_step") or []
            if gb_ and gh_ and gh_[-1] > gb_[-1]:
                worse.append(f"plelens: more compiled graphs at head {gh_} than base {gb_}")
        if cell == "granite_gc" and (b.get("granite_grad_rel") or 0) < 2e-2 and (h.get("granite_grad_rel") or 0) >= 2e-2:
            worse.append(f"granite_gc: GC on vs off LoRA grad norm differs at head ({h.get('granite_grad_rel')})")
        if cell == "g2nr_flex" and isinstance(h.get("g2_grad_rel"), (int, float)) and h["g2_grad_rel"] >= 1e-3 \
                and not (isinstance(b.get("g2_grad_rel"), (int, float)) and b["g2_grad_rel"] >= 1e-3):
            worse.append(f"g2nr_flex: non-reentrant GC LoRA grads differ from no-GC at head (rel {h.get('g2_grad_rel')})")
        if cell == "bclens" and (h.get("recompile_logs") or 0) > (b.get("recompile_logs") or 0):
            worse.append(f"bclens: more recompiles at head ({h.get('recompile_logs')}) than base ({b.get('recompile_logs')})")
        if cell == "studiotok":
            for k in ("rows_sha_eager_routed", "rows_sha_in_process", "rows_sha_online_view", "num_proc_unvetoed",
                      "num_proc_routed", "add_special_tokens", "n_tokens"):
                if b.get(k) != h.get(k):
                    worse.append(f"studiotok: {k} base {b.get(k)!r} vs head {h.get(k)!r}"[:300])
            if not h.get("rows_identical_all_paths"):
                worse.append("studiotok: routed / in-process / online rows differ at head")
            ob, oh = b.get("online_decision"), h.get("online_decision")
            if isinstance(ob, dict) and isinstance(oh, dict) and ob.get("enabled") != oh.get("enabled"):
                worse.append(f"studiotok: online tokenization decision base {ob} vs head {oh}"[:300])
        if cell == "qvlmoe_aux" and b.get("fwd_aux_finite") and not h.get("fwd_aux_finite"):
            worse.append(f"qvlmoe_aux: finite aux_loss at base, not at head ({h.get('fwd_error')})")
        if cell == "tok_save" and b.get("reload_ok") and not h.get("reload_ok"):
            worse.append(f"tok_save: save / reload round trip broke at head ({h.get('reload_loss_rel')}, "
                         f"tokenizer {h.get('tokenizer_roundtrip')})")
        if cell == "lora_noac" and b.get("all_lora_grads_nonzero") and not h.get("all_lora_grads_nonzero"):
            worse.append(f"lora_noac: a LoRA tensor got no gradient at head ({h.get('lora_grads_nonzero')}/{h.get('lora_tensors')})")
        if cell.startswith("gc") and len(h.get("block_compile_failed_msgs") or []) > len(b.get("block_compile_failed_msgs") or []):
            worse.append(f"{cell}: more block compile failures at head: {h.get('block_compile_failed_msgs')}")
        if cell == "gcmem" and b.get("gc_engaged") and not h.get("gc_engaged"):
            worse.append(f"gcmem: layer GC saved memory at base (ratio {b.get('gc_mem_ratio')}), not at head "
                         f"(ratio {h.get('gc_mem_ratio')})")
        if cell == "rl_decode" and b.get("graphs_match_eager_after_step") and not h.get("graphs_match_eager_after_step"):
            worse.append(f"rl_decode: decode graphs diverge from eager after the step at head (rel {h.get('graphs_vs_eager_rel')})")
    g21w, g21n = _g21_head(base, head)
    worse.extend(g21w)
    g22w, g22n = _g22_head(base, head)
    worse.extend(g22w)
    g21n = g21n + g22n
    g23w, g23n = _g23_head(base, head)
    worse.extend(g23w)
    g21n = g21n + g23n
    for _f in (_g24a_head, _g24b_head, _g24c_head, _g25d_head, _g25e_head, _g25f_head, _g25g_head, _g26h_head, _g26i_head, _g29n2_head, _g29n1_head, _g29m1_head, _g29m3_head, _g29m2_head, _g28l3_head, _g28l2_head, _g28l1_head, _g27k_head, _g27j2_head, _g27j1_head):
        _w, _n = _f(base, head)
        worse.extend(_w)
        g21n = g21n + _n
    pb_, fb, cb = _pyt(base)
    ph_, fh, ch = _pyt(head)
    new_fail = sorted(fh - fb)
    if new_fail:
        worse.append("tests failing at head only: " + ", ".join(f"`{t.split('::')[-1]}`" for t in new_fail[:12]))
    new_crash = sorted(ch - cb)
    if new_crash:
        worse.append("test files crashing at head only: " + ", ".join(new_crash))
    detail = (f"newly training at head: {', '.join(fixed) or 'none'}; failing at both (pre-existing): "
              f"{'; '.join(both) or 'none'}; tests failing at both: "
              f"{', '.join(t.split('::')[-1] for t in sorted(fh & fb)[:10]) or 'none'}; "
              f"tests passing at head only: {len(ph_ - pb_ - fb)}"
              + (f"; gate 21 cells: {'; '.join(g21n)}" if g21n else ""))
    if worse:
        return True, "; ".join(worse) + ". " + detail
    return False, "no training cell or test that passed at the base fails at the head; " + detail


def _fmt(c):
    if not c:
        return "-"
    if c.get("cell") == "env" or "env" == c.get("_name"):
        return "ok" if c.get("stage") == "done" else f"FAIL {str(c.get('error'))[:80]}"
    if not _trained(c):
        return f"FAIL@{c.get('stage')} {str(c.get('error') or c.get('rc'))[:110]}"
    losses = c.get("losses") or []
    s = f"{losses[0]:.4f}->{losses[-1]:.4f}" if losses else "?"
    s += "" if c.get("decreasing") is None else (" dec" if c.get("decreasing") else " NOT-dec")
    s += f" pk={c.get('peak_alloc_mb')}M gc={c.get('gc_calls')}"
    dy = c.get("dynamo") or {}
    if dy.get("graph_breaks") is not None:
        s += f" gb={dy.get('graph_breaks')} g={dy.get('unique_graphs')}"
    prof = ((c.get("profile_step1") or c.get("profile_step") or {}).get("counts") or {})
    if prof.get("grouped_mm"):
        s += f" grouped_mm={prof['grouped_mm']}"
    if c.get("moe_backend"):
        s += f" backend={c['moe_backend']}"
    if c.get("lora_on_experts"):
        s += f" lora_experts={c['lora_on_experts']}"
    if "large_head_patch_returns" in c:
        s += f" lh_patch={c['large_head_patch_returns']}"
    if c.get("varlen_hits"):
        s += f" varlen={c['varlen_hits']}"
    for k in ("unsloth_fused", "unsloth_logits_numels", "plain", "cache_used", "input_lens", "cache_keys_seen", "tokens_eq_hf", "first_diff_vs_hf", "saved_for_backward", "step0_logits", "step0_loss", "_grad_norm_max_rel", "step0_grads_none", "lora_layers", "layer_select", "layer_calls_step0", "frozen_prefix_stats_delta", "route", "eager_wrapper_calls", "max_logit_maxabs", "grad_max_rel", "leak_others_maxabs", "ce_packed", "ce_docs", "loss_right", "loss_left", "gnorm_right", "leak_last_pad", "_d_real_lse_right", "_d_real_logits8_right", "_d_real_lse_left", "_d_real_logits8_left", "_d_loss_right", "_d_gnorm_right", "loss_right_after_left_step", "ckpt_coef", "trainer_router_aux_loss_coef", "oracle_nll_plus_ckpt_aux", "rel_vs_nll_plus_ckpt_aux", "moesft_ckpt_coef", "coef_after_train", "config_restored", "prefix_share_engaged", "prefix_share_declined", "prefix_share_verify", "recompute_summary", "recomputed", "gcon_mlp_total_per_step", "gcon_gc_calls_per_step", "control_ok", "gcoff_mlp_total_per_step", "gcoff_peak_alloc_mb", "lost_checkpointing", "layer_forward_names", "seq_packing_flags", "saved_attention_stats", "gc_save_attention_env", "autotune_calls", "warm_loss_eq", "run_attention_calls", "sdpa_q_dtypes", "max_abs_logprob_diff_vs_hf_fp32_eager", "has_flash", "has_xformers", "has_keeps_fp32", "param_dtype", "pg_build_calls", "pg_layouts", "pg_flags", "pg_enabled", "ga", "prompt_tokens", "pg_min_saved", "grad_norms", "beta", "atree_verdict", "atree_lines", "atree_rc", "engaged_on", "arms", "max_loss_diff_on_vs_off", "max_grad_diff_on_vs_off", "has_host_input_embedding", "decision_line", "torchrun_rc", "ranks", "rank_errors", "gen_modes", "has_generate_streams_blocks", "init_method", "backend", "has_set_unshard_async_op", "embed_on_cpu", "embed_device", "head_device", "embed_dtensor", "head_dtensor", "unshard_async_calls", "max_loss_diff_vs_unsharded", "shard_msg", "packed_rows_verdict", "text_prepended_hook", "leak", "leak_position_ids_shapes", "train_position_ids_shapes", "row_tokens", "indexer_vectorised", "stats_delta", "eos_counts", "assistant_only", "kept_tokens", "kept_image_tokens", "kept_labels_text", "collator_class", "ring_backends", "ring_pinned_runs", "processing_class_type", "trainer_processing_class", "hs_fallback_wrapped", "reward_margins", "ref_model_is_none", "resolved_packing", "resolved_padding_free", "global_steps", "pack_stats_after", "uncompiled_msgs", "attn_implementation", "flex_mask_keeps_padding_marker", "flex_mask_calls_per_step", "pattern", "guard_failures_per_step", "seq_packing_grad_ok", "rewards", "granite_gc_calls_on", "granite_kept_mib", "granite_loss_eq", "granite_grad_rel", "layer_forward_name", "seq_lens", "aux_gc_ok", "aux_gc_rel", "aux_loss_step0", "aux_loss_enabled", "router_logits_requested", "step1_loss", "stock_step1_loss", "oracle_nll", "oracle_nll_plus_aux", "rel_vs_stock", "rel_vs_nll_plus_aux", "rel_vs_nll_only", "stock_same_tokens", "moesft_matches_stock", "moesft_keeps_aux", "moesft_drops_aux", "teacher_device", "teacher_trainable", "trainer_class", "tokens", "decode_forced_eq_default", "graph_backend_available", "bswap_equal", "bswap_grad_maxdiff", "n_layers", "layer_forward_names", "block_modes_",  "bswap_grads_compared", "bswap_grew", "slot_pool_message", "ckpt_in_forward", "unsloth_offload_refusal", "swapped_indices", "recompile_logs", "unique_graphs_per_step", "reload_ok", "reload_loss_rel", "ddp_find_unused_default", "loader", "block_modes", "block_compile_failed_msgs", "lora_out_dtypes", "lora_grads_nonzero", "lora_tensors", "fp32_fused_hook", "fp32_fused_calls", "fp32_fused_bf16", "bf16_autocast_only_modules", "fused_qkv_layers", "param_dtype_after", "pinned_in_config", "use_reentrant_config", "use_reentrant_after_init", "aux_loss_enabled", "n_gates", "gates_with_grad", "router_grad_rel_max", "router_grad_rel_vs_nll_only_max", "rlaux_keeps_aux", "rlaux_ok", "train_device", "dora_triton_loaded", "dora_triton_kernel_ok", "dora_cross_term", "dora_mm_out_dtype", "head_chunked_calls", "lm_head_lora_tensors", "lm_head_lora_B_moved", "module_head_calls", "lm_head_type", "fold_stats", "skinny_triton_loaded", "skinny_calls_train", "skinny_calls_greedy", "rollout_shas", "greedy_logits_sha", "gc_kept_max", "kept_default", "kept_vllm_order", "kept_rollout", "vllm_order_eq_rollout", "lora_fused_passes_after", "thread_cap", "cores", "fit_real", "fit_fake32", "moe_backend", "moe_probe_state", "grouped_mm_trains_on", "torch_version_hip", "is_rocm_torch", "grpo_fp32_lm_head_default", "truncated_support_auto", "score_centering_mode", "logprob_dtype", "logprob_maxabs_vs_fp64", "probe_at_import", "probe_after_load", "import_unsloth_s", "load_train_s",
              "g2_grad_rel", "g2_ref", "g2_gc", "fix_installed", "fw_bw_graph_calls", "fw_bw_graph_calls_under_hooks", "nonre_flag",
              "packing_installed", "lean_lora_layers", "prefetch_loader", "engaged", "grpo_fused_engaged", "dpo_chunked_engaged", "grouped_available", "fwd_rel", "bwd_rel",
              "triton_version", "dpo_chunked_calls", "trl_has_concatenated_forward", "expert_param_types",
              "packed_expert_stats_delta", "fused_calls_delta"):
        if k in c:
            s += f" {k}={c[k]}"
    if "gc_mem_ratio" in c:
        s += f" gc_engaged={c.get('gc_engaged')} mem_ratio(on/off)={c.get('gc_mem_ratio')}"
    if "graphs_match_eager_after_step" in c:
        s += f" graphs==eager:{c['graphs_match_eager_after_step']} rel={c.get('graphs_vs_eager_rel'):.2g}"
    if c.get("vision_layer_calls"):
        s += " vlayer=" + ",".join(f"{k}:{v.get('ok')}" for k, v in c["vision_layer_calls"].items())
    return s


def table(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}
    unit = h.get("unit") or b.get("unit") or "?"
    rows = [f"Unit `{unit}` on `{h.get('platform') or b.get('platform')}`. Companion: base "
            f"`{str((b.get('companion') or {}).get('sha'))[:10]}`, head `{str((h.get('companion') or {}).get('sha'))[:10]}`.",
            "", "| cell | base | head |", "|---|---|---|"]
    names = [n for n in list(_cells(b)) + [n for n in _cells(h) if n not in _cells(b)]]
    for n in names:
        rows.append(f"| {n} | {_fmt(_cells(b).get(n))} | {_fmt(_cells(h).get(n))} |")
    env = (_cells(h).get("env") or {})
    if env:
        rows += ["", f"env (head): triton_kernel={env.get('triton_kernel')} torch_compile={env.get('torch_compile')} "
                 f"bnb_nf4_finite={env.get('bnb_nf4_finite')} inductor_use_block_ptr={env.get('inductor_use_block_ptr')} "
                 f"triton_has_block_ptr={env.get('triton_has_block_ptr')} moe_backend_default={env.get('moe_backend_default')}"]
    benv = (_cells(b).get("env") or {})
    if benv and "inductor_use_block_ptr" in benv:
        rows.append(f"env (base): inductor_use_block_ptr={benv.get('inductor_use_block_ptr')}")
    rows.append("")
    rows.append("Versions (head): " + str((h.get("env") or {}).get("env")))
    spreads = {c: _aa_spread(b, c) for c in ("flm16", "moe")}
    rows.append(f"A/A spread at base (max rel per-step loss diff): {spreads}; loss tolerance floor {RTOL}")
    for key in ("pytest", "pytest_companion"):
        for name, o in (("base", b), ("head", h)):
            p = o.get(key)
            if p is not None:
                rows.append(f"{key} {name}: passed={p.get('n_passed')} failed={p.get('n_failed')} "
                            f"skipped={p.get('n_skipped')} absent={p.get('absent_at_this_state')} "
                            f"crashed={p.get('crashed_files')}")
    if unit in NOTES:
        rows += ["", f"ROCm applicability: {NOTES[unit]}"]
    return "\n".join(rows)
