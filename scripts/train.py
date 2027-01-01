"""Pre-train a model from scratch.

    python scripts/train.py --preset nano --steps 1500        # CPU, a few minutes
    python scripts/train.py --preset micro --steps 5000       # GPU / Colab
    torchrun --nproc_per_node 2 scripts/train.py --preset nano --batch-size 16   # data-parallel
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.config import PRESETS  # noqa: E402
from llm.data import TokenDataset  # noqa: E402
from llm.distributed import cleanup_distributed, setup_distributed  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="nano", choices=list(PRESETS))
    ap.add_argument("--data", default="data/corpus.txt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out-dir", default="checkpoints", help="where best.pt / last.pt are written")
    ap.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"],
                    help="muon = Muon on hidden matrices + AdamW on the rest (see docs/advanced/muon.md)")
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "wsd"],
                    help="wsd = Warmup-Stable-Decay (see docs/advanced/wsd-schedule.md)")
    ap.add_argument("--decay-frac", type=float, default=0.2, help="wsd: fraction of steps spent decaying")
    ap.add_argument("--decay-shape", default="sqrt", choices=["linear", "cosine", "sqrt"], help="wsd decay curve")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1, help="final LR as a fraction of --lr")
    ap.add_argument("--experts", type=int, default=0, help="Mixture of Experts: number of experts (0 = dense)")
    ap.add_argument("--top-k", type=int, default=2, help="experts used per token")
    ap.add_argument("--shared-experts", type=int, default=0, help="always-on shared experts (DeepSeek-MoE)")
    ap.add_argument("--moe-balance", default="aux", choices=["aux", "bias"],
                    help="aux = load-balancing loss, bias = aux-loss-free (DeepSeek-V3)")
    ap.add_argument("--moe-bias-rate", type=float, default=1e-3, help="bias step for --moe-balance bias")
    ap.add_argument("--qk-norm", action="store_true", help="RMSNorm on query/key heads (OLMo 2 / Qwen3)")
    ap.add_argument("--attn-softcap", type=float, default=0.0, help="soft-cap attention scores, e.g. 50")
    ap.add_argument("--final-softcap", type=float, default=0.0, help="soft-cap output logits, e.g. 30")
    ap.add_argument("--sliding-window", type=int, default=0, help="local attention window, e.g. 32 (Mistral / Gemma)")
    ap.add_argument("--global-every", type=int, default=0, help="every N-th layer keeps full attention (Gemma 2: 2)")
    ap.add_argument("--mla-kv-rank", type=int, default=0, help="Multi-head Latent Attention latent size, e.g. 32 (DeepSeek)")
    ap.add_argument("--mla-rope-dim", type=int, default=16, help="decoupled RoPE dims under MLA")
    ap.add_argument("--mla-q-rank", type=int, default=0, help="low-rank query compression under MLA, e.g. 64 (0 = off)")
    ap.add_argument("--mla-split-kv", action="store_true", help="MLA: separate latents for keys and values (2x cache)")
    ap.add_argument("--mla-nope-gate", action="store_true", help="MLA: learned per-head scale (init 0) on the content logits")
    ap.add_argument("--mla-nope-gate-frozen", action="store_true",
                    help="MLA with --mla-nope-gate: keep the gate fixed at 0 (no content logits)")
    ap.add_argument("--mla-v-skip", type=int, nargs=2, default=None, metavar=("HOLD", "DECAY"),
                    help="MLA: value skip from x, alpha = 1 for HOLD steps then linear to 0 over DECAY (training scaffold)")
    ap.add_argument("--mla-uv-zero", action="store_true", help="MLA: initialise W_uv (latent -> values) at 0")
    ap.add_argument("--mla-uv-ramp", action="store_true",
                    help="MLA with --mla-v-skip: latent values scaled by (1 - alpha), handed in as the skip anneals")
    ap.add_argument("--mla-up-std", type=float, default=0.0, help="MLA: init std of W_uk / W_uv (0 = 0.02)")
    ap.add_argument("--rope-scaling", default="", choices=["", "linear", "ntk", "yarn"],
                    help="RoPE scaling for longer context (see docs/advanced/rope-scaling.md)")
    ap.add_argument("--rope-factor", type=float, default=1.0, help="context extension factor, e.g. 4")
    ap.add_argument("--rope-original-context", type=int, default=0, help="length RoPE was trained at (0 = preset)")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="recompute activations in backward to save memory (see docs/advanced/gradient-checkpointing.md)")
    ap.add_argument("--checkpoint-every", type=int, default=1, help="checkpoint every N-th block (with --grad-checkpoint)")
    ap.add_argument("--mtp-depth", type=int, default=0,
                    help="multi-token prediction: extra future tokens per position, e.g. 1 (see docs/advanced/multi-token-prediction.md)")
    ap.add_argument("--mtp-weight", type=float, default=0.3, help="weight λ of the MTP loss")
    ap.add_argument("--attn-gate", default="", choices=["", "headwise", "elementwise"],
                    help="sigmoid gate on the attention output (Qwen3-Next: elementwise)")
    ap.add_argument("--attn-sinks", action="store_true",
                    help="learned attention-sink logit per head (gpt-oss), see llm/attention_sinks.py")
    ap.add_argument("--deltanet-ratio", type=int, default=0,
                    help="hybrid stack: N Gated DeltaNet layers per attention layer, e.g. 3 (Qwen3-Next), see llm/gated_deltanet.py")
    ap.add_argument("--deltanet-gate", default="head", choices=["head", "channel"],
                    help="DeltaNet decay gate: per head (Gated DeltaNet) or per key channel (Kimi Delta Attention, llm/kda.py)")
    ap.add_argument("--kda-chunk", default="flat", choices=["flat", "two_level"],
                    help="KDA chunked kernel: 16-token chunks or 64-token two-level chunks (same numbers, llm/kda.py)")
    ap.add_argument("--kda-out-gate", default="silu", choices=["silu", "sigmoid", "lowrank_sigmoid"],
                    help="KDA output gate: full-rank SiLU (default), full-rank sigmoid or Kimi Linear's low-rank sigmoid")
    ap.add_argument("--kda-out-gate-bias", type=float, default=0.0,
                    help="initial bias of the low-rank sigmoid output gate (e.g. -3: gates start almost shut)")
    ap.add_argument("--dsa-topk", type=int, default=0,
                    help="DeepSeek Sparse Attention: keys per query picked by a lightning indexer (0 = dense)")
    ap.add_argument("--dsa-index-heads", type=int, default=4, help="lightning-indexer heads")
    ap.add_argument("--dsa-dense-steps", type=int, default=0,
                    help="dense warm-up steps (indexer learns by imitation) before switching to top-k")
    ap.add_argument("--backend", default=None, choices=[None, "gloo", "nccl"],
                    help="torchrun process-group backend (default: nccl on GPU, gloo on CPU)")
    a = ap.parse_args()
    env = setup_distributed(a.backend)   # no-op unless launched with torchrun (WORLD_SIZE > 1)

    tok = BPETokenizer.load(a.tokenizer)
    cfg = PRESETS[a.preset]
    cfg.vocab_size = tok.vocab_size
    cfg.n_experts, cfg.moe_top_k = a.experts, a.top_k
    cfg.moe_shared_experts, cfg.moe_balance, cfg.moe_bias_rate = a.shared_experts, a.moe_balance, a.moe_bias_rate
    cfg.qk_norm, cfg.attn_softcap, cfg.final_softcap = a.qk_norm, a.attn_softcap, a.final_softcap
    cfg.sliding_window, cfg.global_every = a.sliding_window, a.global_every
    cfg.mla_kv_rank, cfg.mla_rope_dim, cfg.mla_q_rank = a.mla_kv_rank, a.mla_rope_dim, a.mla_q_rank
    cfg.mla_split_kv, cfg.mla_up_std, cfg.mla_nope_gate = a.mla_split_kv, a.mla_up_std, a.mla_nope_gate
    cfg.mla_nope_gate_frozen = a.mla_nope_gate_frozen
    cfg.mla_v_skip = a.mla_v_skip is not None
    cfg.mla_uv_init, cfg.mla_uv_ramp = ("zero" if a.mla_uv_zero else ""), a.mla_uv_ramp
    cfg.rope_scaling, cfg.rope_factor, cfg.rope_original_context = a.rope_scaling, a.rope_factor, a.rope_original_context
    cfg.grad_checkpoint, cfg.checkpoint_every = a.grad_checkpoint, a.checkpoint_every
    cfg.mtp_depth, cfg.mtp_weight = a.mtp_depth, a.mtp_weight
    cfg.attn_gate = a.attn_gate
    cfg.attn_sinks = a.attn_sinks
    cfg.deltanet_ratio = a.deltanet_ratio
    cfg.deltanet_gate = a.deltanet_gate
    cfg.kda_chunk = a.kda_chunk
    cfg.kda_out_gate = a.kda_out_gate
    cfg.kda_out_gate_bias = a.kda_out_gate_bias
    cfg.dsa_topk, cfg.dsa_index_heads = a.dsa_topk, a.dsa_index_heads
    ds = TokenDataset.from_text_file(a.data, tok, cfg.context_length)
    model = GPT(cfg)
    tc = TrainConfig(max_steps=a.steps, batch_size=a.batch_size, lr=a.lr, compile=a.compile, optimizer=a.optimizer,
                     schedule=a.schedule, decay_frac=a.decay_frac, decay_shape=a.decay_shape, min_lr_ratio=a.min_lr_ratio,
                     eval_every=max(50, a.steps // 10), warmup_steps=min(100, a.steps // 10), out_dir=a.out_dir,
                     dsa_dense_steps=a.dsa_dense_steps,
                     mla_v_skip_hold=(a.mla_v_skip or (0, 0))[0], mla_v_skip_decay=(a.mla_v_skip or (0, 0))[1])
    model = train(model, ds, tc, device=env.device if env.enabled else None)
    if env.enabled:
        cleanup_distributed()
    if not env.is_main:
        return
    try:  # sampling is built in chapter 4
        from llm.generate import generate
    except ImportError:
        return
    print("\n--- sample ---")
    print(generate(model, tok, "ROMEO:", max_new_tokens=120))


if __name__ == "__main__":
    main()
