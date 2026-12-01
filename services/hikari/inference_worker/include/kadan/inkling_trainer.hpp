#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kadan/inkling_adapter.hpp"

namespace kadan {

// Versioned binary training checkpoint format ("KADN_TRN" v1) persisting FP32
// master weights, FP32 AdamW first/second moments, step counter, dataset cursor,
// and config so piecemeal multi-night training resumes losslessly after preemption.
inline constexpr std::array<char, 8> kInklingTrainCkptMagic = {
    'K', 'A', 'D', 'N', '_', 'T', 'R', 'N'
};
inline constexpr std::uint32_t kInklingTrainCkptVersion = 1;
inline constexpr std::size_t kMaxTrainCkptBytes = 2ULL * 1024 * 1024 * 1024;

struct AdapterTrainConfig {
    AdapterDomain domain = AdapterDomain::cognitive;
    AdapterKind adapter_kind = AdapterKind::lora;
    std::uint16_t lora_rank = 16;
    float lora_alpha = 32.0f;
    std::uint16_t residual_ffn_dim = 0;  // 0 for cognitive; 128 or 256 for chat/harness
    float ffn_scale = 1.0f;

    float learning_rate = 2e-4f;
    float min_learning_rate = 2e-5f;
    float weight_decay = 0.01f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;

    // 3x loop stability controls for blk.6..17 (executed 3 times per token)
    float max_grad_norm = 1.0f;
    float loop_grad_clip_norm = 0.5f;
    float loop_residual_scale = 0.5f;

    // Optional KL anchoring weight using scale=0 reference log-probs
    float kl_beta = 0.0f;

    std::size_t grad_accum_steps = 4;
    std::size_t max_steps = 100;
    std::size_t max_steps_this_slice = 25;
    std::size_t warmup_steps = 10;
    std::size_t max_seq_len = 2048;
    std::uint64_t seed = 42;

    std::string adapter_id;
    std::string base_model_id;
    std::string weight_variant = "base";
    std::string quant = "iq4-nl";
};

struct TrainingExample {
    std::vector<unsigned> tokens;
    // Per-token mask (same length as `tokens`): 1 for assistant reasoning/reply/tool
    // target positions, 0 for system/user prompt positions (never trained on).
    std::vector<std::uint8_t> assistant_mask;
    // Per-example scalar advantage weight `w_i` (Advantage-Weighted RFT).
    float advantage_weight = 1.0f;
    // Optional contrastive negative trajectory (e.g. bloated vs short_verified).
    std::vector<unsigned> rejected_tokens;
    std::vector<std::uint8_t> rejected_mask;
};

struct TrainingVramEstimate {
    std::size_t trainable_params = 0;
    std::size_t optimizer_state_bytes = 0;  // FP32 weights + grad + AdamW m/v
    std::size_t activation_ckpt_bytes = 0;  // 48-slot FP16 checkpoints + layer scratch
    std::size_t frozen_cognitive_bytes = 0;
    std::size_t total_training_bytes = 0;
};

struct TrainingTierRecommendation {
    bool supported = false;
    std::uint16_t recommended_ffn_dim = 0;  // 0 (unsupported), 128, or 256
    std::uint16_t recommended_cognitive_rank = 0;
    std::uint16_t recommended_domain_rank = 0;
    std::size_t recommended_max_seq_len = 0;
    std::size_t estimated_training_vram_bytes = 0;
    std::string reason;
};

// Validates training configuration, domain/variant rules, and stability bounds.
void validate_train_config(const AdapterTrainConfig& config);

// Exact physical VRAM accounting for training ONE adapter at a time with
// activation checkpointing across Inkling's 24 physical / 48 logical slots.
TrainingVramEstimate inkling_training_vram_bytes(
    const AdapterTrainConfig& config, std::size_t frozen_cognitive_rank = 0
);

// Auto-sizes d_ff (128 vs 256) and LoRA ranks from available GPU headroom above
// the resident model footprint, refusing cleanly when hardware cannot fit.
TrainingTierRecommendation recommend_training_tier(
    std::size_t available_vram_bytes, std::size_t base_model_vram_bytes
);

// FP32 trainable parameter tensor with gradient accumulator and AdamW moments.
struct TrainableTensor {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<float> weight;
    std::vector<float> grad;
    std::vector<float> m;
    std::vector<float> v;

    std::size_t size() const {
        return rows * cols;
    }

    void resize_zero(std::size_t r, std::size_t c) {
        rows = r;
        cols = c;
        const std::size_t n = r * c;
        weight.assign(n, 0.0f);
        grad.assign(n, 0.0f);
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
    }

    void zero_grad() {
        std::fill(grad.begin(), grad.end(), 0.0f);
    }
};

struct TrainableLoraPair {
    LoraTargetKey key{};
    std::size_t in = 0;
    std::size_t out = 0;
    std::size_t rank = 0;
    TrainableTensor a;  // [rank, in]
    TrainableTensor b;  // [out, rank] (strictly zero-initialized on fresh build)
};

struct TrainableResidualFfnLayer {
    std::uint8_t phys_layer = 0;
    std::size_t hidden_dim = 0;
    std::size_t embd_dim = InklingGeometry::n_embd;
    TrainableTensor w_gate;  // [hidden_dim, embd_dim]
    TrainableTensor w_up;    // [hidden_dim, embd_dim]
    TrainableTensor w_down;  // [embd_dim, hidden_dim] (strictly zero-initialized)
};

struct AdapterTrainState {
    AdapterTrainConfig config;
    std::uint64_t step = 0;
    std::uint64_t dataset_cursor = 0;
    double cumulative_loss = 0.0;
    std::uint64_t loss_samples = 0;
    std::vector<TrainableLoraPair> lora_layers;
    std::vector<TrainableResidualFfnLayer> residual_ffn_layers;

    void zero_grads();
    std::size_t total_parameters() const;
};

// Allocates and initializes a fresh training state for Inkling 2 Mini's dense
// targets (all 264 LoRA targets and/or 24 Residual FFN layers), enforcing strict
// zero-init on LoRA B and Residual FFN W_down.
AdapterTrainState init_fresh_train_state(const AdapterTrainConfig& config);

// Exports current FP32 master weights as a validated FP16 InklingAdapter ready
// for staging slot evaluation or promotion.
InklingAdapter export_fp16_adapter(const AdapterTrainState& state);

// ============================================================================
// Differentiable LoRA & Shared Residual FFN Forward/Backward Primitives
// (exact analytical gradients, accumulate `+=` across 3x loop passes)
// ============================================================================

// Computes y[r, o] += scale * (alpha / rank) * (B (A x))[r, o], caching mid = A x
// ([rows, rank]) for backward.
void lora_forward_train(
    const TrainableLoraPair& pair,
    std::span<const float> x,
    std::span<float> y,
    std::span<float> mid_out,
    std::size_t rows,
    float alpha,
    float scale
);

// Exact analytical backward for LoRA:
//   dB += s * dy^T * mid
//   dA += s * (B^T * dy)^T * x
//   dx += s * A^T * (B^T * dy)   (when dx is non-empty)
// Accumulates (`+=`) into pair.a.grad and pair.b.grad so 3x loop passes on
// blk.6..17 accumulate losslessly into the same physical parameter buffers.
void lora_backward_accumulate(
    TrainableLoraPair& pair,
    std::span<const float> x,
    std::span<const float> mid,
    std::span<const float> dy,
    std::span<float> dx_accum,
    std::size_t rows,
    float alpha,
    float scale
);

// Backward pass through a FROZEN promoted `cognitive` LoRA (stacked sequential
// training): propagates `dx += scale * A_cog^T (B_cog^T dy)` without allocating
// or mutating any optimizer state for `cognitive`.
void frozen_lora_backward_input(
    const StackedLoraEntry& frozen_entry,
    std::span<const float> dy,
    std::span<float> dx_accum,
    std::size_t rows,
    float scale
);

struct ResidualFfnActivationCache {
    std::vector<float> gate_pre;  // [rows, hidden_dim]
    std::vector<float> up_pre;    // [rows, hidden_dim]
    std::vector<float> act_mid;   // [rows, hidden_dim] = SiLU(gate_pre) * up_pre
};

// Computes y[r, d] += ffn_scale * W_down(SiLU(W_gate x) * (W_up x))[r, d]
// and saves activations needed for backward.
void residual_ffn_forward_train(
    const TrainableResidualFfnLayer& layer,
    std::span<const float> x,
    std::span<float> y,
    ResidualFfnActivationCache& cache,
    std::size_t rows,
    float ffn_scale
);

// Exact analytical backward for Shared Residual FFN ("129th Expert"),
// accumulating (`+=`) into layer.{w_gate,w_up,w_down}.grad and optional `dx_accum`.
void residual_ffn_backward_accumulate(
    TrainableResidualFfnLayer& layer,
    std::span<const float> x,
    const ResidualFfnActivationCache& cache,
    std::span<const float> dy,
    std::span<float> dx_accum,
    std::size_t rows,
    float ffn_scale
);

// ============================================================================
// Advantage-Weighted Masked Assistant Loss & Zero-VRAM Reference Hook
// ============================================================================

struct LossMetrics {
    float ce_loss = 0.0f;
    float kl_loss = 0.0f;
    float total_loss = 0.0f;
    std::size_t active_assistant_tokens = 0;
};

// Computes per-position target log-probabilities from a `scale=0` reference
// forward pass (zero extra base-model VRAM). Masked-out positions get 0.0f.
std::vector<float> compute_reference_log_probs(
    std::span<const float> ref_logits,  // [seq_len, vocab]
    std::span<const unsigned> targets,  // [seq_len]
    std::span<const std::uint8_t> assistant_mask,
    std::size_t vocab_size
);

// Computes masked assistant-only cross-entropy loss scaled by scalar
// `advantage_weight` (`w_i`), plus optional KL anchor penalty against
// `ref_log_probs` (when non-empty and `kl_beta > 0`), writing exact `d_logits`.
// Tokens where `assistant_mask[t] == 0` receive strictly 0.0f gradient.
LossMetrics compute_weighted_assistant_loss(
    std::span<const float> logits,      // [seq_len, vocab]
    std::span<const unsigned> targets,  // [seq_len]
    std::span<const std::uint8_t> assistant_mask,
    std::size_t vocab_size,
    float advantage_weight,
    std::span<float> d_logits_out,              // [seq_len, vocab]
    std::span<const float> ref_log_probs = {},  // optional [seq_len] from scale=0 pass
    float kl_beta = 0.0f
);

// ============================================================================
// Optimizer, 3x Loop Stability Clipping, & Atomic Staging Checkpoints
// ============================================================================

struct StepStats {
    bool applied = false;
    float learning_rate = 0.0f;
    float loop_grad_norm = 0.0f;
    float global_grad_norm = 0.0f;
};

// Cosine decay with linear warmup.
float scheduled_learning_rate(std::uint64_t step, const AdapterTrainConfig& config);

// Applies 3x loop residual scaling + per-loop-group gradient clipping on
// blk.6..17, then global L2 norm clipping, then one FP32 AdamW update.
// Returns `applied = false` (leaving weights untouched) if any gradient is non-finite.
StepStats clip_and_adamw_step(AdapterTrainState& state);

// Versioned binary serialization & atomic on-disk checkpoint save/load
// ("KADN_TRN" v1) for piecemeal multi-night staging across Linux and Windows.
std::vector<std::byte> serialize_training_checkpoint(const AdapterTrainState& state);
AdapterTrainState parse_training_checkpoint(std::span<const std::byte> bytes);
void save_training_checkpoint_atomic(
    const std::filesystem::path& path, const AdapterTrainState& state
);
AdapterTrainState load_training_checkpoint(const std::filesystem::path& path);

// ============================================================================
// Piecemeal Multi-Night Slice Driver with Step-Boundary Preemption
// ============================================================================

enum class TrainingSliceStatus : std::uint8_t {
    completed = 0,
    paused_for_night = 1,
    preempted = 2,
    failed = 3,
};

std::string_view training_slice_status_name(TrainingSliceStatus status);

struct TrainingSliceResult {
    TrainingSliceStatus status = TrainingSliceStatus::failed;
    std::uint64_t steps_completed_in_slice = 0;
    std::uint64_t total_steps = 0;
    std::uint64_t max_steps = 0;
    float mean_loss = 0.0f;
    std::string error;
};

// Callback invoked per micro-batch to run forward+backward (or reference pass)
// and accumulate gradients into `state`. Returns micro-batch loss.
using MicroBatchStepFn = std::function<float(
    AdapterTrainState& state,
    const TrainingExample& example,
    float accum_scale,
    const std::atomic_bool& cancel
)>;

// Executes up to `config.max_steps_this_slice` optimizer steps toward
// `config.max_steps`, polling `cancel` at every micro-batch and step boundary.
// Persists atomic staging checkpoint on pause/preemption and exports the final
// FP16 adapter ONLY when `state.step >= config.max_steps`.
TrainingSliceResult run_piecemeal_training_slice(
    AdapterTrainState& state,
    std::span<const TrainingExample> dataset,
    const MicroBatchStepFn& micro_step_fn,
    const std::filesystem::path& staging_ckpt_path,
    const std::filesystem::path& staging_adapter_path,
    const std::atomic_bool& cancel,
    const std::function<void(std::uint64_t step, std::uint64_t max_steps, float loss)>&
        progress = {}
);

}  // namespace kadan
