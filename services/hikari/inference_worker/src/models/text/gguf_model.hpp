#pragma once
#include "kadan/text_projection_timing.hpp"
#include "kadan/text_state.hpp"
// Shared pieces of the native GGUF text models: tensor binding, bounded device
// projections, F32 layer math and the per-architecture model interface. Layer
// math follows llama.cpp's GGUF graphs and uses F32 activation arithmetic.
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gguf_placement.hpp"
#include "kadan/dense_compute.hpp"
#include "kadan/gguf_checkpoint.hpp"
#include "kadan/gguf_text.hpp"

namespace kadan::text {
using Vec = std::vector<float>;
using Progress = std::function<void(const char*, std::size_t)>;

void need(bool condition, const char* error);

// Persistent host threads for independent layer math and host-resident
// experts. run() includes the caller; start()/wait() leave it free (for the
// device batch). The first exception is rethrown after every index finishes.
class Workers {
public:
    explicit Workers(std::size_t threads);
    ~Workers();
    Workers(const Workers&) = delete;
    Workers& operator=(const Workers&) = delete;
    void run(std::size_t count, const std::function<void(std::size_t)>& body);
    void start(std::size_t count, std::function<void(std::size_t)> body);
    void wait();

private:
    void work();
    void drain();

    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::vector<std::thread> threads_;
    std::function<void(std::size_t)> task_;
    std::size_t count_ = 0, generation_ = 0;
    std::atomic<std::size_t> generation_atomic_{0}, active_atomic_{0},
        sleeping_workers_{0};
    std::atomic<std::size_t> next_{0};
    std::exception_ptr error_;
    std::atomic<bool> stop_atomic_{false}, waiter_sleeping_{false};
    bool started_ = false;
};

// Every tensor of the checkpoint is bound to an exact GGML shape (columns,
// rows, experts) or explicitly skipped before execution starts.
class GgufWeights {
public:
    GgufWeights(
        const char* root,
        const std::atomic_bool* cancel,
        const char* companion_ple = nullptr
    );
    ~GgufWeights();

    const checkpoint::GgufCheckpoint& gguf() const {
        return *gguf_;
    }

    const std::string& root() const noexcept {
        return root_;
    }

    void set_cancel(const std::atomic_bool& cancel) {
        cancel_ = &cancel;
    }

    void check_cancel() const;

    const std::atomic_bool& cancel() const {
        return *cancel_;
    }

    // F32 parameters read whole on the host.
    void vector(const std::string& name, std::initializer_list<std::uint64_t> shape);
    // A matrix or expert stack: F32 or any gguf::Encoding.
    void matrix(
        const std::string& name,
        std::size_t rows,
        std::size_t columns,
        std::size_t experts = 1
    );
    // A table read by rows() or decode() only; never placed on a device.
    void table(
        const std::string& name,
        std::size_t rows,
        std::size_t columns,
        std::size_t experts = 1
    );
    void skip(std::string_view prefix);
    void finish();
    Vec read(const std::string& name) const;
    // Every decoded value of a small table, expert-major then row-major.
    Vec decode(const std::string& name) const;
    // Decoded whole rows of a matrix or table, for embedding lookups.
    void
    rows(const std::string& name, std::size_t first, std::span<float> output) const;
    // Decoded non-contiguous whole rows of a table (e.g. Engram/PLE gather).
    void gather_rows(
        const std::string& name,
        std::span<const std::uint64_t> row_indices,
        std::span<float> output
    ) const;
    // Loads a bound 2D table's packed bytes into host RAM if it fits within
    // `budget_bytes`. Returns true if resident (newly or already); false if
    // larger than budget (lookups continue streaming via pread / overlapped I/O).
    bool pin_table_in_ram(const std::string& name, Bytes budget_bytes) const;
    bool table_in_ram(const std::string& name) const;
    void release_table_ram(const std::string& name) const;
    Bytes table_bytes(const std::string& name) const;
    // input holds whole rows of `columns`; returns rows of `rows`.
    Vec project(
        DenseCompute& compute,
        const std::string& name,
        std::span<const float> input,
        std::size_t expert = 0
    ) const;

    struct Projection {
        std::string name;
        std::span<const float> input;
        std::size_t expert = 0;
    };

    // Independent projections in one device submission when every input is a
    // few decode rows or a routed expert's rows; otherwise each runs as
    // project() would.
    std::vector<Vec> project(DenseCompute& compute, std::span<const Projection>) const;
    void check_unchanged() const;

    // Host RAM for weight slices that do not win device residency.
    void set_ram_budget(Bytes bytes) {
        ram_budget_ = bytes;
    }

    Bytes ram_budget() const {
        return ram_budget_;
    }

    // Uninitialized host expert slab (avoids multi-MB zero-fill page-fault churn on
    // cold misses) with optional CUDA pinned-memory registration for zero-copy H2D
    // DMA during hybrid prefill streaming.
    struct HostExpertSlab {
        std::unique_ptr<std::byte[]> buf;
        std::size_t bytes = 0;
        bool pinned = false;
        DenseCompute* pin_compute = nullptr;
        std::atomic<Bytes>* pin_counter = nullptr;

        HostExpertSlab() = default;
        HostExpertSlab(const HostExpertSlab&) = delete;
        HostExpertSlab& operator=(const HostExpertSlab&) = delete;

        ~HostExpertSlab() {
            if (pinned && pin_compute && buf) {
                pin_compute->unregister_host_pinned(buf.get());
                if (pin_counter)
                    pin_counter->fetch_sub(bytes, std::memory_order_relaxed);
            }
        }

        const std::byte* data() const noexcept {
            return buf.get();
        }

        std::byte* writable_data() noexcept {
            return buf.get();
        }

        std::size_t size() const noexcept {
            return bytes;
        }
    };

    // Enables best-effort CUDA host pinning (`cudaHostRegister`) on hybrid expert
    // slabs when explicitly requested by GPU streaming prefill (`pin_host_slabs`).
    // Passing `nullptr` disables pinning.
    void
    set_hybrid_pin_compute(DenseCompute* compute, Bytes max_pinned_bytes = 0) const;

    // Best-effort lazy pinning of already-cached host slabs for zero-copy GPU H2D DMA
    // in `stream_offloaded_phase`. Avoids `cudaHostRegister` syscalls and THP page
    // splits on decode-only cold misses.
    void
    pin_host_slabs(std::span<const std::shared_ptr<const HostExpertSlab>> slabs) const;

    // Thread-safe O(1) LRU host RAM cache for offloaded routed expert slices in
    // hybrid single-GPU mode. Bounded strictly by `ram_budget_`; the returned
    // shared_ptr keeps the slice alive even if later reads evict it from the cache.
    std::shared_ptr<const HostExpertSlab> read_or_cache_host_slice(
        const std::string& name, std::size_t expert, const std::atomic_bool& cancel
    ) const;

    // Batch version of `read_or_cache_host_slice`: acquires the cache mutex once
    // on hits and loads cold misses in parallel across host workers.
    void read_or_cache_host_slices(
        const std::string& name,
        std::span<const unsigned> experts,
        std::span<std::shared_ptr<const HostExpertSlab>> out,
        const std::atomic_bool& cancel
    ) const;

    // Copies packed bytes for `(name, expert)` into `dst`, warming the hybrid
    // host RAM LRU cache when within `ram_budget_`.
    void read_host_slice_into(
        const std::string& name,
        std::size_t expert,
        std::span<std::byte> dst,
        const std::atomic_bool& cancel
    ) const;
    void read_host_slice_raw(
        const std::string& name,
        std::size_t expert,
        std::span<std::byte> dst,
        const std::atomic_bool& cancel
    ) const;

    // Opaque pre-resolved handle for a bound matrix to avoid per-layer map and
    // tensor metadata lookups on the hot hybrid CPU MoE path.
    struct HostMatrixHandle {
        const void* entry = nullptr;
        std::uint32_t type = 0;
        std::size_t row_bytes = 0;
        std::size_t experts = 0;
    };

    HostMatrixHandle
    resolve_host_matrix(const std::string& name, std::size_t rows_per_expert) const;

    // Lock-free flat pointer fast path for hot hybrid decode: succeeds without
    // acquiring `hybrid_cache_mutex_` or touching `shared_ptr` refcounts when the
    // host cache is not under eviction pressure and all requested experts are cached.
    bool try_get_flat_host_slices(
        const HostMatrixHandle& handle,
        std::span<const unsigned> experts,
        std::span<const std::byte*> out_ptrs
    ) const noexcept;

    void read_or_cache_host_slices(
        const HostMatrixHandle& handle,
        std::span<const unsigned> experts,
        std::span<std::shared_ptr<const HostExpertSlab>> out,
        const std::atomic_bool& cancel
    ) const;

    // Frees all entries in the hybrid host RAM cache (e.g. before falling back
    // to Strata's Placement cache).
    void clear_hybrid_host_cache() const;

    // Resets Strata's Placement state and host slice cache; when `compute` is
    // non-null, also retires every Strata-tracked slice from its device bank so
    // a subsequent GPU-resident executor starts with a clean weight bank.
    void reset_placement(DenseCompute* compute = nullptr) const;

    // Returns current cached bytes and slice count in the hybrid host RAM cache.
    std::pair<Bytes, std::size_t> hybrid_host_cache_stats() const;

    // Ages slice usage scores by processed tokens.
    void advance(std::size_t tokens) const {
        placement_.advance(tokens);
    }

    Placement::Stats placement() const {
        return placement_.stats();
    }

    // Wall time spent in projections and attention, and bytes projected from
    // slices without device residency, since the previous take_timing().
    struct Timing {
        // projection = prepare (placement and job setup) + device + host wait
        // + the per-matrix fallback and checks.
        double projection = 0, attention = 0, prepare = 0, device = 0, host_wait = 0,
               recurrent = 0;
        std::size_t projections = 0, batches = 0;
        Bytes streamed = 0, host = 0;
        ProjectionTiming projection_detail;
    };

    void set_projection_timing(bool enabled) {
        projection_timing_ = enabled;
    }

    Timing take_timing() const {
        return std::exchange(timing_, {});
    }

    void add_attention(double seconds) const {
        timing_.attention += seconds;
    }

    // Host time of linear-attention recurrences (convolution and delta rule).
    void add_recurrent(double seconds) const {
        timing_.recurrent += seconds;
    }

    // body(i) for every i < count on the shared host workers.
    void
    parallel(std::size_t count, const std::function<void(std::size_t)>& body) const;

    std::uint64_t packed_bytes() const {
        return packed_;
    }

    // Decoded F32 bytes of every bound matrix, for device weight planning.
    std::uint64_t execution_bytes() const {
        return execution_;
    }

    // Describes one bound matrix (or expert slice) for GPU-resident admission.
    InklingMatrixDesc
    describe_matrix(const std::string& name, std::size_t expert = 0) const;

    const checkpoint::GgufCheckpoint& tensor_checkpoint(std::string_view name) const;
    WeightIdentity
    tensor_identity(const std::string& name, std::size_t expert = 0) const;

private:
    struct Matrix {
        std::size_t rows, columns, experts;
        std::uint32_t id = 0;
        mutable std::vector<std::shared_ptr<const HostExpertSlab>> host_slots;
        // Fixed-size atomic raw-pointer mirror allocated once at matrix() bind time
        // (never resized), enabling lock-free reads when `hybrid_cache_evicting_` is
        // false.
        mutable std::unique_ptr<std::atomic<const std::byte*>[]> host_ptrs;
    };

    std::string root_;
    std::unique_ptr<checkpoint::GgufCheckpoint> gguf_;
    std::map<std::string, Matrix, std::less<>> matrices_;
    std::map<std::string, std::size_t, std::less<>> vectors_;
    std::set<std::string, std::less<>> bound_;
    std::vector<std::string> skipped_;
    std::uint64_t packed_ = 0, execution_ = 0;
    const std::atomic_bool* cancel_ = &idle_cancel_;

    struct ResidentTable {
        std::unique_ptr<std::byte[]> data;
        Bytes bytes = 0;
        std::size_t row_bytes = 0;
        std::size_t rows = 0;
        std::size_t columns = 0;
        std::uint32_t type = 0;
    };

    mutable std::map<std::string, ResidentTable, std::less<>> resident_tables_;
    // Projections run on one model thread; device reader callbacks only read
    // host slices, which change between projections.
    Bytes ram_budget_ = 0;
    mutable Placement placement_;
    mutable std::map<SliceKey, std::vector<std::byte>> ram_;

    // Thread-safe O(1) LRU host RAM cache for offloaded Inkling experts in hybrid
    // single-GPU mode, strictly bounded by `ram_budget_`. Keyed by
    // `(uint64_t(matrix.id) << 32) | expert` to avoid per-lookup string copies.
    struct HybridCacheEntry {
        std::shared_ptr<const HostExpertSlab> data;
        std::list<std::uint64_t>::iterator lru_it;
        const Matrix* matrix = nullptr;
        std::size_t expert = 0;
    };

    mutable std::mutex hybrid_cache_mutex_;
    mutable Bytes hybrid_cache_used_ = 0;
    mutable DenseCompute* hybrid_pin_compute_ = nullptr;
    mutable Bytes hybrid_pin_budget_ = 0;
    mutable std::atomic<Bytes> hybrid_pinned_used_{0};
    mutable std::list<std::uint64_t> hybrid_cache_lru_;
    mutable std::unordered_map<std::uint64_t, HybridCacheEntry> hybrid_cache_;
    // Identities derive from each file's opening stat; every projection batch
    // still checks the files before and after it runs.
    mutable std::map<SliceKey, WeightIdentity> identities_;
    mutable Timing timing_;
    // Thread stacks are covered by the engine's fixed host allowance.
    mutable std::unique_ptr<Workers> workers_;
    // Measured bytes times input rows per second of host-executed experts, and
    // bytes per second of slices the device streams over PCIe; they split
    // misses so both sides finish together.
    mutable double host_rate_ = 3e9, stream_rate_ = 10e9;
    std::uint32_t next_matrix_id_ = 0;
    std::atomic_bool idle_cancel_{false};
    mutable bool budgeted_ = false;
    mutable std::atomic<bool> hybrid_cache_evicting_{false};
    mutable std::atomic<bool> hybrid_pin_exhausted_{false};
    bool projection_timing_ = false;

    void place(DenseCompute&, const SliceKey&, Bytes bytes, Placement::Decision&) const;

    void bind(const std::string& name);
};

float sigmoid(float x);
float silu(float x);
// ggml_softplus: linear above 20.
float softplus(float x);
// RMSNorm over consecutive groups of weight.size(), each scaled by weight.
void rms_norm(std::span<float> x, std::span<const float> weight, float eps);
// Unweighted RMSNorm over groups of `width`.
void rms_norm(std::span<float> x, std::size_t width, float eps);
// x / sqrt(sum(x^2) + eps) over groups of `width`, as build_gdn_l2_norm.
void l2_norm(std::span<float> x, std::size_t width, float eps);
// NEOX rotation of the first `rotary` values of each `width` head. Text-only
// interleaved M-RoPE reduces to this because every section shares the position.
void rope(
    std::span<float> x,
    std::size_t width,
    std::size_t rotary,
    std::size_t position,
    float base
);

// Interleaved M-RoPE (IMRoPE) rotation with 4 section counts (e.g. [11, 11, 10, 0]).
// Reduces bit-for-bit to `rope()` when `pos_t == pos_h == pos_w == pos_e`.
void imrope(
    std::span<float> x,
    std::size_t width,
    std::size_t rotary,
    std::int64_t pos_t,
    std::int64_t pos_h,
    std::int64_t pos_w,
    std::int64_t pos_e,
    std::array<int, 4> sections,
    float base
);

// Grouped-query attention for `queries` rows at positions offset..offset+queries-1
// over keys[0..offset+queries). Q/out use [row, head, dim]; K/V [key, kv, dim].
// `scale` multiplies dot products. Uses the device when available.
void attend(
    DenseCompute& compute,
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::size_t queries,
    std::size_t keys,
    std::size_t heads,
    std::size_t kv_heads,
    std::size_t dim,
    std::size_t offset,
    float scale,
    std::span<float> out,
    const std::atomic_bool& cancel
);

// Gated delta rule for one head and token. state holds S[key][value]; decay
// has one entry (scalar gate) or `dim` entries (per-key gate). q is
// pre-scaled by the caller; out receives sum_i S[i][j] q[i].
void delta_rule(
    std::span<float> state,
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> decay,
    float beta,
    std::span<float> out
);

// One architecture's forward pass over whole token rows; KV and recurrent
// state live in the model and are sized for its context at construction.
class Model {
public:
    virtual ~Model() = default;
    virtual std::size_t vocabulary() const = 0;
    virtual bool eos(unsigned token) const = 0;

    // Device bytes of the KV caches that attend_cached mirrors at full context.
    virtual std::size_t device_state_bytes() const {
        return 0;
    }

    virtual std::size_t hybrid_device_state_bytes() const {
        return device_state_bytes();
    }

    // Exact packed byte footprint of matrices admitted to GPU weights (0 falls
    // back to checkpoint packed_bytes + slack in Engine).
    virtual Bytes device_weight_bytes() const {
        return 0;
    }

    virtual void reset() = 0;
    virtual ModelState take_state() = 0;
    virtual void restore_state(ModelState) = 0;

    // Optional fast path restoring a compacted checkpoint directly without
    // materializing full-context host KV buffers. Returns false if unsupported.
    virtual bool
    restore_compact_state_direct(const ModelState&, std::size_t /*positions*/) {
        return false;
    }

    // Returns a compacted copy of the live prefix state without invalidating
    // resident device state (used by CheckpointPool boundary saves).
    virtual ModelState snapshot_state(std::size_t tokens, std::size_t context) {
        auto state = take_state();
        ModelState compacted;
        try {
            compacted = compact_state(state, tokens, context);
        } catch (...) {
            restore_state(std::move(state));
            throw;
        }
        restore_state(std::move(state));
        return compacted;
    }

    // Rows at positions position..position+tokens.size()-1. Image spans whose
    // offset falls within [position, position+tokens.size()) override those
    // rows' input embeddings without applying token_embd_norm. Returns the last
    // Optional pre-allocation hook called once before chunked prefill so GPU
    // KV/indexer mirrors can size directly to the full prompt length.
    virtual void prepare_prefill(std::size_t /*total_tokens*/) {
    }

    // row's logits when requested, else an empty vector.
    virtual Vec forward(
        std::span<const unsigned> tokens,
        std::size_t position,
        bool logits,
        const Progress& progress,
        std::span<const ImageSpan> images = {}
    ) = 0;

    // Optional GPU-resident boundary checkpoint save/rewind (zero full-attention
    // KV re-upload when rewinding a live GPU conversation to an earlier boundary).
    virtual void save_gpu_boundary(
        unsigned /*slot_idx*/, std::size_t /*tokens*/, std::uint64_t /*cache_tag_id*/
    ) {
    }

    virtual bool try_rewind_gpu_boundary(
        unsigned /*slot_idx*/,
        std::size_t /*boundary_tokens*/,
        std::uint64_t /*cache_tag_id*/
    ) {
        return false;
    }

    virtual bool has_gpu_executor() const {
        return false;
    }

    // Tears down any GPU executor and CUDA-pinned host caches while the device
    // context is still alive (called before Engine::park() / Engine::close()
    // resets devices).
    virtual void release_device_executors() {
    }

    // Optional GPU-side argmax fast path (avoids copying full vocab logits to host).
    // Returns std::nullopt when unsupported so Engine falls back to forward() +
    // select().
    virtual std::optional<unsigned> forward_argmax(
        std::span<const unsigned> /*tokens*/,
        std::size_t /*position*/,
        const Progress& /*progress*/,
        std::span<const ImageSpan> /*images*/ = {}
    ) {
        return std::nullopt;
    }

    // Optional GPU-side penalty-free softmax(logits / temperature) or top-k/top-p
    // sampling inside the captured decode CUDA Graph (avoids 800 KB+ logits D2H +
    // CPU scans/sort on T>0 chat). Returns std::nullopt when unsupported.
    virtual std::optional<unsigned> forward_sample(
        std::span<const unsigned> /*tokens*/,
        std::size_t /*position*/,
        float /*temperature*/,
        std::uint64_t /*rng_seed*/,
        const Progress& /*progress*/,
        float /*top_p*/ = 1.0f,
        std::size_t /*top_k*/ = 0
    ) {
        return std::nullopt;
    }

    // Optional non-blocking single-token decode launch overlapped with host
    // detokenization/streaming. Returns false if synchronous execution is required.
    virtual bool begin_forward_async(
        unsigned /*token*/,
        std::size_t /*position*/,
        bool /*stochastic*/,
        float /*temperature*/,
        std::uint64_t /*rng_seed*/
    ) {
        return false;
    }

    virtual unsigned finish_forward_async(const Progress& /*progress*/) {
        throw std::logic_error("gguf_model_no_async_forward");
    }

    virtual void abort_forward_async() noexcept {
    }

    struct VerifyGreedyResult {
        std::size_t accepted_drafts = 0;
        unsigned next_token = 0;
    };

    // Optional multi-row greedy speculative verification (tokens[0] + drafts).
    // Returns std::nullopt when unsupported (hybrid/CPU fallback).
    virtual bool supports_verify_greedy() const noexcept {
        return false;
    }

    virtual std::optional<VerifyGreedyResult> forward_verify_greedy(
        std::span<const unsigned> /*tokens*/, std::size_t /*position*/
    ) {
        return std::nullopt;
    }

    // Optional native MTP speculative step (draft + verify + rollback).
    virtual bool supports_mtp() const noexcept {
        return false;
    }

    virtual std::size_t mtp_draft_limit() const noexcept {
        return 0;
    }

    virtual bool supports_mtp_host_verify() const noexcept {
        return false;
    }

    virtual std::optional<Qwen4MtpStepResult> forward_mtp(
        unsigned /*input_token*/,
        std::size_t /*position*/,
        std::size_t /*n_max*/,
        float /*temperature*/,
        std::uint64_t /*rng_seed*/,
        float /*top_p*/ = 1.0f,
        std::size_t /*top_k*/ = 0
    ) {
        return std::nullopt;
    }

    virtual std::optional<Qwen4MtpStepResult> forward_mtp_host_verified(
        unsigned /*input_token*/,
        std::size_t /*position*/,
        std::size_t /*n_max*/,
        float /*temperature*/,
        std::uint64_t /*rng_seed*/,
        const Engine::MtpHostVerifyFn& /*host_verify*/
    ) {
        return std::nullopt;
    }

    virtual Qwen4MtpStats mtp_stats() const noexcept {
        return {};
    }

    // Optional isolated GPU decision batch evaluation (leaves live chat KV,
    // GPU boundaries, and decode CUDA Graph untouched, projecting only the
    // sparse readout token rows). Returns std::nullopt if unsupported.
    virtual std::optional<std::vector<std::vector<float>>> evaluate_decisions(
        std::span<const unsigned> /*shared_prefix*/,
        std::span<const std::span<const unsigned>> /*suffixes*/,
        std::span<const std::span<const std::uint32_t>> /*readout_ids*/
    ) {
        return std::nullopt;
    }
};

// Exact metadata contract for inkling2_loop, shared by acquisition and loading.
void validate_inkling2_loop(const checkpoint::GgufMetadata&);
void validate_inkling2_loop(const checkpoint::GgufCheckpoint&);

// Binds every tensor; the model is constructed only after finish().
void bind_inkling2_loop(GgufWeights&);

// Host bytes of KV and short-conv state for a context across all logical slots.
std::size_t inkling2_loop_state_bytes(std::size_t context);

// Device bytes of FP16 KV mirrors, short-conv state, relative-bias tables and
// small resident layer parameters for a context across all logical slots.
std::size_t
inkling2_loop_device_state_bytes(std::size_t context, bool include_boundaries = true);

std::unique_ptr<Model> inkling2_loop_model(
    const GgufWeights&,
    DenseCompute&,
    std::size_t context,
    std::uint32_t initial_variant_id = 0
);

// Exact metadata contract for qwen4exp, shared by acquisition and loading.
void validate_qwen4exp(const checkpoint::GgufMetadata&);
void validate_qwen4exp(const checkpoint::GgufCheckpoint&);

// Binds every tensor of qwen4exp (40 main layers, optional blk.40 MTP, blk.1
// Engram/PLE + companion per_layer_token_embd.weight); model is constructed
// only after finish().
void bind_qwen4exp(GgufWeights&);

// Host bytes of DeltaNet recurrent state, blk.1 PLE conv state, and 10 QSA
// FP16 KV + lightning indexer K caches for a context.
std::size_t qwen4exp_state_bytes(std::size_t context);

// Device bytes of QSA FP16 KV + lightning indexer K caches, DeltaNet recurrent
// state, resident parameters, and optional blk.40 MTP QSA cache.
std::size_t qwen4exp_device_state_bytes(
    std::size_t context,
    bool include_mtp = true,
    std::size_t mtp_draft_len = Qwen4Geometry::default_mtp_draft_len
);

std::unique_ptr<Model> qwen4exp_model(
    const GgufWeights&,
    DenseCompute&,
    std::size_t context,
    std::uint32_t initial_variant_id = 0
);

// Exact metadata contract for Qwen3.5-2B CPU decisions (`qwen35`), shared by
// acquisition and loading.
void validate_qwen35(const checkpoint::GgufMetadata&);
void validate_qwen35(const checkpoint::GgufCheckpoint&);

// Binds every tensor of Qwen3.5-2B (24 dense hybrid DeltaNet + Full Attention layers,
// tied `token_embd.weight`); model is constructed only after finish().
void bind_qwen35(GgufWeights&);

// Host bytes of 18 DeltaNet recurrent/conv states and 6 Full Attention KV caches.
std::size_t qwen35_state_bytes(std::size_t context);

std::unique_ptr<Model> qwen35_model(
    const GgufWeights&,
    DenseCompute* compute,
    std::size_t context,
    std::uint32_t initial_variant_id = 0
);

// Pure testable qwen4exp math helpers (Engram n-gram hashing, QSA block
// scoring/selection, mHC 4-stream combine, and MoE top-k softmax routing).
struct Qwen4PleHashSpec {
    std::uint32_t ngram_size = 3;
    std::uint32_t heads_per_ngram = 8;
    std::uint32_t eos_token_id = 248044;
    std::uint32_t image_token_id = 248056;
    std::array<std::uint64_t, 3> multipliers{};
    std::array<std::uint32_t, 16> head_offsets{};
    std::array<std::uint32_t, 16> head_vocab_sizes{};
};

// Computes 16 row indices per token into `per_layer_token_embd.weight`,
// matching llama.cpp-qwen4 `llm_graph_input_qwen4exp_ple::set_input` bit-for-bit.
// `history` holds the preceding committed tokens (oldest-first, up to 2 entries)
// and is updated with the tail of `tokens` unless null.
std::vector<std::uint64_t> qwen4exp_ple_row_indices(
    const Qwen4PleHashSpec& spec,
    std::span<const unsigned> tokens,
    std::span<const std::uint8_t> is_image_token,
    Qwen4TokenHistoryState* history = nullptr
);

// Scores pooled indexer keys [n_pools, idx_dim] against query [n_idx_heads, idx_dim]
// via (1/sqrt(idx_dim)) * sum_h max(0, dot(q[h], k[b])) and returns the sorted
// list of selected token positions (top_k / compress_ratio blocks + tail).
std::vector<std::size_t> qwen4exp_qsa_select_positions(
    std::span<const float> idx_q,
    std::span<const float> idx_k_pooled,
    std::size_t visible_tokens,
    std::size_t n_idx_heads,
    std::size_t idx_dim,
    std::size_t compress_ratio,
    std::size_t top_k
);

// Softmax over router logits, top-k selection, renormalization to sum=1, and
// optional scaling (matching Qwen4's 256-expert top-8 routing).
std::vector<std::pair<std::size_t, float>> qwen4exp_moe_route_topk(
    std::span<const float> logits, std::size_t top_k, float weight_scale = 1.0f
);
}  // namespace kadan::text
