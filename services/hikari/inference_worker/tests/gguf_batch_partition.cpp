// Fake device downloads contain tags, never projection arithmetic or inference.
#include "kadan/gguf_batch_partition.hpp"

#include <array>
#include <iostream>
#include <source_location>

using namespace kadan;

namespace {
void check(bool ok, std::source_location location = std::source_location::current()) {
    if (!ok)
        throw std::runtime_error(
            "gguf_batch_partition_test:" + std::to_string(location.line())
        );
}

void eligibility_and_mixed_dispatch() {
    WeightIdentity identity;
    unsigned reads = 0, callbacks = 0;
    DenseCompute::GgufWeightSource source = [&](std::size_t, std::span<std::byte>) {
        ++reads;
    };
    std::vector<float> input(8 * 256, 1), first(8 * 19, -1), second(8, -1);
    std::array<DenseCompute::GgufBatchJob, 2> jobs{
        {{&identity, gguf::Encoding::q4_k, &source, input, 256, 19, first, true},
         {&identity, std::nullopt, &source, input, 256, 1, second, false}}
    };
    const std::array<Bytes, 2> capacities{1, 3};
    auto run = [&] {
        if (!gguf_batch_supported(jobs, capacities.size()))
            return false;
        for (std::size_t device = 0; device < capacities.size(); ++device)
            for (std::size_t j = 0; j < jobs.size(); ++j) {
                const auto& job = jobs[j];
                auto p = gguf_batch_partition(
                    job.in, job.out, job.encoding, capacities, device, 64 * 1024 * 1024
                );
                if (!p.count)
                    continue;
                ++callbacks;
                std::vector<std::byte> bytes;
                (*job.source)(p.first, bytes);
                std::vector<float> local(8 * p.count, float(j + device * 10));
                p.scatter(std::as_bytes(std::span(local)), job.output, job.out);
            }
        return true;
    };
    check(run());
    check(callbacks == 3 && reads == 3);
    for (std::size_t r = 0; r < 8; ++r) {
        for (std::size_t c = 0; c < 19; ++c)
            check(first[r * 19 + c] == (c < 4 ? 0 : 10));
        check(second[r] == 11);
    }
    auto rejected = [&](auto change) {
        auto saved = jobs;
        std::fill(first.begin(), first.end(), -1);
        std::fill(second.begin(), second.end(), -1);
        reads = callbacks = 0;
        change(jobs[1]);
        check(!run());
        check(!reads && !callbacks);
        check(std::all_of(first.begin(), first.end(), [](float v) { return v == -1; }));
        check(std::all_of(second.begin(), second.end(), [](float v) {
            return v == -1;
        }));
        jobs = saved;
    };
    // Prefill experts beyond one matvec pass are accepted up to the job bound.
    std::vector<float> prefill(9 * 256), prefill_output(9);
    {
        auto saved = jobs;
        jobs[1].input = prefill;
        jobs[1].output = prefill_output;
        check(gguf_batch_supported(jobs, capacities.size()));
        jobs = saved;
    }
    constexpr auto too_many = DenseCompute::gguf_batch_max_rows + 1;
    std::vector<float> large(too_many * 256), large_output(too_many);
    rejected([&](auto& job) {
        job.input = large;
        job.output = large_output;
    });
    rejected([](auto& job) { job.identity = nullptr; });
    rejected([](auto& job) { job.source = nullptr; });
    rejected([](auto& job) { job.in = 0; });
    rejected([](auto& job) { job.out = 0; });
    rejected([](auto& job) { job.input = {}; });
    rejected([](auto& job) { job.output = {}; });
    rejected([](auto& job) { job.in = 255; });
    std::vector<float> unaligned_input(8 * 128);
    rejected([&](auto& job) {
        job.encoding = gguf::Encoding::q4_k;
        job.in = 128;
        job.input = unaligned_input;
    });
    check(!gguf_batch_supported({}, 2));
    check(!gguf_batch_supported(jobs, 0));
}

void dispatch(std::span<const Bytes> capacities) {
    constexpr Bytes scratch = 64 * 1024 * 1024;
    const std::array<std::optional<gguf::Encoding>, 13> encodings{
        std::nullopt,
        gguf::Encoding::q3_k,
        gguf::Encoding::q4_k,
        gguf::Encoding::q5_k,
        gguf::Encoding::q8_0,
        gguf::Encoding::q6_k,
        gguf::Encoding::iq3_xxs,
        gguf::Encoding::iq4_nl,
        gguf::Encoding::iq4_xs,
        gguf::Encoding::iq2_s,
        gguf::Encoding::iq3_s,
        gguf::Encoding::bf16,
        gguf::Encoding::f16
    };
    // Mixed jobs, uneven partitions and a job narrower than the device count.
    for (auto rows : {1u, 8u}) {
        for (auto out : {1u, 19u, 131u}) {
            for (auto encoding : encodings) {
                constexpr std::size_t in = 256;
                std::vector<float> output(rows * out, -1);
                std::vector<unsigned> owners(out);
                std::size_t previous = 0;
                for (std::size_t device = 0; device < capacities.size(); ++device) {
                    const auto p = gguf_batch_partition(
                        in, out, encoding, capacities, device, scratch
                    );
                    check(p.first == previous);
                    previous += p.count;
                    check(p.first == weight_boundary(out, capacities, device));
                    if (!p.count) {
                        check(!p.chunks());
                        p.scatter({}, output, out);
                        continue;
                    }
                    // Same keys/chunk shape as an individual projection's local plan.
                    const auto plan = encoding
                                          ? gguf_projection_plan(
                                                in, p.count, *encoding, false, scratch
                                            )
                                          : projection_plan(
                                                in,
                                                std::min(
                                                    p.count,
                                                    std::size_t(16 * 1024 * 1024)
                                                        / (in * sizeof(float))
                                                ),
                                                sizeof(float),
                                                false,
                                                1,
                                                scratch
                                            );
                    check(p.chunk_columns == plan.columns);
                    std::vector<float> local(rows * p.count, -1);
                    std::size_t chunks = 0;
                    for (std::size_t offset = 0; offset < p.count;
                         offset += p.chunk_columns) {
                        ++chunks;
                        const auto count = std::min(p.chunk_columns, p.count - offset);
                        const auto first = p.first + offset;
                        for (std::size_t c = 0; c < count; ++c) {
                            ++owners[first + c];
                            for (std::size_t r = 0; r < rows; ++r)
                                local[r * p.count + offset + c] =
                                    float(r * out + first + c);
                        }
                    }
                    check(chunks == p.chunks());
                    p.scatter(std::as_bytes(std::span(local)), output, out);
                }
                check(previous == out);
                for (auto owner : owners)
                    check(owner == 1);
                for (std::size_t i = 0; i < output.size(); ++i)
                    check(output[i] == float(i));
            }
        }
    }

    // Scratch-limited multi-chunk fixtures explicitly verify multiple chunks and a
    // partial final tail chunk for both dense and packed GGUF projections.
    constexpr std::size_t in = 256;
    constexpr std::size_t out = 50;
    constexpr Bytes fixed_tile256 =
        8 * 1024 * 1024 + 4096 + projection_status_bytes + 256 * in * 9 + 256 * 4;
    constexpr Bytes per_col_tile256 = in * sizeof(float) + 8 + 256 * 8;
    constexpr Bytes dense_tight_scratch = fixed_tile256 + 11 * per_col_tile256;
    constexpr Bytes gguf_tight_scratch =
        gguf_projection_reserve_bytes + dense_tight_scratch;
    for (const auto& [encoding, tight_scratch] :
         std::array<std::pair<std::optional<gguf::Encoding>, Bytes>, 2>{
             {{std::nullopt, dense_tight_scratch},
              {gguf::Encoding::q4_k, gguf_tight_scratch}}
         }) {
        std::vector<float> output(2 * out, -1);
        std::vector<unsigned> owners(out);
        bool saw_multi_chunk_partial_tail = false;
        for (std::size_t device = 0; device < capacities.size(); ++device) {
            const auto p = gguf_batch_partition(
                in, out, encoding, capacities, device, tight_scratch
            );
            if (!p.count)
                continue;
            check(p.chunk_columns == std::min<std::size_t>(p.count, 11));
            if (p.count > 11 && p.count % p.chunk_columns != 0)
                saw_multi_chunk_partial_tail = true;
            std::vector<float> local(2 * p.count, -1);
            std::size_t chunks = 0;
            for (std::size_t offset = 0; offset < p.count; offset += p.chunk_columns) {
                ++chunks;
                const auto count = std::min(p.chunk_columns, p.count - offset);
                for (std::size_t c = 0; c < count; ++c) {
                    ++owners[p.first + offset + c];
                    for (std::size_t r = 0; r < 2; ++r)
                        local[r * p.count + offset + c] =
                            float(r * out + p.first + offset + c);
                }
            }
            check(chunks == p.chunks());
            check(chunks == (p.count + p.chunk_columns - 1) / p.chunk_columns);
            p.scatter(std::as_bytes(std::span(local)), output, out);
        }
        check(saw_multi_chunk_partial_tail);
        for (auto owner : owners)
            check(owner == 1);
        for (std::size_t i = 0; i < output.size(); ++i)
            check(output[i] == float(i));
    }
}

void plan_device_weights_tests() {
    constexpr Bytes mib = 1024ULL * 1024;
    constexpr Bytes gib = 1024ULL * mib;

    // Asymmetric dual GPU (24 GiB primary + 12 GiB secondary with ~7.13 GiB free):
    // state_device must pick the roomiest GPU (0), reserve the full state
    // envelope on GPU 0 only, and water-fill the weight inventory across both GPUs.
    {
        const std::array<Bytes, 2> caps{
            20ULL * gib + 256 * mib,
            7ULL * gib + 130 * mib,
        };
        const Bytes inventory = 18ULL * gib + 480 * mib;
        const Bytes state_reserve = 4ULL * gib + 640 * mib;
        const auto plan = plan_device_weights(caps, inventory, state_reserve);
        check(plan.fits);
        check(plan.state_device == 0);
        check(plan.weight_capacities.size() == 2 && plan.bank_bounds.size() == 2);
        // Secondary GPU gets its full 7.13 GiB; primary GPU takes the remaining ~11.35
        // GiB.
        check(plan.weight_capacities[1] == caps[1]);
        check(plan.weight_capacities[0] == inventory - caps[1]);
        // Primary GPU keeps well over the full state_reserve unreserved in its ledger.
        check(caps[0] - plan.bank_bounds[0] >= state_reserve);
        check(plan.bank_bounds[1] <= caps[1]);
    }

    // Symmetric dual GPU with spare capacity water-fills 50/50.
    {
        const std::array<Bytes, 2> caps{22ULL * gib, 22ULL * gib};
        const auto plan = plan_device_weights(caps, 18ULL * gib, 4ULL * gib);
        check(plan.fits);
        check(plan.state_device == 0);
        check(plan.weight_capacities[0] == 9ULL * gib);
        check(plan.weight_capacities[1] == 9ULL * gib);
        check(plan.bank_bounds[0] == 9ULL * gib + 16 * mib);
        check(plan.bank_bounds[1] == 9ULL * gib + 16 * mib);
    }

    // Single GPU: reserves spare headroom up to state_reserve without forcing
    // a fitting model to overflow.
    {
        const std::array<Bytes, 1> caps{22ULL * gib};
        const auto plan = plan_device_weights(caps, 18ULL * gib, 5ULL * gib);
        check(plan.fits);
        check(plan.state_device == 0);
        check(plan.weight_capacities[0] == 18ULL * gib);
        check(caps[0] - plan.bank_bounds[0] == 4ULL * gib);
    }

    // Tight single GPU with optional boundary reserve: spare headroom between
    // hybrid_state_reserve and state_reserve keeps the full model resident
    // instead of evicting weights for optional GPU boundary snapshots.
    {
        const std::array<Bytes, 1> caps{17ULL * gib + 128 * mib};
        const Bytes inventory = 16ULL * gib + 192 * mib;
        const Bytes full_reserve = 1ULL * gib + 160 * mib;
        const Bytes hybrid_reserve = 840ULL * mib;
        const auto plan = plan_device_weights(
            caps, inventory, full_reserve, std::nullopt, hybrid_reserve
        );
        check(plan.fits);
        check(plan.weight_capacities[0] == inventory);
        check(caps[0] - plan.bank_bounds[0] >= hybrid_reserve);
    }

    // Oversubscribed dual GPU: reserves up to state_cap / 4 on state_device
    // only, protecting full-context KV mirrors while leaving the secondary GPU's
    // full capacity for weights.
    {
        const std::array<Bytes, 2> caps{8ULL * gib, 16ULL * gib};
        const auto plan = plan_device_weights(caps, 30ULL * gib, 4ULL * gib);
        check(!plan.fits);
        check(plan.state_device == 1);
        check(plan.weight_capacities[0] == 8ULL * gib);
        check(plan.weight_capacities[1] == 12ULL * gib);
        check(plan.bank_bounds[0] <= 8ULL * gib);
        check(plan.bank_bounds[1] <= 12ULL * gib);
    }

    // Oversubscribed single 16 GiB GPU: reserves full 65k FP16 KV state (~2.67 GiB)
    // so mirrors never fail mid-conversation, leaving ~10.8 GiB for hybrid weights.
    {
        const std::array<Bytes, 1> caps{13ULL * gib + 512 * mib};
        const Bytes state_reserve = 2ULL * gib + 700 * mib;
        const auto plan = plan_device_weights(caps, 18ULL * gib, state_reserve);
        check(!plan.fits);
        check(plan.state_device == 0);
        check(caps[0] - plan.bank_bounds[0] >= state_reserve);
        check(plan.bank_bounds[0] == caps[0] - state_reserve);
    }

    // Locked state device preserves an existing mirror owner even if another
    // device currently reports more free VRAM.
    {
        const std::array<Bytes, 2> caps{20ULL * gib, 10ULL * gib};
        const auto plan = plan_device_weights(caps, 18ULL * gib, 4ULL * gib, 1);
        check(plan.fits);
        check(plan.state_device == 1);
        check(caps[1] - plan.bank_bounds[1] >= 4ULL * gib);
    }

    // Empty device list and zero-inventory edge cases.
    {
        const auto empty_zero = plan_device_weights({}, 0, 1024);
        check(empty_zero.fits && empty_zero.weight_capacities.empty());
        const auto empty_nonzero = plan_device_weights({}, 1024, 1024);
        check(!empty_nonzero.fits);
        const std::array<Bytes, 1> caps{1ULL * gib};
        const auto zero_inv = plan_device_weights(caps, 0, 128 * mib);
        check(zero_inv.fits && zero_inv.state_device == 0);
        check(zero_inv.bank_bounds[0] == 16 * mib);
    }
}
}  // namespace

int main() {
    eligibility_and_mixed_dispatch();
    dispatch(std::array<Bytes, 1>{7});
    dispatch(std::array<Bytes, 2>{1, 1});
    dispatch(std::array<Bytes, 2>{1, 3});
    dispatch(std::array<Bytes, 3>{0, 1, 0});
    dispatch(std::array<Bytes, 3>{0, 0, 0});
    plan_device_weights_tests();
    std::cout << "gguf batch partition tests passed\n";
}
