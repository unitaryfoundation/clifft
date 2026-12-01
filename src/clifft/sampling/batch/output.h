#pragma once

// Materializes retained rows after executor dispatch and assembles survivor batches.

#include "clifft/sampling/batch/bits.h"
#include "clifft/sampling/batch/executor.h"
#include "clifft/sampling/executable_plan.h"
#include "clifft/sampling/results.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace clifft::sampling::batch_detail {

inline size_t checked_output_size(uint32_t shots, size_t stride) {
    if (stride != 0 && shots > std::numeric_limits<size_t>::max() / stride) {
        throw std::length_error("sampling output size exceeds size_t range");
    }
    return static_cast<size_t>(shots) * stride;
}

template <typename Result>
void resize_output_rows(Result& result, uint32_t shots, const ExecutablePlan& plan,
                        SamplingOutputs outputs) {
    result.measurements.resize(checked_output_size(
        shots, outputs.measurements() ? outputs.stride(plan.num_visible_records()) : 0));
    result.detectors.resize(
        checked_output_size(shots, outputs.syndromes() ? outputs.stride(plan.num_detectors()) : 0));
    result.observables.resize(checked_output_size(
        shots, outputs.syndromes() ? outputs.stride(plan.num_observables()) : 0));
    result.exp_vals.resize(
        checked_output_size(shots, outputs.expectations() ? plan.num_exp_vals() : 0));
}

// Row storage without per-call execution or tuning metadata.
struct OutputRows {
    std::vector<uint8_t> measurements;
    std::vector<uint8_t> detectors;
    std::vector<uint8_t> observables;
    std::vector<double> exp_vals;
};

// Retains only completed survivor rows. Workers write disjoint batch slots
// after dispatch; final assembly restores shot order independently of scheduling.
class SurvivorRowCollector {
  public:
    SurvivorRowCollector(uint32_t shots, uint32_t capacity, bool retain)
        : batches_(retain ? (uint64_t{shots} + capacity - 1) / capacity : 0), capacity_(capacity) {}

    OutputRows& batch(uint32_t first_shot) { return batches_[first_shot / capacity_]; }

    void finish(SamplingSurvivorResult& result) {
        if (batches_.empty()) {
            return;
        }
        // Move single-batch outputs and assemble one field at a time, releasing
        // its collected pieces before allocating the next result field.
        const auto assemble = [&](auto field, auto& output) {
            size_t size = 0;
            for (const auto& batch : batches_) {
                const auto count = (batch.*field).size();
                if (count > output.max_size() - size) {
                    throw std::length_error("sampling output exceeds vector size limit");
                }
                size += count;
            }
            output = std::move(batches_.front().*field);
            output.reserve(size);
            for (size_t i = 1; i < batches_.size(); ++i) {
                auto& values = batches_[i].*field;
                output.insert(output.end(), values.begin(), values.end());
                std::remove_reference_t<decltype(values)>{}.swap(values);
            }
        };
        assemble(&OutputRows::measurements, result.measurements);
        assemble(&OutputRows::detectors, result.detectors);
        assemble(&OutputRows::observables, result.observables);
        assemble(&OutputRows::exp_vals, result.exp_vals);
    }

  private:
    std::vector<OutputRows> batches_;
    uint32_t capacity_;
};

template <typename Rows>
void copy_batch_expectations(std::span<double> output, const BatchClassicalState& executor,
                             uint32_t num_exp_vals, Rows rows) noexcept {
    if (num_exp_vals == 0) {
        return;
    }
    // The executor stores columns and the result stores rows. Copy neighboring
    // lanes together to reuse each source cache line without scattering writes
    // across the whole batch's output rows.
    constexpr uint32_t kTileLanes = 8;
    const uint32_t lanes = executor.surviving_shots();
    for (uint32_t first = 0; first < lanes; first += kTileLanes) {
        const uint32_t count = std::min(kTileLanes, lanes - first);
        std::array<size_t, kTileLanes> offsets{};
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t row = first + i;
            if constexpr (!std::is_integral_v<Rows>) {
                row = rows[row];
            }
            offsets[i] = static_cast<size_t>(row) * num_exp_vals;
        }
        for (uint32_t exp_val = 0; exp_val < num_exp_vals; ++exp_val) {
            for (uint32_t i = 0; i < count; ++i) {
                output[offsets[i] + exp_val] = executor.exp_val(first + i, exp_val);
            }
        }
    }
}

// Scatters the finalized lanes of one batch into row-major result vectors, one
// row per shot index. Transposing whole columns reads each packed word once
// instead of once per lane.
template <typename Output, typename Rows>
void copy_batch_rows(Output& output, const BatchClassicalState& executor,
                     const ExecutablePlan& plan, SamplingOutputs outputs, Rows rows) noexcept {
    if (outputs.measurements()) {
        transpose_bit_columns_to_rows(
            executor.record_columns(), plan.num_visible_records(), rows, output.measurements,
            outputs.stride(plan.num_visible_records()), outputs.bit_packed);
    }
    if (outputs.syndromes()) {
        transpose_bit_columns_to_rows(executor.detector_columns(), plan.num_detectors(), rows,
                                      output.detectors, outputs.stride(plan.num_detectors()),
                                      outputs.bit_packed);
        transpose_bit_columns_to_rows(executor.observable_columns(), plan.num_observables(), rows,
                                      output.observables, outputs.stride(plan.num_observables()),
                                      outputs.bit_packed);
    }
    if constexpr (requires { output.exp_vals; }) {
        if (outputs.expectations()) {
            copy_batch_expectations(output.exp_vals, executor, plan.num_exp_vals(), rows);
        }
    }
}

template <typename Output>
void copy_batch_rows(Output& output, const BatchClassicalState& executor,
                     const ExecutablePlan& plan, SamplingOutputs outputs = {}) noexcept {
    copy_batch_rows(output, executor, plan, outputs, executor.shot_indices());
}

}  // namespace clifft::sampling::batch_detail
