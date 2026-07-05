/*
 * Copyright (c) 2024 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <ATen/Utils.h>
#include <ATen/core/Generator.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>

#include <ATen/cuda/detail/UnpackRaw.cuh>
#include <flashinfer/sampling.cuh>
#include <mutex>

#include "pytorch_extension_utils.h"

using namespace flashinfer;

void softmax(at::Tensor workspace_buffer, at::Tensor logits, at::Tensor output,
             std::optional<at::Tensor> maybe_temperature_arr, double temperature_val,
             bool enable_pdl) {
  CHECK_INPUT(workspace_buffer);
  CHECK_INPUT(logits);
  CHECK_INPUT(output);
  auto device = logits.device();
  CHECK_DIM(2, logits);  // logits: (batch_size, vocab_size)
  unsigned int batch_size = logits.size(0);
  unsigned int vocab_size = logits.size(1);

  bool has_temperature_arr = maybe_temperature_arr.has_value();

  const c10::cuda::OptionalCUDAGuard device_guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaError_t status = sampling::OnlineSoftmax<float>(
      static_cast<float*>(logits.data_ptr()), static_cast<float*>(output.data_ptr()), batch_size,
      vocab_size,
      has_temperature_arr ? static_cast<float*>(maybe_temperature_arr->data_ptr()) : nullptr,
      temperature_val, workspace_buffer.data_ptr(),
      workspace_buffer.element_size() * workspace_buffer.size(0), enable_pdl, stream);
  TORCH_CHECK(status == cudaSuccess,
              "OnlineSoftmax failed with error code " + std::string(cudaGetErrorString(status)));
}

void sampling_from_logits(at::Tensor logits, at::Tensor output,
                          std::optional<at::Tensor> maybe_indices, bool deterministic,
                          std::optional<at::Generator> gen_) {
  CHECK_INPUT(logits);
  auto device = logits.device();
  CHECK_DIM(2, logits);  // logits: (batch_size, vocab_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = logits.size(1);

  uint64_t philox_seed, philox_offset;
  auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
      gen_, at::cuda::detail::getDefaultCUDAGenerator());
  std::lock_guard<std::mutex> lock(gen->mutex_);
  at::PhiloxCudaState rng_engine_inputs = gen->philox_cuda_state(batch_size * vocab_size);
  philox_seed = rng_engine_inputs.seed_.val;
  philox_offset = rng_engine_inputs.offset_.val;

  const c10::cuda::OptionalCUDAGuard device_guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaError_t status = sampling::SamplingFromLogits(
      static_cast<float*>(logits.data_ptr()), static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices->data_ptr()) : nullptr,
      batch_size, vocab_size, deterministic, philox_seed, philox_offset, stream);
  TORCH_CHECK(status == cudaSuccess, "SamplingFromLogits failed with error code " +
                                         std::string(cudaGetErrorString(status)));
}

void sampling_from_probs(at::Tensor probs, at::Tensor output,
                         std::optional<at::Tensor> maybe_indices, bool deterministic,
                         std::optional<at::Generator> gen_) {
  CHECK_INPUT(probs);
  auto device = probs.device();
  CHECK_DIM(2, probs);  // probs: (batch_size, vocab_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = probs.size(1);

  uint64_t philox_seed, philox_offset;
  auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
      gen_, at::cuda::detail::getDefaultCUDAGenerator());
  std::lock_guard<std::mutex> lock(gen->mutex_);
  at::PhiloxCudaState rng_engine_inputs = gen->philox_cuda_state(batch_size);
  philox_seed = rng_engine_inputs.seed_.val;
  philox_offset = rng_engine_inputs.offset_.val;

  const c10::cuda::OptionalCUDAGuard device_guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaError_t status = sampling::SamplingFromProb(
      static_cast<float*>(probs.data_ptr()), static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices->data_ptr()) : nullptr,
      batch_size, vocab_size, deterministic, philox_seed, philox_offset, stream);
  TORCH_CHECK(status == cudaSuccess, "SamplingFromProbs failed with error code " +
                                         std::string(cudaGetErrorString(status)));
}

void top_p_sampling_from_probs(at::Tensor probs, at::Tensor output,
                               std::optional<at::Tensor> maybe_indices,
                               std::optional<at::Tensor> maybe_top_p_arr, double top_p_val,
                               bool deterministic, std::optional<at::Generator> gen_) {
  CHECK_INPUT(probs);
  auto device = probs.device();
  CHECK_DIM(2, probs);  // probs: (batch_size, vocab_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = probs.size(1);
  bool has_top_p_arr = maybe_top_p_arr.has_value();
  uint64_t philox_seed, philox_offset;
  auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
      gen_, at::cuda::detail::getDefaultCUDAGenerator());
  std::lock_guard<std::mutex> lock(gen->mutex_);
  at::PhiloxCudaState rng_engine_inputs = gen->philox_cuda_state(32 * batch_size);
  philox_seed = rng_engine_inputs.seed_.val;
  philox_offset = rng_engine_inputs.offset_.val;

  const c10::cuda::OptionalCUDAGuard device_guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaError_t status = sampling::TopPSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()), static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices->data_ptr()) : nullptr,
      has_top_p_arr ? static_cast<float*>(maybe_top_p_arr->data_ptr()) : nullptr, batch_size,
      top_p_val, vocab_size, deterministic, philox_seed, philox_offset, stream);
  TORCH_CHECK(status == cudaSuccess, "TopPSamplingFromProbs failed with error code " +
                                         std::string(cudaGetErrorString(status)));
}
// void top_p_sampling_from_probs(at::Tensor probs, at::Tensor output,
//                                std::optional<at::Tensor> maybe_indices,
//                                std::optional<at::Tensor> maybe_top_p_arr, double top_p_val,
//                                bool deterministic, std::optional<at::Generator> gen_) {
//     CHECK_INPUT(probs);
//     auto device = probs.device();
//     CHECK_DIM(2, probs);  // probs: (batch_size, vocab_size)
//     unsigned int batch_size = output.size(0);
//     unsigned int vocab_size = probs.size(1);
//     bool has_top_p_arr = maybe_top_p_arr.has_value();
//     const uint32_t* guide_mask_bits_ptr = nullptr;
//     at::Tensor mask_contig;
//     if (maybe_mask_buffer.has_value() && tau < 1.0) {
//     const at::Tensor& mask = *maybe_mask_buffer;
//     CHECK_INPUT(mask);
//     CHECK_EQ(mask.device(), device);
//     TORCH_CHECK(mask.scalar_type() == at::kInt, "mask_buffer must be int32 (torch.int32)");
//     TORCH_CHECK(mask.dim() == 2, "mask_buffer must be 2D");
//     TORCH_CHECK((unsigned)mask.size(0) == batch_size, "guide_mask batch mismatch");
//     TORCH_CHECK((unsigned)mask.size(1) == (vocab_size + 31) / 32,
//                 "mask_buffer last dim must be (vocab_size+31)//32");
//     mask_contig = mask.contiguous();
//     guide_mask_bits_ptr = reinterpret_cast<const uint32_t*>(mask_contig.data_ptr<int32_t>());
//     }
//     uint64_t philox_seed, philox_offset;
//     auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
//         gen_, at::cuda::detail::getDefaultCUDAGenerator());
//     std::lock_guard<std::mutex> lock(gen->mutex_);
//     at::PhiloxCudaState rng_engine_inputs = gen->philox_cuda_state(32 * batch_size);
//     philox_seed = rng_engine_inputs.seed_.val;
//     philox_offset = rng_engine_inputs.offset_.val;

//     const c10::cuda::OptionalCUDAGuard device_guard(device);
//     auto stream = at::cuda::getCurrentCUDAStream();
//     cudaError_t status = sampling::TopPSamplingFromProb<float, int>(
//         static_cast<float*>(probs.data_ptr()), 
//         static_cast<int*>(output.data_ptr()),
//         maybe_indices.has_value() ? static_cast<int*>(maybe_indices->data_ptr()) : nullptr,
//         has_top_p_arr ? static_cast<float*>(maybe_top_p_arr->data_ptr()) : nullptr, batch_size,
//         top_p_val, 
//         vocab_size, 
//         deterministic,
//         philox_seed,
//         philox_offset,
        
//         guide_mask_bits_ptr,
//         static_cast<float>(tau),
//         stream);
//     TORCH_CHECK(status == cudaSuccess, "TopPSamplingFromProbs failed with error code " +
//                                             std::string(cudaGetErrorString(status)));
// }
// void top_k_sampling_from_probs(at::Tensor probs, at::Tensor output,
//                                std::optional<at::Tensor> maybe_indices,
//                                std::optional<at::Tensor> maybe_top_k_arr, int64_t top_k_val,
//                                bool deterministic, std::optional<at::Generator> gen_) {
//   CHECK_INPUT(probs);
//   CHECK_INPUT(output);
//   auto device = probs.device();
//   CHECK_EQ(output.device(), device);
//   CHECK_DIM(2, probs);   // probs: (batch_size, vocab_size)
//   CHECK_DIM(1, output);  // output: (batch_size)
//   unsigned int batch_size = output.size(0);
//   unsigned int vocab_size = probs.size(1);
//   bool has_top_k_arr = maybe_top_k_arr.has_value();
//   uint64_t philox_seed, philox_offset;
//   auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
//       gen_, at::cuda::detail::getDefaultCUDAGenerator());
//   std::lock_guard<std::mutex> lock(gen->mutex_);
//   at::PhiloxCudaState rng_engine_inputs = gen->philox_cuda_state(32 * batch_size);
//   philox_seed = rng_engine_inputs.seed_.val;
//   philox_offset = rng_engine_inputs.offset_.val;

//   const c10::cuda::OptionalCUDAGuard device_guard(device);
//   auto stream = at::cuda::getCurrentCUDAStream();
//   cudaError_t status = sampling::TopKSamplingFromProb<float, int>(
//       static_cast<float*>(probs.data_ptr()), static_cast<int*>(output.data_ptr()),
//       maybe_indices.has_value() ? static_cast<int*>(maybe_indices->data_ptr()) : nullptr,
//       has_top_k_arr ? static_cast<float*>(maybe_top_k_arr->data_ptr()) : nullptr, batch_size,
//       top_k_val, vocab_size, deterministic, philox_seed, philox_offset, stream);
//   TORCH_CHECK(status == cudaSuccess, "TopKSamplingFromProbs failed with error code " +
//                                          std::string(cudaGetErrorString(status)));
// }

void top_k_sampling_from_probs(
    at::Tensor probs, at::Tensor output,
    std::optional<at::Tensor> maybe_indices,
    std::optional<at::Tensor> maybe_top_k_arr, int64_t top_k_val,
    bool deterministic,
    // --- 引导相关：全局位集池 + 每样本行号 ---
    std::optional<at::Tensor> maybe_mask_buffer,  // [PoolRows, ceil(V/32)] int32
    std::optional<at::Tensor> maybe_mask_indices, // [B] int32, 每样本位集行号；无引导时可无/全 -1
    double tau,
    // --- 终止保护：受保护 token id（EOS/stop），[B, P] int32，空槽 -1 ---
    std::optional<at::Tensor> maybe_protected_ids,
    // --- generator 保持最后 ---
    std::optional<at::Generator> gen_) {

  CHECK_INPUT(probs);
  CHECK_INPUT(output);
  auto device = probs.device();
  CHECK_EQ(output.device(), device);
  CHECK_DIM(2, probs);   // probs: (B, V)
  CHECK_DIM(1, output);  // output: (B)

  const unsigned int batch_size = static_cast<unsigned>(output.size(0));
  const unsigned int vocab_size = static_cast<unsigned>(probs.size(1));
  const unsigned int words_per_row = (vocab_size + 31u) / 32u;

  // ---- 可选 indices（重排） ----
  int* indices_ptr = nullptr;
  at::Tensor indices_contig;
  if (maybe_indices.has_value()) {
    const at::Tensor& idx = *maybe_indices;
    CHECK_INPUT(idx);
    CHECK_EQ(idx.device(), device);
    TORCH_CHECK(idx.scalar_type() == at::kInt, "indices must be int32 (torch.int32)");
    TORCH_CHECK(idx.dim() == 1 && static_cast<unsigned>(idx.size(0)) == batch_size,
                "indices must be 1D tensor with length = batch_size");
    indices_contig = idx.contiguous();
    indices_ptr = indices_contig.data_ptr<int>();
  }

  // ---- 可选 per-row top-k ----
  int* top_k_arr_ptr = nullptr;
  at::Tensor topk_contig;
  if (maybe_top_k_arr.has_value()) {
    const at::Tensor& tk = *maybe_top_k_arr;
    CHECK_INPUT(tk);
    CHECK_EQ(tk.device(), device);
    TORCH_CHECK(tk.scalar_type() == at::kInt, "top_k_arr must be int32 (torch.int32)");
    TORCH_CHECK(tk.dim() == 1 && static_cast<unsigned>(tk.size(0)) == batch_size,
                "top_k_arr must be 1D tensor with length = batch_size");
    topk_contig = tk.contiguous();
    top_k_arr_ptr = topk_contig.data_ptr<int>();
  }

  // ---- mask_indices（每样本位集行号；与 batch 对齐）----
  const int32_t* mask_indices_ptr = nullptr;
  at::Tensor mi_contig;
  if (maybe_mask_indices.has_value()) {
    auto mi = *maybe_mask_indices;
    CHECK_INPUT(mi);
    CHECK_EQ(mi.device(), device);
    TORCH_CHECK(mi.scalar_type() == at::kInt, "mask_indices must be int32 (torch.int32)");
    TORCH_CHECK(mi.dim() == 1 && static_cast<unsigned>(mi.size(0)) == batch_size,
                "mask_indices must be 1D with length = batch_size");
    if (!mi.is_contiguous()) mi = mi.contiguous();
    mi_contig = mi;
    mask_indices_ptr = mi_contig.data_ptr<int32_t>();
  }

  // ---- mask_buffer（全局位集池）；只要求列数够用，不再与 B 比较行数 ----
  const uint32_t* guide_mask_bits_ptr = nullptr;
  at::Tensor mask_contig;
  if (maybe_mask_buffer.has_value()) {
    auto gm = *maybe_mask_buffer;
    CHECK_INPUT(gm);
    CHECK_EQ(gm.device(), device);
    TORCH_CHECK(gm.scalar_type() == at::kInt, "mask_buffer must be int32 (torch.int32)");
    TORCH_CHECK(gm.dim() == 2, "mask_buffer must be 2D [PoolRows, ceil(V/32)]");
    TORCH_CHECK(static_cast<unsigned>(gm.size(1)) >= words_per_row,
                "mask_buffer last dim must be >= (vocab_size+31)//32");
    if (!gm.is_contiguous()) gm = gm.contiguous();
    mask_contig = gm;
    guide_mask_bits_ptr =
        reinterpret_cast<const uint32_t*>(mask_contig.data_ptr<int32_t>());
  }

  // ---- protected_ids（终止保护；[B, P] int32，空槽 -1）----
  const int32_t* protected_ids_ptr = nullptr;
  uint32_t p_max = 0;
  at::Tensor prot_contig;
  if (maybe_protected_ids.has_value()) {
    auto pt = *maybe_protected_ids;
    CHECK_INPUT(pt);
    CHECK_EQ(pt.device(), device);
    TORCH_CHECK(pt.scalar_type() == at::kInt, "protected_ids must be int32 (torch.int32)");
    TORCH_CHECK(pt.dim() == 2 && static_cast<unsigned>(pt.size(0)) == batch_size,
                "protected_ids must be 2D [batch_size, P]");
    if (pt.size(1) > 0) {
      if (!pt.is_contiguous()) pt = pt.contiguous();
      prot_contig = pt;
      protected_ids_ptr = prot_contig.data_ptr<int32_t>();
      p_max = static_cast<uint32_t>(pt.size(1));
    }
  }

  const float tau_f = static_cast<float>(tau);

  // ---- RNG (Philox) ----
  uint64_t philox_seed, philox_offset;
  auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
      gen_, at::cuda::detail::getDefaultCUDAGenerator());
  std::lock_guard<std::mutex> lock(gen->mutex_);
  at::PhiloxCudaState rng_engine_inputs =
      gen->philox_cuda_state(32ull * static_cast<uint64_t>(batch_size));
  philox_seed   = rng_engine_inputs.seed_.val;
  philox_offset = rng_engine_inputs.offset_.val;

  const c10::cuda::OptionalCUDAGuard device_guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();

  // ---- 调度扩展内核（参数顺序与 kernel 完全一致）----
  cudaError_t status = sampling::TopKSamplingFromProb<float, int>(
      /*probs*/         probs.data_ptr<float>(),
      /*output*/        output.data_ptr<int>(),
      /*indices*/       indices_ptr,
      /*top_k_arr*/     top_k_arr_ptr,
      /*batch_size*/    batch_size,
      /*top_k_val*/     static_cast<uint32_t>(top_k_val),
      /*d*/             vocab_size,
      /*deterministic*/ deterministic,
      /*philox_seed*/   philox_seed,
      /*philox_offset*/ philox_offset,
      /*guide_bits*/    guide_mask_bits_ptr, // 允许为 nullptr
      /*mask_indices*/  mask_indices_ptr,    // 允许为 nullptr（或全 -1）
      /*tau*/           tau_f,
      /*protected_ids*/ protected_ids_ptr,   // 允许为 nullptr
      /*p_max*/         p_max,
      /*stream*/        stream);

  TORCH_CHECK(status == cudaSuccess,
              "TopKSamplingFromProbs failed: ",
              std::string(cudaGetErrorString(status)));
}


void min_p_sampling_from_probs(at::Tensor probs, at::Tensor output,
                               std::optional<at::Tensor> maybe_indices,
                               std::optional<at::Tensor> maybe_min_p_arr, double min_p_val,
                               bool deterministic, std::optional<at::Generator> gen_) {
  CHECK_INPUT(probs);
  CHECK_INPUT(output);
  auto device = probs.device();
  CHECK_EQ(output.device(), device);
  CHECK_DIM(2, probs);   // probs: (batch_size, vocab_size)
  CHECK_DIM(1, output);  // output: (batch_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = probs.size(1);
  bool has_min_p_arr = maybe_min_p_arr.has_value();
  uint64_t philox_seed, philox_offset;
  auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
      gen_, at::cuda::detail::getDefaultCUDAGenerator());
  std::lock_guard<std::mutex> lock(gen->mutex_);
  at::PhiloxCudaState rng_engine_inputs = gen->philox_cuda_state(batch_size);
  philox_seed = rng_engine_inputs.seed_.val;
  philox_offset = rng_engine_inputs.offset_.val;

  const c10::cuda::OptionalCUDAGuard device_guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaError_t status = sampling::MinPSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()),
      has_min_p_arr ? static_cast<float*>(maybe_min_p_arr->data_ptr()) : nullptr,
      static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices->data_ptr()) : nullptr,
      batch_size, min_p_val, vocab_size, deterministic, philox_seed, philox_offset, stream);
  TORCH_CHECK(status == cudaSuccess, "MinPSamplingFromProb failed with error code " +
                                         std::string(cudaGetErrorString(status)));
}

void top_k_top_p_sampling_from_probs(at::Tensor probs, at::Tensor output,
                                     std::optional<at::Tensor> maybe_indices,
                                     std::optional<at::Tensor> maybe_top_k_arr, double top_k_val,
                                     std::optional<at::Tensor> maybe_top_p_arr, double top_p_val,
                                     bool deterministic, std::optional<at::Generator> gen_) {
  CHECK_INPUT(probs);
  CHECK_INPUT(output);
  auto device = probs.device();
  CHECK_EQ(output.device(), device);
  CHECK_DIM(2, probs);   // probs: (batch_size, vocab_size)
  CHECK_DIM(1, output);  // output: (batch_size)
  unsigned int batch_size = output.size(0);
  unsigned int vocab_size = probs.size(1);
  bool has_top_k_arr = maybe_top_k_arr.has_value();
  bool has_top_p_arr = maybe_top_p_arr.has_value();
  uint64_t philox_seed, philox_offset;
  auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
      gen_, at::cuda::detail::getDefaultCUDAGenerator());
  std::lock_guard<std::mutex> lock(gen->mutex_);
  at::PhiloxCudaState rng_engine_inputs = gen->philox_cuda_state(32 * batch_size);
  philox_seed = rng_engine_inputs.seed_.val;
  philox_offset = rng_engine_inputs.offset_.val;

  const c10::cuda::OptionalCUDAGuard device_guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaError_t status = sampling::TopKTopPSamplingFromProb<float, int>(
      static_cast<float*>(probs.data_ptr()),
      has_top_k_arr ? static_cast<int*>(maybe_top_k_arr->data_ptr()) : nullptr,
      has_top_p_arr ? static_cast<float*>(maybe_top_p_arr->data_ptr()) : nullptr,
      static_cast<int*>(output.data_ptr()),
      maybe_indices.has_value() ? static_cast<int*>(maybe_indices->data_ptr()) : nullptr,
      batch_size, top_k_val, top_p_val, vocab_size, deterministic, philox_seed, philox_offset,
      stream);
  TORCH_CHECK(status == cudaSuccess, "TopKTopPSamplingFromProbs failed with error code " +
                                         std::string(cudaGetErrorString(status)));
}

void chain_speculative_sampling(at::Tensor draft_probs, at::Tensor draft_token_ids,
                                at::Tensor target_probs, at::Tensor output_token_ids,
                                at::Tensor output_accepted_token_num,
                                at::Tensor output_emitted_draft_token_num, bool deterministic,
                                std::optional<at::Generator> gen_) {
  CHECK_INPUT(draft_probs);
  CHECK_INPUT(draft_token_ids);
  CHECK_INPUT(target_probs);
  auto device = draft_probs.device();
  CHECK_EQ(draft_token_ids.device(), device);
  CHECK_EQ(target_probs.device(), device);
  CHECK_DIM(3, draft_probs);      // draft_probs: (batch_size, num_speculate_tokens, vocab_size)
  CHECK_DIM(2, draft_token_ids);  // draft_token_ids: (batch_size, num_speculate_tokens)
  CHECK_DIM(3, target_probs);  // target_probs: (batch_size, num_speculate_tokens + 1, vocab_size)
  unsigned int batch_size = draft_probs.size(0);
  unsigned int num_speculate_tokens = draft_probs.size(1);
  unsigned int vocab_size = draft_probs.size(2);
  CHECK_EQ(batch_size, draft_token_ids.size(0));
  CHECK_EQ(batch_size, target_probs.size(0));
  CHECK_EQ(num_speculate_tokens + 1, target_probs.size(1));
  CHECK_EQ(vocab_size, target_probs.size(2));
  CHECK_EQ(batch_size, output_accepted_token_num.size(0));
  CHECK_EQ(batch_size, output_emitted_draft_token_num.size(0));
  uint64_t philox_seed, philox_offset;
  auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
      gen_, at::cuda::detail::getDefaultCUDAGenerator());
  std::lock_guard<std::mutex> lock(gen->mutex_);
  at::PhiloxCudaState rng_engine_inputs =
      gen->philox_cuda_state(batch_size * (num_speculate_tokens + 1));
  philox_seed = rng_engine_inputs.seed_.val;
  philox_offset = rng_engine_inputs.offset_.val;

  const c10::cuda::OptionalCUDAGuard device_guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaError_t status = sampling::ChainSpeculativeSampling<float, int>(
      static_cast<float*>(draft_probs.data_ptr()), static_cast<int*>(draft_token_ids.data_ptr()),
      static_cast<float*>(target_probs.data_ptr()), static_cast<int*>(output_token_ids.data_ptr()),
      static_cast<int*>(output_accepted_token_num.data_ptr()),
      static_cast<int*>(output_emitted_draft_token_num.data_ptr()), batch_size,
      num_speculate_tokens, vocab_size, deterministic, philox_seed, philox_offset, stream);

  TORCH_CHECK(status == cudaSuccess, "ChainSpeculativeSampling failed with error code " +
                                         std::string(cudaGetErrorString(status)));
}
