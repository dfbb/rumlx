// Fused GatedDeltaNet recurrence step kernel for Apple Silicon MLX Metal.
//
// Inputs:
//   q:        [B, T, Hk, Dk]   (InT)
//   k:        [B, T, Hk, Dk]   (InT)
//   v:        [B, T, Hv, Dv]   (InT)
//   decay:    [B, T, Hv]       (float / InT, already exp(g))
//   beta:     [B, T, Hv]       (float / InT, already sigmoid(b))
//   state_in: [B, Hv, Dv, Dk]  (StT, row-major over Dk)
//   T_arr:    [1]              (int32 sequence length)
//
// Outputs:
//   y:           [B, T, Hv, Dv]     (InT)
//   state_out:   [B, Hv, Dv, Dk]    (StT)
//   state_trace: [B, T, Hv, Dv, Dk] (StT, only when RUMLX_DELTA_WRITE_TRACE is defined)
//
// Template parameters: InT, StT, Dk (multiple of 32), Dv, Hk, Hv (multiple of Hk).
// Launch grid: (32, Dv, B * Hv), threadgroup: (32, min(4, Dv), 1).

auto n = thread_position_in_grid.z;
auto b_idx = n / Hv;
auto hv_idx = n % Hv;
auto hk_idx = hv_idx / (Hv / Hk);
constexpr int n_per_t = Dk / 32;
int T = T_arr[0];

auto q_ = q + (size_t)b_idx * (size_t)T * (size_t)Hk * (size_t)Dk + (size_t)hk_idx * (size_t)Dk;
auto k_ = k + (size_t)b_idx * (size_t)T * (size_t)Hk * (size_t)Dk + (size_t)hk_idx * (size_t)Dk;
auto v_ = v + (size_t)b_idx * (size_t)T * (size_t)Hv * (size_t)Dv + (size_t)hv_idx * (size_t)Dv;
y += (size_t)b_idx * (size_t)T * (size_t)Hv * (size_t)Dv + (size_t)hv_idx * (size_t)Dv;

auto dk_idx = thread_position_in_threadgroup.x;
auto dv_idx = thread_position_in_grid.y;

auto i_state = state_in + ((size_t)n * (size_t)Dv + (size_t)dv_idx) * (size_t)Dk;
auto o_state = state_out + ((size_t)n * (size_t)Dv + (size_t)dv_idx) * (size_t)Dk;

#ifdef RUMLX_DELTA_WRITE_TRACE
auto t_state = state_trace +
    ((((size_t)b_idx * (size_t)T * (size_t)Hv + (size_t)hv_idx) * (size_t)Dv) + (size_t)dv_idx) *
        (size_t)Dk;
const size_t trace_step_stride = (size_t)Hv * (size_t)Dv * (size_t)Dk;
#endif

float state[n_per_t];
for (int i = 0; i < n_per_t; ++i) {
  auto s_idx = n_per_t * dk_idx + i;
  state[i] = static_cast<float>(i_state[s_idx]);
}

auto decay_ = decay + (size_t)b_idx * (size_t)T * (size_t)Hv;
auto beta_ = beta + (size_t)b_idx * (size_t)T * (size_t)Hv;

for (int t = 0; t < T; ++t) {
  float dec_val = static_cast<float>(decay_[hv_idx]);
  float kv_mem = 0.0f;
  for (int i = 0; i < n_per_t; ++i) {
    auto s_idx = n_per_t * dk_idx + i;
    state[i] = state[i] * dec_val;
    kv_mem += state[i] * static_cast<float>(k_[s_idx]);
  }
  kv_mem = simd_sum(kv_mem);

  float delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);

  float out = 0.0f;
  for (int i = 0; i < n_per_t; ++i) {
    auto s_idx = n_per_t * dk_idx + i;
    state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
    out += state[i] * static_cast<float>(q_[s_idx]);
  }
  out = simd_sum(out);

  if (thread_index_in_simdgroup == 0) {
    y[dv_idx] = static_cast<InT>(out);
  }

#ifdef RUMLX_DELTA_WRITE_TRACE
  for (int i = 0; i < n_per_t; ++i) {
    auto s_idx = n_per_t * dk_idx + i;
    t_state[s_idx] = static_cast<StT>(state[i]);
  }
  t_state += trace_step_stride;
#endif

  q_ += Hk * Dk;
  k_ += Hk * Dk;
  v_ += Hv * Dv;
  y += Hv * Dv;
  decay_ += Hv;
  beta_ += Hv;
}

for (int i = 0; i < n_per_t; ++i) {
  auto s_idx = n_per_t * dk_idx + i;
  o_state[s_idx] = static_cast<StT>(state[i]);
}
