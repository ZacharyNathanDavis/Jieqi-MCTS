// SPDX-License-Identifier: MIT
#pragma once
#include <cmath>
#include <cstddef>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace jieqi {
// Check IEEE-754 exponent bits in parallel. Both infinities and every NaN
// representation have an all-ones exponent; finite values never do. No
// fast-math option is required, and subnormals and signed zero remain valid.
inline bool all_finite(const float* values, std::size_t count) {
  std::size_t i = 0;
#if defined(_M_X64) || defined(__SSE2__)
  const __m128i exponent = _mm_set1_epi32(0x7f800000);
  __m128i bad = _mm_setzero_si128();
  for (; i + 4 <= count; i += 4) {
    const __m128i bits = _mm_castps_si128(_mm_loadu_ps(values + i));
    bad = _mm_or_si128(bad, _mm_cmpeq_epi32(_mm_and_si128(bits, exponent), exponent));
  }
  if (_mm_movemask_epi8(bad)) return false;
#endif
  for (; i < count; ++i) if (!std::isfinite(values[i])) return false;
  return true;
}
}  // namespace jieqi
