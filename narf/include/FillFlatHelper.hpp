#ifndef NARF_FILLFLATHELPER_H
#define NARF_FILLFLATHELPER_H

#include "ROOT/RDF/ActionHelpers.hxx"
#include "ROOT/RDF/Utils.hxx"
#include "TROOT.h"
#include "atomic_adaptor.hpp"
#include "traits.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace narf {

struct FlatAxis {
  enum Kind : uint8_t {
    Regular = 0,
    Variable = 1,
    Integer = 2,
    IntCategory = 3,
    Boolean = 4
  };

  Kind kind = Regular;
  bool underflow = true;
  bool overflow = true;
  bool circular = false;
  int size = 0;
  double low = 0.0;
  double high = 0.0;
  double span = 0.0; // high - low (exact Boost division: (x - low) / span)
  int ilow = 0;
  std::ptrdiff_t stride = 0; // in accumulator units (1 double for Double, 2 doubles for Weight)
  std::vector<double> edges;
  std::vector<int> cats;

  inline int index(double x) const noexcept {
    switch (kind) {
    case Regular: {
      // Exact match to boost::histogram::axis::regular::index
      double z = (x - low) / span;
      int i;
      if (circular) {
        if (std::isfinite(z)) {
          z -= std::floor(z);
          i = static_cast<int>(z * size);
        } else {
          i = size;
        }
      } else {
        if (z < 1.0) {
          if (z >= 0.0) {
            i = static_cast<int>(z * size);
          } else {
            i = -1;
          }
        } else if (!overflow && z == 1.0) {
          i = size - 1;
        } else {
          i = size; // also for NaN
        }
      }
      if (i < 0)
        return underflow ? 0 : -1;
      if (i >= size)
        return overflow ? (size + (underflow ? 1 : 0)) : -1;
      return i + (underflow ? 1 : 0);
    }
    case Variable: {
      // Exact match to boost::histogram::axis::variable::index
      if (circular) {
        const double a = edges.front();
        const double b = edges.back();
        x -= std::floor((x - a) / (b - a)) * (b - a);
      }
      int i;
      if (!overflow && x == edges.back()) {
        i = size - 1;
      } else {
        i = static_cast<int>(
            std::upper_bound(edges.begin(), edges.end(), x) - edges.begin() - 1);
      }
      if (i < 0)
        return underflow ? 0 : -1;
      if (i >= size)
        return overflow ? (size + (underflow ? 1 : 0)) : -1;
      return i + (underflow ? 1 : 0);
    }
    case Integer: {
      if (std::isnan(x)) {
        return overflow ? (size + (underflow ? 1 : 0)) : -1;
      }
      int i = static_cast<int>(std::floor(x)) - ilow;
      if (circular) {
        i = ((i % size) + size) % size;
        return i + (underflow ? 1 : 0);
      }
      if (i < 0) {
        return underflow ? 0 : -1;
      }
      if (i >= size) {
        return overflow ? (size + (underflow ? 1 : 0)) : -1;
      }
      return i + (underflow ? 1 : 0);
    }
    case IntCategory: {
      const int xi = static_cast<int>(x);
      for (int i = 0; i < size; ++i) {
        if (cats[i] == xi)
          return i;
      }
      return overflow ? size : -1;
    }
    case Boolean: {
      return (x != 0.0) ? 1 : 0;
    }
    }
    return -1;
  }
};

inline FlatAxis make_flat_regular(int n, double low, double high, bool uf,
                                  bool of, bool circ, std::ptrdiff_t stride) {
  FlatAxis a;
  a.kind = FlatAxis::Regular;
  a.size = n;
  a.low = low;
  a.high = high;
  a.span = high - low;
  a.underflow = uf;
  a.overflow = of;
  a.circular = circ;
  a.stride = stride;
  return a;
}

inline FlatAxis make_flat_variable(const std::vector<double> &edges, bool uf,
                                   bool of, bool circ, std::ptrdiff_t stride) {
  FlatAxis a;
  a.kind = FlatAxis::Variable;
  a.size = static_cast<int>(edges.size()) - 1;
  a.edges = edges;
  a.underflow = uf;
  a.overflow = of;
  a.circular = circ;
  a.stride = stride;
  return a;
}

inline FlatAxis make_flat_integer(int ilow, int ihigh, bool uf, bool of,
                                  bool circ, std::ptrdiff_t stride) {
  FlatAxis a;
  a.kind = FlatAxis::Integer;
  a.size = ihigh - ilow;
  a.ilow = ilow;
  a.underflow = uf;
  a.overflow = of;
  a.circular = circ;
  a.stride = stride;
  return a;
}

inline FlatAxis make_flat_int_category(const std::vector<int> &cats, bool of,
                                       std::ptrdiff_t stride) {
  FlatAxis a;
  a.kind = FlatAxis::IntCategory;
  a.size = static_cast<int>(cats.size());
  a.cats = cats;
  a.underflow = false;
  a.overflow = of;
  a.stride = stride;
  return a;
}

inline FlatAxis make_flat_boolean(std::ptrdiff_t stride) {
  FlatAxis a;
  a.kind = FlatAxis::Boolean;
  a.size = 2;
  a.underflow = false;
  a.overflow = false;
  a.stride = stride;
  return a;
}

// Non-templated RDataFrame histogram fill helper that writes directly into
// a Python hist.Hist's flat numpy buffer (zero duplicate histogram memory,
// zero boost::histogram / tensor_accumulator template explosion in Cling).
//
// For small histograms (per_slot = true), each TBB slot fills its own
// contiguous non-atomic double buffer and reduces into the target numpy buffer
// once in Finalize(). For large histograms (per_slot = false), threads perform
// relaxed atomic float64 CAS directly into the target numpy buffer.
class FillFlatHelper : public ROOT::Detail::RDF::RActionImpl<FillFlatHelper> {
public:
  using Result_t = int;

private:
  struct State {
    double *target = nullptr; // points directly into hist.Hist.view(flow=True)
    bool is_weight = false;   // false => Double (1 double/bin), true => Weight (2 doubles/bin: val, var)
    bool per_slot = false;
    bool use_atomic = false;
    bool contiguous_tensor = true;
    bool is_permutation_tensor = false; // tensor_elem_offsets is a permutation of 0..tensor_size-1
    bool use_delta_base = false;        // sparse delta-from-ref atomic accumulation for Double tensors
    size_t rank = 0;
    size_t nbins_axes = 1;  // product of filled axes extents
    size_t tensor_size = 1; // product of tensor_axes sizes
    size_t slot_elems = 1;  // doubles per slot = nbins_axes * tensor_size * (is_weight ? 2 : 1)
    std::vector<FlatAxis> axes;
    std::vector<std::ptrdiff_t> slot_axis_strides; // contiguous strides in slot buffer (in units of tensor_size)
    std::vector<std::ptrdiff_t> tensor_elem_offsets; // in accumulator units (1 or 2 doubles) in target
    std::vector<size_t> tensor_src_idx;              // inverse permutation: target j -> eigen k
    std::vector<std::vector<double>> slot_buffers;
    std::vector<double> base_sum;                    // per-bin baseline sum for use_delta_base

    static inline void atomic_add_relaxed(double *addr, double val) noexcept {
      static_assert(sizeof(std::atomic<double>) == sizeof(double) &&
                    alignof(std::atomic<double>) == alignof(double));
      auto *a = reinterpret_cast<std::atomic<double> *>(addr);
      double expected = a->load(std::memory_order_relaxed);
      double desired = expected + val;
      while (!a->compare_exchange_weak(expected, desired,
                                       std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
        desired = expected + val;
      }
    }

    __attribute__((noinline)) void fill_scalar(unsigned int slot,
                                               const double *coords,
                                               double w) noexcept {
      const size_t r = rank;
      if (per_slot) {
        std::ptrdiff_t bin = 0;
        for (size_t d = 0; d < r; ++d) {
          const int idx = axes[d].index(coords[d]);
          if (idx < 0)
            return;
          bin += static_cast<std::ptrdiff_t>(idx) * slot_axis_strides[d];
        }
        double *dst = slot_buffers[slot].data();
        if (is_weight) {
          dst[2 * bin] += w;
          dst[2 * bin + 1] += w * w;
        } else {
          dst[bin] += w;
        }
      } else {
        std::ptrdiff_t off = 0;
        for (size_t d = 0; d < r; ++d) {
          const int idx = axes[d].index(coords[d]);
          if (idx < 0)
            return;
          off += static_cast<std::ptrdiff_t>(idx) * axes[d].stride;
        }
        if (use_atomic) {
          if (is_weight) {
            atomic_add_relaxed(target + 2 * off, w);
            atomic_add_relaxed(target + 2 * off + 1, w * w);
          } else {
            atomic_add_relaxed(target + off, w);
          }
        } else {
          if (is_weight) {
            target[2 * off] += w;
            target[2 * off + 1] += w * w;
          } else {
            target[off] += w;
          }
        }
      }
    }

    __attribute__((noinline)) void fill_tensor_f64(unsigned int slot,
                                                   const double *__restrict__ coords,
                                                   double scale,
                                                   const double *__restrict__ tdata,
                                                   size_t tsize) noexcept {
      const size_t r = rank;
      if (per_slot) {
        std::ptrdiff_t bin = 0;
        for (size_t d = 0; d < r; ++d) {
          const int idx = axes[d].index(coords[d]);
          if (idx < 0)
            return;
          bin += static_cast<std::ptrdiff_t>(idx) * slot_axis_strides[d];
        }
        double *__restrict__ base =
            slot_buffers[slot].data() +
            bin * static_cast<std::ptrdiff_t>(tsize) * (is_weight ? 2 : 1);
        if (is_weight) {
          for (size_t k = 0; k < tsize; ++k) {
            const double w = scale * tdata[k];
            base[2 * k] += w;
            base[2 * k + 1] += w * w;
          }
        } else {
          if (scale == 1.0) {
            for (size_t k = 0; k < tsize; ++k)
              base[k] += tdata[k];
          } else {
            for (size_t k = 0; k < tsize; ++k)
              base[k] += scale * tdata[k];
          }
        }
      } else {
        std::ptrdiff_t off = 0;
        std::ptrdiff_t bin = 0;
        if (use_delta_base) {
          for (size_t d = 0; d < r; ++d) {
            const int idx = axes[d].index(coords[d]);
            if (idx < 0)
              return;
            off += static_cast<std::ptrdiff_t>(idx) * axes[d].stride;
            bin += static_cast<std::ptrdiff_t>(idx) * slot_axis_strides[d];
          }
          // Detect constant-baseline sparse tensors (e.g. effStatTnP = 1.0,
          // muonScale = nominal_weight, zero-padded tensors) in O(1).
          const double v0 = tdata[0];
          const double vm = tdata[tsize >> 1];
          const double v1 = tdata[tsize - 1];
          double ref = 0.0;
          bool has_ref = false;
          if (v0 == v1 && std::isfinite(v0)) {
            ref = v0;
            has_ref = true;
          } else if (v0 == vm && std::isfinite(v0)) {
            ref = v0;
            has_ref = true;
          } else if (vm == v1 && std::isfinite(vm)) {
            ref = vm;
            has_ref = true;
          }
          if (has_ref) {
            if (ref != 0.0) {
              atomic_add_relaxed(base_sum.data() + bin, scale * ref);
            }
            if (contiguous_tensor) {
              double *base = target + off;
              for (size_t k = 0; k < tsize; ++k) {
                const double vk = tdata[k];
                if (vk != ref) {
                  atomic_add_relaxed(base + k, scale * (vk - ref));
                }
              }
            } else {
              const std::ptrdiff_t *toffs = tensor_elem_offsets.data();
              for (size_t k = 0; k < tsize; ++k) {
                const double vk = tdata[k];
                if (vk != ref) {
                  atomic_add_relaxed(target + off + toffs[k],
                                     scale * (vk - ref));
                }
              }
            }
            return;
          }
        } else {
          for (size_t d = 0; d < r; ++d) {
            const int idx = axes[d].index(coords[d]);
            if (idx < 0)
              return;
            off += static_cast<std::ptrdiff_t>(idx) * axes[d].stride;
          }
        }
        if (contiguous_tensor) {
          if (use_atomic) {
            if (is_weight) {
              double *base = target + 2 * off;
              for (size_t k = 0; k < tsize; ++k) {
                const double w = scale * tdata[k];
                atomic_add_relaxed(base + 2 * k, w);
                atomic_add_relaxed(base + 2 * k + 1, w * w);
              }
            } else {
              double *base = target + off;
              for (size_t k = 0; k < tsize; ++k) {
                atomic_add_relaxed(base + k, scale * tdata[k]);
              }
            }
          } else {
            if (is_weight) {
              double *base = target + 2 * off;
              for (size_t k = 0; k < tsize; ++k) {
                const double w = scale * tdata[k];
                base[2 * k] += w;
                base[2 * k + 1] += w * w;
              }
            } else {
              double *base = target + off;
              for (size_t k = 0; k < tsize; ++k)
                base[k] += scale * tdata[k];
            }
          }
        } else if (is_permutation_tensor) {
          // Sequential writes to shared target buffer, gathering from L1-hot tdata
          const size_t *sidx = tensor_src_idx.data();
          if (use_atomic) {
            if (is_weight) {
              double *base = target + 2 * off;
              for (size_t j = 0; j < tsize; ++j) {
                const double w = scale * tdata[sidx[j]];
                atomic_add_relaxed(base + 2 * j, w);
                atomic_add_relaxed(base + 2 * j + 1, w * w);
              }
            } else {
              double *base = target + off;
              for (size_t j = 0; j < tsize; ++j) {
                atomic_add_relaxed(base + j, scale * tdata[sidx[j]]);
              }
            }
          } else {
            if (is_weight) {
              double *base = target + 2 * off;
              for (size_t j = 0; j < tsize; ++j) {
                const double w = scale * tdata[sidx[j]];
                base[2 * j] += w;
                base[2 * j + 1] += w * w;
              }
            } else {
              double *base = target + off;
              for (size_t j = 0; j < tsize; ++j) {
                base[j] += scale * tdata[sidx[j]];
              }
            }
          }
        } else {
          const std::ptrdiff_t *toffs = tensor_elem_offsets.data();
          if (use_atomic) {
            if (is_weight) {
              for (size_t k = 0; k < tsize; ++k) {
                const double w = scale * tdata[k];
                const std::ptrdiff_t pos = 2 * (off + toffs[k]);
                atomic_add_relaxed(target + pos, w);
                atomic_add_relaxed(target + pos + 1, w * w);
              }
            } else {
              for (size_t k = 0; k < tsize; ++k) {
                atomic_add_relaxed(target + off + toffs[k], scale * tdata[k]);
              }
            }
          } else {
            if (is_weight) {
              for (size_t k = 0; k < tsize; ++k) {
                const double w = scale * tdata[k];
                const std::ptrdiff_t pos = 2 * (off + toffs[k]);
                target[pos] += w;
                target[pos + 1] += w * w;
              }
            } else {
              for (size_t k = 0; k < tsize; ++k) {
                target[off + toffs[k]] += scale * tdata[k];
              }
            }
          }
        }
      }
    }

    __attribute__((noinline)) void fill_tensor_f32(unsigned int slot,
                                                   const double *coords,
                                                   double scale,
                                                   const float *tdata,
                                                   size_t tsize) noexcept {
      // Small stack buffer for common tensor sizes; heap fallback for huge ones
      constexpr size_t kStackMax = 2048;
      double sbuf[kStackMax];
      std::vector<double> hbuf;
      double *tmp = sbuf;
      if (tsize > kStackMax) {
        hbuf.resize(tsize);
        tmp = hbuf.data();
      }
      for (size_t k = 0; k < tsize; ++k)
        tmp[k] = static_cast<double>(tdata[k]);
      fill_tensor_f64(slot, coords, scale, tmp, tsize);
    }

    __attribute__((noinline)) void finalize() {
      const size_t r = rank;

      if (use_delta_base && !base_sum.empty()) {
        bool any_nonzero = false;
        for (size_t i = 0; i < nbins_axes; ++i) {
          if (base_sum[i] != 0.0) {
            any_nonzero = true;
            break;
          }
        }
        if (any_nonzero) {
          bool exact_bin_layout = (contiguous_tensor || is_permutation_tensor);
          if (exact_bin_layout) {
            for (size_t d = 0; d < r; ++d) {
              if (axes[d].stride !=
                  slot_axis_strides[d] *
                      static_cast<std::ptrdiff_t>(tensor_size)) {
                exact_bin_layout = false;
                break;
              }
            }
          }
          if (exact_bin_layout) {
            for (size_t flat_bin = 0; flat_bin < nbins_axes; ++flat_bin) {
              const double bval = base_sum[flat_bin];
              if (bval == 0.0)
                continue;
              double *__restrict__ dst =
                  target + flat_bin * tensor_size;
              for (size_t j = 0; j < tensor_size; ++j)
                dst[j] += bval;
            }
          } else {
            std::vector<std::ptrdiff_t> extents(r);
            for (size_t d = 0; d < r; ++d) {
              extents[d] = axes[d].size + (axes[d].underflow ? 1 : 0) +
                           (axes[d].overflow ? 1 : 0);
            }
            const std::ptrdiff_t *toffs = tensor_elem_offsets.data();
            for (size_t flat_bin = 0; flat_bin < nbins_axes; ++flat_bin) {
              const double bval = base_sum[flat_bin];
              if (bval == 0.0)
                continue;
              size_t rem = flat_bin;
              std::ptrdiff_t target_bin_off = 0;
              for (size_t d = r; d-- > 0;) {
                const std::ptrdiff_t idx =
                    static_cast<std::ptrdiff_t>(rem % extents[d]);
                rem /= static_cast<size_t>(extents[d]);
                target_bin_off += idx * axes[d].stride;
              }
              if (contiguous_tensor || is_permutation_tensor) {
                double *__restrict__ dst = target + target_bin_off;
                for (size_t j = 0; j < tensor_size; ++j)
                  dst[j] += bval;
              } else {
                for (size_t k = 0; k < tensor_size; ++k)
                  target[target_bin_off + toffs[k]] += bval;
              }
            }
          }
        }
        base_sum.clear();
        base_sum.shrink_to_fit();
      }

      if (!per_slot || slot_buffers.empty())
        return;
      const size_t nslots = slot_buffers.size();

      // Fast path: slot buffer layout matches target buffer 1-to-1
      bool exact_flat_layout = contiguous_tensor;
      if (exact_flat_layout) {
        for (size_t d = 0; d < r; ++d) {
          if (axes[d].stride !=
              slot_axis_strides[d] * static_cast<std::ptrdiff_t>(tensor_size)) {
            exact_flat_layout = false;
            break;
          }
        }
      }

      if (exact_flat_layout) {
        double *__restrict__ dst = target;
        for (size_t s = 0; s < nslots; ++s) {
          const double *__restrict__ ss = slot_buffers[s].data();
          for (size_t i = 0; i < slot_elems; ++i) {
            dst[i] += ss[i];
          }
        }
        slot_buffers.clear();
        slot_buffers.shrink_to_fit();
        return;
      }

      // Reduce all slot buffers into slot 0 first.
      double *__restrict__ s0 = slot_buffers[0].data();
      for (size_t s = 1; s < nslots; ++s) {
        const double *__restrict__ ss = slot_buffers[s].data();
        for (size_t i = 0; i < slot_elems; ++i) {
          s0[i] += ss[i];
        }
      }

      // Scatter slot 0 into target numpy buffer using exact axis & tensor strides.
      std::vector<std::ptrdiff_t> extents(r);
      for (size_t d = 0; d < r; ++d) {
        extents[d] = axes[d].size + (axes[d].underflow ? 1 : 0) +
                     (axes[d].overflow ? 1 : 0);
      }

      const std::ptrdiff_t *toffs = tensor_elem_offsets.data();
      for (size_t flat_bin = 0; flat_bin < nbins_axes; ++flat_bin) {
        size_t rem = flat_bin;
        std::ptrdiff_t target_bin_off = 0;
        for (size_t d = r; d-- > 0;) {
          const std::ptrdiff_t idx = static_cast<std::ptrdiff_t>(rem % extents[d]);
          rem /= static_cast<size_t>(extents[d]);
          target_bin_off += idx * axes[d].stride;
        }
        const double *src = s0 + flat_bin * tensor_size * (is_weight ? 2 : 1);
        if (contiguous_tensor) {
          if (is_weight) {
            double *dst = target + 2 * target_bin_off;
            for (size_t k = 0; k < 2 * tensor_size; ++k)
              dst[k] += src[k];
          } else {
            double *dst = target + target_bin_off;
            for (size_t k = 0; k < tensor_size; ++k)
              dst[k] += src[k];
          }
        } else {
          if (is_weight) {
            for (size_t k = 0; k < tensor_size; ++k) {
              const std::ptrdiff_t pos = 2 * (target_bin_off + toffs[k]);
              target[pos] += src[2 * k];
              target[pos + 1] += src[2 * k + 1];
            }
          } else {
            for (size_t k = 0; k < tensor_size; ++k) {
              target[target_bin_off + toffs[k]] += src[k];
            }
          }
        }
      }

      slot_buffers.clear();
      slot_buffers.shrink_to_fit();
    }
  };

  std::shared_ptr<State> fState;
  std::shared_ptr<int> fResult = std::make_shared<int>(0);

  template <typename T> class ScalarConstIterator {
    const T *obj_;

  public:
    ScalarConstIterator(const T *obj) : obj_(obj) {}
    const T &operator*() const { return *obj_; }
    ScalarConstIterator<T> &operator++() { return *this; }
  };

  template <typename T,
            typename std::enable_if<!ROOT::Internal::RDF::IsDataContainer<T>::value,
                                    int>::type = 0>
  static ScalarConstIterator<T> MakeBegin(const T &val) {
    return ScalarConstIterator<T>(&val);
  }

  template <typename T,
            typename std::enable_if<ROOT::Internal::RDF::IsDataContainer<T>::value,
                                    int>::type = 0>
  static auto MakeBegin(const T &val) {
    return std::begin(val);
  }

  template <typename T,
            typename std::enable_if<!ROOT::Internal::RDF::IsDataContainer<T>::value,
                                    int>::type = 0>
  static std::size_t GetSize(const T &) {
    return 1;
  }

  template <typename T,
            typename std::enable_if<ROOT::Internal::RDF::IsDataContainer<T>::value,
                                    int>::type = 0>
  static std::size_t GetSize(const T &val) {
    return std::size(val);
  }

  template <typename Tuple, std::size_t... Idxs>
  inline void fill_tuple_scalar(unsigned int slot, const Tuple &tup,
                                std::index_sequence<Idxs...>) noexcept {
    constexpr std::size_t N = std::tuple_size_v<Tuple>;
    const size_t r = fState->rank;
    double coords[N > 0 ? N : 1];
    // Fill coordinates and dispatch remaining weight arguments at runtime r
    size_t pos = 0;
    double scale = 1.0;
    const double *td_f64 = nullptr;
    const float *td_f32 = nullptr;
    size_t tsize = 0;

    auto process_arg = [&](const auto &arg) noexcept {
      using Ad = std::decay_t<decltype(arg)>;
      if constexpr (tensor_traits<Ad>::is_tensor) {
        using scalar_t = typename Ad::Scalar;
        tsize = static_cast<size_t>(arg.size());
        if constexpr (std::is_same_v<scalar_t, double>) {
          td_f64 = arg.data();
        } else {
          td_f32 = arg.data();
        }
      } else {
        if (pos < r) {
          coords[pos++] = static_cast<double>(arg);
        } else {
          scale *= static_cast<double>(arg);
        }
      }
    };
    (process_arg(std::get<Idxs>(tup)), ...);

    if (td_f64) {
      fState->fill_tensor_f64(slot, coords, scale, td_f64, tsize);
    } else if (td_f32) {
      fState->fill_tensor_f32(slot, coords, scale, td_f32, tsize);
    } else {
      fState->fill_scalar(slot, coords, scale);
    }
  }

  template <typename Tuple, std::size_t... Idxs>
  inline void fill_tuple_iter(unsigned int slot, const Tuple &tup,
                              std::index_sequence<Idxs...>) noexcept {
    constexpr std::size_t N = std::tuple_size_v<Tuple>;
    const size_t r = fState->rank;
    double coords[N > 0 ? N : 1];
    size_t pos = 0;
    double scale = 1.0;
    const double *td_f64 = nullptr;
    const float *td_f32 = nullptr;
    size_t tsize = 0;

    auto process_arg = [&](const auto &arg) noexcept {
      using Ad = std::decay_t<decltype(arg)>;
      if constexpr (tensor_traits<Ad>::is_tensor) {
        using scalar_t = typename Ad::Scalar;
        tsize = static_cast<size_t>(arg.size());
        if constexpr (std::is_same_v<scalar_t, double>) {
          td_f64 = arg.data();
        } else {
          td_f32 = arg.data();
        }
      } else {
        if (pos < r) {
          coords[pos++] = static_cast<double>(arg);
        } else {
          scale *= static_cast<double>(arg);
        }
      }
    };
    (process_arg(*std::get<Idxs>(tup)), ...);

    if (td_f64) {
      fState->fill_tensor_f64(slot, coords, scale, td_f64, tsize);
    } else if (td_f32) {
      fState->fill_tensor_f32(slot, coords, scale, td_f32, tsize);
    } else {
      fState->fill_scalar(slot, coords, scale);
    }
  }

  template <std::size_t ColIdx, typename End_t, typename... Its>
  void ExecLoop(unsigned int slot, End_t end, Its... its) {
    auto nop = [](auto &&...) {};
    for (auto itst = std::forward_as_tuple(its...);
         std::get<ColIdx>(itst) != end; nop(++its...)) {
      fill_tuple_iter(slot, itst, std::index_sequence_for<Its...>{});
    }
  }

public:
  FillFlatHelper(FillFlatHelper &&) = default;
  FillFlatHelper(const FillFlatHelper &) = delete;

  FillFlatHelper(void *target_data, bool is_weight, bool use_atomic,
                 bool per_slot, const std::vector<FlatAxis> &axes,
                 const std::vector<std::ptrdiff_t> &tensor_elem_offsets)
      : fState(std::make_shared<State>()) {
    fState->target = static_cast<double *>(target_data);
    fState->is_weight = is_weight;
    fState->use_atomic = use_atomic;
    fState->per_slot = per_slot;
    fState->axes = axes;
    fState->rank = axes.size();
    fState->tensor_elem_offsets = tensor_elem_offsets;
    fState->tensor_size =
        tensor_elem_offsets.empty() ? 1 : tensor_elem_offsets.size();

    // Check if tensor_elem_offsets == {0, 1, 2, ..., tensor_size - 1}
    fState->contiguous_tensor = true;
    for (size_t k = 0; k < tensor_elem_offsets.size(); ++k) {
      if (tensor_elem_offsets[k] != static_cast<std::ptrdiff_t>(k)) {
        fState->contiguous_tensor = false;
        break;
      }
    }
    if (!fState->contiguous_tensor && tensor_elem_offsets.size() > 1) {
      const size_t ts = tensor_elem_offsets.size();
      std::vector<size_t> inv(ts, ts);
      bool is_perm = true;
      for (size_t k = 0; k < ts; ++k) {
        const std::ptrdiff_t o = tensor_elem_offsets[k];
        if (o < 0 || static_cast<size_t>(o) >= ts ||
            inv[static_cast<size_t>(o)] != ts) {
          is_perm = false;
          break;
        }
        inv[static_cast<size_t>(o)] = k;
      }
      if (is_perm) {
        fState->is_permutation_tensor = true;
        fState->tensor_src_idx = std::move(inv);
      }
    }

    // Compute contiguous slot axis strides (row-major over filled axes)
    const size_t r = axes.size();
    fState->slot_axis_strides.resize(r, 1);
    size_t nbins = 1;
    for (size_t d = r; d-- > 0;) {
      fState->slot_axis_strides[d] = static_cast<std::ptrdiff_t>(nbins);
      const size_t ext = static_cast<size_t>(axes[d].size) +
                         (axes[d].underflow ? 1 : 0) +
                         (axes[d].overflow ? 1 : 0);
      nbins *= ext;
    }
    fState->nbins_axes = nbins;
    fState->slot_elems = nbins * fState->tensor_size * (is_weight ? 2 : 1);

    if (per_slot) {
      const unsigned int nslots =
          ROOT::IsImplicitMTEnabled() ? std::max(1U, ROOT::GetThreadPoolSize())
                                      : 1U;
      fState->slot_buffers.resize(nslots);
      for (unsigned int s = 0; s < nslots; ++s) {
        fState->slot_buffers[s].assign(fState->slot_elems, 0.0);
      }
    } else if (use_atomic && !is_weight && fState->tensor_size >= 16 &&
               nbins <= 524288) {
      fState->use_delta_base = true;
      fState->base_sum.assign(nbins, 0.0);
    }
  }

  void Initialize() {
    if (ROOT::IsImplicitMTEnabled() && !fState->use_atomic) {
      const unsigned int nslots = std::max(1U, ROOT::GetThreadPoolSize());
      if (!fState->per_slot) {
        fState->per_slot = true;
      }
      if (fState->slot_buffers.size() < nslots) {
        const size_t old_n = fState->slot_buffers.size();
        fState->slot_buffers.resize(nslots);
        for (size_t s = old_n; s < nslots; ++s) {
          fState->slot_buffers[s].assign(fState->slot_elems, 0.0);
        }
      }
    }
  }
  void InitTask(TTreeReader *, unsigned int) {}

  template <typename... ValTypes,
            typename std::enable_if<
                !std::disjunction<
                    ROOT::Internal::RDF::IsDataContainer<ValTypes>...>::value,
                int>::type = 0>
  void Exec(unsigned int slot, const ValTypes &...xs) {
    constexpr std::size_t n_tensors =
        (std::size_t(0) + ... +
         (tensor_traits<std::decay_t<ValTypes>>::is_tensor ? 1 : 0));
    static_assert(n_tensors <= 1,
                  "FillFlatHelper supports at most one tensor weight column");
    const auto tup = std::forward_as_tuple(xs...);
    fill_tuple_scalar(slot, tup, std::index_sequence_for<ValTypes...>{});
  }

  template <typename... Xs,
            typename std::enable_if<
                std::disjunction<
                    ROOT::Internal::RDF::IsDataContainer<Xs>...>::value,
                int>::type = 0>
  void Exec(unsigned int slot, const Xs &...xs) {
    constexpr std::size_t n_tensors =
        (std::size_t(0) + ... +
         (tensor_traits<std::decay_t<Xs>>::is_tensor ? 1 : 0));
    static_assert(n_tensors <= 1,
                  "FillFlatHelper supports at most one tensor weight column");
    constexpr std::array<bool, sizeof...(Xs)> isContainer{
        ROOT::Internal::RDF::IsDataContainer<Xs>::value...};
    constexpr std::size_t colidx = ROOT::Internal::RDF::FindIdxTrue(isContainer);
    static_assert(colidx < sizeof...(Xs),
                  "Error: index of collection-type argument not found.");
    auto const xrefend =
        std::end(std::get<colidx>(std::forward_as_tuple(xs...)));
    std::array<std::size_t, sizeof...(xs)> sizes = {{GetSize(xs)...}};
    for (std::size_t i = 0; i < sizeof...(xs); ++i) {
      if (isContainer[i] && sizes[i] != sizes[colidx]) {
        throw std::runtime_error(
            "Cannot fill histogram with values in containers of different "
            "sizes.");
      }
    }
    ExecLoop<colidx>(slot, xrefend, MakeBegin(xs)...);
  }

  void Finalize() { fState->finalize(); }

  std::shared_ptr<int> GetResultPtr() const { return fResult; }
  std::string GetActionName() { return "FillFlat"; }
};

} // namespace narf

#endif
