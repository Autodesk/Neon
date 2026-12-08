// Fused stencil + density splat through make_density_kernel.
//
// A 7-point Jacobi step whose per-cell callable writes its output and returns it as the
// splat density is compared against the unfused pipeline (Jacobi kernel, then a Map splat
// of its output), inside a Skeleton, for OverlapMode None / Standard / Extended, on one GPU
// and on every visible GPU:
//   - the fused step's output field equals the unfused one exactly;
//   - the two frames agree within float-atomic reordering;
//   - the fused frame holds the whole output's mass, so under OCC both the Internal and the
//     Boundary half splatted into the shared framebuffer;
//   - under OCC on >= 2 GPUs, the fused kernel was really split into both halves.

#include <carbon/carbon.h>
#include <carbon/dense.h>
#include <carbon/logging.h>
#include <carbon/memory_side.h>
#include <carbon/render.h>
#include <carbon/skeleton.h>
#include <carbon/stencil.h>
#include <carbon/system.h>
#include <carbon/transfer.h>

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using Field = carbon::Dense::Field<float, 1>;

template <typename Part>
[[nodiscard]] CARBON_HD auto
jacobi_at(const Part& in,
          carbon::Dense::Span span,
          carbon::Dense::Idx idx) -> float {
  const float c = in.read(span, idx, 0);
  float acc = 0.0F;
  const carbon::int8_3d offsets[6] = {{1, 0, 0},  {-1, 0, 0}, {0, 1, 0},
                                      {0, -1, 0}, {0, 0, 1},  {0, 0, -1}};
  for (const auto& off : offsets) {
    const auto n = in.neighbour(span, idx, off, 0);
    acc += n.valid ? n.value : c;
  }
  return acc * (1.0F / 6.0F);
}

[[nodiscard]] auto
build_init_kernel(const carbon::Dense& dense,
                  Field& field) -> carbon::Kernel {
  return dense.make_kernel([&field](carbon::KernelLoader& loader) {
    auto out = loader.write(field);
    return [out] CARBON_HD(carbon::Dense::Span span, carbon::Dense::Idx idx) -> void {
      const auto gc = span.global_location(idx);
      const int64_t h = (gc.x * 7 + gc.y * 13 + gc.z * 29) % 97;
      out.write(span, idx, 0, 0.5F + 0.01F * static_cast<float>(h));
    };
  });
}

[[nodiscard]] auto
build_fused_kernel(const carbon::Dense& dense,
                   carbon::DensityImage& image,
                   const carbon::Camera& camera,
                   Field& in,
                   Field& out) -> carbon::Kernel {
  return carbon::make_density_kernel(
      dense, image, camera,
      [&in, &out](carbon::KernelLoader& loader) {
        const auto src = loader.read_stencil(in);
        auto dst = loader.write(out);
        return [src, dst] CARBON_HD(carbon::Dense::Span span, carbon::Dense::Idx idx) -> float {
          const float v = jacobi_at(src, span, idx);
          dst.write(span, idx, 0, v);
          return v;
        };
      },
      {}, 1.0F, 1, 0.0F, "jacobi_render");
}

[[nodiscard]] auto
build_jacobi_kernel(const carbon::Dense& dense,
                    Field& in,
                    Field& out) -> carbon::Kernel {
  return carbon::Kernel::compute(
      dense,
      [&in, &out](carbon::KernelLoader& loader) {
        const auto src = loader.read_stencil(in);
        auto dst = loader.write(out);
        return [src, dst] CARBON_HD(carbon::Dense::Span span, carbon::Dense::Idx idx) -> void {
          dst.write(span, idx, 0, jacobi_at(src, span, idx));
        };
      },
      "jacobi");
}

[[nodiscard]] auto
build_splat_kernel(const carbon::Dense& dense,
                   carbon::DensityImage& image,
                   const carbon::Camera& camera,
                   Field& field) -> carbon::Kernel {
  return carbon::make_density_kernel(
      dense, image, camera,
      [&field](carbon::KernelLoader& loader) {
        const auto part = loader.read(field);
        return [part] CARBON_HD(carbon::Dense::Span span, carbon::Dense::Idx idx) -> float {
          return part.read(span, idx, 0);
        };
      },
      {}, 1.0F, 1, 0.0F, "splat");
}

[[nodiscard]] auto
download_owned(const carbon::System& sys,
               const carbon::Dense& dense,
               Field& field,
               const carbon::Stream& stream) -> std::vector<float> {
  carbon::Transfer<float>(sys, field.gpu_buffers(), field.cpu_buffers())(stream);
  stream.wait();
  std::vector<float> out;
  const auto& spans = dense.spans();
  for (size_t g = 0; g < spans.size(); ++g) {
    const auto& span = spans[g];
    const auto ext = span.logic_extent();
    const int64_t pitch = span.xy_slab_elements();
    const int64_t nx = span.haloed_extent().x;
    const float* base = field.cpu_buffers()[g].data();
    for (int64_t z = 0; z < ext.z; ++z) {
      for (int64_t y = 0; y < ext.y; ++y) {
        for (int64_t x = 0; x < ext.x; ++x) {
          out.push_back(base[(span.halo_z() + z) * pitch + y * nx + x]);
        }
      }
    }
  }
  return out;
}

[[nodiscard]] auto
mode_name(carbon::OverlapMode mode) -> std::string {
  switch (mode) {
    case carbon::OverlapMode::None:
      return "none";
    case carbon::OverlapMode::Standard:
      return "standard";
    case carbon::OverlapMode::Extended:
      return "extended";
    default:
      return "other";
  }
}

void
check_mode(carbon::System& sys,
           carbon::OverlapMode mode) {
  const size_t gpus = sys.gpu_group().size();
  const std::string tag =
      "test_render_fused_stencil[" + mode_name(mode) + ", " + std::to_string(gpus) + " GPU(s)]";

  const carbon::int64_3d extent{40, 36, 16 * static_cast<int64_t>(gpus)};
  const carbon::Stencil stencil(
      std::vector<carbon::int32_3d>{
          {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}},
      /*remove_center=*/true);
  const carbon::Dense dense(sys, extent, stencil);
  auto in = dense.newField<float, 1>(carbon::MemorySide::HostDevice);
  auto out = dense.newField<float, 1>(carbon::MemorySide::HostDevice);
  const carbon::Stream stream = sys.stream();

  build_init_kernel(dense, in).launch(stream);
  stream.wait();

  const auto ge = dense.global_extent();
  const carbon::float32_3d lo = dense.origin();
  const float sp = dense.spacing();
  const carbon::float32_3d hi{lo.x + static_cast<float>(ge.x) * sp,
                              lo.y + static_cast<float>(ge.y) * sp,
                              lo.z + static_cast<float>(ge.z) * sp};
  const carbon::Camera camera =
      carbon::Camera::frame_bounds(lo, hi, {0.0F, -1.0F, 0.0F}, {0.0F, 0.0F, 1.0F}, 1.2F, 160, 120);
  carbon::DensityImage image(sys, 160, 120);

  image.clear(stream);
  stream.wait();
  carbon::Skeleton fused(sys, carbon::Skeleton::Options(mode));
  fused.add(build_fused_kernel(dense, image, camera, in, out));
  fused.compile();
  const auto phases = fused.run_profile();
  fused.wait();
  image.combine(stream);
  const std::vector<float> fused_frame = image.host_frame();
  const std::vector<float> fused_out = download_owned(sys, dense, out, stream);

  bool saw_internal = false;
  bool saw_boundary = false;
  for (const auto& phase : phases) {
    for (const auto& step : phase.steps) {
      if (step.user_kernel_index != 0U) {
        continue;
      }
      saw_internal = saw_internal || step.view == carbon::DataView::Internal;
      saw_boundary = saw_boundary || step.view == carbon::DataView::Boundary;
    }
  }
  if (mode != carbon::OverlapMode::None && gpus >= 2U && !(saw_internal && saw_boundary)) {
    carbon::log::throw_with_log<std::runtime_error>(
        "{}: expected the fused kernel split into Internal + Boundary (internal={}, "
        "boundary={})",
        tag, saw_internal, saw_boundary);
  }

  image.clear(stream);
  stream.wait();
  carbon::Skeleton unfused(sys, carbon::Skeleton::Options(mode));
  unfused.add(build_jacobi_kernel(dense, in, out));
  unfused.add(build_splat_kernel(dense, image, camera, out));
  unfused.compile();
  unfused.run();
  unfused.wait();
  image.combine(stream);
  const std::vector<float> unfused_frame = image.host_frame();
  const std::vector<float> unfused_out = download_owned(sys, dense, out, stream);

  if (fused_out.size() != unfused_out.size() ||
      fused_out.size() != static_cast<size_t>(ge.x * ge.y * ge.z)) {
    carbon::log::throw_with_log<std::runtime_error>("{}: owned size mismatch ({} vs {})", tag,
                                                    fused_out.size(), unfused_out.size());
  }
  double out_mass = 0.0;
  for (size_t i = 0; i < fused_out.size(); ++i) {
    if (fused_out[i] != unfused_out[i]) {
      carbon::log::throw_with_log<std::runtime_error>(
          "{}: output differs at owned cell {}: fused {} unfused {}", tag, i, fused_out[i],
          unfused_out[i]);
    }
    out_mass += static_cast<double>(fused_out[i]);
  }

  double fused_sum = 0.0;
  double peak = 0.0;
  double max_diff = 0.0;
  for (size_t i = 0; i < fused_frame.size(); ++i) {
    fused_sum += static_cast<double>(fused_frame[i]);
    peak = std::max(peak, static_cast<double>(unfused_frame[i]));
    max_diff = std::max(max_diff, std::abs(static_cast<double>(fused_frame[i]) -
                                           static_cast<double>(unfused_frame[i])));
  }
  if (peak <= 0.0 || max_diff > 1.0e-5 * peak) {
    carbon::log::throw_with_log<std::runtime_error>("{}: frames differ: max |diff| {} vs peak {}",
                                                    tag, max_diff, peak);
  }
  const double mass_rel = std::abs(fused_sum - out_mass) / out_mass;
  if (mass_rel > 1.0e-4) {
    carbon::log::throw_with_log<std::runtime_error>(
        "{}: fused frame mass {} != output mass {} (rel {}); a split half did not splat", tag,
        fused_sum, out_mass, mass_rel);
  }
  CARBON_LOG_INFO("{}: ok (frame max |diff| {:.3g} of peak {:.3g}, mass rel err {:.3g})", tag,
                  max_diff, peak, mass_rel);
}

}  // namespace

auto
main() -> int {
  carbon::init();
  const auto devices = carbon::get_all_devices();
  if (devices.empty()) {
    CARBON_LOG_INFO("test_render_fused_stencil: no GPU, skip");
    return EXIT_SUCCESS;
  }

  std::vector<carbon::System> systems;
  systems.emplace_back(std::vector<carbon::detail::Gpu>{devices.front()});
  if (devices.size() >= 2U) {
    systems.emplace_back(devices);
  }
  for (auto& sys : systems) {
    for (const auto mode : {carbon::OverlapMode::None, carbon::OverlapMode::Standard,
                            carbon::OverlapMode::Extended}) {
      check_mode(sys, mode);
    }
  }
  return EXIT_SUCCESS;
}
