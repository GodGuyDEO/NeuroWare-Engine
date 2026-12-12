// CPU stub for the gen CLI.
//
// The uncommitted generate.cpp --cuda path calls nw::make_cuda_device(), but the
// CPU `gen` target does not link cuda_device.cu (that build has no CUDA), so the
// symbol was undefined and `sh core/build.sh --all` stopped at the `gen` target.
// This stub provides the symbol so the CPU target links. It returns nullptr (this
// build has no CUDA), so `--cuda` on CPU gen fails gracefully. No CUDA logic.
#include "engine.h"
namespace nw {
std::unique_ptr<Device> make_cuda_device(int) { return nullptr; }
}