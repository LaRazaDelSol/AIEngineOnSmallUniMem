// isa_dump: compile compute pipelines from .spv files (no weights, tiny memory). Run with RADV_DEBUG=shaders to get the
// ACO disassembly of each:  RADV_DEBUG=shaders isa_dump a.spv b.spv ... 2> isa.txt
#include "ps5lm/vk.hpp"
#include <cstdio>
int main(int argc, char** argv) {
    ps5lm::vk::Ctx ctx;
    for (int i = 1; i < argc; ++i) { std::fprintf(stderr, "=== ISA_DUMP %s\n", argv[i]); auto p = ctx.pipeline(argv[i], 128, 32); (void)p; }
    return 0;
}
