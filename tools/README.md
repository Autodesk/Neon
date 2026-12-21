# tools/

Stand-alone checks that need no GPU or MPI unless stated. Built by hand; the archive this was
developed from had no CMake files.

## direct_plan_check.cpp  (CPU only)

Builds the *real* Pencil/Brick `Direct` halo plans for every rank of many process grids (uneven
splits, one-cell-thick chunks, open and periodic axes, scalar / D3Q19 / D3Q27 semantics), checks the
NCCL pairing contract (every send meets a recv of the same size and key, in order, none left over:
a violation is a hang), then runs the real gather/scatter code over a simulated network and verifies
every halo cell a population needs.

    g++ -std=c++20 -O1 -I include tools/direct_plan_check.cpp src/process_grid.cpp src/logging.cpp \
        -lspdlog -lfmt -o direct_plan_check
    ./direct_plan_check --max-ranks 64        # exit 0 = all consistent
    ./direct_plan_check --self-test           # injects a fault; must report it
    ./direct_plan_check --self-test-count     # injects a size mismatch; must report it

## layout_alignment_bench.cu  (needs a GPU)

Reproduces the LBM kernel's memory-access pattern and varies only the x pitch / window origin, to
test whether row misalignment explains the slower Brick Internal kernel.

    nvcc -O3 -std=c++17 -arch=sm_90 tools/layout_alignment_bench.cu -o layout_alignment_bench
    ./layout_alignment_bench --n 512
