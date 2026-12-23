# Carbon topology-aware rank mapping (initial implementation)

This patch adds a rank-permutation layer to `ProcessGrid`. It does **not** reorder
`MPI_COMM_WORLD`, create a replacement MPI communicator, or change NCCL rank IDs.

## API

For an MPI build (`CARBON_HAVE_MPI_NCCL`):

```cpp
const carbon::ProcessGrid pg =
    carbon::ProcessGrid::topology_aware(*distributed, decomposition);
```

All MPI ranks must call this method. It gathers the node leader, local rank, and
local size for every world rank. The current implementation requires a
homogeneous allocation (the same number of MPI ranks on every node) and an exact
tiling of the logical process grid by node-local tiles.

To choose the node-local tile explicitly:

```cpp
const carbon::ProcessGrid pg = carbon::ProcessGrid::topology_aware(
    *distributed, carbon::DecompositionMode::Pencil,
    carbon::int32_3d{1, 2, 2});
```

To supply a fully explicit permutation, construct the desired process grid and
call `with_rank_mapping`. The vector is indexed by logical row-major rank and
contains the corresponding physical MPI world rank:

```cpp
const auto pg = carbon::ProcessGrid::custom(16, 1, 4, 4).with_rank_mapping({
    0, 1, 4, 5, 2, 3, 6, 7,
    8, 9, 12, 13, 10, 11, 14, 15
});
```

For four Leonardo nodes with four ranks per node and a `(1,4,4)` pencil grid,
the automatic heuristic chooses a `(1,2,2)` node-local tile. With conventional
world-rank ordering (ranks 0-3 on node 0, 4-7 on node 1, etc.), the logical to
physical mapping is:

```text
logical rank:  0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
world rank:   0  1  4  5  2  3  6  7  8  9 12 13 10 11 14 15
```

## Semantics and communication correctness

- `ProcessGrid::coords_of(world_rank)` maps a physical world rank to logical
  domain coordinates.
- `ProcessGrid::rank_of(coords)` maps logical coordinates back to a physical
  world rank.
- Existing MPI/NCCL communicators remain in `MPI_COMM_WORLD` rank order.
- Existing halo-neighbour code that obtains peers through `ProcessGrid::rank_of`
  therefore continues to receive physical peer ranks.
- The default `ProcessGrid::make` and `ProcessGrid::custom` retain identity
  mapping and preserve existing behaviour.

No changes to `DenseDistributed`, `DenseDisgDistributed`, or the halo exchange
algorithms are required for the permutation: they already obtain geometry via
`coords_of` and peer IDs via `rank_of`.

## Initial heuristic limitations

The automatic tile selector balances the fractions `local_dims / process_grid_dims`
subject to exact divisibility and prefers Z locality as a deterministic tie-break.
It is a starting heuristic, not a communication-volume optimizer. Heterogeneous
node sizes, partial tiles, and hardware-specific intra-node GPU connectivity are
not handled yet. Those should be added only after validating this first mapping
on Leonardo.

## Applying the patch

From the root of the matching Carbon source tree:

```bash
patch -p1 < topology-aware-rank-mapping.patch
```

The supplied `Neon.zip` did not contain the repository root build files or test
tree, and this environment has no MPI compiler wrapper. Consequently this patch
has not been compiled or run under MPI; it needs a build and multi-node validation
in the full checkout before production use.
