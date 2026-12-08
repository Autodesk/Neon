"""Native Carbon free functions registered for use in Warp kernels.

Partition operations are methods only (``part.read(idx, c)``). The free functions here
are ``get_x/y/z``, ``ngh_idx``, the neighbour-value helpers ``value`` / ``value_or`` /
``valid``, and the generated-code-only ``set_and_validate`` (Dense, fed by
:mod:`carbon.launch`) and ``set_from_thread`` (Block, SubGrid). Both kinds bind to
``carbon_warp::ops`` and are attached by :mod:`carbon.warp_api` / :mod:`carbon.warp_builtins`.
"""
