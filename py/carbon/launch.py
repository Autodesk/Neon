"""Launch glue for generated Dense kernels; not part of the Carbon API.

``thread_ijk`` maps the CUDA thread to view-relative ``(ix, iy, iz)``; the generated
prologue then calls ``carbon.ops.set_and_validate``. Binds to ``carbon_warp::launch`` and
is attached by :mod:`carbon.warp_builtins`.
"""
