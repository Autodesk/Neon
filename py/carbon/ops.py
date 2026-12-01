"""Native Carbon operations registered for use in Warp kernels.

Kernels call ``carbon.ops.<name>(...)``; partitions additionally expose their
operations as methods (``part.read(idx, c)``). Both bind to ``carbon_warp::ops``.
Handles are attached by :mod:`carbon.warp_api` / :mod:`carbon.warp_builtins`.
"""
