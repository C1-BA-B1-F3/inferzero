# Fork notice

This repository is an unofficial fork of [rizagp/inferzero](https://github.com/rizagp/inferzero), maintained by
[C1-BA-B1-F3](https://github.com/C1-BA-B1-F3). It is not endorsed by the upstream authors.

Branch `perf/qwen4-arc130t-precision` contains modified engine, kernel, tool and documentation files for an
experimental original-precision Qwen4 profile on the Intel Arc 130T integrated GPU. The upstream `LICENSE` and
`NOTICE` files are retained. Upstream inferzero is licensed under the Apache License 2.0; see `LICENSE` and
`NOTICE`.

The branch is a research snapshot. It has not been accepted by upstream and currently does not meet upstream's
top-token accuracy gate on the official `bench/kl_options.ps1` corpus. See `README.md` and `README.zh-CN.md` for
measured results, scope and limitations. Relaxed-precision profiles are not part of this branch's published results.
