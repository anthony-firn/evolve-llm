# Third-party crates added by the native shell

`browser/native` adds these crates from crates.io to the engine's dependency tree. They are the
Linux (Wayland) window and presentation stack of winit and softbuffer; everything else the shell
uses (tokio, rustls on ring, Parley, vello_cpu, png) was already in `browser/Cargo.lock`. Versions
and checksums are pinned in `browser/Cargo.lock`. Each crate keeps its own licence; all are
permissive. The X11, KMS and client-side-decoration features of winit and softbuffer are off.

| Crate | Version | Licence |
|---|---|---|
| ahash | 0.8.17 | MIT OR Apache-2.0 |
| calloop | 0.13.0 | MIT |
| calloop-wayland-source | 0.3.0 | MIT |
| dlib | 0.5.3 | MIT |
| downcast-rs | 1.2.1 | MIT/Apache-2.0 |
| dpi | 0.1.2 | Apache-2.0 AND MIT |
| libloading | 0.8.9 | ISC |
| linux-raw-sys | 0.12.1 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| linux-raw-sys | 0.4.15 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| pkg-config | 0.3.34 | MIT OR Apache-2.0 |
| polling | 3.12.0 | Apache-2.0 OR MIT |
| quick-xml | 0.41.0 | MIT |
| rustix | 0.38.44 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| rustix | 1.1.6 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| scoped-tls | 1.0.1 | MIT/Apache-2.0 |
| smithay-client-toolkit | 0.19.2 | MIT |
| smol_str | 0.2.2 | MIT OR Apache-2.0 |
| softbuffer | 0.4.8 | MIT OR Apache-2.0 |
| wayland-backend | 0.3.17 | MIT |
| wayland-client | 0.31.15 | MIT |
| wayland-csd-frame | 0.3.0 | MIT |
| wayland-cursor | 0.31.14 | MIT |
| wayland-protocols-plasma | 0.3.12 | MIT |
| wayland-protocols | 0.32.13 | MIT |
| wayland-protocols-wlr | 0.3.12 | MIT |
| wayland-scanner | 0.31.11 | MIT |
| wayland-sys | 0.31.11 | MIT |
| winit | 0.30.13 | Apache-2.0 |
| xcursor | 0.3.12 | MIT |
| xkbcommon-dl | 0.4.2 | MIT |
| xkeysym | 0.2.1 | MIT OR Apache-2.0 OR Zlib |

The lockfile also lists 50 more new crates that this Linux build does not use, mostly winit's and
softbuffer's Windows, macOS, iOS, Android and Redox backends (objc2, windows-sys, ndk, jni and
similar). Cargo records every platform's dependencies; these are not downloaded or built here.

The shell's program also contains the fonts in `browser/fonts`; their copyright lines and licences
are in the repository's `NOTICE` and beside the fonts.
