# example-stableDiffusion

Example for **rigStableDiffusion**: local image generation through a pinned, prebuilt `sd-cli`,
with a preview window.

```bash
cmake -S packs/rigStableDiffusion/examples/example-stableDiffusion -B packs/rigStableDiffusion/examples/example-stableDiffusion/build
cmake --build packs/rigStableDiffusion/examples/example-stableDiffusion/build --target example-stableDiffusion
./packs/rigStableDiffusion/examples/example-stableDiffusion/build/bin/example-stableDiffusion --prompt "a red cube on a table"
```

The build downloads one SHA256-verified `sd-cli` archive (Vulkan on Windows and Linux x86_64,
Metal on macOS) and deploys it to `bin/data/stableDiffusion/runtime`.

Modes:

- **Window (default).** Opens a `Stable Diffusion` panel. It waits for the device probe, runs one
  generation from the frame loop, and shows the status line (backend, device, seed) and the PNG.
  The window stays open until you close it.
- **`--smoke`.** Headless: runs one generation when the engine and a model are present, otherwise
  exits 0 and says why. Use it for CI and offline checks.
- **`--out path.png`.** Headless CLI: generates once, copies the PNG there, exits.

Put a checkpoint in the shared diffusion folder, or pass `--model <file>`. Other flags:
`--prompt`, `--device`, `--size`, `--steps`.
