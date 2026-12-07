# rigStableDiffusion

Local image generation for RigKit. A leaf pack on **rigGenImage**: in `setup()` it registers a
`stable-diffusion` backend, so every generate panel and agent tool that already talks to
`GenImageService` gains a local engine with no new code.

The engine is [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) as a pinned,
SHA256-verified prebuilt `sd-cli`, run out of process one job at a time. It is never compiled in a
RigKit build. A crash or VRAM exhaustion fails that job; the Draw loop keeps running.

## Use it

App `app.json` lists the leaf (the trunk and helpers come from `pack.json`):

```json
{ "name": "rigStableDiffusion", "url": "https://github.com/rigkid/rigStableDiffusion.git", "ref": "main" }
```

App `CMakeLists.txt`, after `add_rigkit_application`:

```cmake
rigsd_deploy(my-app-target)
```

That downloads the pinned archive once and copies it to `<exeDir>/data/stableDiffusion/runtime`.
Then request images through the trunk:

```cpp
auto& svc = packs->getPack<rigkit::rigGenImage>()->service();
rigkit::GenImageRequest req;
req.prompt = "a red cube on a wooden table";
req.width = req.height = 512;
req.steps = 20;
svc.submit(std::move(req)); // no model named: the backend's default
```

Text to image, image to image (`strength`) and inpaint (white mask = edit) are supported.
`status()` reports the device that will really run (`vulkan`, `cuda`, `metal`, `cpu`) and a plain
reason when the backend cannot run (no `sd-cli`, no models, no devices).

## Models

Put `.safetensors`, `.gguf` or `.ckpt` files in the shared store, `diffusion` lane:

| Platform | Folder |
|----------|--------|
| any | `$RIGKIT_MODELS_DIR/diffusion` when that variable is set |
| Windows | `%LOCALAPPDATA%\RigKit\models\diffusion` |
| macOS | `~/Library/Application Support/RigKit/models/diffusion` |
| Linux | `$XDG_DATA_HOME/RigKit/models/diffusion` (else `~/.local/share/...`) |

The pack lists the folder through **rigAssetLib** (catalog `.rigkit-catalog.json` in the folder).
Nothing is downloaded for you. A single-file checkpoint (SD 1.x, SDXL, SD3.5) only needs the
`Model` pref, or leave it empty to use the first file found. Split models (FLUX, Qwen-Image,
Z-Image) set `Diffusion Model` plus the `VAE`, `T5-XXL`, `CLIP-L` or `LLM Encoder` files they
ship with. Distilled models want `CFG Scale` about 1.0.

## Preferences

`StableDiffusionPrefs` (File > Preferences): executable override, models folder, model and
companion files, device (`Vulkan1`, `CPU`, ... from `sd-cli --list-devices`; empty =
first discrete GPU, else first GPU, else CPU), sampler, CFG scale, threads, offload to CPU.
Edit while idle.

## Platforms and risk

- **Windows x64 / Linux x86_64:** Vulkan build by default (`-DRIGSD_BACKEND=cpu` for CPU only).
  The Linux archive is built on Ubuntu 26.04; older glibc may not run it.
- **macOS arm64:** Metal build.
- **Raspberry Pi 5 (Linux arm64): Pi risk.** No upstream prebuilt exists. `rigsd_deploy` warns and
  ships nothing; build stable-diffusion.cpp yourself and set the `Executable` pref. Expect CPU
  speeds (minutes per image); the Hailo NPU does not run this engine.
- Non-ASCII characters in file paths are not supported on Windows (ANSI `CreateProcess`).

CUDA needs the separate `cudart` archive: unpack it yourself and set the `Executable` pref.

## Example

[`examples/example-stableDiffusion`](examples/example-stableDiffusion/README.md) is a headless
smoke and CLI. `--smoke` skips cleanly when the engine or a model is missing.

[API/docs](https://rigkid.github.io/rigStableDiffusion/)
