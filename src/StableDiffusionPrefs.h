#pragma once

#include <string>
#include <vector>
#include "ecs/PropertyReflection.h"

namespace rigkit {

/**
 * @brief Preferences for **rigStableDiffusion** (File > Preferences).
 * @details Paths may be absolute or relative to the models folder. Empty `modelsDir` means the
 * shared store `AppPaths::getSharedModelsDir("diffusion")`, so every RigKit app sees the same
 * checkpoints. Single-file checkpoints (SD 1.x, SDXL, SD3.5) need only `model`. Split models
 * (FLUX, Qwen-Image, Z-Image) set `diffusionModel` plus the encoders and VAE they ship with.
 * Edit while no job is running.
 */
struct StableDiffusionPrefs {
	std::string executable;		///< Empty = the deployed `data/stableDiffusion/runtime/sd-cli`.
	std::string modelsDir;		///< Empty = shared diffusion model store.
	std::string model;			///< Default checkpoint (`-m`); empty = first file found.
	std::string diffusionModel; ///< Standalone diffusion weights (`--diffusion-model`).
	std::string vae;
	std::string clipL;
	std::string clipG;
	std::string t5xxl;
	std::string llm; ///< LLM text encoder for FLUX.2 / Qwen-Image / Z-Image (`--llm`).
	std::string
		device; ///< Empty = automatic. A device id from `sd-cli --list-devices`, e.g. Vulkan1, CPU.
	std::string sampler;	   ///< Empty = engine default (`--sampling-method`).
	float cfgScale = 0.f;	   ///< <= 0 = engine default. Distilled models want about 1.0.
	int threads = 0;		   ///< 0 = engine default.
	bool offloadToCpu = false; ///< Keep weights in RAM, stream to VRAM (less VRAM, slower).

	std::vector<sProp> GetProperties() {
		return {
			{0, "Executable", EPT_STRING, &executable},
			{1, "Models Folder", EPT_STRING, &modelsDir},
			{2, "Model", EPT_STRING, &model},
			{3, "Diffusion Model", EPT_STRING, &diffusionModel},
			{4, "VAE", EPT_STRING, &vae},
			{5, "CLIP-L", EPT_STRING, &clipL},
			{6, "CLIP-G", EPT_STRING, &clipG},
			{7, "T5-XXL", EPT_STRING, &t5xxl},
			{8, "LLM Encoder", EPT_STRING, &llm},
			{9, "Device", EPT_STRING, &device},
			{10, "Sampler", EPT_STRING, &sampler},
			{11, "CFG Scale", EPT_FLOAT, &cfgScale},
			{12, "Threads", EPT_INT, &threads},
			{13, "Offload To CPU", EPT_BOOL, &offloadToCpu},
		};
	}
};

} // namespace rigkit
