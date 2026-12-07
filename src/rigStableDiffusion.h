#pragma once

#include "core/pack/IPack.h"
#include "StableDiffusionBackend.h"
#include "StableDiffusionPrefs.h"

namespace rigkit {

/**
 * @brief Local image-generation leaf pack.
 * @details No ImGui. In `setup()` it registers a `StableDiffusionBackend` (id
 * `stable-diffusion`) on the **rigGenImage** service, so the generate panels and agent tools
 * gain a local engine without new code. The app build calls `rigsd_deploy(<target>)`
 * (cmake/FetchStableDiffusion.cmake) to ship the pinned `sd-cli` next to the exe. Models live in
 * the shared store `AppPaths::getSharedModelsDir("diffusion")`. Does not pick models for you
 * beyond the first file found, and does not download weights.
 */
class rigStableDiffusion : public IPack {
  public:
	rigStableDiffusion();

	void setup() override;
	void cleanup() override;

	StableDiffusionPrefs& prefs() { return m_prefs; }

	/** @brief Re-scan models and devices (Preferences > Refresh); safe while idle. */
	void refresh();

  private:
	StableDiffusionPrefs m_prefs;
};

} // namespace rigkit
