#pragma once

#include "core/U_core.h"

#include <memory>
#include <string>

namespace rigkit {
class rigGenImage;
class rigStableDiffusion;
} // namespace rigkit
class SdPreviewPanel;

class StableDiffusionApp : public rigkit::IApp {
  public:
	void parseCommandLineArgs(const rigkit::CommandLineArgs& args) override;
	void setup() override;
	void update(float) override;
	void exit() override;

	bool failed() const { return m_failed; }

  private:
	bool runSmokeOrCli();
	void startWindowedPreview();
	void updateWindowedPreview();

	std::shared_ptr<rigkit::rigGenImage> m_gen;
	std::shared_ptr<rigkit::rigStableDiffusion> m_sd;
	bool m_smoke = false;
	bool m_failed = false;
	/// Windowed mode (no --smoke, no --out): the window stays open and previews the image.
	SdPreviewPanel* m_preview = nullptr;
	bool m_submitted = false;
	bool m_finished = false;
	std::string m_prompt = "a simple red cube on a wooden table, studio light";
	std::string m_outPath;
	std::string m_model;
	std::string m_device;
	int m_size = 512;
	int m_steps = 20;
};
