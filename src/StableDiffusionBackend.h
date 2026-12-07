#pragma once

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "IGenImageBackend.h"
#include "StableDiffusionPrefs.h"

namespace rigkit {

/**
 * @brief Local image generation through a prebuilt `sd-cli` (stable-diffusion.cpp).
 * @details Usage: `rigStableDiffusion::setup()` registers one on `GenImageService`. The engine
 * runs out of process, one `sd-cli` per job, so a crash or VRAM exhaustion fails that job and
 * never the Draw loop. At construction and on refresh() it looks for the executable, lists the
 * models in the shared store, and asks `sd-cli --list-devices` on a background thread; until
 * that answers, status() reports not available with a reason. `actualBackend` / `actualDevice`
 * name the device the job really uses (automatic = first discrete GPU, else first GPU, else
 * CPU). Does not download models and does not edit the user's weights.
 *
 * Modes: text to image, image to image (`strength`), inpaint (white mask = edit).
 */
class StableDiffusionBackend : public IGenImageBackend {
  public:
	explicit StableDiffusionBackend(StableDiffusionPrefs& prefs);
	~StableDiffusionBackend() override;

	/** @brief Re-find the executable and models, re-list devices (async). Main thread. */
	void refresh();

	std::string id() const override { return "stable-diffusion"; }
	GenImageBackendStatus status() const override;
	bool supportsMode(GenImageMode mode) const override;
	std::string modelLabel(GenImageMode mode) const override;
	std::vector<std::string> modelChoices(GenImageMode mode) const override;
	std::string validate(const GenImageRequest& req) const override;
	GenImageBackendResult generate(const GenImageRequest& req,
								   const GenImageJobControl& job) override;

  private:
	struct Device {
		std::string id;	  ///< As printed by `--list-devices` (`Vulkan1`, `CUDA0`, `CPU`).
		std::string name; ///< Marketing name.
	};

	/// Everything status() needs, refreshed off the UI thread. Guarded by m_mu.
	struct Snapshot {
		std::string executable;			 ///< Empty when none was found.
		std::string modelsDir;			 ///< Folder the models were listed from.
		std::vector<std::string> models; ///< Absolute paths, sorted.
		std::vector<Device> devices;
		bool probing = false;
		std::string probeError; ///< Non-empty when `--list-devices` failed.
	};

	void probeDevices(std::string exe);
	Snapshot snapshot() const;
	/// Pick the device id for the current prefs. Empty result: @p why says what is wrong.
	bool resolveDevice(const Snapshot& snap, Device& out, std::string& why) const;
	/// Absolute path of the checkpoint a request would use, or empty with @p why.
	std::string resolveModel(const Snapshot& snap, const std::string& requested,
							 std::string& why) const;
	std::string resolvePath(const Snapshot& snap, const std::string& path) const;

	StableDiffusionPrefs& m_prefs;
	mutable std::mutex m_mu;
	Snapshot m_snap;
	std::thread m_probe;
	std::atomic<bool> m_stop{false};
};

} // namespace rigkit
