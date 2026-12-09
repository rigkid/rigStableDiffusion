#include "app.h"

#include "rendering/U_gladGlfw.h"
#include "core/RigKitEngine.h"
#include "core/pack/MPack.h"
#include "core/util/CommandLineArgs.h"
#include "packs/rigComponent/src/rigComponent.h"
#include "packs/rigImage/src/Image.h"
#include "packs/rigSystems/src/rigSystems.h"
#include "Mui.h"
#include "SdPreviewPanel.h"
#include "rigGenImage.h"
#include "rigImGui.h"
#include "rigStableDiffusion.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <spdlog/spdlog.h>
#include <thread>

void StableDiffusionApp::parseCommandLineArgs(const rigkit::CommandLineArgs& args) {
	IApp::parseCommandLineArgs(args);
	if (args.hasFlag("smoke") || args.hasFlag("smoke-stablediffusion")) {
		m_smoke = true;
	}
	if (const auto p = args.getValue("prompt")) {
		m_prompt = *p;
	}
	if (const auto o = args.getValue("out")) {
		m_outPath = *o;
	}
	if (const auto m = args.getValue("model")) {
		m_model = *m;
	}
	if (const auto d = args.getValue("device")) {
		m_device = *d;
	}
	if (const auto s = args.getValue("size")) {
		m_size = std::max(64, std::atoi(s->c_str()));
	}
	if (const auto s = args.getValue("steps")) {
		m_steps = std::max(1, std::atoi(s->c_str()));
	}
	if (args.hasFlag("help") || args.hasFlag("h")) {
		std::cout
			<< "example-stableDiffusion - rigStableDiffusion CLI / smoke\n\n"
			<< "  --smoke              Skip the live run when the engine or a model is missing "
			   "(exit 0)\n"
			<< "  --prompt <text>      Generation prompt\n"
			<< "  --model <file>       Checkpoint (absolute, or relative to the models folder)\n"
			<< "  --device <id>        Device id from `sd-cli --list-devices` (default: "
			   "automatic)\n"
			<< "  --size <px>          Square output size, multiple of 8 (default 512)\n"
			<< "  --steps <n>          Sampling steps (default 20)\n"
			<< "  --out <file.png>     Copy result PNG here\n"
			<< "  --help\n\n"
			<< "Models: put .safetensors / .gguf files in the shared diffusion folder\n"
			<< "(RIGKIT_MODELS_DIR/diffusion, else the per-user RigKit models folder).\n";
		std::exit(0);
	}
}

bool StableDiffusionApp::runSmokeOrCli() {
	if (!m_gen || !m_sd) {
		spdlog::error("example-stableDiffusion: missing packs");
		return false;
	}
	auto& svc = m_gen->service();
	if (!m_model.empty()) {
		m_sd->prefs().model = m_model;
	}
	if (!m_device.empty()) {
		m_sd->prefs().device = m_device;
	}
	m_sd->refresh();

	rigkit::IGenImageBackend* backend = svc.backend("stable-diffusion");
	if (!backend) {
		spdlog::error("example-stableDiffusion: backend not registered");
		return false;
	}

	// Device listing runs in the background; wait for the answer.
	rigkit::GenImageBackendStatus status = backend->status();
	for (int i = 0; i < 600 && status.pending; ++i) {
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
		status = backend->status();
	}
	spdlog::info("example-stableDiffusion: available={} actual={} device='{}' model='{}'",
				 status.available, status.actualBackend, status.actualDevice,
				 backend->modelLabel(rigkit::GenImageMode::TextToImage));
	if (!status.available) {
		if (m_smoke) {
			spdlog::info("example-stableDiffusion --smoke: backend unavailable ({}) - skip (ok)",
						 status.unavailableReason);
			return true;
		}
		spdlog::error("example-stableDiffusion: backend unavailable ({}); pass --smoke to skip",
					  status.unavailableReason);
		return false;
	}

	rigkit::GenImageRequest req;
	req.backendId = backend->id();
	req.prompt = m_prompt;
	req.width = m_size;
	req.height = m_size;
	req.steps = m_steps;
	if (!svc.submit(std::move(req))) {
		spdlog::error("example-stableDiffusion: submit failed ({})", svc.statusText());
		return false;
	}

	rigkit::GenImageResult result;
	if (!svc.waitForResult(result, 30 * 60 * 1000)) {
		spdlog::error("example-stableDiffusion: timed out ({})", svc.statusText());
		return false;
	}
	if (!result.ok) {
		spdlog::error("example-stableDiffusion: {}", result.error);
		return false;
	}
	spdlog::info("example-stableDiffusion: {} ({} on {}, seed {})", result.pngPath,
				 result.actualBackend, result.actualDevice, result.seed);

	if (!m_outPath.empty()) {
		namespace fs = std::filesystem;
		std::error_code ec;
		fs::create_directories(fs::path(m_outPath).parent_path(), ec);
		fs::copy_file(result.pngPath, m_outPath, fs::copy_options::overwrite_existing, ec);
		if (ec) {
			spdlog::error("example-stableDiffusion: copy to '{}' failed: {}", m_outPath,
						  ec.message());
			return false;
		}
		spdlog::info("example-stableDiffusion: copied to {}", m_outPath);
	}
	return true;
}

void StableDiffusionApp::setup() {
	spdlog::info("example-stableDiffusion");
	auto* packs = m_engine->getPackManager();
	if (!packs) {
		m_failed = true;
		return;
	}
	packs->registerPack<rigkit::rigComponent>();
	packs->registerPack<rigkit::rigSystems>();
	packs->registerPack<rigkit::rigImGui>();
	packs->registerPack<rigkit::rigGenImage>();
	packs->registerPack<rigkit::rigStableDiffusion>();
	packs->initAll();
	packs->setupAll();
	m_gen = packs->getPack<rigkit::rigGenImage>();
	m_sd = packs->getPack<rigkit::rigStableDiffusion>();

	// Headless runs (--smoke, or --out for a CLI copy) generate once and exit.
	if (m_smoke || !m_outPath.empty()) {
		m_failed = !runSmokeOrCli();
		if (auto* win = m_engine->getWindow()) {
			glfwSetWindowShouldClose(win, GLFW_TRUE);
		}
		return;
	}
	startWindowedPreview();
}

void StableDiffusionApp::startWindowedPreview() {
	if (auto* mui = rigkit::rigImGui::mui(m_engine)) {
		if (auto* wm = mui->getWindowManager()) {
			m_preview = wm->createWindow<SdPreviewPanel>().get();
			wm->showWindow("Stable Diffusion");
		}
	}
	if (!m_preview || !m_gen || !m_sd) {
		m_failed = true;
		spdlog::error("example-stableDiffusion: no window manager (rigImGui) - cannot preview");
		return;
	}
	if (!m_model.empty()) {
		m_sd->prefs().model = m_model;
	}
	if (!m_device.empty()) {
		m_sd->prefs().device = m_device;
	}
	m_sd->refresh();
	m_preview->setStatus("Probing devices...");
}

void StableDiffusionApp::update(float) {
	if (!m_preview || m_finished) {
		return;
	}
	updateWindowedPreview();
}

void StableDiffusionApp::updateWindowedPreview() {
	auto& svc = m_gen->service();
	if (!m_submitted) {
		rigkit::IGenImageBackend* backend = svc.backend("stable-diffusion");
		if (!backend) {
			m_preview->setStatus("Backend not registered.");
			m_finished = true;
			return;
		}
		const rigkit::GenImageBackendStatus status = backend->status();
		if (status.pending) {
			return; // device probe still running; try again next frame
		}
		if (!status.available) {
			m_preview->setStatus("Unavailable: " + status.unavailableReason);
			m_finished = true;
			return;
		}
		rigkit::GenImageRequest req;
		req.backendId = backend->id();
		req.prompt = m_prompt;
		req.width = m_size;
		req.height = m_size;
		req.steps = m_steps;
		if (!svc.submit(std::move(req))) {
			m_preview->setStatus("Could not start: " + svc.statusText());
			m_finished = true;
			return;
		}
		m_submitted = true;
		m_preview->setStatus("Generating " + std::to_string(m_size) + " px, " +
							 std::to_string(m_steps) + " steps on " + status.actualBackend +
							 (status.actualDevice.empty() ? "" : " (" + status.actualDevice + ")") +
							 " ...");
		return;
	}

	rigkit::GenImageResult result;
	if (!svc.poll(result)) {
		return;
	}
	m_finished = true;
	if (!result.ok) {
		m_preview->setStatus("Failed: " + result.error);
		return;
	}
	const bool shown = m_preview->showImage(result.pngPath);
	m_preview->setStatus(std::string(shown ? "" : "Saved, but the preview could not load: ") +
						 result.pngPath + "\nbackend " + result.actualBackend +
						 (result.actualDevice.empty() ? "" : " on " + result.actualDevice) +
						 ", seed " + std::to_string(result.seed));
}

void StableDiffusionApp::exit() {
	if (m_preview) {
		m_preview->releaseImage();
	}
}