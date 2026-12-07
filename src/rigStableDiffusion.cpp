#include "rigStableDiffusion.h"

#include "core/RigKitEngine.h"
#include "core/pack/PackRegistry.h"
#include "core/util/MSettings.h"
#include "rigGenImage.h"

#include <spdlog/spdlog.h>

namespace rigkit {

rigStableDiffusion::rigStableDiffusion() : IPack("rigStableDiffusion") {}

void rigStableDiffusion::setup() {
	auto* gen = getPack<rigGenImage>("rigGenImage");
	if (!gen) {
		spdlog::error("[rigStableDiffusion] rigGenImage is not loaded; backend not registered");
		return;
	}
	if (auto* engine = getEngine()) {
		if (auto* settings = engine->getSettingsManager()) {
			settings->registerPreferences(
				"rigStableDiffusion.prefs", "rigStableDiffusion", &m_prefs, [this]() { refresh(); },
				"AI");
			settings->clearDirty();
		}
	}
	// Prefs are loaded by now, so the backend's first scan sees the saved model folder.
	gen->service().addBackend(std::make_unique<StableDiffusionBackend>(m_prefs));
	spdlog::info("[rigStableDiffusion] setup - backend registered");
}

void rigStableDiffusion::cleanup() {
	if (auto* engine = getEngine()) {
		if (auto* settings = engine->getSettingsManager()) {
			settings->unregisterPreferences("rigStableDiffusion.prefs");
		}
	}
}

void rigStableDiffusion::refresh() {
	auto* gen = getPack<rigGenImage>("rigGenImage");
	if (!gen) {
		return;
	}
	auto* backend =
		dynamic_cast<StableDiffusionBackend*>(gen->service().backend("stable-diffusion"));
	if (backend) {
		backend->refresh();
	}
}

} // namespace rigkit

namespace {
struct rigStableDiffusionRegistrar {
	rigStableDiffusionRegistrar() {
		rigkit::PackRegistry::instance().addFactory("rigStableDiffusion", []() {
			return std::shared_ptr<rigkit::IPack>(std::make_shared<rigkit::rigStableDiffusion>());
		});
	}
};
static rigStableDiffusionRegistrar rigStableDiffusion_auto_reg;
} // namespace
