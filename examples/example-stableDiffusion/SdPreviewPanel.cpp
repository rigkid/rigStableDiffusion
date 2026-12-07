#include "SdPreviewPanel.h"

#include <imgui.h>
#include <cstdint>

SdPreviewPanel::SdPreviewPanel() : ImGuiPanel("Stable Diffusion") {}

bool SdPreviewPanel::showImage(const std::string& pngPath) {
	rig::image::destroy(m_tex);
	return rig::image::loadTexture(pngPath, m_tex);
}

void SdPreviewPanel::releaseImage() {
	rig::image::destroy(m_tex);
}

void SdPreviewPanel::renderContents() {
	ImGui::TextWrapped("%s", m_status.c_str());
	if (m_tex.tex == 0) {
		return;
	}
	// Fit the image to the window width; keep the aspect ratio.
	float w = static_cast<float>(m_tex.w);
	float h = static_cast<float>(m_tex.h);
	const float avail = ImGui::GetContentRegionAvail().x;
	if (avail > 1.f && w > avail) {
		h *= avail / w;
		w = avail;
	}
	ImGui::Image(reinterpret_cast<ImTextureID>(static_cast<uintptr_t>(m_tex.tex)), ImVec2(w, h));
}
