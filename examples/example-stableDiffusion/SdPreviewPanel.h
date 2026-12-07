#pragma once

#include <string>

#include "packs/rigImGui/src/ImGuiPanel.h"
#include "packs/rigImage/src/Image.h"

/**
 * @brief Window that shows the job status and the generated image.
 * @details Usage: created through the window manager by the example app. The app pushes status
 * text with setStatus() and the finished PNG with showImage(). Holds one GLES texture; call
 * releaseImage() from IApp::exit() while the GL context is still alive.
 */
class SdPreviewPanel : public rigkit::ImGuiPanel {
  public:
	SdPreviewPanel();

	void setStatus(std::string text) { m_status = std::move(text); }
	/** @brief Load @p pngPath as the preview, replacing the previous image. Needs the GL context.
	 */
	bool showImage(const std::string& pngPath);
	/** @brief Free the GL texture. Needs the GL context. */
	void releaseImage();

  protected:
	void renderContents() override;

  private:
	std::string m_status = "Starting...";
	rig::image::GpuTexture m_tex;
};
