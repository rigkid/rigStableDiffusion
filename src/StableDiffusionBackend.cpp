#include "StableDiffusionBackend.h"

#include "core/util/AppPaths.h"
#include "ModelCatalog.h"
#include "ProcessStdio.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

#include <spdlog/spdlog.h>

namespace rigkit {

namespace fs = std::filesystem;

namespace {

#if defined(_WIN32)
constexpr const char* kExeName = "sd-cli.exe";
#else
constexpr const char* kExeName = "sd-cli";
#endif

const std::vector<std::string> kModelExtensions = {".safetensors", ".gguf", ".ckpt"};

std::string lower(std::string s) {
	std::transform(s.begin(), s.end(), s.begin(),
				   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return s;
}

std::string trim(const std::string& s) {
	size_t a = 0;
	size_t b = s.size();
	while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) {
		++a;
	}
	while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
		--b;
	}
	return s.substr(a, b - a);
}

bool isIntelName(const std::string& name) {
	return lower(name).find("intel") != std::string::npos;
}

/// `Vulkan1` -> `vulkan`, `CUDA0` -> `cuda`, `MTL0` -> `metal`, `CPU` -> `cpu`.
std::string kindOfDevice(const std::string& id) {
	size_t n = 0;
	while (n < id.size() && std::isalpha(static_cast<unsigned char>(id[n]))) {
		++n;
	}
	const std::string kind = lower(id.substr(0, n));
	if (kind == "mtl") {
		return "metal";
	}
	if (kind == "hip") {
		return "rocm";
	}
	return kind;
}

bool isCpuId(const std::string& id) {
	return kindOfDevice(id) == "cpu";
}

std::vector<std::string> splitLines(const std::string& text) {
	std::vector<std::string> lines;
	std::string cur;
	for (const char c : text) {
		if (c == '\n' || c == '\r') {
			if (!cur.empty()) {
				lines.push_back(cur);
				cur.clear();
			}
		} else {
			cur += c;
		}
	}
	if (!cur.empty()) {
		lines.push_back(cur);
	}
	return lines;
}

std::string lastErrorLine(const std::string& output) {
	const auto lines = splitLines(output);
	std::string pick;
	for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
		const std::string low = lower(*it);
		if (low.find("[error]") != std::string::npos || low.find("error") != std::string::npos) {
			pick = trim(*it);
			break;
		}
	}
	if (pick.empty() && !lines.empty()) {
		pick = trim(lines.back());
	}
	if (pick.size() > 300) {
		pick.resize(300);
	}
	return pick;
}

bool writeFile(const fs::path& path, const std::string& text) {
	std::ofstream f(path, std::ios::binary);
	f.write(text.data(), static_cast<std::streamsize>(text.size()));
	return static_cast<bool>(f);
}

bool writeBytes(const fs::path& path, const std::vector<uint8_t>& bytes) {
	std::ofstream f(path, std::ios::binary);
	f.write(reinterpret_cast<const char*>(bytes.data()),
			static_cast<std::streamsize>(bytes.size()));
	return static_cast<bool>(f);
}

bool readBytes(const fs::path& path, std::vector<uint8_t>& out) {
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) {
		return false;
	}
	const std::streamsize size = f.tellg();
	if (size <= 0) {
		return false;
	}
	out.resize(static_cast<size_t>(size));
	f.seekg(0);
	f.read(reinterpret_cast<char*>(out.data()), size);
	return static_cast<bool>(f);
}

/// Lines of `sd-cli --list-devices` look like `Vulkan1<TAB>NVIDIA GeForce RTX 3060`; the engine's
/// log lines carry no tab, so a tab separates a device row from noise. The log goes to stderr
/// and the rows to stdout through one merged pipe, so a row can land glued to the end of a
/// partial log line (`...ggml-vulkan.dllVulkan0<TAB>...`). The id is the trailing
/// `<known backend><digits>` run before the tab, or a clean whole-line token for an unknown one.
bool parseDeviceLine(const std::string& line, std::string& id, std::string& name) {
	static const char* const kKinds[] = {"Vulkan", "CUDA", "CPU",	 "MTL",	 "Metal", "ROCm",
										 "HIP",	   "SYCL", "OpenCL", "CANN", "BLAS",  "RPC"};
	const size_t tab = line.find('\t');
	if (tab == std::string::npos) {
		return false;
	}
	name = trim(line.substr(tab + 1));
	const std::string head = trim(line.substr(0, tab));
	if (name.empty() || head.empty()) {
		return false;
	}
	size_t digits = head.size();
	while (digits > 0 && std::isdigit(static_cast<unsigned char>(head[digits - 1]))) {
		--digits;
	}
	const std::string letters = head.substr(0, digits);
	for (const char* kind : kKinds) {
		const std::string k(kind);
		if (letters.size() >= k.size() &&
			letters.compare(letters.size() - k.size(), k.size(), k) == 0) {
			id = k + head.substr(digits);
			return true;
		}
	}
	const bool clean =
		std::all_of(head.begin(), head.end(), [](unsigned char c) { return std::isalnum(c) != 0; });
	if (!clean || letters.empty()) {
		return false;
	}
	id = head;
	return true;
}
} // namespace

StableDiffusionBackend::StableDiffusionBackend(StableDiffusionPrefs& prefs) : m_prefs(prefs) {
	refresh();
}

StableDiffusionBackend::~StableDiffusionBackend() {
	m_stop = true;
	if (m_probe.joinable()) {
		m_probe.join();
	}
}

void StableDiffusionBackend::refresh() {
	m_stop = true;
	if (m_probe.joinable()) {
		m_probe.join();
	}
	m_stop = false;

	Snapshot snap;
	if (!m_prefs.executable.empty()) {
		if (fs::exists(m_prefs.executable)) {
			snap.executable = m_prefs.executable;
		}
	} else {
		const fs::path deployed =
			fs::path(AppPaths::getDataDir()) / "stableDiffusion" / "runtime" / kExeName;
		if (fs::exists(deployed)) {
			snap.executable = deployed.string();
		}
	}

	snap.modelsDir =
		m_prefs.modelsDir.empty() ? AppPaths::getSharedModelsDir("diffusion") : m_prefs.modelsDir;
	asset::Catalog catalog;
	if (asset::scanModelLane(catalog, snap.modelsDir, kModelExtensions)) {
		snap.models = asset::modelFiles(catalog);
	}
	snap.probing = !snap.executable.empty();

	const std::string exe = snap.executable;
	{
		std::lock_guard<std::mutex> lock(m_mu);
		m_snap = std::move(snap);
	}
	if (!exe.empty()) {
		m_probe = std::thread([this, exe]() { probeDevices(exe); });
	}
}

void StableDiffusionBackend::probeDevices(std::string exe) {
	const std::string cwd = fs::path(exe).parent_path().string();
	// The engine occasionally ends before its device rows reach the pipe; ask again before
	// reporting "no devices".
	ProcessRunResult run;
	std::vector<Device> devices;
	for (int attempt = 0; attempt < 3 && devices.empty(); ++attempt) {
		run = runProcess(exe, {"--list-devices"}, cwd, 30000, &m_stop);
		if (m_stop) {
			return;
		}
		if (!run.started || run.timedOut) {
			break;
		}
		for (const std::string& line : splitLines(run.output)) {
			Device d;
			if (parseDeviceLine(line, d.id, d.name)) {
				devices.push_back(std::move(d));
			}
		}
	}

	std::string error;
	if (!run.started) {
		error = "could not start sd-cli";
	} else if (run.timedOut) {
		error = "sd-cli --list-devices timed out";
	} else if (devices.empty()) {
		error = "sd-cli reported no devices";
		spdlog::warn("[rigStableDiffusion] --list-devices output ({} bytes): {}", run.output.size(),
					 run.output.substr(0, 400));
	}

	std::lock_guard<std::mutex> lock(m_mu);
	m_snap.devices = std::move(devices);
	m_snap.probeError = std::move(error);
	m_snap.probing = false;
	spdlog::info("[rigStableDiffusion] {} device(s){}", m_snap.devices.size(),
				 m_snap.probeError.empty() ? "" : " - " + m_snap.probeError);
}

StableDiffusionBackend::Snapshot StableDiffusionBackend::snapshot() const {
	std::lock_guard<std::mutex> lock(m_mu);
	return m_snap;
}

bool StableDiffusionBackend::resolveDevice(const Snapshot& snap, Device& out,
										   std::string& why) const {
	if (!m_prefs.device.empty()) {
		for (const Device& d : snap.devices) {
			if (lower(d.id) == lower(m_prefs.device)) {
				out = d;
				return true;
			}
		}
		std::string have;
		for (const Device& d : snap.devices) {
			have += (have.empty() ? "" : ", ") + d.id;
		}
		why = "Device '" + m_prefs.device + "' not found (have: " + have + ")";
		return false;
	}
	// Automatic: first discrete-looking GPU, else first GPU, else CPU.
	const Device* firstGpu = nullptr;
	for (const Device& d : snap.devices) {
		if (isCpuId(d.id)) {
			continue;
		}
		if (!isIntelName(d.name)) {
			out = d;
			return true;
		}
		if (!firstGpu) {
			firstGpu = &d;
		}
	}
	if (firstGpu) {
		out = *firstGpu;
		return true;
	}
	for (const Device& d : snap.devices) {
		if (isCpuId(d.id)) {
			out = d;
			return true;
		}
	}
	why = "sd-cli reported no usable device";
	return false;
}

std::string StableDiffusionBackend::resolvePath(const Snapshot& snap,
												const std::string& path) const {
	if (path.empty()) {
		return {};
	}
	const fs::path p(path);
	if (p.is_absolute()) {
		return p.string();
	}
	return (fs::path(snap.modelsDir) / p).string();
}

std::string StableDiffusionBackend::resolveModel(const Snapshot& snap, const std::string& requested,
												 std::string& why) const {
	std::string name = requested.empty() ? m_prefs.model : requested;
	if (name.empty()) {
		if (snap.models.empty()) {
			why = "No models in " + snap.modelsDir;
			return {};
		}
		return snap.models.front();
	}
	const std::string path = resolvePath(snap, name);
	if (!fs::exists(path)) {
		why = "Model not found: " + path;
		return {};
	}
	return path;
}

GenImageBackendStatus StableDiffusionBackend::status() const {
	const Snapshot snap = snapshot();
	GenImageBackendStatus st;
	st.backendId = id();
	st.label = "Stable Diffusion (local)";
	st.cloud = false;
	st.actualBackend = "unavailable";

	if (snap.executable.empty()) {
		st.unavailableReason = m_prefs.executable.empty()
								   ? "sd-cli not deployed (the app build calls rigsd_deploy)"
								   : "sd-cli not found: " + m_prefs.executable;
		return st;
	}
	if (snap.probing) {
		st.pending = true;
		st.unavailableReason = "Probing devices...";
		return st;
	}
	if (!snap.probeError.empty()) {
		st.unavailableReason = snap.probeError;
		return st;
	}
	if (snap.models.empty() && m_prefs.model.empty() && m_prefs.diffusionModel.empty()) {
		st.unavailableReason = "No models in " + snap.modelsDir;
		return st;
	}
	Device dev;
	std::string why;
	if (!resolveDevice(snap, dev, why)) {
		st.unavailableReason = why;
		return st;
	}
	st.available = true;
	st.actualBackend = kindOfDevice(dev.id);
	st.actualDevice = dev.name;
	return st;
}

bool StableDiffusionBackend::supportsMode(GenImageMode mode) const {
	(void)mode;
	return true;
}

std::string StableDiffusionBackend::modelLabel(GenImageMode mode) const {
	(void)mode;
	if (m_prefs.model.empty() && !m_prefs.diffusionModel.empty()) {
		return fs::path(m_prefs.diffusionModel).filename().string();
	}
	if (!m_prefs.model.empty()) {
		return fs::path(m_prefs.model).filename().string();
	}
	const Snapshot snap = snapshot();
	return snap.models.empty() ? "(no model)" : fs::path(snap.models.front()).filename().string();
}

std::vector<std::string> StableDiffusionBackend::modelChoices(GenImageMode mode) const {
	(void)mode;
	return snapshot().models;
}

std::string StableDiffusionBackend::validate(const GenImageRequest& req) const {
	if (req.width < 64 || req.height < 64 || req.width % 8 != 0 || req.height % 8 != 0) {
		return "Width and height must be multiples of 8 and at least 64";
	}
	const Snapshot snap = snapshot();
	const bool split =
		req.model.empty() && m_prefs.model.empty() && !m_prefs.diffusionModel.empty();
	std::string why;
	if (split) {
		const std::string path = resolvePath(snap, m_prefs.diffusionModel);
		if (!fs::exists(path)) {
			return "Diffusion model not found: " + path;
		}
	} else if (resolveModel(snap, req.model, why).empty()) {
		return why;
	}
	for (const std::string* companion :
		 {&m_prefs.vae, &m_prefs.clipL, &m_prefs.clipG, &m_prefs.t5xxl, &m_prefs.llm}) {
		if (!companion->empty() && !fs::exists(resolvePath(snap, *companion))) {
			return "File not found: " + resolvePath(snap, *companion);
		}
	}
	Device dev;
	if (!resolveDevice(snap, dev, why)) {
		return why;
	}
	return {};
}

GenImageBackendResult StableDiffusionBackend::generate(const GenImageRequest& req,
													   const GenImageJobControl& job) {
	GenImageBackendResult out;
	const Snapshot snap = snapshot();
	const StableDiffusionPrefs prefs = m_prefs;

	Device dev;
	std::string why;
	if (snap.executable.empty() || !resolveDevice(snap, dev, why)) {
		out.error = snap.executable.empty() ? "sd-cli not available" : why;
		return out;
	}
	out.actualBackend = kindOfDevice(dev.id);
	out.actualDevice = dev.name;

	const bool split = req.model.empty() && prefs.model.empty() && !prefs.diffusionModel.empty();
	std::string modelPath;
	if (split) {
		modelPath = resolvePath(snap, prefs.diffusionModel);
	} else {
		modelPath = resolveModel(snap, req.model, why);
		if (modelPath.empty()) {
			out.error = why;
			return out;
		}
	}

	int64_t seed = req.seed;
	if (seed < 0) {
		std::random_device rd;
		seed = static_cast<int64_t>(rd() & 0x7fffffffu);
	}

	std::error_code ec;
	const fs::path dir =
		fs::temp_directory_path(ec) /
		("rigkit-sd-" +
		 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
	fs::create_directories(dir, ec);
	if (ec) {
		out.error = "cannot create work folder: " + ec.message();
		return out;
	}
	struct DirGuard {
		fs::path path;
		~DirGuard() {
			std::error_code e;
			fs::remove_all(path, e);
		}
	} guard{dir};

	const fs::path outPng = dir / "out.png";
	// Prompts travel as files: no command-line quoting or length limits to get wrong.
	const fs::path promptFile = dir / "prompt.txt";
	if (!writeFile(promptFile, req.prompt)) {
		out.error = "cannot write prompt file";
		return out;
	}

	std::vector<std::string> args = {
		"--prompt-file",
		promptFile.string(),
		"-W",
		std::to_string(req.width),
		"-H",
		std::to_string(req.height),
		"--steps",
		std::to_string(std::max(1, req.steps)),
		"-s",
		std::to_string(seed),
		"-o",
		outPng.string(),
		"--backend",
		lower(dev.id),
	};
	if (!req.negativePrompt.empty()) {
		const fs::path neg = dir / "negative.txt";
		writeFile(neg, req.negativePrompt);
		args.insert(args.end(), {"--negative-prompt-file", neg.string()});
	}
	args.insert(args.end(), {split ? "--diffusion-model" : "-m", modelPath});
	const std::pair<const char*, const std::string*> companions[] = {
		{"--vae", &prefs.vae},	   {"--clip_l", &prefs.clipL}, {"--clip_g", &prefs.clipG},
		{"--t5xxl", &prefs.t5xxl}, {"--llm", &prefs.llm},
	};
	for (const auto& c : companions) {
		if (!c.second->empty()) {
			args.insert(args.end(), {c.first, resolvePath(snap, *c.second)});
		}
	}
	const float cfg = req.cfgScale > 0.f ? req.cfgScale : prefs.cfgScale;
	if (cfg > 0.f) {
		args.insert(args.end(), {"--cfg-scale", std::to_string(cfg)});
	}
	if (!prefs.sampler.empty()) {
		args.insert(args.end(), {"--sampling-method", prefs.sampler});
	}
	if (prefs.threads > 0) {
		args.insert(args.end(), {"-t", std::to_string(prefs.threads)});
	}
	if (prefs.offloadToCpu) {
		args.push_back("--offload-to-cpu");
	}
	if (req.mode != GenImageMode::TextToImage) {
		const fs::path init = dir / "init.png";
		if (req.sourcePng.empty() || !writeBytes(init, req.sourcePng)) {
			out.error = "missing source image";
			return out;
		}
		args.insert(args.end(), {"-i", init.string(), "--strength", std::to_string(req.strength)});
		if (req.mode == GenImageMode::Inpaint) {
			const fs::path mask = dir / "mask.png";
			if (req.maskPng.empty() || !writeBytes(mask, req.maskPng)) {
				out.error = "missing mask image";
				return out;
			}
			args.insert(args.end(), {"--mask", mask.string()});
		}
	}

	job.progress("Generating on " + dev.name + "...");
	const ProcessRunResult run =
		runProcess(snap.executable, args, fs::path(snap.executable).parent_path().string(),
				   30 * 60 * 1000, &job.cancel, [&job](const std::string& chunk) {
					   // The engine redraws one progress bar line with carriage returns; show the
					   // latest.
					   std::string latest;
					   for (const std::string& line : splitLines(chunk)) {
						   if (line.find('|') != std::string::npos) {
							   latest = trim(line);
						   }
					   }
					   if (!latest.empty()) {
						   job.progress(latest);
					   }
				   });

	if (run.cancelled) {
		out.error = "cancelled";
		return out;
	}
	if (!run.started) {
		out.error = "could not start sd-cli";
		return out;
	}
	if (run.timedOut) {
		out.error = "sd-cli timed out";
		return out;
	}
	if (!readBytes(outPng, out.bytes)) {
		const std::string detail = lastErrorLine(run.output);
		out.error = detail.empty() ? "sd-cli produced no image" : "sd-cli: " + detail;
		return out;
	}
	out.ok = true;
	out.seed = seed;
	return out;
}

} // namespace rigkit
