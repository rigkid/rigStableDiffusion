# Pin of the upstream stable-diffusion.cpp release (leejet/stable-diffusion.cpp).
# The pack never builds the engine from source (Pi / rebuild cost). An app that wants a local
# copy calls, after add_rigkit_application:
#
#   rigsd_deploy(example-yourApp)
#
# That downloads one SHA256-verified archive and copies it to <exeDir>/data/stableDiffusion/runtime
# (host helper: cmake/RigKitRuntime.cmake). Option RIGSD_BACKEND picks vulkan (default, any GPU)
# or cpu. CUDA needs the separate cudart archive: unpack it yourself and set the backend
# `executable` pref.
#
# No prebuilt exists for Linux arm64 (Raspberry Pi 5): rigsd_deploy warns and ships nothing; the
# backend then reports unavailable unless `executable` in its prefs points at your own build.
# The Linux x86_64 asset targets Ubuntu 26.04 (recent glibc) - older distros may not run it.

set(RIGSD_RELEASE "master-1203-da1c031" CACHE STRING "Pinned stable-diffusion.cpp release tag")
set(RIGSD_BACKEND "vulkan" CACHE STRING "Windows / Linux x86_64 build: vulkan or cpu")
set_property(CACHE RIGSD_BACKEND PROPERTY STRINGS vulkan cpu)
option(RIGSD_FETCH_RUNTIME "Download the pinned sd-cli release when rigsd_deploy is used" ON)

set(RIGSD_SHA_win_vulkan_x64 "01146642e16092308ac55cb1a34bd214ac177c4ec44d40023c605eea8bb4b36f"
	CACHE INTERNAL "sd win vulkan sha256")
set(RIGSD_SHA_win_cpu_x64 "7f19e922fc5d0648b80db506397c6652e36d4eb1bef9564dc43fa270799d0827"
	CACHE INTERNAL "sd win cpu sha256")
set(RIGSD_SHA_linux_vulkan_x64 "68afd5f7eb5684e26cdcf6d4ea6037c38ca467ce91809bc2fedf651e62e74697"
	CACHE INTERNAL "sd linux vulkan sha256")
set(RIGSD_SHA_linux_cpu_x64 "461476e73a9b70b7d127456826d642e85b93f4cea97cc2bd27e43803245c2325"
	CACHE INTERNAL "sd linux cpu sha256")
set(RIGSD_SHA_macos_arm64 "994f41af5a98e65dd6229b866ee16a12e11e38e3e5c31cf8deed858b823a9a5d"
	CACHE INTERNAL "sd macos arm64 sha256")

function(rigsd_deploy app_target)
	if(NOT TARGET ${app_target})
		message(WARNING "[rigStableDiffusion] rigsd_deploy: unknown target ${app_target}")
		return()
	endif()
	if(NOT RIGSD_FETCH_RUNTIME)
		message(STATUS
			"[rigStableDiffusion] fetch OFF - place sd-cli under <exeDir>/data/stableDiffusion/runtime")
		return()
	endif()

	set(_proc "${CMAKE_HOST_SYSTEM_PROCESSOR}")
	if(_proc STREQUAL "")
		set(_proc "${CMAKE_SYSTEM_PROCESSOR}")
	endif()
	string(TOLOWER "${_proc}" _proc)

	# Release asset names embed the short commit: master-1203-da1c031 -> master-da1c031.
	string(REGEX REPLACE "^master-[0-9]+-" "master-" _stem "${RIGSD_RELEASE}")

	set(_asset "")
	set(_sha "")
	set(_exe "sd-cli")
	if(WIN32)
		set(_exe "sd-cli.exe")
		if(_proc MATCHES "amd64|x86_64")
			if(RIGSD_BACKEND STREQUAL "cpu")
				set(_asset "sd-${_stem}-bin-win-cpu-x64.zip")
				set(_sha "${RIGSD_SHA_win_cpu_x64}")
			else()
				set(_asset "sd-${_stem}-bin-win-vulkan-x64.zip")
				set(_sha "${RIGSD_SHA_win_vulkan_x64}")
			endif()
		endif()
	elseif(APPLE)
		if(_proc MATCHES "arm64|aarch64")
			set(_asset "sd-${_stem}-bin-Darwin-macOS-26.7.2-arm64.zip")
			set(_sha "${RIGSD_SHA_macos_arm64}")
		endif()
	elseif(UNIX)
		if(_proc MATCHES "x86_64|amd64")
			if(RIGSD_BACKEND STREQUAL "cpu")
				set(_asset "sd-${_stem}-bin-Linux-Ubuntu-26.04-x86_64.zip")
				set(_sha "${RIGSD_SHA_linux_cpu_x64}")
			else()
				set(_asset "sd-${_stem}-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip")
				set(_sha "${RIGSD_SHA_linux_vulkan_x64}")
			endif()
		endif()
	endif()

	if(_asset STREQUAL "" OR _sha STREQUAL "")
		message(WARNING
			"[rigStableDiffusion] no prebuilt sd-cli for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}; "
			"build stable-diffusion.cpp yourself and set the pack's `executable` pref")
		return()
	endif()

	if(DEFINED RIGKIT_ROOT AND NOT RIGKIT_ROOT STREQUAL "")
		set(_helper "${RIGKIT_ROOT}/cmake/RigKitRuntime.cmake")
	else()
		set(_helper "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../../cmake/RigKitRuntime.cmake")
	endif()
	include("${_helper}")

	rigkit_deploy_runtime(${app_target}
		NAME rigStableDiffusion
		VERSION ${RIGSD_RELEASE}
		URL "https://github.com/leejet/stable-diffusion.cpp/releases/download/${RIGSD_RELEASE}/${_asset}"
		SHA256 ${_sha}
		DEST stableDiffusion/runtime
		EXECUTABLES ${_exe})
endfunction()
