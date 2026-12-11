#!/bin/bash
# Patched RADV for the PS5 console (GFX1013 has no dot4: the EXL3 trellis byte sum lowered to 3 SDWA adds per weight).
# Mesa 26.2.7 (= the console's vulkan-radeon) + ps5lm-msad-bytesum.patch: udot_4x8_uadd(a, 0x01010101, c) -> msad_4x8(a, 0, c)
# = one v_msad_u8. Bit-identical outputs (window 19: 239/239 rows), +11% served decode (15.0 -> 16.7 tok/s hard).
# Build host: WSL Ubuntu 24.04 (deps via `wsl -u root apt-get install libdrm-dev libelf-dev zlib1g-dev libexpat1-dev bison
# flex libzstd-dev python3-venv libudev-dev`); libdrm 2.4.134 built into ~/mesa/prefix (Mesa needs >= 2.4.133).
# Deploy: ~/ps5lm/mesa-ps5lm/{libvulkan_radeon.so, radeon_icd.json}; glm_server.py --vk-icd passes VK_ICD_FILENAMES via sudo.
set -euo pipefail
cd ~/mesa
[ -f mesa-26.2.7.tar.xz ] || curl -sSfL -o mesa-26.2.7.tar.xz https://archive.mesa3d.org/mesa-26.2.7.tar.xz
[ -f libdrm-2.4.134.tar.xz ] || curl -sSfL -o libdrm-2.4.134.tar.xz https://dri.freedesktop.org/libdrm/libdrm-2.4.134.tar.xz
[ -d venv ] || python3 -m venv venv
. venv/bin/activate; pip install -q "meson>=1.4" mako pyyaml packaging
if [ ! -f prefix/lib/x86_64-linux-gnu/pkgconfig/libdrm_amdgpu.pc ]; then
  tar -xf libdrm-2.4.134.tar.xz; (cd libdrm-2.4.134 && meson setup build --prefix=$HOME/mesa/prefix -Dbuildtype=release -Dintel=disabled \
    -Dradeon=disabled -Damdgpu=enabled -Dnouveau=disabled -Dvmwgfx=disabled -Dtests=false -Dman-pages=disabled -Dvalgrind=disabled && ninja -C build install)
fi
rm -rf mesa-26.2.7 && tar -xf mesa-26.2.7.tar.xz && (cd mesa-26.2.7 && patch -p1 < "$(dirname "$0")/ps5lm-msad-bytesum.patch")
cd mesa-26.2.7 && PKG_CONFIG_PATH=$HOME/mesa/prefix/lib/x86_64-linux-gnu/pkgconfig meson setup build -Dbuildtype=release -Dvulkan-drivers=amd \
  -Dgallium-drivers= -Dplatforms= -Dllvm=disabled -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dgles1=disabled \
  -Dgles2=disabled -Dvideo-codecs= -Dbuild-tests=false -Dvalgrind=disabled -Dlibunwind=disabled
ninja -C build src/amd/vulkan/libvulkan_radeon.so
echo "built: $PWD/build/src/amd/vulkan/libvulkan_radeon.so"
