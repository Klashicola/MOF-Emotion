<p align="center">
<img src="MOF-Emotion/logo.png" alt="MOF-Emotion Logo" width="280" />
</p>

# MOF-Emotion

**PS1 / PS2 Texture Baker, UV Unwrapper, Downscaler & Retro Lighting Toolkit for Blender**

> \[!CAUTION\]
> **Experimental & Heavily AI-Coded Project**
>
> * This project is an experiment. It is **not** made for everyday production use and is **heavily AI-coded**.
>
> * **THIS IS NOT A ONE-CLICK SOLUTION. IT'S JUST A HEAD START.** It is strongly recommended to do your own hand-made edits afterward to get the best results—and to learn Python to build your own add-ons, or study the PS1/PS2 art style so you can achieve it manually!
>
> * Always save and back up your `.blend` files before running batch bake or downscale operations.

## Features

* **PS1 & PS2 Quick Presets:** One-click presets for PS1 (`128×128`, 4-bit CLUT, Closest filtering, flat shading) and PS2 (`256×256`, 16-bit `RGB555`, Linear filtering, warm/cool lighting).

* **Color & Material Baking:** Converts solid-color materials, textured materials, or Vertex Colors (Color Attributes) into a single `32×32`, `64×64`, `128×128`, or `256×256` texture sheet.

* **Multi-Model Selection:** Select multiple mesh objects to either pack and bake them into one **Shared Texture Sheet** or bake per-object sheets.

* **MOF Integration:** Automatically uses the **Blender MOF** addon (`MOF-Blender` or [MOF-Blender-Linux](https://github.com/Klashicola/MOF-Blender-Linux)) when installed and configured, with automatic fallback to Blender's **Smart UV Project** or **Lightmap Pack**.

* **PS2 Transparency & Env-Map Reflections:**

  * **Preserve Transparency (Alpha)** with an adjustable **Glass / Visor Opacity** slider.

  * **PS2 Env-Map Reflections** with an adjustable **Reflection Strength** slider that bakes a reflectivity mask and layers a PS2-style sphere/environment reflection onto glossy/metallic/visor surfaces.

* **PS1/PS2 Color Quantization & Dithering:** Supports `16-bit (RGB555)`, `8-bit CLUT (256 colors)`, `4-bit CLUT (16-color adaptive palette)`, and `4×4 Ordered Bayer Dithering`.

* **Downscale & Replace Textures:** Batch-downscales existing material image textures (`32–512 px`, aspect-preserving or forced square) with optional PS2 color quantization and dithering.

* **PS1 / PS2 Lighting System:** Non-destructive `MOF_Emotion_LightRig` setup for **EEVEE** (including EEVEE Next) and **Cycles** (0–1 bounces), **Standard** color management, optional **PS2 Bloom** (Blender 4.x & 5.x / Bforartists 5.4 compositor compatible), and optional **Retro Fog**.

* **Render & Aspect Ratio Presets:** Quick setup for `320×240` (PS1 4:3), `640×448` (PS2 NTSC 4:3), `640×512` (PS2 PAL 4:3), `854×480` (PS2 16:9), and `1440×1080` / `1920×1080` HD, plus FPS, AA samples, pixel filter width, and screen dither.

* **PS1 Retro Extras:** Flat-shade polygons, unlit/shadeless shader mode, and fixed-point vertex grid snapping.

## Requirements

* **Blender 4.0+** (also tested on **Bforartists 5.4 / Blender 5.x**)

* *(Optional, required for MOF unwrapping)* **Blender MOF** addon:

  * Windows: [Ultikynnys/MOF-Blender](https://github.com/Ultikynnys/MOF-Blender)

  * Linux: [Klashicola/MOF-Blender-Linux](https://github.com/Klashicola/MOF-Blender-Linux) (by **cylinda**)

## Installation

1. Download `MOF-Emotion.zip`.

2. In Blender, go to **Edit → Preferences → Add-ons → Install from Disk** and select `MOF-Emotion.zip`.

3. Enable **MOF-Emotion**.

4. Open the **3D Viewport Sidebar (`N`) → MOF-Emotion**.

*(You can toggle the startup welcome/disclaimer popup on or off inside the popup itself or in the addon's Preferences.)*

## Bug Reports

Report any bugs to **cylinda** on Twitter or Discord.