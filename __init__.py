# MOF-Emotion - PS1/PS2 Texture Baker, UV Unwrapper, Downscaler & Lighting for Blender
# Copyright (C) 2026
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

bl_info = {
    "name": "MOF-Emotion",
    "author": "cylinda / Gemini",
    "version": (1, 8, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > MOF-Emotion",
    "description": "PS1/PS2-style multi-model UV unwrapper (MOF/Smart UV), color/alpha/reflection baker, texture downscaler, and retro lighting system",
    "category": "UV",
}

import math
import os
import numpy as np
import bpy
import bpy.utils.previews
from bpy.props import (
    IntProperty,
    FloatProperty,
    FloatVectorProperty,
    BoolProperty,
    EnumProperty,
    PointerProperty,
)
from bpy.types import Operator, Panel, PropertyGroup, AddonPreferences


preview_collections = {}
LIGHT_COLLECTION_NAME = "MOF_Emotion_LightRig"

BAYER_4X4 = np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5],
], dtype=np.float32) / 16.0 - 0.5


def is_mof_available(context):
    return (
        hasattr(bpy.ops.object, "auto_uv_operator")
        and hasattr(context.scene, "mof_properties")
    )


def get_target_meshes(context):
    objs = [o for o in context.selected_objects if o.type == "MESH"]
    if not objs and context.active_object and context.active_object.type == "MESH":
        objs = [context.active_object]
    return objs


def get_eevee_engine_id():
    enum_items = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    ids = {item.identifier for item in enum_items}
    if "BLENDER_EEVEE_NEXT" in ids:
        return "BLENDER_EEVEE_NEXT"
    return "BLENDER_EEVEE"


def apply_ps2_quantization(tex_image, ps2_format, use_dithering):
    """Apply PS1/PS2-style bit-depth quantization and 4x4 Bayer dithering."""
    if ps2_format == "RGBA8":
        return

    w, h = tex_image.size
    if w <= 0 or h <= 0:
        return

    pixels = np.array(tex_image.pixels[:], dtype=np.float32).reshape((h, w, 4))
    rgb = pixels[:, :, :3].copy()

    if ps2_format == "RGB555":
        levels = 31.0
        if use_dithering:
            bayer = np.tile(BAYER_4X4, (math.ceil(h / 4), math.ceil(w / 4)))[:h, :w, None]
            rgb = np.clip(rgb + bayer / levels, 0.0, 1.0)
        rgb = np.round(rgb * levels) / levels

    elif ps2_format == "CLUT8":
        levels = np.array([7.0, 7.0, 3.0], dtype=np.float32)[None, None, :]
        if use_dithering:
            bayer = np.tile(BAYER_4X4, (math.ceil(h / 4), math.ceil(w / 4)))[:h, :w, None]
            rgb = np.clip(rgb + bayer / levels, 0.0, 1.0)
        rgb = np.round(rgb * levels) / levels

    elif ps2_format == "CLUT4":
        flat = rgb.reshape(-1, 3)
        q = np.round(flat * 31.0) / 31.0
        uniq, counts = np.unique(q, axis=0, return_counts=True)
        if len(uniq) > 16:
            top_idx = np.argsort(-counts)[:16]
            palette = uniq[top_idx]
        else:
            palette = uniq

        work = rgb
        if use_dithering:
            bayer = np.tile(BAYER_4X4, (math.ceil(h / 4), math.ceil(w / 4)))[:h, :w, None]
            work = np.clip(rgb + bayer * (1.0 / 12.0), 0.0, 1.0)

        work_flat = work.reshape(-1, 3)
        dists = np.sum((work_flat[:, None, :] - palette[None, :, :]) ** 2, axis=2)
        nearest = np.argmin(dists, axis=1)
        rgb = palette[nearest].reshape((h, w, 3))

    pixels[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    tex_image.pixels.foreach_set(pixels.ravel())
    tex_image.update()


def snap_uvs_to_texel_grid(mesh, uv_layer, tex_size):
    """Snap UV coordinates to the texture's pixel grid to prevent sub-pixel shimmer."""
    if tex_size <= 0 or not uv_layer:
        return
    inv = 1.0 / float(tex_size)
    for loop in uv_layer.data:
        loop.uv.x = round(loop.uv.x * tex_size) * inv
        loop.uv.y = round(loop.uv.y * tex_size) * inv
    mesh.update()


def material_has_normal_map(mat):
    if not mat or not mat.use_nodes or not mat.node_tree:
        return False
    for n in mat.node_tree.nodes:
        if n.type in ("NORMAL_MAP", "BUMP"):
            return True
        if n.type == "BSDF_PRINCIPLED" and "Normal" in n.inputs and n.inputs["Normal"].is_linked:
            return True
    return False


def extract_material_alpha_and_refl(mat, glass_opacity=0.35):
    """Estimate scalar opacity (0..1) and reflectivity (0..1) from a material (including Mix Shaders)."""
    opacity = 1.0
    refl = 0.0
    if not mat or not mat.use_nodes or not mat.node_tree:
        return opacity, refl

    nodes = mat.node_tree.nodes
    bsdfs = [n for n in nodes if n.type == "BSDF_PRINCIPLED"]
    has_mix = any(n.type == "MIX_SHADER" for n in nodes)
    has_transp_node = any(n.type in ("BSDF_TRANSPARENT", "BSDF_GLASS", "BSDF_REFRACTION") for n in nodes)
    has_gloss = any(n.type == "BSDF_GLOSSY" for n in nodes)

    if bsdfs:
        opacities = []
        refls = []
        for bsdf in bsdfs:
            alpha_val = bsdf.inputs["Alpha"].default_value if "Alpha" in bsdf.inputs else 1.0
            trans_val = 0.0
            if "Transmission Weight" in bsdf.inputs:
                trans_val = bsdf.inputs["Transmission Weight"].default_value
            elif "Transmission" in bsdf.inputs:
                trans_val = bsdf.inputs["Transmission"].default_value

            if has_transp_node and alpha_val > 0.95 and trans_val < 0.05:
                alpha_val = glass_opacity
            if trans_val > 0.05:
                opacities.append(max(0.05, min(1.0, alpha_val * (1.0 - (1.0 - glass_opacity) * trans_val))))
            else:
                opacities.append(max(0.05, min(1.0, alpha_val)))

            metallic = bsdf.inputs["Metallic"].default_value if "Metallic" in bsdf.inputs else 0.0
            roughness = bsdf.inputs["Roughness"].default_value if "Roughness" in bsdf.inputs else 0.5
            coat = bsdf.inputs["Coat Weight"].default_value if "Coat Weight" in bsdf.inputs else 0.0
            spec = bsdf.inputs["Specular IOR Level"].default_value if "Specular IOR Level" in bsdf.inputs else 0.5

            gloss = max(0.0, 1.0 - roughness)
            # Only treat non-metallic surfaces as reflective when noticeably glossy (roughness < 0.35),
            # so default Principled BSDF (roughness=0.5, spec=0.5) stays matte.
            gloss_refl = (((0.35 - roughness) / 0.35) ** 1.5) * spec * 0.7 if roughness < 0.35 else 0.0
            r_val = max(metallic * gloss, trans_val * gloss, coat * 0.85, gloss_refl)
            refls.append(max(0.0, min(1.0, r_val)))

        opacity = min(opacities)
        refl = max(refls)
        if has_mix and has_gloss:
            refl = max(refl, 0.65)
    else:
        if has_transp_node:
            opacity = glass_opacity
            refl = 0.75 if has_gloss or any(n.type == "BSDF_GLASS" for n in nodes) else 0.2
        elif has_gloss:
            refl = 0.85

    # Respect Mix Shader factor if mixing with Transparent BSDF
    if has_mix and has_transp_node:
        for mix in nodes:
            if mix.type == "MIX_SHADER":
                fac_in = mix.inputs.get("Fac")
                if fac_in and not fac_in.is_linked:
                    # Blend between opaque and transparent
                    opacity = min(opacity, max(0.05, min(1.0, 1.0 - fac_in.default_value * (1.0 - glass_opacity))))

    return opacity, refl


class MOFEmotionPreferences(AddonPreferences):
    bl_idname = __package__

    show_welcome_popup: BoolProperty(
        name="Show Welcome Popup on Enable / Startup",
        default=True,
        description="Show the MOF-Emotion welcome and disclaimer popup when enabling the addon or starting Blender",
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "show_welcome_popup")
        layout.operator(OBJECT_OT_mof_emotion_disclaimer.bl_idname, text="Open Welcome Popup Now", icon="INFO")


class OBJECT_OT_mof_emotion_disclaimer(Operator):
    bl_idname = "object.mof_emotion_disclaimer"
    bl_label = "Welcome to MOF-Emotion!"
    bl_description = "Show the MOF-Emotion welcome & disclaimer popup"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=460)

    def draw(self, context):
        layout = self.layout

        pcoll = preview_collections.get("main")
        if pcoll and "logo" in pcoll:
            row = layout.row()
            row.alignment = "CENTER"
            row.template_icon(icon_value=pcoll["logo"].icon_id, scale=8.0)

        col = layout.column(align=True)
        col.label(text="Welcome to MOF-Emotion! (PlayStation + MOF (Ministry of Flat))")
        col.separator(factor=0.6)
        col.label(text="Here are some disclaimers and mumbo jumbo:")
        col.separator(factor=0.4)
        col.label(text="- This project is an experiment. It's not made for everyday use and")
        col.label(text="  heavily uses AI. I recommend you learn Python and make addons yourself,")
        col.label(text="  or study the PS2 art style so you can do it without the addon!")
        col.label(text="- To use MOF UV unwrapping, you NEED the Blender MOF plugin.")
        col.label(text="- (Don't have Windows? Use the Linux fork released by cylinda!)")
        col.separator(factor=0.6)
        col.label(text="Now we've got our ground rules. Go ahead and mess around.")
        col.label(text="Report any bugs to cylinda on Twitter or Discord.")

        warn_box = layout.box()
        warn_col = warn_box.column(align=True)
        warn_col.alert = True
        warn_col.label(text="THIS IS NOT A ONE-CLICK SOLUTION. IT'S JUST A HEAD START.", icon="ERROR")
        warn_col.label(text="IT IS RECOMMENDED TO DO YOUR OWN HAND-MADE EDITS")
        warn_col.label(text="AFTERWARDS TO GET THE BEST RESULTS.")

        addon = context.preferences.addons.get(__package__)
        if addon and hasattr(addon.preferences, "show_welcome_popup"):
            layout.separator()
            layout.prop(addon.preferences, "show_welcome_popup", text="Show this popup when enabling / on startup")

    def execute(self, context):
        return {"FINISHED"}


class MOFEmotionProperties(PropertyGroup):
    source_mode: EnumProperty(
        name="Color Source",
        items=[
            ("AUTO", "Auto (Materials / VCol)", "Use Material colors if present, otherwise Vertex Colors"),
            ("MATERIALS", "Solid / Material Colors", "Bake all material slots into a texture sheet"),
            ("VCOL", "Vertex Colors (Color Attr)", "Bake the active Color Attribute into a texture sheet"),
        ],
        default="AUTO",
    )
    texture_size: EnumProperty(
        name="Resolution",
        items=[
            ("32", "32 x 32", "Tiny PS1 prop/tile sheet"),
            ("64", "64 x 64", "PS1 character/prop sheet"),
            ("128", "128 x 128", "PS1/PS2 standard prop sheet"),
            ("256", "256 x 256", "Max classic PS2 character/environment sheet"),
        ],
        default="256",
    )
    ps2_format: EnumProperty(
        name="Color Depth",
        items=[
            ("RGB555", "16-bit (RGB555)", "Authentic PS1/PS2 15/16-bit color"),
            ("CLUT8", "8-bit CLUT (256 colors)", "PS1/PS2 8-bit indexed palette approximation"),
            ("CLUT4", "4-bit CLUT (16 colors)", "PS1/PS2 4-bit indexed 16-color palette"),
            ("RGBA8", "24-bit True Color", "Full color without bit-depth reduction"),
        ],
        default="RGB555",
    )
    use_dithering: BoolProperty(
        name="4x4 Bayer Dithering",
        default=True,
        description="Apply PS1/PS2-style 4x4 ordered dithering during color quantization",
    )
    snap_uvs: BoolProperty(
        name="Snap UVs to Texel Grid",
        default=False,
        description="Align UV coordinates to exact pixel boundaries",
    )
    ps2_matte_shader: BoolProperty(
        name="Retro Matte Material",
        default=True,
        description="Set high roughness (0.9) and low specular (0.15) on non-reflective areas",
    )
    preserve_alpha: BoolProperty(
        name="Preserve Transparency (Alpha)",
        default=True,
        description="Bake material Alpha / Transmission into the texture sheet's alpha channel (PS2 GS Alpha Blending)",
    )
    ps2_env_reflection: BoolProperty(
        name="PS2 Env-Map Reflections",
        default=True,
        description="Bake a reflectivity mask and layer a PS2-style sphere/environment reflection onto glossy/metallic/visor parts",
    )
    ps2_glass_opacity: FloatProperty(
        name="Glass / Visor Opacity",
        default=0.35,
        min=0.05,
        max=1.0,
        subtype="FACTOR",
        description="Default opacity for transparent/transmissive materials like visors and glass",
    )
    preserve_normals: BoolProperty(
        name="Preserve Normal Maps",
        default=True,
        description="Bake existing Normal/Bump maps into a tangent-space normal map on the final material",
    )
    recalc_normals: BoolProperty(
        name="Recalculate Outside Normals",
        default=False,
        description="Recalculate mesh face normals outside before unwrapping and baking",
    )
    ps2_reflection_strength: FloatProperty(
        name="Reflection Strength",
        default=0.28,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="Intensity of the PS2 environment map reflection overlay",
    )
    shared_sheet: BoolProperty(
        name="Pack Selected into Shared Sheet",
        default=True,
        description="When multiple meshes are selected, pack and bake all of them onto one shared texture sheet",
    )
    unwrap_method: EnumProperty(
        name="Unwrap Method",
        items=[
            ("MOF", "MOF (Ministry of Flat)", "Use the MOF Linux/Windows addon if configured, otherwise Smart UV"),
            ("SMART", "Smart UV Project", "Unwrap using Blender Smart UV Project"),
            ("LIGHTMAP", "Lightmap Pack", "Unwrap using Blender Lightmap Pack"),
        ],
        default="MOF",
    )
    island_margin: FloatProperty(
        name="UV Island Margin",
        default=0.02,
        min=0.0,
        max=0.5,
        precision=3,
        description="Space between UV islands to prevent color bleeding",
    )
    bake_margin: IntProperty(
        name="Bake Bleed (px)",
        default=2,
        min=0,
        max=32,
        description="Pixel padding around UV islands during baking",
    )
    filter_mode: EnumProperty(
        name="Texture Filtering",
        items=[
            ("Linear", "Linear (PS2 Bilinear)", "Authentic PS2 hardware bilinear texture filtering"),
            ("Closest", "Closest (PS1 Crisp)", "Nearest-neighbor filtering with no blur"),
        ],
        default="Linear",
    )
    overwrite_uv: BoolProperty(
        name="Reuse Active UV Map",
        default=False,
        description="Unwrap into the active UV map instead of creating a new 'Baked_UV' map",
    )
    pack_image: BoolProperty(
        name="Pack Image in .blend",
        default=True,
        description="Embed generated/downscaled textures inside the .blend file",
    )

    # PS1 Retro Extras
    ps1_flat_shading: BoolProperty(
        name="PS1 Flat-Shade Faces",
        default=False,
        description="Set all polygons to flat shading for a faceted PS1 low-poly look",
    )
    ps1_shadeless: BoolProperty(
        name="PS1 Unlit / Shadeless",
        default=False,
        description="Use Emission shader instead of Principled BSDF for pure unlit PS1/retro look",
    )
    ps1_grid_size: FloatProperty(
        name="Vertex Grid Size",
        default=0.02,
        min=0.001,
        max=1.0,
        precision=3,
        description="Grid step size for PS1 fixed-point vertex snapping",
    )

    # Downscaler settings
    downscale_max_res: EnumProperty(
        name="Max Texture Size",
        items=[
            ("32", "32 px", "Downscale textures to max 32 px"),
            ("64", "64 px", "Downscale textures to max 64 px"),
            ("128", "128 px", "Downscale textures to max 128 px"),
            ("256", "256 px", "Downscale textures to max 256 px"),
            ("512", "512 px", "Downscale textures to max 512 px"),
        ],
        default="256",
    )
    downscale_force_square: BoolProperty(
        name="Force Square",
        default=False,
        description="Resize to exact square (e.g. 256x256) instead of preserving aspect ratio",
    )
    downscale_apply_ps2: BoolProperty(
        name="Apply Color & Dither",
        default=True,
        description="Quantize and dither downscaled textures using the Color Depth setting above",
    )

    # PS1/PS2 Lighting System settings
    lighting_era: EnumProperty(
        name="Lighting Style",
        items=[
            ("PS1", "PS1 (Crisp / Direct)", "Single harsh directional light, flat ambient fill, zero bounce GI"),
            ("PS2", "PS2 (Warm Key + Rim)", "Warm directional key, cool rim/fill light, optional retro bloom"),
        ],
        default="PS2",
    )
    lighting_engine: EnumProperty(
        name="Render Engine",
        items=[
            ("EEVEE", "EEVEE", "Fast real-time viewport/render engine"),
            ("CYCLES", "Cycles (0-1 Bounce)", "Path tracer tuned with zero/low bounces for retro look"),
        ],
        default="EEVEE",
    )
    lighting_key_energy: FloatProperty(
        name="Key Light Strength",
        default=3.0,
        min=0.1,
        max=20.0,
        description="Brightness of the main directional Sun light",
    )
    lighting_ambient: FloatProperty(
        name="Ambient Fill",
        default=0.35,
        min=0.0,
        max=2.0,
        description="World ambient fill strength (higher = flatter retro shadows)",
    )
    lighting_shadow_softness: FloatProperty(
        name="Shadow Softness",
        default=1.0,
        min=0.0,
        max=15.0,
        description="Sun light angular diameter in degrees (lower = sharper PS1-style shadows)",
    )
    lighting_standard_cm: BoolProperty(
        name="Standard Color Management",
        default=True,
        description="Switch View Transform from AgX/Filmic to 'Standard' for punchy retro colors",
    )
    lighting_ps2_bloom: BoolProperty(
        name="PS2 Bloom (Compositor)",
        default=True,
        description="Add a subtle Fog Glow glare node in the scene compositor for classic PS2 bloom",
    )
    lighting_fog_enable: BoolProperty(
        name="Enable Retro Fog",
        default=False,
        description="Add distance mist/fog to the World background",
    )
    lighting_fog_color: FloatVectorProperty(
        name="Sky / Fog Color",
        subtype="COLOR",
        default=(0.18, 0.20, 0.28),
        min=0.0,
        max=1.0,
        description="Ambient sky and retro fog color",
    )
    lighting_fog_distance: FloatProperty(
        name="Fog Distance",
        default=35.0,
        min=2.0,
        max=500.0,
        description="Mist depth distance in Blender units",
    )

    # PS1 / PS2 Render & Aspect Ratio settings
    render_aspect_preset: EnumProperty(
        name="Resolution / Aspect",
        items=[
            ("PS1_4_3", "320 x 240 (PS1 4:3)", "Classic PS1 4:3 native resolution"),
            ("PS2_NTSC_4_3", "640 x 448 (PS2 NTSC 4:3)", "Classic PS2 NTSC 4:3 framebuffer"),
            ("PS2_PAL_4_3", "640 x 512 (PS2 PAL 4:3)", "Classic PS2 PAL 4:3 framebuffer"),
            ("PS2_16_9", "854 x 480 (PS2 16:9 Widescreen)", "Square-pixel PS2 16:9 widescreen"),
            ("HD_4_3", "1440 x 1080 (HD 4:3)", "Crisp 4:3 HD showcase resolution"),
            ("HD_16_9", "1920 x 1080 (HD 16:9)", "Crisp 16:9 HD showcase resolution"),
        ],
        default="PS2_NTSC_4_3",
    )
    render_fps: IntProperty(
        name="Frame Rate (FPS)",
        default=30,
        min=12,
        max=120,
        description="Target frame rate (30 fps or 60 fps)",
    )
    render_aa_samples: IntProperty(
        name="Render Samples (AA)",
        default=1,
        min=1,
        max=64,
        description="1 = crisp jagged PS1/PS2 edges (no AA); higher = smoother edges",
    )
    render_filter_size: FloatProperty(
        name="Pixel Filter Width",
        default=0.5,
        min=0.01,
        max=2.0,
        description="0.01 = razor-sharp PS1 pixels; 1.0-1.5 = softer PS2 CRT look",
    )
    render_screen_dither: FloatProperty(
        name="Screen Dither",
        default=1.0,
        min=0.0,
        max=2.0,
        description="Post-render screen dithering intensity",
    )


class OBJECT_OT_mof_emotion_preset(Operator):
    bl_idname = "object.mof_emotion_preset"
    bl_label = "Apply Era Preset"
    bl_description = "Load recommended PS1 or PS2 texture, shading & lighting settings"

    era: EnumProperty(
        items=[
            ("PS1", "PS1", ""),
            ("PS2", "PS2", ""),
        ],
        default="PS2",
    )

    def execute(self, context):
        props = context.scene.mof_emotion_props
        if self.era == "PS1":
            props.texture_size = "128"
            props.ps2_format = "CLUT4"
            props.use_dithering = True
            props.filter_mode = "Closest"
            props.snap_uvs = True
            props.ps2_matte_shader = True
            props.ps1_flat_shading = True
            props.downscale_max_res = "128"
            props.lighting_era = "PS1"
            props.lighting_shadow_softness = 0.1
            props.lighting_ambient = 0.45
            props.lighting_ps2_bloom = False
        else:
            props.texture_size = "256"
            props.ps2_format = "RGB555"
            props.use_dithering = True
            props.filter_mode = "Linear"
            props.snap_uvs = False
            props.ps2_matte_shader = True
            props.ps1_flat_shading = False
            props.downscale_max_res = "256"
            props.lighting_era = "PS2"
            props.lighting_shadow_softness = 2.0
            props.lighting_ambient = 0.30
            props.lighting_ps2_bloom = True
        return {"FINISHED"}


class OBJECT_OT_mof_emotion_lighting(Operator):
    bl_idname = "object.mof_emotion_apply_lighting"
    bl_label = "Apply PS1/PS2 Lighting"
    bl_description = "Set up PS1 or PS2 style lights, world ambient, color management, and optional bloom/fog"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.mof_emotion_props
        scene = context.scene

        if props.lighting_engine == "CYCLES":
            scene.render.engine = "CYCLES"
            if hasattr(scene, "cycles"):
                scene.cycles.max_bounces = 0 if props.lighting_era == "PS1" else 1
                scene.cycles.diffuse_bounces = 0 if props.lighting_era == "PS1" else 1
                scene.cycles.glossy_bounces = 1
                scene.cycles.samples = 16 if props.lighting_era == "PS1" else 32
        else:
            scene.render.engine = get_eevee_engine_id()

        if props.lighting_standard_cm:
            scene.view_settings.view_transform = "Standard"
            scene.view_settings.look = "None"

        old_col = bpy.data.collections.get(LIGHT_COLLECTION_NAME)
        if old_col:
            for obj in list(old_col.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.collections.remove(old_col)

        rig_col = bpy.data.collections.new(LIGHT_COLLECTION_NAME)
        scene.collection.children.link(rig_col)

        key_data = bpy.data.lights.new(name="MOF_Key_Sun", type="SUN")
        key_data.energy = props.lighting_key_energy
        key_data.angle = math.radians(props.lighting_shadow_softness)
        key_data.color = (1.0, 0.96, 0.90) if props.lighting_era == "PS2" else (1.0, 1.0, 0.98)

        key_obj = bpy.data.objects.new(name="MOF_Key_Sun", object_data=key_data)
        key_obj.location = (4.0, -4.0, 6.0)
        key_obj.rotation_euler = (math.radians(52.0), math.radians(10.0), math.radians(38.0))
        rig_col.objects.link(key_obj)

        if props.lighting_era == "PS2":
            rim_data = bpy.data.lights.new(name="MOF_Rim_Sun", type="SUN")
            rim_data.energy = props.lighting_key_energy * 0.45
            rim_data.angle = math.radians(max(2.0, props.lighting_shadow_softness * 2.0))
            rim_data.color = (0.65, 0.80, 1.0)
            if hasattr(rim_data, "use_shadow"):
                rim_data.use_shadow = False

            rim_obj = bpy.data.objects.new(name="MOF_Rim_Sun", object_data=rim_data)
            rim_obj.location = (-4.0, 5.0, 4.0)
            rim_obj.rotation_euler = (math.radians(115.0), math.radians(-15.0), math.radians(-140.0))
            rig_col.objects.link(rim_obj)

        if not scene.world:
            scene.world = bpy.data.worlds.new("MOF_Emotion_World")
        world = scene.world
        world.use_nodes = True
        w_nodes = world.node_tree.nodes
        w_links = world.node_tree.links
        w_nodes.clear()

        w_out = w_nodes.new("ShaderNodeOutputWorld")
        w_bg = w_nodes.new("ShaderNodeBackground")
        w_bg.inputs["Color"].default_value = (
            props.lighting_fog_color[0],
            props.lighting_fog_color[1],
            props.lighting_fog_color[2],
            1.0,
        )
        w_bg.inputs["Strength"].default_value = props.lighting_ambient
        w_links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

        if props.lighting_fog_enable:
            world.mist_settings.use_mist = True
            world.mist_settings.start = 2.0
            world.mist_settings.depth = props.lighting_fog_distance
            world.mist_settings.falloff = "LINEAR" if props.lighting_era == "PS1" else "QUADRATIC"

            w_vol = w_nodes.new("ShaderNodeVolumeScatter")
            w_vol.inputs["Color"].default_value = (
                props.lighting_fog_color[0],
                props.lighting_fog_color[1],
                props.lighting_fog_color[2],
                1.0,
            )
            w_vol.inputs["Density"].default_value = min(0.08, 1.0 / max(1.0, props.lighting_fog_distance))
            w_links.new(w_vol.outputs["Volume"], w_out.inputs["Volume"])

        c_tree = None
        if hasattr(scene, "node_tree"):
            if props.lighting_ps2_bloom:
                scene.use_nodes = True
            c_tree = scene.node_tree if scene.use_nodes else None
        elif hasattr(scene, "compositing_node_group"):
            if props.lighting_ps2_bloom and scene.compositing_node_group is None:
                nt = bpy.data.node_groups.new("MOF_PS2_Compositor", "CompositorNodeTree")
                nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
                scene.compositing_node_group = nt
            c_tree = scene.compositing_node_group

        if props.lighting_ps2_bloom and c_tree is not None:
            c_nodes = c_tree.nodes
            c_links = c_tree.links

            rl_node = next((n for n in c_nodes if n.type == "R_LAYERS"), None)
            if not rl_node:
                rl_node = c_nodes.new("CompositorNodeRLayers")

            comp_node = next((n for n in c_nodes if n.type in ("COMPOSITE", "GROUP_OUTPUT")), None)
            if not comp_node:
                if hasattr(scene, "node_tree"):
                    comp_node = c_nodes.new("CompositorNodeComposite")
                else:
                    comp_node = c_nodes.new("NodeGroupOutput")

            glare_node = c_nodes.get("MOF_PS2_Bloom")
            if not glare_node:
                glare_node = c_nodes.new("CompositorNodeGlare")
                glare_node.name = "MOF_PS2_Bloom"

            if hasattr(glare_node, "glare_type"):
                glare_node.glare_type = "FOG_GLOW"
            if hasattr(glare_node, "quality"):
                glare_node.quality = "MEDIUM"
            if hasattr(glare_node, "threshold"):
                glare_node.threshold = 0.85
            elif "Threshold" in glare_node.inputs:
                glare_node.inputs["Threshold"].default_value = 0.85
            if hasattr(glare_node, "size"):
                glare_node.size = 7
            elif "Size" in glare_node.inputs:
                glare_node.inputs["Size"].default_value = 7
            if hasattr(glare_node, "mix"):
                glare_node.mix = -0.35
            elif "Mix" in glare_node.inputs:
                glare_node.inputs["Mix"].default_value = -0.35

            out_sock = comp_node.inputs.get("Image") or (comp_node.inputs[0] if comp_node.inputs else None)
            if out_sock is not None:
                c_links.new(rl_node.outputs["Image"], glare_node.inputs["Image"])
                c_links.new(glare_node.outputs["Image"], out_sock)
        elif c_tree is not None:
            glare_node = c_tree.nodes.get("MOF_PS2_Bloom")
            if glare_node:
                c_tree.nodes.remove(glare_node)

        self.report({"INFO"}, f"Applied {props.lighting_era} lighting for {props.lighting_engine}")
        return {"FINISHED"}




class OBJECT_OT_mof_emotion_render_settings(Operator):
    bl_idname = "object.mof_emotion_apply_render"
    bl_label = "Apply Render & Aspect Settings"
    bl_description = "Configure scene resolution, 4:3 / 16:9 aspect ratio, FPS, anti-aliasing, and pixel filter"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.mof_emotion_props
        scene = context.scene
        r = scene.render

        res_map = {
            "PS1_4_3": (320, 240),
            "PS2_NTSC_4_3": (640, 448),
            "PS2_PAL_4_3": (640, 512),
            "PS2_16_9": (854, 480),
            "HD_4_3": (1440, 1080),
            "HD_16_9": (1920, 1080),
        }
        w, h = res_map.get(props.render_aspect_preset, (640, 448))
        r.resolution_x = w
        r.resolution_y = h
        r.resolution_percentage = 100
        r.pixel_aspect_x = 1.0
        r.pixel_aspect_y = 1.0
        r.fps = props.render_fps
        r.filter_size = props.render_filter_size
        r.dither_intensity = props.render_screen_dither

        if hasattr(scene, "eevee"):
            if hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = props.render_aa_samples
            if hasattr(scene.eevee, "taa_samples"):
                scene.eevee.taa_samples = props.render_aa_samples
        if hasattr(scene, "cycles"):
            scene.cycles.samples = props.render_aa_samples

        self.report({"INFO"}, f"Applied {w}x{h} @ {props.render_fps}fps (AA={props.render_aa_samples})")
        return {"FINISHED"}

class OBJECT_OT_mof_emotion_remove_lighting(Operator):
    bl_idname = "object.mof_emotion_remove_lighting"
    bl_label = "Remove Lights"
    bl_description = "Remove the MOF_Emotion_LightRig collection and PS2 Bloom node"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        old_col = bpy.data.collections.get(LIGHT_COLLECTION_NAME)
        if old_col:
            for obj in list(old_col.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.collections.remove(old_col)

        c_tree = getattr(scene, "node_tree", None) if getattr(scene, "use_nodes", False) else getattr(scene, "compositing_node_group", None)
        if c_tree is not None:
            glare_node = c_tree.nodes.get("MOF_PS2_Bloom")
            if glare_node:
                c_tree.nodes.remove(glare_node)

        self.report({"INFO"}, "Removed MOF-Emotion lighting rig")
        return {"FINISHED"}


class OBJECT_OT_mof_emotion_ps1_snap(Operator):
    bl_idname = "object.mof_emotion_ps1_vertex_snap"
    bl_label = "Snap Vertices to PS1 Grid"
    bl_description = "Quantize vertex positions of selected mesh(es) to a coarse fixed-point grid"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if not get_target_meshes(context):
            cls.poll_message_set("Select at least one mesh object")
            return False
        return True

    def execute(self, context):
        props = context.scene.mof_emotion_props
        objs = get_target_meshes(context)
        step = props.ps1_grid_size
        inv = 1.0 / step
        total_verts = 0

        for obj in objs:
            mesh = obj.data
            for v in mesh.vertices:
                v.co.x = round(v.co.x * inv) * step
                v.co.y = round(v.co.y * inv) * step
                v.co.z = round(v.co.z * inv) * step
            mesh.update()
            total_verts += len(mesh.vertices)

        self.report({"INFO"}, f"Snapped {total_verts} vertices across {len(objs)} mesh(es) to {step} grid")
        return {"FINISHED"}


class OBJECT_OT_mof_emotion_bake(Operator):
    bl_idname = "object.mof_emotion_bake"
    bl_label = "Convert Colors to Texture"
    bl_description = "Auto-unwrap selected mesh(es) and bake colors, transparency, and PS2 env-map reflectivity into a texture sheet"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        props = getattr(context.scene, "mof_emotion_props", None)
        objs = get_target_meshes(context)
        if not objs:
            cls.poll_message_set("Select at least one mesh object")
            return False

        for obj in objs:
            has_mats = any(slot.material is not None for slot in obj.material_slots)
            has_vcol = bool(obj.data.color_attributes)
            if props:
                if props.source_mode == "MATERIALS" and not has_mats:
                    cls.poll_message_set(f"'{obj.name}' has no materials assigned")
                    return False
                if props.source_mode == "VCOL" and not has_vcol:
                    cls.poll_message_set(f"'{obj.name}' has no Color Attributes")
                    return False
            if not has_mats and not has_vcol:
                cls.poll_message_set(f"'{obj.name}' has neither materials nor Color Attributes")
                return False
        return True

    def _run_smart_or_lightmap(self, props, objs, context):
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        context.view_layer.objects.active = objs[0]

        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        if props.unwrap_method == "LIGHTMAP":
            bpy.ops.uv.lightmap_pack(
                PREF_CONTEXT="ALL_FACES",
                PREF_PACK_IN_ONE=True,
                PREF_NEW_UVLAYER=False,
                PREF_BOX_DIV=12,
                PREF_MARGIN_DIV=max(0.01, props.island_margin),
            )
        else:
            bpy.ops.uv.smart_project(
                angle_limit=math.radians(66.0),
                island_margin=props.island_margin,
                area_weight=0.0,
                correct_aspect=True,
                scale_to_bounds=True,
            )
        bpy.ops.object.mode_set(mode="OBJECT")

    def _unwrap_group(self, context, props, objs, uv_name):
        for o in objs:
            if props.overwrite_uv and o.data.uv_layers.active:
                uv_layer = o.data.uv_layers.active
            else:
                uv_layer = o.data.uv_layers.get(uv_name) or o.data.uv_layers.new(name=uv_name)
                o.data.uv_layers.active = uv_layer
            uv_layer.active_render = True

        used_mof = False
        if props.unwrap_method == "MOF":
            if is_mof_available(context):
                mof_props = context.scene.mof_properties
                mof_props.resolution = int(props.texture_size)
                mof_props.pixel_padding = props.bake_margin
                mof_props.target_uv_map = uv_name

                bpy.ops.object.select_all(action="DESELECT")
                for o in objs:
                    o.select_set(True)
                context.view_layer.objects.active = objs[0]

                if bpy.ops.object.auto_uv_operator.poll():
                    res = bpy.ops.object.auto_uv_operator()
                    if "FINISHED" in res:
                        used_mof = True

                if used_mof and len(objs) > 1:
                    for o in objs:
                        uv_l = o.data.uv_layers.get(uv_name)
                        if uv_l is not None:
                            o.data.uv_layers.active = uv_l
                    bpy.ops.object.select_all(action="DESELECT")
                    for o in objs:
                        o.select_set(True)
                    context.view_layer.objects.active = objs[0]
                    bpy.ops.object.mode_set(mode="EDIT")
                    bpy.ops.mesh.select_all(action="SELECT")
                    bpy.ops.uv.select_all(action="SELECT")
                    bpy.ops.uv.pack_islands(margin=props.island_margin)
                    bpy.ops.object.mode_set(mode="OBJECT")

                if not used_mof:
                    self.report({"WARNING"}, "MOF not ready (check zip path/runner); falling back to Smart UV Project")
                    self._run_smart_or_lightmap(props, objs, context)
            else:
                self.report({"WARNING"}, "MOF addon not detected; falling back to Smart UV Project")
                self._run_smart_or_lightmap(props, objs, context)
        else:
            self._run_smart_or_lightmap(props, objs, context)

        return used_mof

    def _build_final_material(self, mat_name, tex_image, refl_image, norm_image, uv_name, props, has_alpha, has_refl):
        final_mat = bpy.data.materials.get(mat_name) or bpy.data.materials.new(name=mat_name)
        final_mat.use_nodes = True
        f_nodes = final_mat.node_tree.nodes
        f_links = final_mat.node_tree.links
        f_nodes.clear()

        f_out = f_nodes.new("ShaderNodeOutputMaterial")
        f_tex = f_nodes.new("ShaderNodeTexImage")
        f_uv = f_nodes.new("ShaderNodeUVMap")

        f_tex.image = tex_image
        f_tex.interpolation = props.filter_mode
        f_uv.uv_map = uv_name
        f_links.new(f_uv.outputs["UV"], f_tex.inputs["Vector"])

        color_output = f_tex.outputs["Color"]

        # PS2 Sphere/Environment Map Reflection Overlay
        if props.ps2_env_reflection and has_refl and refl_image is not None:
            refl_tex = f_nodes.new("ShaderNodeTexImage")
            refl_tex.image = refl_image
            refl_tex.interpolation = props.filter_mode
            f_links.new(f_uv.outputs["UV"], refl_tex.inputs["Vector"])

            tex_coord = f_nodes.new("ShaderNodeTexCoord")
            sep_xyz = f_nodes.new("ShaderNodeSeparateXYZ")
            f_links.new(tex_coord.outputs["Reflection"], sep_xyz.inputs["Vector"])

            # Map reflection Z (-1..1) -> (0..1) into a classic PS2 sky/horizon sphere-map ramp
            map_range = f_nodes.new("ShaderNodeMapRange")
            map_range.inputs["From Min"].default_value = -1.0
            map_range.inputs["From Max"].default_value = 1.0
            map_range.inputs["To Min"].default_value = 0.0
            map_range.inputs["To Max"].default_value = 1.0
            f_links.new(sep_xyz.outputs["Z"], map_range.inputs["Value"])

            env_ramp = f_nodes.new("ShaderNodeValToRGB")
            elems = env_ramp.color_ramp.elements
            elems[0].position = 0.20
            elems[0].color = (0.02, 0.03, 0.06, 1.0)
            elems[1].position = 0.50
            elems[1].color = (0.75, 0.85, 1.0, 1.0)
            e_sky = env_ramp.color_ramp.elements.new(0.75)
            e_sky.color = (0.12, 0.25, 0.50, 1.0)
            f_links.new(map_range.outputs["Result"], env_ramp.inputs["Fac"])

            # Scale reflection mask by user Reflection Strength
            refl_mul = f_nodes.new("ShaderNodeMath")
            refl_mul.operation = "MULTIPLY"
            refl_mul.use_clamp = True
            f_links.new(refl_tex.outputs["Color"], refl_mul.inputs[0])
            refl_mul.inputs[1].default_value = props.ps2_reflection_strength

            env_mix = f_nodes.new("ShaderNodeMix")
            env_mix.data_type = "RGBA"
            env_mix.blend_type = "ADD"
            f_links.new(refl_mul.outputs["Value"], env_mix.inputs["Factor"])
            f_links.new(color_output, env_mix.inputs[6])
            f_links.new(env_ramp.outputs["Color"], env_mix.inputs[7])
            color_output = env_mix.outputs[2]

        if props.ps1_shadeless:
            f_emit = f_nodes.new("ShaderNodeEmission")
            f_links.new(color_output, f_emit.inputs["Color"])
            if has_alpha and props.preserve_alpha:
                f_transp = f_nodes.new("ShaderNodeBsdfTransparent")
                f_mix_s = f_nodes.new("ShaderNodeMixShader")
                f_links.new(f_tex.outputs["Alpha"], f_mix_s.inputs["Fac"])
                f_links.new(f_transp.outputs["BSDF"], f_mix_s.inputs[1])
                f_links.new(f_emit.outputs["Emission"], f_mix_s.inputs[2])
                f_links.new(f_mix_s.outputs["Shader"], f_out.inputs["Surface"])
            else:
                f_links.new(f_emit.outputs["Emission"], f_out.inputs["Surface"])
        else:
            f_bsdf = f_nodes.new("ShaderNodeBsdfPrincipled")
            if props.ps2_matte_shader:
                if "Roughness" in f_bsdf.inputs:
                    f_bsdf.inputs["Roughness"].default_value = 0.9
                if "Specular IOR Level" in f_bsdf.inputs:
                    f_bsdf.inputs["Specular IOR Level"].default_value = 0.15
            f_links.new(color_output, f_bsdf.inputs["Base Color"])
            if has_alpha and props.preserve_alpha and "Alpha" in f_bsdf.inputs:
                f_links.new(f_tex.outputs["Alpha"], f_bsdf.inputs["Alpha"])
            if norm_image is not None and props.preserve_normals and "Normal" in f_bsdf.inputs:
                n_tex = f_nodes.new("ShaderNodeTexImage")
                n_tex.image = norm_image
                n_tex.interpolation = props.filter_mode
                if hasattr(n_tex.image, "colorspace_settings"):
                    n_tex.image.colorspace_settings.name = "Non-Color"
                n_map = f_nodes.new("ShaderNodeNormalMap")
                f_links.new(f_uv.outputs["UV"], n_tex.inputs["Vector"])
                f_links.new(n_tex.outputs["Color"], n_map.inputs["Color"])
                f_links.new(n_map.outputs["Normal"], f_bsdf.inputs["Normal"])
            f_links.new(f_bsdf.outputs["BSDF"], f_out.inputs["Surface"])

        if hasattr(final_mat, "blend_method") and has_alpha and props.preserve_alpha:
            final_mat.blend_method = "BLEND"

        return final_mat

    def _make_solid_emit_mat(self, name, color_rgba, target_img):
        bm = bpy.data.materials.new(name=name)
        bm.use_nodes = True
        nodes = bm.node_tree.nodes
        links = bm.node_tree.links
        nodes.clear()
        out_n = nodes.new("ShaderNodeOutputMaterial")
        emit_n = nodes.new("ShaderNodeEmission")
        emit_n.inputs["Color"].default_value = color_rgba
        img_n = nodes.new("ShaderNodeTexImage")
        img_n.image = target_img
        img_n.select = True
        nodes.active = img_n
        links.new(emit_n.outputs["Emission"], out_n.inputs["Surface"])
        return bm

    def _socket_to_color_output(self, nodes, links, sock):
        """Return an RGBA socket representing the value of a node input socket."""
        if sock is None:
            return None
        if sock.is_linked:
            return sock.links[0].from_socket
        rgb_n = nodes.new("ShaderNodeRGB")
        val = sock.default_value
        if hasattr(val, "__len__") and len(val) >= 3:
            rgb_n.outputs[0].default_value = (val[0], val[1], val[2], val[3] if len(val) > 3 else 1.0)
        else:
            f = float(val)
            rgb_n.outputs[0].default_value = (f, f, f, 1.0)
        return rgb_n.outputs[0]

    def _extract_shader_albedo_output(self, nodes, links, shader_sock, depth=0):
        """Trace a Shader socket to an RGBA color output for lossless EMIT baking."""
        if depth > 16 or shader_sock is None or not shader_sock.is_linked:
            return None
        src_node = shader_sock.links[0].from_node
        nt = src_node.type

        if nt == "BSDF_TRANSPARENT":
            return None

        if nt == "BSDF_PRINCIPLED":
            base_out = self._socket_to_color_output(nodes, links, src_node.inputs.get("Base Color"))
            emit_str_in = src_node.inputs.get("Emission Strength")
            emit_col_in = src_node.inputs.get("Emission Color") or src_node.inputs.get("Emission")
            has_emit = emit_col_in is not None and emit_str_in is not None and (
                emit_str_in.is_linked or emit_str_in.default_value > 0.001
            )
            if has_emit:
                emit_out = self._socket_to_color_output(nodes, links, emit_col_in)
                if emit_out is not None and base_out is not None:
                    add_mix = nodes.new("ShaderNodeMix")
                    add_mix.data_type = "RGBA"
                    add_mix.blend_type = "ADD"
                    add_mix.clamp_factor = True
                    if emit_str_in.is_linked:
                        links.new(emit_str_in.links[0].from_socket, add_mix.inputs["Factor"])
                    else:
                        add_mix.inputs["Factor"].default_value = min(1.0, max(0.0, emit_str_in.default_value))
                    links.new(base_out, add_mix.inputs[6])
                    links.new(emit_out, add_mix.inputs[7])
                    return add_mix.outputs[2]
            return base_out

        if nt in ("BSDF_DIFFUSE", "BSDF_GLOSSY", "BSDF_GLASS", "BSDF_TRANSLUCENT", "BSDF_REFRACTION", "EMISSION"):
            return self._socket_to_color_output(nodes, links, src_node.inputs.get("Color"))

        if nt == "MIX_SHADER":
            c1 = self._extract_shader_albedo_output(nodes, links, src_node.inputs[1], depth + 1)
            c2 = self._extract_shader_albedo_output(nodes, links, src_node.inputs[2], depth + 1)
            if c1 is None and c2 is None:
                return None
            if c1 is None:
                return c2
            if c2 is None:
                return c1
            mix = nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.clamp_factor = True
            fac_in = src_node.inputs.get("Fac")
            if fac_in is not None:
                if fac_in.is_linked:
                    links.new(fac_in.links[0].from_socket, mix.inputs["Factor"])
                else:
                    mix.inputs["Factor"].default_value = fac_in.default_value
            links.new(c1, mix.inputs[6])
            links.new(c2, mix.inputs[7])
            return mix.outputs[2]

        if nt == "ADD_SHADER":
            c1 = self._extract_shader_albedo_output(nodes, links, src_node.inputs[0], depth + 1)
            c2 = self._extract_shader_albedo_output(nodes, links, src_node.inputs[1], depth + 1)
            if c1 is None:
                return c2
            if c2 is None:
                return c1
            mix = nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "ADD"
            mix.inputs["Factor"].default_value = 1.0
            links.new(c1, mix.inputs[6])
            links.new(c2, mix.inputs[7])
            return mix.outputs[2]

        return None

    def _extract_shader_alpha_output(self, nodes, links, shader_sock, glass_opacity, depth=0):
        """Trace a Shader socket to a scalar opacity (0..1) socket for textured alpha baking."""
        if depth > 16 or shader_sock is None or not shader_sock.is_linked:
            return None
        src_node = shader_sock.links[0].from_node
        nt = src_node.type

        if nt == "BSDF_TRANSPARENT":
            val_n = nodes.new("ShaderNodeValue")
            val_n.outputs[0].default_value = 0.0
            return val_n.outputs[0]

        if nt in ("BSDF_GLASS", "BSDF_REFRACTION"):
            val_n = nodes.new("ShaderNodeValue")
            val_n.outputs[0].default_value = glass_opacity
            return val_n.outputs[0]

        if nt == "BSDF_PRINCIPLED":
            alpha_in = src_node.inputs.get("Alpha")
            if alpha_in is not None and alpha_in.is_linked:
                return alpha_in.links[0].from_socket
            return None

        if nt == "MIX_SHADER":
            a1 = self._extract_shader_alpha_output(nodes, links, src_node.inputs[1], glass_opacity, depth + 1)
            a2 = self._extract_shader_alpha_output(nodes, links, src_node.inputs[2], glass_opacity, depth + 1)
            if a1 is None and a2 is None:
                return None
            if a1 is None:
                a1_n = nodes.new("ShaderNodeValue")
                a1_n.outputs[0].default_value = 1.0
                a1 = a1_n.outputs[0]
            if a2 is None:
                a2_n = nodes.new("ShaderNodeValue")
                a2_n.outputs[0].default_value = 1.0
                a2 = a2_n.outputs[0]
            mix = nodes.new("ShaderNodeMix")
            mix.data_type = "FLOAT"
            mix.clamp_factor = True
            fac_in = src_node.inputs.get("Fac")
            if fac_in is not None:
                if fac_in.is_linked:
                    links.new(fac_in.links[0].from_socket, mix.inputs["Factor"])
                else:
                    mix.inputs["Factor"].default_value = fac_in.default_value
            links.new(a1, mix.inputs[2])
            links.new(a2, mix.inputs[3])
            return mix.outputs[0]

        return None

    def _make_albedo_bake_material(self, mat, target_img):
        """Create a temporary copy of mat wired to bake true surface color via EMIT (or DIFFUSE fallback)."""
        if mat is None:
            return self._make_solid_emit_mat("__MOF_Empty_Bake__", (0.8, 0.8, 0.8, 1.0), target_img), "EMIT"

        bm = mat.copy()
        bm.name = f"__MOF_Albedo_{mat.name[:32]}"
        if not bm.use_nodes or not bm.node_tree:
            col = tuple(bm.diffuse_color)
            bpy.data.materials.remove(bm)
            return self._make_solid_emit_mat("__MOF_Simple_Bake__", col, target_img), "EMIT"

        nodes = bm.node_tree.nodes
        links = bm.node_tree.links
        out_node = next((n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if out_node is None:
            out_node = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)

        color_out = None
        if out_node is not None and "Surface" in out_node.inputs:
            color_out = self._extract_shader_albedo_output(nodes, links, out_node.inputs["Surface"])

        if color_out is not None:
            emit_n = nodes.new("ShaderNodeEmission")
            links.new(color_out, emit_n.inputs["Color"])
            links.new(emit_n.outputs["Emission"], out_node.inputs["Surface"])
            bake_mode = "EMIT"
        else:
            # Fallback for custom shader node groups: zero Metallic so DIFFUSE color still bakes
            for n in nodes:
                if n.type == "BSDF_PRINCIPLED" and "Metallic" in n.inputs:
                    if not n.inputs["Metallic"].is_linked:
                        n.inputs["Metallic"].default_value = 0.0
            bake_mode = "DIFFUSE"

        for n in nodes:
            n.select = False
        img_n = nodes.new("ShaderNodeTexImage")
        img_n.image = target_img
        img_n.select = True
        nodes.active = img_n
        return bm, bake_mode

    def _restore_obj_materials(self, saved_obj_slots):
        for o, slot_specs in saved_obj_slots.items():
            o.data.materials.clear()
            for _ in slot_specs:
                o.data.materials.append(None)
            for idx, (link_type, mat) in enumerate(slot_specs):
                slot = o.material_slots[idx]
                slot.link = link_type
                slot.material = mat

    def _bake_scalar_pass(self, context, scene, objs, target_img, value_fn, glass_opacity=0.35, use_textured_alpha=False):
        """Bake a per-material scalar (0..1) or textured alpha via 1-sample EMIT into target_img."""
        temp_mats = []
        mat_cache = {}
        for idx, o in enumerate(objs):
            mesh = o.data
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            context.view_layer.objects.active = o
            scene.render.bake.use_clear = (idx == 0)

            orig_slots = [slot.material for slot in o.material_slots]
            if not orig_slots:
                bm = self._make_solid_emit_mat("__Scalar_Bake__", (1.0, 1.0, 1.0, 1.0), target_img)
                mesh.materials.append(bm)
                temp_mats.append(bm)
            else:
                for slot_i, mat in enumerate(orig_slots):
                    if mat not in mat_cache:
                        bm = None
                        if use_textured_alpha and mat is not None and mat.use_nodes and mat.node_tree:
                            copy_m = mat.copy()
                            nodes = copy_m.node_tree.nodes
                            links = copy_m.node_tree.links
                            out_n = next((n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) or next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
                            alpha_out = self._extract_shader_alpha_output(nodes, links, out_n.inputs.get("Surface") if out_n else None, glass_opacity)
                            if alpha_out is not None and out_n is not None:
                                emit_n = nodes.new("ShaderNodeEmission")
                                links.new(alpha_out, emit_n.inputs["Color"])
                                links.new(emit_n.outputs["Emission"], out_n.inputs["Surface"])
                                for n in nodes:
                                    n.select = False
                                img_n = nodes.new("ShaderNodeTexImage")
                                img_n.image = target_img
                                img_n.select = True
                                nodes.active = img_n
                                bm = copy_m
                            else:
                                bpy.data.materials.remove(copy_m)
                        if bm is None:
                            val = value_fn(mat)
                            bm = self._make_solid_emit_mat("__Scalar_Bake__", (val, val, val, 1.0), target_img)
                        mat_cache[mat] = bm
                        temp_mats.append(bm)
                    o.material_slots[slot_i].material = mat_cache[mat]

            bpy.ops.object.bake(type="EMIT")

        return temp_mats

    def _bake_group(self, context, props, objs):
        scene = context.scene
        size = int(props.texture_size)
        objs = [o for o in objs if o.type == "MESH" and len(o.data.polygons) > 0]
        if not objs:
            self.report({"ERROR"}, "Selected mesh(es) have no faces to bake")
            return False, False

        # Ensure single-user mesh datablocks when multiple objects share the same mesh data
        # so per-object material/UV changes never clobber sibling objects mid-bake.
        seen_data = set()
        for o in objs:
            if o.data in seen_data:
                o.data = o.data.copy()
            seen_data.add(o.data)

        saved_visibility = {o: (o.hide_viewport, o.hide_render, o.hide_get()) for o in objs}
        for o in objs:
            o.hide_viewport = False
            o.hide_render = False
            o.hide_set(False)

        # Capture original active_render UV names BEFORE unwrapping so source textures
        # sample the original UVs instead of the newly generated Baked_UV!
        orig_uv_names = {}
        for o in objs:
            uvs = o.data.uv_layers
            orig_uv = next((u for u in uvs if u.active_render), None) or uvs.active
            orig_uv_names[o] = orig_uv.name if orig_uv is not None else None

        if props.recalc_normals:
            bpy.ops.object.select_all(action="DESELECT")
            for o in objs:
                o.select_set(True)
            context.view_layer.objects.active = objs[0]
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.normals_make_consistent(inside=False)
            bpy.ops.object.mode_set(mode="OBJECT")

        uv_name = objs[0].data.uv_layers.active.name if (props.overwrite_uv and objs[0].data.uv_layers.active) else "Baked_UV"

        used_mof = self._unwrap_group(context, props, objs, uv_name)

        baked_uv_names = {}
        for o in objs:
            mesh = o.data
            uv_layer = mesh.uv_layers.get(uv_name) or mesh.uv_layers.active
            if uv_layer is None:
                self.report({"ERROR"}, f"No UV layer found on '{o.name}' after unwrapping")
                return False, used_mof
            baked_uv_names[o] = uv_layer.name
            # Set Baked_UV as active (bake target), while keeping orig_uv as active_render (source texture sampling)
            mesh.uv_layers.active = uv_layer
            orig_name = orig_uv_names.get(o)
            if orig_name and orig_name != uv_layer.name and orig_name in mesh.uv_layers:
                mesh.uv_layers[orig_name].active_render = True
                uv_layer.active_render = False
            else:
                uv_layer.active_render = True
            if props.snap_uvs:
                snap_uvs_to_texel_grid(mesh, uv_layer, size)
            if props.ps1_flat_shading and len(mesh.polygons) > 0:
                mesh.polygons.foreach_set("use_smooth", [False] * len(mesh.polygons))
                mesh.update()

        img_base = objs[0].name if len(objs) == 1 else f"{objs[0].name}_Atlas"
        img_name = f"{img_base}_Sheet_{size}"
        existing_img = bpy.data.images.get(img_name)
        if existing_img:
            bpy.data.images.remove(existing_img)

        tex_image = bpy.data.images.new(
            name=img_name,
            width=size,
            height=size,
            alpha=props.preserve_alpha,
        )

        # Detect if any material has transparency, reflectivity, or normals before baking
        saved_obj_slots = {o: [(slot.link, slot.material) for slot in o.material_slots] for o in objs}
        any_alpha = False
        any_refl = False
        any_norm = False
        for slot_specs in saved_obj_slots.values():
            for _, m in slot_specs:
                op, rf = extract_material_alpha_and_refl(m, props.ps2_glass_opacity)
                if op < 0.99:
                    any_alpha = True
                if rf > 0.05:
                    any_refl = True
                if material_has_normal_map(m):
                    any_norm = True

        bake_cfg = scene.render.bake
        saved_engine = scene.render.engine
        saved_samples = scene.cycles.samples if hasattr(scene, "cycles") else 1
        saved_margin = bake_cfg.margin
        saved_use_clear = bake_cfg.use_clear
        saved_pass_direct = bake_cfg.use_pass_direct
        saved_pass_indirect = bake_cfg.use_pass_indirect
        saved_pass_color = bake_cfg.use_pass_color
        saved_pass_diffuse = bake_cfg.use_pass_diffuse
        saved_sel_to_active = bake_cfg.use_selected_to_active
        saved_target = bake_cfg.target
        saved_use_cage = bake_cfg.use_cage
        saved_use_multires = bake_cfg.use_multires
        saved_use_lores = bake_cfg.use_lores_mesh
        saved_split_mats = bake_cfg.use_split_materials
        saved_normal_space = bake_cfg.normal_space
        saved_normal_r = bake_cfg.normal_r
        saved_normal_g = bake_cfg.normal_g
        saved_normal_b = bake_cfg.normal_b

        bake_mats = []
        alpha_img = None
        refl_img = None
        norm_img = None

        try:
            scene.render.engine = "CYCLES"
            scene.cycles.samples = 1
            bake_cfg.margin = props.bake_margin
            bake_cfg.use_selected_to_active = False
            bake_cfg.target = "IMAGE_TEXTURES"
            bake_cfg.use_cage = False
            bake_cfg.use_multires = False
            bake_cfg.use_lores_mesh = False
            bake_cfg.use_split_materials = False
            bake_cfg.use_pass_diffuse = True

            # Pass 1: Bake Albedo / Color (using duplicated temp materials so originals stay untouched)
            albedo_cache = {}
            for idx, o in enumerate(objs):
                mesh = o.data
                has_mats = any(slot.material is not None for slot in o.material_slots)
                use_materials = (
                    True if props.source_mode == "MATERIALS"
                    else False if props.source_mode == "VCOL"
                    else has_mats
                )

                bpy.ops.object.select_all(action="DESELECT")
                o.select_set(True)
                context.view_layer.objects.active = o
                bake_cfg.use_clear = (idx == 0)

                if use_materials:
                    slot_specs = saved_obj_slots[o]
                    if not slot_specs:
                        bm = self._make_solid_emit_mat("__MOF_Empty_Bake__", (0.8, 0.8, 0.8, 1.0), tex_image)
                        mesh.materials.append(bm)
                        bake_mats.append(bm)
                        bpy.ops.object.bake(type="EMIT")
                    else:
                        uses_diffuse_fallback = False
                        for slot_i, (_, mat) in enumerate(slot_specs):
                            if mat not in albedo_cache:
                                bm, bmode = self._make_albedo_bake_material(mat, tex_image)
                                albedo_cache[mat] = (bm, bmode)
                                bake_mats.append(bm)
                            bm, bmode = albedo_cache[mat]
                            if bmode == "DIFFUSE":
                                uses_diffuse_fallback = True
                            o.material_slots[slot_i].material = bm

                        if uses_diffuse_fallback:
                            bake_cfg.use_pass_direct = False
                            bake_cfg.use_pass_indirect = False
                            bake_cfg.use_pass_color = True
                            bpy.ops.object.bake(type="DIFFUSE")
                        else:
                            bpy.ops.object.bake(type="EMIT")
                else:
                    if not mesh.color_attributes:
                        raise RuntimeError(f"'{o.name}' has no Color Attributes to bake")
                    color_attr = mesh.color_attributes.active_color or mesh.color_attributes[0]
                    bake_mat = bpy.data.materials.new(name="__VCol_Bake_Temp__")
                    bake_mat.use_nodes = True
                    nodes = bake_mat.node_tree.nodes
                    links = bake_mat.node_tree.links
                    nodes.clear()

                    out_node = nodes.new("ShaderNodeOutputMaterial")
                    emit_node = nodes.new("ShaderNodeEmission")
                    attr_node = nodes.new("ShaderNodeAttribute")
                    img_node = nodes.new("ShaderNodeTexImage")

                    attr_node.attribute_name = color_attr.name
                    img_node.image = tex_image

                    links.new(attr_node.outputs["Color"], emit_node.inputs["Color"])
                    links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

                    for n in nodes:
                        n.select = False
                    img_node.select = True
                    nodes.active = img_node

                    if not o.material_slots:
                        mesh.materials.append(bake_mat)
                    else:
                        for slot in o.material_slots:
                            slot.material = bake_mat
                    bake_mats.append(bake_mat)

                    bpy.ops.object.bake(type="EMIT")

            # Restore original materials before scalar / normal passes
            self._restore_obj_materials(saved_obj_slots)

            # Pass 2: Bake Alpha into tex_image.alpha if needed
            if props.preserve_alpha and any_alpha:
                alpha_img = bpy.data.images.new(name="__MOF_Temp_Alpha__", width=size, height=size, alpha=False)
                bake_mats.extend(
                    self._bake_scalar_pass(
                        context, scene, objs, alpha_img,
                        lambda m: extract_material_alpha_and_refl(m, props.ps2_glass_opacity)[0],
                        glass_opacity=props.ps2_glass_opacity,
                        use_textured_alpha=True,
                    )
                )
                # Copy baked opacity into tex_image alpha channel
                rgba = np.array(tex_image.pixels[:], dtype=np.float32).reshape((-1, 4))
                a_px = np.array(alpha_img.pixels[:], dtype=np.float32).reshape((-1, 4))
                rgba[:, 3] = np.clip(a_px[:, 0], 0.0, 1.0)
                tex_image.pixels.foreach_set(rgba.ravel())
                tex_image.update()
                bpy.data.images.remove(alpha_img)
                alpha_img = None

                self._restore_obj_materials(saved_obj_slots)

            # Pass 3: Bake PS2 Env-Map Reflectivity Mask if needed
            if props.ps2_env_reflection and any_refl:
                refl_name = f"{img_base}_Refl_{size}"
                old_refl = bpy.data.images.get(refl_name)
                if old_refl:
                    bpy.data.images.remove(old_refl)
                refl_img = bpy.data.images.new(name=refl_name, width=size, height=size, alpha=False)
                bake_mats.extend(
                    self._bake_scalar_pass(
                        context, scene, objs, refl_img,
                        lambda m: extract_material_alpha_and_refl(m, props.ps2_glass_opacity)[1],
                    )
                )
                self._restore_obj_materials(saved_obj_slots)

            # Pass 4: Bake Tangent-Space Normal Map if materials use normals/bump
            if props.preserve_normals and any_norm:
                norm_name = f"{img_base}_Norm_{size}"
                old_norm = bpy.data.images.get(norm_name)
                if old_norm:
                    bpy.data.images.remove(old_norm)
                norm_img = bpy.data.images.new(name=norm_name, width=size, height=size, alpha=False)
                if hasattr(norm_img, "colorspace_settings"):
                    norm_img.colorspace_settings.name = "Non-Color"

                bake_cfg.normal_space = "TANGENT"
                bake_cfg.normal_r = "POS_X"
                bake_cfg.normal_g = "POS_Y"
                bake_cfg.normal_b = "POS_Z"

                norm_cache = {}
                for idx, o in enumerate(objs):
                    bpy.ops.object.select_all(action="DESELECT")
                    o.select_set(True)
                    context.view_layer.objects.active = o
                    bake_cfg.use_clear = (idx == 0)
                    for slot_i, (_, mat) in enumerate(saved_obj_slots[o]):
                        if mat not in norm_cache:
                            if mat is None:
                                nm = bpy.data.materials.new(name="__MOF_Norm_Flat__")
                                nm.use_nodes = True
                            else:
                                nm = mat.copy()
                                nm.name = f"__MOF_Norm_{mat.name[:32]}"
                                if not nm.use_nodes:
                                    nm.use_nodes = True
                            nodes = nm.node_tree.nodes
                            for n in nodes:
                                n.select = False
                            img_node = nodes.new("ShaderNodeTexImage")
                            img_node.image = norm_img
                            img_node.select = True
                            nodes.active = img_node
                            norm_cache[mat] = nm
                            bake_mats.append(nm)
                        o.material_slots[slot_i].material = norm_cache[mat]
                    bpy.ops.object.bake(type="NORMAL")

                self._restore_obj_materials(saved_obj_slots)

        except Exception as e:
            self.report({"ERROR"}, f"Bake failed: {e}")
            self._restore_obj_materials(saved_obj_slots)
            return False, used_mof
        finally:
            for bm in bake_mats:
                try:
                    bpy.data.materials.remove(bm)
                except Exception:
                    pass
            if alpha_img is not None:
                try:
                    bpy.data.images.remove(alpha_img)
                except Exception:
                    pass
            scene.render.engine = saved_engine
            if hasattr(scene, "cycles"):
                scene.cycles.samples = saved_samples
            bake_cfg.margin = saved_margin
            bake_cfg.use_clear = saved_use_clear
            bake_cfg.use_pass_direct = saved_pass_direct
            bake_cfg.use_pass_indirect = saved_pass_indirect
            bake_cfg.use_pass_color = saved_pass_color
            bake_cfg.use_pass_diffuse = saved_pass_diffuse
            bake_cfg.use_selected_to_active = saved_sel_to_active
            bake_cfg.target = saved_target
            bake_cfg.use_cage = saved_use_cage
            bake_cfg.use_multires = saved_use_multires
            bake_cfg.use_lores_mesh = saved_use_lores
            bake_cfg.use_split_materials = saved_split_mats
            bake_cfg.normal_space = saved_normal_space
            bake_cfg.normal_r = saved_normal_r
            bake_cfg.normal_g = saved_normal_g
            bake_cfg.normal_b = saved_normal_b
            for o, (hv, hr, hg) in saved_visibility.items():
                try:
                    o.hide_viewport = hv
                    o.hide_render = hr
                    o.hide_set(hg)
                except Exception:
                    pass

        # Activate Baked_UV as active_render now that baking is complete
        for o in objs:
            b_uv = o.data.uv_layers.get(baked_uv_names[o])
            if b_uv is not None:
                o.data.uv_layers.active = b_uv
                b_uv.active_render = True

        apply_ps2_quantization(tex_image, props.ps2_format, props.use_dithering)

        if props.pack_image:
            tex_image.pack()
            if refl_img is not None:
                refl_img.pack()
            if norm_img is not None:
                norm_img.pack()

        final_mat = self._build_final_material(
            f"{img_base}_Retro_Mat",
            tex_image,
            refl_img,
            norm_img,
            uv_name,
            props,
            any_alpha,
            any_refl,
        )
        for o in objs:
            o.data.materials.clear()
            o.data.materials.append(final_mat)

        return True, used_mof

    def execute(self, context):
        props = context.scene.mof_emotion_props
        objs = get_target_meshes(context)
        if not objs:
            self.report({"ERROR"}, "No mesh objects selected")
            return {"CANCELLED"}

        previous_mode = context.active_object.mode if context.active_object else "OBJECT"
        if previous_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        used_mof = False
        if props.shared_sheet or len(objs) == 1:
            ok, used_mof = self._bake_group(context, props, objs)
            if not ok:
                return {"CANCELLED"}
        else:
            for o in objs:
                ok, mof_flag = self._bake_group(context, props, [o])
                used_mof = used_mof or mof_flag
                if not ok:
                    return {"CANCELLED"}

        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        context.view_layer.objects.active = objs[0]

        if previous_mode != "OBJECT":
            bpy.ops.object.mode_set(mode=previous_mode)

        method_label = "MOF" if used_mof else props.unwrap_method
        self.report(
            {"INFO"},
            f"Baked {len(objs)} mesh(es) at {props.texture_size}x{props.texture_size} {props.ps2_format} ({method_label})",
        )
        return {"FINISHED"}


class OBJECT_OT_mof_emotion_downscale(Operator):
    bl_idname = "object.mof_emotion_downscale_textures"
    bl_label = "Downscale & Replace Textures"
    bl_description = "Downscale all image textures on selected mesh(es) to retro resolution and replace them in materials"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        objs = get_target_meshes(context)
        if not objs:
            cls.poll_message_set("Select at least one mesh object")
            return False
        for obj in objs:
            for slot in obj.material_slots:
                mat = slot.material
                if mat and mat.use_nodes:
                    for node in mat.node_tree.nodes:
                        if node.type == "TEX_IMAGE" and node.image is not None:
                            return True
        cls.poll_message_set("No image textures found in selected object materials")
        return False

    def execute(self, context):
        props = context.scene.mof_emotion_props
        max_res = int(props.downscale_max_res)
        objs = get_target_meshes(context)

        replaced_map = {}
        nodes_updated = 0

        for obj in objs:
            for slot in obj.material_slots:
                mat = slot.material
                if not mat or not mat.use_nodes:
                    continue
                for node in mat.node_tree.nodes:
                    if node.type != "TEX_IMAGE" or node.image is None:
                        continue

                    orig_img = node.image
                    if orig_img in replaced_map:
                        node.image = replaced_map[orig_img]
                        node.interpolation = props.filter_mode
                        nodes_updated += 1
                        continue

                    w, h = orig_img.size
                    if w <= 0 or h <= 0:
                        continue

                    if props.downscale_force_square:
                        new_w, new_h = max_res, max_res
                    else:
                        if max(w, h) <= max_res:
                            new_w, new_h = w, h
                        elif w >= h:
                            new_w = max_res
                            new_h = max(1, int(round(h * (max_res / float(w)))))
                        else:
                            new_h = max_res
                            new_w = max(1, int(round(w * (max_res / float(h)))))

                    new_name = f"{orig_img.name}_Retro_{new_w}x{new_h}"
                    existing = bpy.data.images.get(new_name)
                    if existing:
                        bpy.data.images.remove(existing)

                    new_img = orig_img.copy()
                    new_img.name = new_name
                    _ = len(new_img.pixels)
                    if (new_w, new_h) != (w, h):
                        new_img.scale(new_w, new_h)

                    is_non_color = hasattr(orig_img, "colorspace_settings") and orig_img.colorspace_settings.name == "Non-Color"
                    if props.downscale_apply_ps2 and not is_non_color:
                        apply_ps2_quantization(new_img, props.ps2_format, props.use_dithering)

                    if props.pack_image:
                        new_img.pack()

                    replaced_map[orig_img] = new_img
                    node.image = new_img
                    node.interpolation = props.filter_mode
                    nodes_updated += 1

        if nodes_updated == 0:
            self.report({"WARNING"}, "No image texture nodes were updated")
            return {"CANCELLED"}

        self.report(
            {"INFO"},
            f"Downscaled {len(replaced_map)} texture(s) across {len(objs)} mesh(es) (max {max_res}px)",
        )
        return {"FINISHED"}


class VIEW3D_PT_mof_emotion(Panel):
    bl_label = "MOF-Emotion"
    bl_idname = "VIEW3D_PT_mof_emotion"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MOF-Emotion"

    def draw(self, context):
        layout = self.layout
        props = context.scene.mof_emotion_props
        objs = get_target_meshes(context)

        # Custom Logo
        pcoll = preview_collections.get("main")
        if pcoll and "logo" in pcoll:
            row = layout.row()
            row.alignment = "CENTER"
            row.template_icon(icon_value=pcoll["logo"].icon_id, scale=11.0)

        if objs:
            mat_count = sum(1 for o in objs for s in o.material_slots if s.material is not None)
            vcol_count = sum(len(o.data.color_attributes) for o in objs)
            layout.label(
                text=f"Selected: {len(objs)} Mesh(es), {mat_count} Mat(s), {vcol_count} VCol(s)",
                icon="OBJECT_DATA",
            )
        else:
            layout.label(text="Select one or more Mesh objects", icon="INFO")

        if props.unwrap_method == "MOF":
            if is_mof_available(context):
                layout.label(text="MOF Addon: Detected", icon="CHECKMARK")
            else:
                layout.label(text="MOF Addon: Not found (will use Smart UV)", icon="INFO")

        # Era Quick Presets + Welcome/Disclaimer button
        row = layout.row(align=True)
        row.operator(OBJECT_OT_mof_emotion_preset.bl_idname, text="PS1 Preset").era = "PS1"
        row.operator(OBJECT_OT_mof_emotion_preset.bl_idname, text="PS2 Preset").era = "PS2"
        row.operator(OBJECT_OT_mof_emotion_disclaimer.bl_idname, text="", icon="INFO")

        box = layout.box()
        box.label(text="Texture & Color Settings", icon="IMAGE_DATA")
        box.prop(props, "source_mode")
        box.prop(props, "texture_size")
        box.prop(props, "ps2_format")
        if props.ps2_format != "RGBA8":
            box.prop(props, "use_dithering")
        box.prop(props, "filter_mode")
        box.prop(props, "ps2_matte_shader")
        box.prop(props, "preserve_alpha")
        if props.preserve_alpha:
            box.prop(props, "ps2_glass_opacity", slider=True)
        box.prop(props, "ps2_env_reflection")
        if props.ps2_env_reflection:
            box.prop(props, "ps2_reflection_strength", slider=True)
        box.prop(props, "preserve_normals")

        box2 = layout.box()
        box2.label(text="UV & Multi-Model Bake", icon="UV")
        if len(objs) > 1:
            box2.prop(props, "shared_sheet")
        box2.prop(props, "unwrap_method")
        if props.unwrap_method != "MOF" or len(objs) > 1:
            box2.prop(props, "island_margin")
        box2.prop(props, "bake_margin")
        box2.prop(props, "recalc_normals")
        box2.prop(props, "snap_uvs")
        box2.prop(props, "overwrite_uv")
        box2.prop(props, "pack_image")

        layout.operator(OBJECT_OT_mof_emotion_bake.bl_idname, icon="RENDER_STILL")

        box_light = layout.box()
        box_light.label(text="PS1 / PS2 Lighting System", icon="LIGHT_SUN")
        box_light.prop(props, "lighting_era")
        box_light.prop(props, "lighting_engine")
        box_light.prop(props, "lighting_key_energy")
        box_light.prop(props, "lighting_ambient")
        box_light.prop(props, "lighting_shadow_softness")
        box_light.prop(props, "lighting_standard_cm")
        box_light.prop(props, "lighting_ps2_bloom")
        box_light.prop(props, "lighting_fog_enable")
        if props.lighting_fog_enable:
            box_light.prop(props, "lighting_fog_color")
            box_light.prop(props, "lighting_fog_distance")
        row = box_light.row(align=True)
        row.operator(OBJECT_OT_mof_emotion_lighting.bl_idname, icon="OUTLINER_OB_LIGHT")
        row.operator(OBJECT_OT_mof_emotion_remove_lighting.bl_idname, text="", icon="TRASH")

        box_ren = layout.box()
        box_ren.label(text="Render & Aspect Ratio", icon="OUTPUT")
        box_ren.prop(props, "render_aspect_preset")
        box_ren.prop(props, "render_fps")
        box_ren.prop(props, "render_aa_samples")
        box_ren.prop(props, "render_filter_size")
        box_ren.prop(props, "render_screen_dither")
        box_ren.operator(OBJECT_OT_mof_emotion_render_settings.bl_idname, icon="SCENE")

        box_ps1 = layout.box()
        box_ps1.label(text="PS1 Retro Extras", icon="MOD_DECIM")
        box_ps1.prop(props, "ps1_flat_shading")
        box_ps1.prop(props, "ps1_shadeless")
        row = box_ps1.row(align=True)
        row.prop(props, "ps1_grid_size")
        row.operator(OBJECT_OT_mof_emotion_ps1_snap.bl_idname, text="Snap Verts")

        box3 = layout.box()
        box3.label(text="Downscale Existing Textures", icon="FULLSCREEN_EXIT")
        box3.prop(props, "downscale_max_res")
        box3.prop(props, "downscale_force_square")
        box3.prop(props, "downscale_apply_ps2")
        box3.operator(OBJECT_OT_mof_emotion_downscale.bl_idname, icon="IMAGE_RGB")


def _show_welcome_timer():
    try:
        addon = bpy.context.preferences.addons.get(__package__)
        if addon and getattr(addon.preferences, "show_welcome_popup", True):
            if hasattr(bpy.ops.object, "mof_emotion_disclaimer"):
                bpy.ops.object.mof_emotion_disclaimer("INVOKE_DEFAULT")
    except Exception:
        pass
    return None


classes = (
    MOFEmotionPreferences,
    MOFEmotionProperties,
    OBJECT_OT_mof_emotion_disclaimer,
    OBJECT_OT_mof_emotion_preset,
    OBJECT_OT_mof_emotion_lighting,
    OBJECT_OT_mof_emotion_remove_lighting,
    OBJECT_OT_mof_emotion_render_settings,
    OBJECT_OT_mof_emotion_ps1_snap,
    OBJECT_OT_mof_emotion_bake,
    OBJECT_OT_mof_emotion_downscale,
    VIEW3D_PT_mof_emotion,
)


def register():
    pcoll = bpy.utils.previews.new()
    logo_path = os.path.join(os.path.dirname(__file__), "logo.png")
    if os.path.exists(logo_path):
        pcoll.load("logo", logo_path, "IMAGE")
    preview_collections["main"] = pcoll

    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mof_emotion_props = PointerProperty(type=MOFEmotionProperties)

    if not bpy.app.background:
        bpy.app.timers.register(_show_welcome_timer, first_interval=0.4)


def unregister():
    if bpy.app.timers.is_registered(_show_welcome_timer):
        bpy.app.timers.unregister(_show_welcome_timer)

    for pcoll in preview_collections.values():
        bpy.utils.previews.remove(pcoll)
    preview_collections.clear()

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.mof_emotion_props


if __name__ == "__main__":
    register()
