/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

/*
  creative effects: a multi-axis optical filter in the spirit of selective
  focus lenses.

  1. a blur amount r(x,y) in [0, 1] is built per pixel from the distance to a
     sweet spot (or a slice), and from luminance, local detail, saturation and
     hue proximity
  2. the map is smoothed with a gaussian
  3. a variable-radius kernel (disc, linear, radial zoom or tangential swirl)
     gathers the image, optionally weighting neighbors by their own radius so
     that blurry highlights spill onto sharp surroundings (scatter-as-gather),
     with radial chromatic aberration and a vignette

  All lengths are fractions of the image's short side, so the preview and the
  export match. Constants inherited from the prototype are expressed in
  "reference pixels": pixels of the same image scaled to a short side of
  REF_SHORT_SIDE.
*/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif
#include "bauhaus/bauhaus.h"
#include "common/color_picker.h"
#include "common/colorspaces_inline_conversions.h"
#include "common/darktable.h"
#include "common/gaussian.h"
#include "common/iop_profile.h"
#include "common/math.h"
#include "common/opencl.h"
#include "control/control.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/tiling.h"
#include "dtgtk/gradientslider.h"
#include "dtgtk/paint.h"
#include "dtgtk/togglebutton.h"
#include "gui/accelerators.h"
#include "gui/color_picker_proxy.h"
#include "gui/draw.h"
#include "gui/gtk.h"
#include "gui/presets.h"
#include "iop/iop_api.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

DT_MODULE_INTROSPECTION(1, dt_iop_creativeeffects_params_t)

#define REF_SHORT_SIDE 680.0f
#define DISC_BASE_SAMPLES 48
#define DISC_MAX_SAMPLES 128
#define LINE_BASE_SAMPLES 20
#define LINE_MAX_SAMPLES 64
#define MAX_LEVELS 10
#define GOLDEN_ANGLE 2.39996323f
// the largest glass displacement and the grain's cell size, in short sides
#define GLASS_REACH 0.03f
#define GRAIN_SIZE (1.0f / 1500.0f)

typedef enum dt_iop_creativeeffects_shape_t
{
  DT_CFX_SHAPE_SPOT = 0,  // $DESCRIPTION: "sweet spot"
  DT_CFX_SHAPE_SLICE = 1, // $DESCRIPTION: "slice"
} dt_iop_creativeeffects_shape_t;

typedef enum dt_iop_creativeeffects_combine_t
{
  DT_CFX_COMBINE_ADD = 0,      // $DESCRIPTION: "additive"
  DT_CFX_COMBINE_MULTIPLY = 1, // $DESCRIPTION: "multiplicative"
} dt_iop_creativeeffects_combine_t;

typedef enum dt_iop_creativeeffects_kernel_t
{
  DT_CFX_KERNEL_DISC = 0,   // $DESCRIPTION: "disc"
  DT_CFX_KERNEL_LINEAR = 1, // $DESCRIPTION: "linear motion"
  DT_CFX_KERNEL_ZOOM = 2,   // $DESCRIPTION: "radial zoom"
  DT_CFX_KERNEL_SWIRL = 3,  // $DESCRIPTION: "tangential swirl"
  DT_CFX_KERNEL_FLOW = 4,   // $DESCRIPTION: "edge flow"
} dt_iop_creativeeffects_kernel_t;

typedef enum dt_iop_creativeeffects_area_t
{
  DT_CFX_AREA_ALL = 0,     // $DESCRIPTION: "whole image"
  DT_CFX_AREA_BLURRED = 1, // $DESCRIPTION: "blurred areas"
} dt_iop_creativeeffects_area_t;

typedef enum dt_iop_creativeeffects_fabric_t
{
  DT_CFX_FABRIC_CANVAS = 0, // $DESCRIPTION: "canvas"
  DT_CFX_FABRIC_LINEN = 1,  // $DESCRIPTION: "linen"
  DT_CFX_FABRIC_BURLAP = 2, // $DESCRIPTION: "burlap"
  DT_CFX_FABRIC_TWILL = 3,  // $DESCRIPTION: "twill"
  DT_CFX_FABRIC_BASKET = 4, // $DESCRIPTION: "basket weave"
  DT_CFX_FABRIC_VELVET = 5, // $DESCRIPTION: "crushed velvet"
} dt_iop_creativeeffects_fabric_t;

typedef struct dt_iop_creativeeffects_params_t
{
  // focus
  dt_iop_creativeeffects_shape_t shape; // $DEFAULT: DT_CFX_SHAPE_SPOT $DESCRIPTION: "focus shape"
  float center_x;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "center x"
  float center_y;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "center y"
  float spatial_weight; // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "position weight"
  gboolean spatial_invert; // $DEFAULT: FALSE $DESCRIPTION: "invert position"
  float sweet_size;     // $MIN: 0.0 $MAX: 0.8 $DEFAULT: 0.18 $DESCRIPTION: "sharp zone size"
  float falloff;        // $MIN: 0.3 $MAX: 3.0 $DEFAULT: 1.35 $DESCRIPTION: "falloff gamma"
  float transition;     // $MIN: 0.02 $MAX: 1.0 $DEFAULT: 0.67 $DESCRIPTION: "transition width"
  float slice_angle;    // $MIN: 0.0 $MAX: 180.0 $DEFAULT: 25.0 $DESCRIPTION: "angle"
  // stretches the spot into an ellipse along the angle, keeping its area
  float elongation;     // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "elongation"
  float protect;        // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "protect sharp zone"

  // modulation of the blur amount by image content
  dt_iop_creativeeffects_combine_t combine; // $DEFAULT: DT_CFX_COMBINE_ADD $DESCRIPTION: "combine"
  float base_offset;    // $MIN: -0.5 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "base amount"
  float luma_weight;    // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "lightness weight"
  gboolean luma_invert; // $DEFAULT: FALSE $DESCRIPTION: "invert lightness"
  // the lightness levels (CIE L*/100) the weight acts on, selected and
  // tapered as the detail range is
  float luma_from;      // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "lightness range start"
  float luma_low;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.9 $DESCRIPTION: "lightness range low"
  float luma_high;      // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "lightness range high"
  float luma_to;        // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "lightness range end"
  float detail_weight;  // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "detail weight"
  gboolean detail_invert; // $DEFAULT: FALSE $DESCRIPTION: "invert detail"
  // the detail levels the weight acts on, from smooth (0) to busy (1): fully
  // selected from detail_low to detail_high, tapering off down to detail_from
  // and up to detail_to
  float detail_from;    // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.25 $DESCRIPTION: "detail range start"
  float detail_low;     // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "detail range low"
  float detail_high;    // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "detail range high"
  float detail_to;      // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "detail range end"
  float sat_weight;     // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "saturation weight"
  gboolean sat_invert;  // $DEFAULT: FALSE $DESCRIPTION: "invert saturation"
  // the saturation levels the weight acts on, selected and tapered as the
  // detail range is
  float sat_from;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.1 $DESCRIPTION: "saturation range start"
  float sat_low;        // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.6 $DESCRIPTION: "saturation range low"
  float sat_high;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "saturation range high"
  float sat_to;         // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "saturation range end"
  float hue_weight;     // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "hue weight"
  gboolean hue_invert;  // $DEFAULT: FALSE $DESCRIPTION: "invert hue"
  // the hues the weight acts on, as positions along the hue slider (see
  // _hue_pos), selected and tapered as the detail range is
  float hue_from;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.45 $DESCRIPTION: "hue range start"
  float hue_low;        // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.6 $DESCRIPTION: "hue range low"
  float hue_high;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.75 $DESCRIPTION: "hue range high"
  float hue_to;         // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.9 $DESCRIPTION: "hue range end"
  float map_smoothing;  // $MIN: 0.0 $MAX: 0.05 $DEFAULT: 0.0047 $DESCRIPTION: "map smoothing"
  // the masking panel's mask tone curve, applied to the smoothed map
  float map_brightness; // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "map brightness"
  float map_contrast;   // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "map contrast"

  // optics
  dt_iop_creativeeffects_kernel_t kernel; // $DEFAULT: DT_CFX_KERNEL_DISC $DESCRIPTION: "blur kernel"
  float max_radius;     // $MIN: 0.0 $MAX: 0.1 $DEFAULT: 0.0265 $DESCRIPTION: "max blur radius"
  float motion_angle;   // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 0.0 $DESCRIPTION: "motion angle"
  float hue_to_angle;   // $MIN: -180.0 $MAX: 180.0 $DEFAULT: 0.0 $DESCRIPTION: "hue to angle"
  float scatter;        // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.85 $DESCRIPTION: "scatter"
  float glow;           // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "glow"
  float swirl;          // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.25 $DESCRIPTION: "disc swirl"
  float bokeh;          // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "bokeh profile"
  float highlights;     // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "highlight boost"
  float ca;             // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.2 $DESCRIPTION: "chromatic aberration"
  float vignette;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "vignette"

  // light: a displaced copy of the image in the blurred areas, as a prism
  // held before the lens makes, and a red glow around the highlights
  float ghost;          // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "prism ghost"
  float ghost_shift;    // $MIN: 0.0 $MAX: 0.4 $DEFAULT: 0.08 $DESCRIPTION: "ghost distance"
  float ghost_angle;    // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 135.0 $DESCRIPTION: "ghost direction"
  float halation;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "halation"
  float halation_size;  // $MIN: 0.001 $MAX: 0.05 $DEFAULT: 0.012 $DESCRIPTION: "halation size"

  // texture in the blurred areas, which keeps heavy blurs from looking
  // synthetic: the image seen through frosted or rippled glass, and grain
  float glass;          // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "glass"
  float glass_size;     // $MIN: 0.001 $MAX: 0.1 $DEFAULT: 0.01 $DESCRIPTION: "glass size"
  float grain;          // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "grain"

  // backdrop: light and texture for a plain studio backdrop. The surface
  // and the light act on backdrop_area and lie on the backdrop, floor
  // included; the texture vignette and the print texture cover the whole
  // frame, as a print's would
  dt_iop_creativeeffects_area_t backdrop_area; // $DEFAULT: DT_CFX_AREA_ALL $DESCRIPTION: "apply to"
  int variation;        // $MIN: 0 $MAX: 100 $DEFAULT: 0 $DESCRIPTION: "variation"
  float mottle;         // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "painted mottle"
  float mottle_size;    // $MIN: 0.02 $MAX: 1.0 $DEFAULT: 0.35 $DESCRIPTION: "mottle size"
  float mottle_rough;   // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "mottle roughness"
  float mottle_color;   // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.3 $DESCRIPTION: "mottle color"
  float folds;          // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "muslin folds"
  float folds_size;     // $MIN: 0.02 $MAX: 0.6 $DEFAULT: 0.2 $DESCRIPTION: "fold width"
  float fabric;         // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "fabric weave"
  float fabric_size;    // $MIN: 0.002 $MAX: 0.03 $DEFAULT: 0.006 $DESCRIPTION: "weave size"
  dt_iop_creativeeffects_fabric_t fabric_type; // $DEFAULT: DT_CFX_FABRIC_CANVAS $DESCRIPTION: "fabric"
  float fabric_irregular; // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.3 $DESCRIPTION: "irregularity"
  float floor_y;        // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 1.0 $DESCRIPTION: "floor line"
  float floor_depth;    // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "floor perspective"
  float light;          // $MIN: -2.0 $MAX: 2.0 $DEFAULT: 0.0 $DESCRIPTION: "background light"
  float light_size;     // $MIN: 0.05 $MAX: 2.0 $DEFAULT: 0.5 $DESCRIPTION: "light size"
  float light_x;        // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "light x"
  float light_y;        // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.4 $DESCRIPTION: "light y"
  float light_hue;      // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 35.0 $DESCRIPTION: "light gel hue"
  float light_tint;     // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "light gel"
  float surround;       // $MIN: 0.0 $MAX: 3.0 $DEFAULT: 0.0 $DESCRIPTION: "darken surround"
  float surround_hue;   // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 200.0 $DESCRIPTION: "surround gel hue"
  float surround_tint;  // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "surround gel"
  float tex_vignette;   // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "texture vignette"
  float tex_vignette_size; // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.5 $DESCRIPTION: "clean center"
  float weave;          // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "print texture"
  float weave_size;     // $MIN: 0.001 $MAX: 0.01 $DEFAULT: 0.0035 $DESCRIPTION: "texture size"

  // color in the blurred areas, as strong as the blur, and in the sharp
  // ones, as strong as the sharpness. Both sets keep the same field order,
  // which _color_params relies on
  float blur_hue_shift;  // $MIN: -180.0 $MAX: 180.0 $DEFAULT: 0.0 $DESCRIPTION: "hue shift"
  float blur_rainbow;    // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "rainbow"
  float blur_saturation; // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "saturation"
  float blur_exposure;   // $MIN: -3.0 $MAX: 3.0 $DEFAULT: 0.0 $DESCRIPTION: "exposure"
  float blur_contrast;   // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "contrast"
  float blur_tint_hue;   // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 30.0 $DESCRIPTION: "tint hue"
  float blur_tint;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "tint strength"
  float sharp_hue_shift;  // $MIN: -180.0 $MAX: 180.0 $DEFAULT: 0.0 $DESCRIPTION: "hue shift"
  float sharp_rainbow;    // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "rainbow"
  float sharp_saturation; // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "saturation"
  float sharp_exposure;   // $MIN: -3.0 $MAX: 3.0 $DEFAULT: 0.0 $DESCRIPTION: "exposure"
  float sharp_contrast;   // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "contrast"
  float sharp_tint_hue;   // $MIN: 0.0 $MAX: 360.0 $DEFAULT: 30.0 $DESCRIPTION: "tint hue"
  float sharp_tint;       // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "tint strength"
} dt_iop_creativeeffects_params_t;

typedef enum dt_iop_creativeeffects_display_t
{
  DT_CFX_DISPLAY_NONE = 0,
  DT_CFX_DISPLAY_BLUR_MAP,
  DT_CFX_DISPLAY_LUMA,
  DT_CFX_DISPLAY_SAT,
  DT_CFX_DISPLAY_DETAIL,
  DT_CFX_DISPLAY_HUE,
} dt_iop_creativeeffects_display_t;

typedef enum dt_iop_creativeeffects_grab_t
{
  DT_CFX_GRAB_NONE = 0,
  DT_CFX_GRAB_CENTER,
  DT_CFX_GRAB_SIZE,
  DT_CFX_GRAB_TRANSITION,
  DT_CFX_GRAB_ROTATE,
} dt_iop_creativeeffects_grab_t;

typedef enum dt_iop_creativeeffects_picker_plane_t
{
  DT_CFX_PLANE_DETAIL = 0,
  DT_CFX_PLANE_HUE,        // position along the hue slider
  DT_CFX_PLANE_HUE_WEIGHT, // how much a pixel's hue counts, see _hue_gate
  DT_CFX_PLANE_LUMA,
  DT_CFX_PLANE_SAT,
  DT_CFX_PLANES
} dt_iop_creativeeffects_picker_plane_t;

typedef enum dt_iop_creativeeffects_tab_t
{
  DT_CFX_TAB_FOCUS,
  DT_CFX_TAB_MAP,
  DT_CFX_TAB_BLUR,
  DT_CFX_TAB_EFFECTS,
  DT_CFX_TAB_COLOR,
  DT_CFX_TAB_BACKDROP,
  DT_CFX_TABS
} dt_iop_creativeeffects_tab_t;

typedef struct dt_iop_creativeeffects_gui_data_t
{
  GtkNotebook *notebook;
  GtkWidget *pages[DT_CFX_TABS];
  gboolean tab_active[DT_CFX_TABS]; // what the tab labels show
  dt_gui_collapsible_section_t color_section[2]; // blurred, sharp
  GtkWidget *gel_hue[2], *gel[2];                // light, surround
  GtkWidget *tint_hue[2], *tint[2]; // blurred, sharp
  GtkWidget *max_radius, *ghost_shift, *ghost_angle, *halation_size, *glass_size;
  GtkWidget *shape, *center_x, *center_y, *sweet_size, *transition, *falloff, *slice_angle, *elongation;
  GtkWidget *base_offset, *luma_weight, *sat_weight, *detail_weight, *hue_weight, *map_smoothing;
  GtkWidget *spatial_weight, *luma_invert, *sat_invert, *detail_invert, *hue_invert;
  GtkWidget *luma_range, *luma_picker, *sat_range, *sat_picker;
  GtkWidget *detail_range, *detail_picker, *hue_range, *hue_picker;
  // the maps the pickers read, from the last preview run, one plane each
  // (see dt_iop_creativeeffects_picker_plane_t); under gui_lock
  float *picker_maps;
  dt_iop_roi_t picker_roi;
  GtkWidget *kernel, *motion_angle, *hue_to_angle, *swirl, *bokeh;
  dt_iop_creativeeffects_display_t display; // shared with the pipe, under gui_lock
  dt_iop_creativeeffects_grab_t grab;
  gboolean dragging;
  gboolean show_overlay;
  float rotate_from_pointer, rotate_from_angle; // where a rotation drag started, in degrees
} dt_iop_creativeeffects_gui_data_t;

typedef dt_iop_creativeeffects_params_t dt_iop_creativeeffects_data_t;

typedef struct dt_iop_creativeeffects_global_data_t
{
  int kernel_properties, kernel_sobel, kernel_detail, kernel_map, kernel_refine, kernel_any;
  int kernel_display, kernel_excess, kernel_spread, kernel_sharp, kernel_down4, kernel_down1, kernel_main;
} dt_iop_creativeeffects_global_data_t;

const char *name()
{
  return _("creative effects");
}

const char *aliases()
{
  return _("lensbaby|selective focus|bokeh|zoom blur|swirl");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self,
                                _("selective-focus optical blur driven by position and image content"),
                                _("creative"), _("linear, RGB, scene-referred"), _("linear, RGB"),
                                _("linear, RGB, scene-referred"));
}

int flags()
{
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING | IOP_FLAGS_ALLOW_TILING;
}

int default_group()
{
  return IOP_GROUP_EFFECTS | IOP_GROUP_EFFECT;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

// ---------------------------------------------------------------------------
// geometry shared by modify_roi_in(), tiling_callback() and process()
// ---------------------------------------------------------------------------

typedef struct _geometry_t
{
  float img_w, img_h;  // full image at this module, in roi pixels
  float short_side;    // the unit every length parameter is a fraction of
  float ref;           // roi pixels per reference pixel
  float max_radius;    // roi pixels
  float sigma_map;     // roi pixels
  float sigma_flow;    // roi pixels, smoothing of the edge flow field
  float sigma_halo;    // roi pixels
  float ghost_blur;    // roi pixels
  int pad;             // input context needed around the output
} _geometry_t;

static void _get_geometry(const dt_iop_creativeeffects_data_t *d,
                          const dt_dev_pixelpipe_iop_t *piece,
                          const float scale,
                          _geometry_t *geo)
{
  geo->img_w = piece->buf_in.width * scale;
  geo->img_h = piece->buf_in.height * scale;
  geo->short_side = fmaxf(fminf(geo->img_w, geo->img_h), 1.0f);
  geo->ref = geo->short_side / REF_SHORT_SIDE;
  geo->max_radius = d->max_radius * geo->short_side;
  geo->sigma_map = d->map_smoothing * geo->short_side;
  geo->sigma_flow = d->kernel == DT_CFX_KERNEL_FLOW ? 4.0f * geo->ref + 0.25f * geo->max_radius : 0.0f;
  geo->sigma_halo = d->halation > 0.0f ? d->halation_size * geo->short_side : 0.0f;
  geo->ghost_blur = 3.0f * geo->ref + 0.5f * geo->max_radius;

  // the disc swirl stretches the kernel tangentially beyond max_radius
  const float stretch = d->kernel == DT_CFX_KERNEL_DISC ? 1.0f + fabsf(d->swirl) * 1.45f : 1.0f;
  const float diagonal = sqrtf(sqf(geo->img_w) + sqf(geo->img_h));
  const float ca_reach = d->ca * diagonal * 0.022f;
  const float ghost_reach = d->ghost > 0.0f ? 1.1f * d->ghost_shift * geo->short_side + 2.0f * geo->ghost_blur
                                            : 0.0f;
  const float glass_reach = GLASS_REACH * d->glass * geo->short_side;
  // neighbors read the blur map, which depends on the smoothing and sobel context
  const float reach = fmaxf(geo->max_radius * stretch + ca_reach, ghost_reach) + glass_reach + 3.0f * geo->sigma_map
                      + 3.0f * fmaxf(geo->sigma_flow, geo->sigma_halo) + 2.0f * fmaxf(geo->ref, 1.0f) + 2.0f;
  geo->pad = (int)ceilf(reach);
}

void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *roi_out,
                   dt_iop_roi_t *roi_in)
{
  *roi_in = *roi_out;
  const dt_iop_creativeeffects_data_t *d = piece->data;
  _geometry_t geo;
  _get_geometry(d, piece, roi_out->scale, &geo);

  const int iw = (int)(geo.img_w + 0.5f);
  const int ih = (int)(geo.img_h + 0.5f);
  const int xend = roi_out->x + roi_out->width;
  const int yend = roi_out->y + roi_out->height;
  const int x0 = MIN(MAX(roi_out->x - geo.pad, 0), roi_out->x);
  const int y0 = MIN(MAX(roi_out->y - geo.pad, 0), roi_out->y);
  const int x1 = MAX(MIN(xend + geo.pad, iw), xend);
  const int y1 = MAX(MIN(yend + geo.pad, ih), yend);

  roi_in->x = x0;
  roi_in->y = y0;
  roi_in->width = x1 - x0;
  roi_in->height = y1 - y0;
}

// the padding of modify_roi_in() moves no pixels: the detail and raster masks
// arrive at the padded size and only need cropping. Without this the pipe
// rejects them for their size (pixelpipe_hb.c:_distort_piece_roi)
void distort_mask(dt_iop_module_t *self,
                  dt_dev_pixelpipe_iop_t *piece,
                  const float *const in,
                  float *const out,
                  const dt_iop_roi_t *const roi_in,
                  const dt_iop_roi_t *const roi_out)
{
  const int dx = roi_out->x - roi_in->x;
  const int dy = roi_out->y - roi_in->y;
  DT_OMP_FOR()
  for(int y = 0; y < roi_out->height; y++)
  {
    const int iy = CLAMP(y + dy, 0, roi_in->height - 1);
    for(int x = 0; x < roi_out->width; x++)
    {
      const int ix = CLAMP(x + dx, 0, roi_in->width - 1);
      out[(size_t)y * roi_out->width + x] = in[(size_t)iy * roi_in->width + ix];
    }
  }
}

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  const dt_iop_creativeeffects_data_t *d = piece->data;
  _geometry_t geo;
  _get_geometry(d, piece, roi_in->scale, &geo);

  // input, output, pyramid (1/3 of the input) and six single-channel maps,
  // two more for the edge flow and one for the halation
  const int maps = 6 + (d->kernel == DT_CFX_KERNEL_FLOW ? 2 : 0) + (d->halation > 0.0f ? 1 : 0);
  tiling->factor = 2.0f + 0.34f + maps / 4.0f + 0.25f;
  // the device keeps a four-channel pyramid of its own, with level 0 a copy
  // of the input, four single-channel maps and a source for the detail, and
  // the gaussian's two scratch maps
  tiling->factor_cl = 2.0f + 1.34f + 0.34f + 1.25f + 0.5f + (d->kernel == DT_CFX_KERNEL_FLOW ? 0.5f : 0.0f)
                      + (d->halation > 0.0f ? 0.25f : 0.0f);
  tiling->maxbuf = 1.0f;
  tiling->maxbuf_cl = 1.34f;
  tiling->overhead = 0;
  tiling->overlap = geo.pad;
  tiling->align = 1;
}

// ---------------------------------------------------------------------------
// sampling helpers
// ---------------------------------------------------------------------------

typedef struct _level_t
{
  const float *buf;
  int w, h;
} _level_t;

static inline float _smoothstep(const float e0, const float e1, const float x)
{
  const float t = CLAMPF((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// how much a value belongs to a range: fully from low to high, tapering off
// down to from and up to to. A taper of zero width is a hard edge that keeps
// its end of the range selected, so that a range reaching an end of its
// slider selects the values there
static inline float _range_select(const float v, const float from, const float low, const float high, const float to)
{
  if(v < low)
    return low > from ? _smoothstep(from, low, v) : 0.0f;
  if(v > high)
    return to > high ? 1.0f - _smoothstep(high, to, v) : 0.0f;
  return 1.0f;
}

static inline float _detail_select(const float v, const dt_iop_creativeeffects_params_t *d)
{
  return _range_select(v, d->detail_from, d->detail_low, d->detail_high, d->detail_to);
}

static inline float _luma_select(const float v, const dt_iop_creativeeffects_params_t *d)
{
  return _range_select(v, d->luma_from, d->luma_low, d->luma_high, d->luma_to);
}

static inline float _sat_select(const float v, const dt_iop_creativeeffects_params_t *d)
{
  return _range_select(v, d->sat_from, d->sat_low, d->sat_high, d->sat_to);
}

// CIE lightness L*/100, so that the range markers spread over the tones as
// they look: middle gray sits near the middle of the slider
static inline float _lightness(const float Y)
{
  const float y = fmaxf(Y, 0.0f);
  const float f = y > 216.0f / 24389.0f ? cbrtf(y) : (24389.0f / 27.0f * y + 16.0f) / 116.0f;
  return CLAMPF(1.16f * f - 0.16f, 0.0f, 1.0f);
}

// the hue slider starts and ends at magenta, so that the ranges of reds,
// skin, foliage and sky never straddle its ends
#define HUE_ORIGIN (300.0f / 360.0f)

static inline float _hue_pos(const float hue)
{
  const float u = hue - HUE_ORIGIN;
  return u < 0.0f ? u + 1.0f : u;
}

// grays carry no hue, keep them from matching by accident
static inline float _hue_gate(const float sat)
{
  return _smoothstep(0.05f, 0.25f, sat);
}

static inline float _hue_select(const float hue, const float sat, const dt_iop_creativeeffects_params_t *d)
{
  return _range_select(_hue_pos(hue), d->hue_from, d->hue_low, d->hue_high, d->hue_to) * _hue_gate(sat);
}

static inline float _bilinear1(const float *const restrict buf,
                               const int w,
                               const int h,
                               float x,
                               float y)
{
  x = CLAMPF(x, 0.0f, (float)(w - 1));
  y = CLAMPF(y, 0.0f, (float)(h - 1));
  const int x0 = (int)x;
  const int y0 = (int)y;
  const int x1 = MIN(x0 + 1, w - 1);
  const int y1 = MIN(y0 + 1, h - 1);
  const float fx = x - x0;
  const float fy = y - y0;
  const float a = buf[(size_t)y0 * w + x0];
  const float b = buf[(size_t)y0 * w + x1];
  const float c = buf[(size_t)y1 * w + x0];
  const float e = buf[(size_t)y1 * w + x1];
  return (a + (b - a) * fx) * (1.0f - fy) + (c + (e - c) * fx) * fy;
}

static inline void _bilinear4(const _level_t *const lv,
                              float x,
                              float y,
                              dt_aligned_pixel_t out)
{
  const int w = lv->w;
  const int h = lv->h;
  x = CLAMPF(x, 0.0f, (float)(w - 1));
  y = CLAMPF(y, 0.0f, (float)(h - 1));
  const int x0 = (int)x;
  const int y0 = (int)y;
  const int x1 = MIN(x0 + 1, w - 1);
  const int y1 = MIN(y0 + 1, h - 1);
  const float fx = x - x0;
  const float fy = y - y0;
  const float *const a = lv->buf + 4 * ((size_t)y0 * w + x0);
  const float *const b = lv->buf + 4 * ((size_t)y0 * w + x1);
  const float *const c = lv->buf + 4 * ((size_t)y1 * w + x0);
  const float *const e = lv->buf + 4 * ((size_t)y1 * w + x1);
  for_each_channel(k)
  {
    const float top = a[k] + (b[k] - a[k]) * fx;
    const float bot = c[k] + (e[k] - c[k]) * fx;
    out[k] = top + (bot - top) * fy;
  }
}

// fetch from the pyramid at a fractional level; x, y in level 0 pixels
static inline void _fetch(const _level_t *const levels,
                          const int nlev,
                          const float x,
                          const float y,
                          const float lev,
                          dt_aligned_pixel_t out)
{
  const int l0 = MIN((int)lev, nlev - 1);
  const float t = lev - l0;
  const float s0 = 1.0f / (float)(1 << l0);
  _bilinear4(&levels[l0], (x + 0.5f) * s0 - 0.5f, (y + 0.5f) * s0 - 0.5f, out);
  if(t > 0.01f && l0 + 1 < nlev)
  {
    // pyramid levels are blended so that the prefilter changes smoothly
    // with the kernel size, or the level switch shows as a seam
    const float s1 = 0.5f * s0;
    dt_aligned_pixel_t up;
    _bilinear4(&levels[l0 + 1], (x + 0.5f) * s1 - 0.5f, (y + 0.5f) * s1 - 0.5f, up);
    for_each_channel(k) out[k] += (up[k] - out[k]) * t;
  }
}

static inline void _fetch_ca(const _level_t *const levels,
                             const int nlev,
                             const float x,
                             const float y,
                             const float lev,
                             const gboolean use_ca,
                             const float cax,
                             const float cay,
                             dt_aligned_pixel_t out)
{
  _fetch(levels, nlev, x, y, lev, out);
  if(use_ca)
  {
    dt_aligned_pixel_t tmp;
    _fetch(levels, nlev, x + cax, y + cay, lev, tmp);
    out[0] = tmp[0];
    _fetch(levels, nlev, x - cax, y - cay, lev, tmp);
    out[2] = tmp[2];
  }
}

// one-channel twin of _fetch(), for the blur map
static inline float _fetch1(const _level_t *const levels,
                            const int nlev,
                            const float x,
                            const float y,
                            const float lev)
{
  const int l0 = MIN((int)lev, nlev - 1);
  const float t = lev - l0;
  const float s0 = 1.0f / (float)(1 << l0);
  const _level_t *const a = &levels[l0];
  float v = _bilinear1(a->buf, a->w, a->h, (x + 0.5f) * s0 - 0.5f, (y + 0.5f) * s0 - 0.5f);
  if(t > 0.01f && l0 + 1 < nlev)
  {
    const float s1 = 0.5f * s0;
    const _level_t *const b = &levels[l0 + 1];
    v += (_bilinear1(b->buf, b->w, b->h, (x + 0.5f) * s1 - 0.5f, (y + 0.5f) * s1 - 0.5f) - v) * t;
  }
  return v;
}

// interleaved gradient noise in [0, 1): its pattern is fine and even enough
// to dither the sample positions without reading as grain
static inline float _ign(const float x, const float y)
{
  const float v = 0.06711056f * x + 0.00583715f * y;
  const float f = 52.9829189f * (v - floorf(v));
  return f - floorf(f);
}

// a lattice point hashed to [-1, 1]
static inline float _lattice(const int x, const int y, const uint32_t seed)
{
  uint32_t h = ((uint32_t)x * 0x8da6b343u) ^ ((uint32_t)y * 0xd8163841u) ^ (seed * 0xcb1ab31fu);
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return (float)h * (2.0f / 4294967296.0f) - 1.0f;
}

// smooth value noise in [-1, 1], one lattice cell per unit
static inline float _value_noise(const float x, const float y, const uint32_t seed)
{
  const float fx = floorf(x);
  const float fy = floorf(y);
  const int ix = (int)fx;
  const int iy = (int)fy;
  const float tx = x - fx;
  const float ty = y - fy;
  const float sx = tx * tx * (3.0f - 2.0f * tx);
  const float sy = ty * ty * (3.0f - 2.0f * ty);
  const float a = _lattice(ix, iy, seed);
  const float b = _lattice(ix + 1, iy, seed);
  const float c = _lattice(ix, iy + 1, seed);
  const float e = _lattice(ix + 1, iy + 1, seed);
  const float top = a + (b - a) * sx;
  const float bottom = c + (e - c) * sx;
  return top + (bottom - top) * sy;
}

// two octaves, the finer one turned so that the lattice does not show
static inline float _glass_noise(const float x, const float y, const uint32_t seed)
{
  const float n1 = _value_noise(x, y, seed);
  const float n2 = _value_noise(2.1f * (0.6f * x - 0.8f * y), 2.1f * (0.8f * x + 0.6f * y), seed + 7u);
  return (n1 + 0.5f * n2) * (1.0f / 1.5f);
}

static void _downsample1(const float *const restrict src,
                         const int sw,
                         const int sh,
                         float *const restrict dst,
                         const int dw,
                         const int dh)
{
  DT_OMP_FOR()
  for(int y = 0; y < dh; y++)
  {
    const int ya = MIN(2 * y, sh - 1);
    const int yb = MIN(2 * y + 1, sh - 1);
    for(int x = 0; x < dw; x++)
    {
      const int xa = MIN(2 * x, sw - 1);
      const int xb = MIN(2 * x + 1, sw - 1);
      dst[(size_t)y * dw + x] = 0.25f * (src[(size_t)ya * sw + xa] + src[(size_t)ya * sw + xb]
                                         + src[(size_t)yb * sw + xa] + src[(size_t)yb * sw + xb]);
    }
  }
}

static void _downsample(const float *const restrict src,
                        const int sw,
                        const int sh,
                        float *const restrict dst,
                        const int dw,
                        const int dh)
{
  DT_OMP_FOR()
  for(int y = 0; y < dh; y++)
  {
    const int ya = MIN(2 * y, sh - 1);
    const int yb = MIN(2 * y + 1, sh - 1);
    for(int x = 0; x < dw; x++)
    {
      const int xa = MIN(2 * x, sw - 1);
      const int xb = MIN(2 * x + 1, sw - 1);
      const float *const p0 = src + 4 * ((size_t)ya * sw + xa);
      const float *const p1 = src + 4 * ((size_t)ya * sw + xb);
      const float *const p2 = src + 4 * ((size_t)yb * sw + xa);
      const float *const p3 = src + 4 * ((size_t)yb * sw + xb);
      float *const o = dst + 4 * ((size_t)y * dw + x);
      for_each_channel(k) o[k] = 0.25f * (p0[k] + p1[k] + p2[k] + p3[k]);
    }
  }
}

// hue and saturation follow the prototype: HSV of display-encoded sRGB, which
// is also what the target hue slider shows. Both are exposure invariant.
static inline void _pixel_properties(const float *const restrict px,
                                     const dt_iop_order_iccprofile_info_t *const profile,
                                     float *luma,
                                     float *hue,
                                     float *sat)
{
  dt_aligned_pixel_t rgb = { px[0], px[1], px[2], 0.0f };
  dt_aligned_pixel_t srgb;
  if(profile)
  {
    dt_aligned_pixel_t XYZ;
    dt_ioppr_rgb_to_xyz(rgb, XYZ, profile);
    *luma = XYZ[1];
    dt_XYZ_to_Rec709_D50(XYZ, srgb);
  }
  else
  {
    *luma = 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2];
    copy_pixel(srgb, rgb);
  }
  for(int c = 0; c < 3; c++) srgb[c] = powf(fmaxf(srgb[c], 0.0f), 1.0f / 2.2f);
  dt_aligned_pixel_t HSV;
  dt_RGB_2_HSV(srgb, HSV);
  *hue = HSV[0];
  *sat = CLAMPF(HSV[1], 0.0f, 1.0f);
}

// how well a pixel meets a criterion: its match, or for an inverted
// criterion how far it falls outside the range
static inline float _polarity(const float match, const gboolean invert)
{
  return invert ? 1.0f - match : match;
}

// a criterion in multiplicative mode: 1 at weight 0, so that it is ignored,
// and the match itself at weight 1
static inline float _scale_term(const float match, const float weight)
{
  return 1.0f - weight + weight * match;
}

// the mask tone curve of src/develop/blend.c: 0 and 1 stay put, so the
// brightness lifts or lowers only the partly blurred areas. e = exp(3 contrast)
static inline float _map_tone(const float v, const float brightness, const float e)
{
  float x = 2.0f * v - 1.0f;
  if(brightness >= 1.0f)
    x = v > 0.0f ? 1.0f : -1.0f;
  else if(brightness <= -1.0f)
    x = v < 1.0f ? -1.0f : 1.0f;
  else if(brightness > 0.0f)
    x = fminf((x + brightness) / (1.0f - brightness), 1.0f);
  else
    x = fmaxf((x + brightness) / (1.0f + brightness), -1.0f);
  return CLAMPF(0.5f * x * e / (1.0f + (e - 1.0f) * fabsf(x)) + 0.5f, 0.0f, 1.0f);
}

static inline void _heat_map(const float v, float *out)
{
  static const float c[4][3] = { { 0.05f, 0.03f, 0.12f },
                                 { 0.45f, 0.10f, 0.45f },
                                 { 0.88f, 0.38f, 0.12f },
                                 { 0.99f, 0.92f, 0.55f } };
  const float t = CLAMPF(v, 0.0f, 1.0f) * 3.0f;
  const int i = MIN((int)t, 2);
  const float f = t - i;
  for(int k = 0; k < 3; k++)
    out[k] = powf(c[i][k] + (c[i + 1][k] - c[i][k]) * f, 2.2f);
}

// ---------------------------------------------------------------------------
// processing
// ---------------------------------------------------------------------------

#define RAINBOW_STEPS 72

// one color stage, set up once per run
typedef struct _grade_t
{
  gboolean active;
  float hue_shift, rainbow, saturation, exposure, contrast, tint;
  dt_aligned_pixel_t lum;  // luminance weights of the working rgb
  dt_aligned_pixel_t tint_gain; // the tint color as a filter of luminance 1
  // the same for the rainbow's hues, around the circle from the tint hue
  dt_aligned_pixel_t rainbow_gain[RAINBOW_STEPS + 1];
} _grade_t;

// a display sRGB hue as a working rgb filter of luminance 1
static void _filter_gain(const float hue,
                         const dt_iop_order_iccprofile_info_t *const profile,
                         const float *const lum,
                         float *const gain)
{
  const dt_aligned_pixel_t HSV = { hue - floorf(hue), 0.75f, 1.0f, 0.0f };
  dt_aligned_pixel_t srgb, XYZ;
  dt_HSV_2_RGB(HSV, srgb);
  dt_sRGB_to_XYZ(srgb, XYZ);
  if(profile)
    dt_apply_transposed_color_matrix(XYZ, profile->matrix_out_transposed, gain);
  else
    dt_XYZ_to_Rec709_D50(XYZ, gain);
  const float y = lum[0] * gain[0] + lum[1] * gain[1] + lum[2] * gain[2];
  for(int c = 0; c < 3; c++) gain[c] = fmaxf(gain[c], 0.0f) / fmaxf(y, 1e-6f);
  gain[3] = 0.0f;
}

// fractal value noise of about unit deviation: octaves of doubling
// frequency, each turned against the last so that the lattice does not show
static inline float _fbm(float x, float y, const int octaves, const float rough, const uint32_t seed)
{
  float sum = 0.0f, amp = 1.0f, norm = 0.0f;
  for(int o = 0; o < octaves; o++)
  {
    sum += amp * _value_noise(x, y, seed + 13u * (uint32_t)o);
    norm += amp * amp;
    const float nx = 2.03f * (0.6f * x - 0.8f * y) + 17.1f;
    y = 2.03f * (0.8f * x + 0.6f * y) + 5.3f;
    x = nx;
    amp *= rough;
  }
  // a value noise octave deviates by about 0.43
  return sum * (2.3f / sqrtf(norm));
}

// hanging fabric: noise stretched along y, two octaves left upright
static inline float _folds_noise(const float u, const float v, const uint32_t sd)
{
  return (_value_noise(u, v, 24u + sd) + 0.35f * _value_noise(2.03f * u + 5.1f, 2.03f * v + 3.7f, 25u + sd))
         * (2.3f / 1.06f);
}

// the backdrop settings as the pixel loops read them, lengths in pixels of
// the full image at this scale. cfx_backdrop_t in creativeeffects.cl has the
// same members in the same order
typedef struct _backdrop_t
{
  int on, all, light_on, tv_on, fl_on, fb_rule, sd;
  float mottle, m_freq, m_rough, c_amount, c_freq;
  float folds, f_freq, f_warp;
  float fb_amount, fb_freq, fb_mean, fb_g, fb_dip, fb_slub, fb_wander, fb_thick, fb_irr;
  float fl_y, fl_a, fl_f, fl_w, fl_cx;
  float light, surround, lx, ly, l_freq;
  float mdiff[3], lgain[3], sgain[3];
  float tv_amount, tv_start, tv_cx, tv_cy, tv_ix, tv_iy, tv_f0, tv_f1, tv_f2;
  float wv_amount, wv_freq;
} _backdrop_t;

// where pixel X, Y lies on the backdrop: a wall facing the camera that sweeps
// into a floor below fl_y. The floor is seen in perspective from a camera of
// focal length fl_f, with the horizon fl_a above the floor line: it shrinks
// toward the floor line and converges on the middle of the image. comp is
// how many backdrop units one pixel spans at most, for the textures to fade
// before they alias
static inline void _backdrop_surface(const _backdrop_t *b, const float X, const float Y,
                                     float *U, float *V, float *comp)
{
  *U = X;
  *V = Y;
  *comp = 1.0f;
  const float dy = Y - b->fl_y;
  if(!b->fl_on || dy <= 0.0f) return;
  const float s = b->fl_a / (dy + b->fl_a);
  // the sweep: a smooth bend from the wall into the floor, which a straight
  // corner would show as a crease in the textures
  const float t = _smoothstep(0.0f, b->fl_w, dy);
  *U = X + t * (X - b->fl_cx) * (s - 1.0f);
  *V = Y + t * (b->fl_y + b->fl_f * (1.0f - s) - Y);
  *comp = 1.0f + t * (fmaxf(s, b->fl_f * s * s / b->fl_a) - 1.0f);
}

// threads crossing over and under in turn, each of its own thickness: the
// height of the cloth, 0 to 1, at u, v counted in threads
static inline float _weave(const float uu, const float vv, const uint32_t seed_u, const uint32_t seed_v)
{
  const float fu = floorf(uu);
  const float fv = floorf(vv);
  const int iu = (int)fu;
  const int iv = (int)fv;
  const float su = sinf(M_PI_F * (uu - fu));
  const float sv = sinf(M_PI_F * (vv - fv));
  const float col = 0.875f + 0.125f * _lattice(iu, 0, seed_u);
  const float row = 0.875f + 0.125f * _lattice(0, iv, seed_v);
  return ((iu + iv) & 1) ? su * col * (0.75f + 0.25f * sv) : sv * row * (0.75f + 0.25f * su);
}

// threads finer than a few pixels alias into a moire: weaves fade out below that
static inline float _weave_fade(const float period)
{
  return CLAMPF((period - 1.5f) / 2.5f, 0.0f, 1.0f);
}

// how the threads cross: fb_rule in _backdrop_t
#define CFX_WEAVE_PLAIN 0
#define CFX_WEAVE_TWILL 1
#define CFX_WEAVE_BASKET 2
#define CFX_WEAVE_NONE 3

// the height of the backdrop cloth at u, v counted in threads, about 0 to 1
static inline float _fabric(const _backdrop_t *b, float uu, float vv)
{
  const uint32_t sd = (uint32_t)b->sd;
  if(b->fb_rule == CFX_WEAVE_NONE)
  {
    // crushed velvet: no threads to see, but a pile pressed flat in random
    // directions, which catches the light along the creases
    const float n = _fbm(0.1f * uu, 0.1f * vv, 4, 0.45f + 0.25f * b->fb_irr, 45u + sd);
    return 0.5f + 0.3f * tanhf(1.5f * n) + 0.5f * expf(-4.0f * n * n);
  }
  // threads wander off a straight line, each its own way
  const float wu = b->fb_wander * _value_noise(0.5f * uu, 0.1f * vv, 47u + sd);
  const float wv = b->fb_wander * _value_noise(0.1f * uu, 0.5f * vv, 48u + sd);
  uu += wu;
  vv += wv;
  const float fu = floorf(uu);
  const float fv = floorf(vv);
  const int iu = (int)fu;
  const int iv = (int)fv;
  // thickness, uneven from thread to thread and, with slubs, along each one
  const float tu = 1.0f + b->fb_thick * _lattice(iu, 0, 43u + sd)
                   + b->fb_slub * fmaxf(_value_noise(13.1f * iu, 0.15f * vv, 49u + sd), 0.0f);
  const float tv = 1.0f + b->fb_thick * _lattice(0, iv, 44u + sd)
                   + b->fb_slub * fmaxf(_value_noise(0.15f * uu, 13.1f * iv, 50u + sd), 0.0f);
  // a thicker thread is wider and stands higher; fb_g above 1 thins all of
  // them, leaving gaps
  const float pu = tu * powf(fmaxf(sinf(M_PI_F * (uu - fu)), 0.0f), b->fb_g / tu);
  const float pv = tv * powf(fmaxf(sinf(M_PI_F * (vv - fv)), 0.0f), b->fb_g / tv);
  const int warp_up = b->fb_rule == CFX_WEAVE_TWILL ? ((iu - iv) & 3) < 2
                    : b->fb_rule == CFX_WEAVE_BASKET ? ((iu >> 1) + (iv >> 1)) & 1
                    : (iu + iv) & 1;
  return warp_up ? pu * (b->fb_dip + (1.0f - b->fb_dip) * pv) : pv * (b->fb_dip + (1.0f - b->fb_dip) * pu);
}

static void _backdrop_init(const dt_iop_creativeeffects_data_t *d,
                           const _geometry_t *geo,
                           const dt_iop_order_iccprofile_info_t *const profile,
                           const float *const lum,
                           _backdrop_t *b)
{
  memset(b, 0, sizeof(*b));
  const float S = geo->short_side;
  b->all = d->backdrop_area == DT_CFX_AREA_ALL;

  b->mottle = 0.8f * d->mottle;
  b->m_freq = 1.0f / fmaxf(d->mottle_size * S, 1e-3f);
  b->m_rough = 0.3f + 0.45f * d->mottle_rough;
  // a warm-cool drift with no luminance of its own: both gains have unit
  // luminance. It comes with the mottle, or the default would not be a no-op
  b->c_amount = 0.25f * d->mottle_color * fminf(2.0f * d->mottle, 1.0f);
  b->c_freq = b->m_freq / 1.4f;
  dt_aligned_pixel_t warm, cool;
  _filter_gain(30.0f / 360.0f, profile, lum, warm);
  _filter_gain(215.0f / 360.0f, profile, lum, cool);
  for(int c = 0; c < 3; c++) b->mdiff[c] = 0.5f * (warm[c] - cool[c]);

  b->folds = d->folds;
  b->f_freq = 1.0f / fmaxf(d->folds_size * S, 1e-3f);
  b->f_warp = b->f_freq / 3.0f;

  b->sd = 101 * d->variation;

  // what makes each cloth: how the threads cross, how thin they are (fb_g),
  // and how much the irregularity adds to its own slubs and wander
  static const struct { int rule; float g, dip, slub, wander; } cloth[] = {
    [DT_CFX_FABRIC_CANVAS] = { CFX_WEAVE_PLAIN, 1.0f, 0.75f, 0.0f, 0.0f },
    [DT_CFX_FABRIC_LINEN] = { CFX_WEAVE_PLAIN, 1.4f, 0.75f, 1.0f, 0.1f },
    [DT_CFX_FABRIC_BURLAP] = { CFX_WEAVE_PLAIN, 4.0f, 0.6f, 0.4f, 0.35f },
    [DT_CFX_FABRIC_TWILL] = { CFX_WEAVE_TWILL, 1.0f, 0.9f, 0.0f, 0.0f },
    [DT_CFX_FABRIC_BASKET] = { CFX_WEAVE_BASKET, 1.2f, 0.9f, 0.0f, 0.0f },
    [DT_CFX_FABRIC_VELVET] = { CFX_WEAVE_NONE, 1.0f, 1.0f, 0.0f, 0.0f },
  };
  const int type = CLAMP((int)d->fabric_type, 0, (int)(sizeof(cloth) / sizeof(cloth[0])) - 1);
  const float irr = d->fabric_irregular;
  b->fb_rule = cloth[type].rule;
  b->fb_g = cloth[type].g;
  b->fb_dip = cloth[type].dip;
  b->fb_slub = cloth[type].slub + 0.6f * irr;
  b->fb_wander = cloth[type].wander + 0.3f * irr;
  b->fb_thick = 0.06f + 0.25f * irr;
  b->fb_irr = irr;
  b->fb_freq = 1.0f / fmaxf(d->fabric_size * S, 1e-3f);
  // the cloths differ in their mean and contrast: measured here and taken
  // out, so the amount looks alike for all of them
  b->fb_amount = 0.0f;
  if(d->fabric > 0.0f)
  {
    const float step = b->fb_rule == CFX_WEAVE_NONE ? 7.31f : 0.731f;
    double s1 = 0.0, s2 = 0.0;
    const int n = 48;
    for(int j = 0; j < n; j++)
      for(int i = 0; i < n; i++)
      {
        const float h = _fabric(b, step * (i + 0.19f * j) + 0.05f, step * (j - 0.23f * i) + 37.3f);
        s1 += h;
        s2 += h * h;
      }
    const double mean = s1 / (n * n);
    const float sdev = sqrtf(fmaxf((float)(s2 / (n * n) - mean * mean), 1e-6f));
    b->fb_mean = (float)mean;
    b->fb_amount = 0.15f * d->fabric / sdev;
  }

  // a lens a little longer than normal; the perspective slider lowers the
  // camera, which brings the horizon down to the floor line
  b->fl_on = d->floor_y < 1.0f;
  b->fl_y = d->floor_y * geo->img_h;
  b->fl_f = 2.5f * S;
  b->fl_a = 2.0f * S * powf(0.1f, d->floor_depth);
  b->fl_w = 0.12f * S;
  b->fl_cx = 0.5f * geo->img_w;

  // the light lies on the backdrop too: a pool on the wall spills onto the
  // floor foreshortened
  b->light_on = d->light != 0.0f || d->surround > 0.0f || d->light_tint > 0.0f || d->surround_tint > 0.0f;
  b->light = d->light;
  b->surround = d->surround;
  float comp;
  _backdrop_surface(b, d->light_x * geo->img_w, d->light_y * geo->img_h, &b->lx, &b->ly, &comp);
  b->l_freq = 1.0f / fmaxf(d->light_size * S, 1e-3f);
  dt_aligned_pixel_t lg, sg;
  _filter_gain(d->light_hue / 360.0f, profile, lum, lg);
  _filter_gain(d->surround_hue / 360.0f, profile, lum, sg);
  for(int c = 0; c < 3; c++)
  {
    b->lgain[c] = d->light_tint * (lg[c] - 1.0f);
    b->sgain[c] = d->surround_tint * (sg[c] - 1.0f);
  }

  b->on = b->mottle > 0.0f || b->folds > 0.0f || b->fb_amount > 0.0f || b->light_on;

  b->tv_on = d->tex_vignette > 0.0f;
  b->tv_amount = d->tex_vignette;
  b->tv_start = 0.15f + 0.85f * d->tex_vignette_size;
  b->tv_cx = 0.5f * geo->img_w;
  b->tv_cy = 0.5f * geo->img_h;
  b->tv_ix = 2.0f / fmaxf(geo->img_w, 1.0f);
  b->tv_iy = 2.0f / fmaxf(geo->img_h, 1.0f);
  b->tv_f0 = 1.0f / (0.15f * S);
  b->tv_f1 = 1.0f / (0.12f * S);
  b->tv_f2 = 1.0f / (0.03f * S);

  // the print texture shows at 100% and in the export, not in a small preview
  const float period = d->weave_size * S;
  b->wv_amount = 0.4f * d->weave * _weave_fade(period);
  b->wv_freq = 1.0f / fmaxf(period, 1e-3f);
}

// light and texture for a plain backdrop, at pixel X, Y of the full image,
// where the blur map is r01
static inline void _backdrop(const _backdrop_t *b, const float X, const float Y, const float r01, float *o)
{
  float ev = 0.0f;
  dt_aligned_pixel_t gain = { 1.0f, 1.0f, 1.0f, 1.0f };
  const float wgt = b->all ? 1.0f : r01;
  if(b->on && wgt > 0.0f)
  {
    float U, V, comp;
    _backdrop_surface(b, X, Y, &U, &V, &comp);
    float bev = 0.0f;
    if(b->mottle > 0.0f)
    {
      bev += b->mottle * _fbm(U * b->m_freq, V * b->m_freq, 5, b->m_rough, 21u + b->sd);
      const float c = b->c_amount * _fbm(U * b->c_freq, V * b->c_freq, 3, 0.5f, 22u + b->sd);
      for(int k = 0; k < 3; k++) gain[k] += c * b->mdiff[k];
    }
    if(b->folds > 0.0f)
    {
      // folds a few times longer than wide, bending as they hang; lit from
      // the side, so each has a light face and a shadow face
      const float fu = U * b->f_freq + 0.6f * _value_noise(U * b->f_warp, V * b->f_warp, 23u + b->sd);
      const float fv = V * b->f_freq * 0.2f;
      const float shade = _folds_noise(fu + 0.15f, fv, b->sd) - _folds_noise(fu - 0.15f, fv, b->sd);
      bev += b->folds * (0.35f * tanhf(1.5f * shade) + 0.1f * _folds_noise(fu, fv, b->sd));
    }
    if(b->fb_amount > 0.0f)
    {
      // velvet's creases are about ten threads apart
      const float span = b->fb_rule == CFX_WEAVE_NONE ? 10.0f : 1.0f;
      const float fade = _weave_fade(span / (b->fb_freq * comp));
      bev += b->fb_amount * fade * (_fabric(b, U * b->fb_freq, V * b->fb_freq) - b->fb_mean);
    }
    if(b->light_on)
    {
      const float dx = (U - b->lx) * b->l_freq;
      const float dy = (V - b->ly) * b->l_freq;
      const float pool = expf(-(dx * dx + dy * dy));
      bev += b->light * pool - b->surround * (1.0f - pool);
      for(int k = 0; k < 3; k++) gain[k] += pool * b->lgain[k] + (1.0f - pool) * b->sgain[k];
    }
    ev += wgt * bev;
    for(int k = 0; k < 3; k++) gain[k] = 1.0f + wgt * (gain[k] - 1.0f);
  }
  if(b->tv_on)
  {
    const float ex = (X - b->tv_cx) * b->tv_ix;
    const float ey = (Y - b->tv_cy) * b->tv_iy;
    const float dn = sqrtf(ex * ex + 0.8f * ey * ey) + 0.18f * _fbm(X * b->tv_f0, Y * b->tv_f0, 3, 0.5f, 30u + b->sd);
    const float edge = _smoothstep(b->tv_start, b->tv_start + 0.7f, dn);
    if(edge > 0.0f)
    {
      const float tex = 0.55f * _fbm(X * b->tv_f1, Y * b->tv_f1, 4, 0.5f, 32u + b->sd)
                        + 0.35f * _fbm(X * b->tv_f2, Y * b->tv_f2, 5, 0.65f, 31u + b->sd);
      ev -= b->tv_amount * edge * (1.3f - 0.9f * tanhf(tex));
    }
  }
  if(b->wv_amount > 0.0f)
    ev += b->wv_amount * (_weave(X * b->wv_freq, Y * b->wv_freq, 41u, 42u) - 0.5f);
  const float f = exp2f(ev);
  for(int k = 0; k < 3; k++) o[k] *= f * gain[k];
}

// the color params of the blurred areas, or of the sharp ones
typedef struct _color_params_t
{
  float hue_shift, rainbow, saturation, exposure, contrast, tint_hue, tint;
} _color_params_t;

static inline const _color_params_t *_color_params(const dt_iop_creativeeffects_params_t *p, const gboolean sharp)
{
  return (const _color_params_t *)(sharp ? &p->sharp_hue_shift : &p->blur_hue_shift);
}

static void _grade_init(const _color_params_t *d,
                        const dt_iop_order_iccprofile_info_t *const profile,
                        _grade_t *gr)
{
  gr->hue_shift = deg2radf(d->hue_shift);
  gr->rainbow = d->rainbow;
  gr->saturation = d->saturation;
  gr->exposure = d->exposure;
  gr->contrast = d->contrast;
  gr->tint = d->tint;
  gr->active = gr->hue_shift != 0.0f || gr->rainbow != 0.0f || gr->saturation != 0.0f
               || gr->exposure != 0.0f || gr->contrast != 0.0f || gr->tint != 0.0f;

  if(profile)
    for(int c = 0; c < 3; c++) gr->lum[c] = profile->matrix_in[1][c];
  else
  {
    const dt_aligned_pixel_t rec709 = { 0.2126f, 0.7152f, 0.0722f, 0.0f };
    copy_pixel(gr->lum, rec709);
  }
  gr->lum[3] = 0.0f;

  // the tint picks its color as the tint hue slider shows it, in display sRGB
  const float hue = d->tint_hue / 360.0f;
  _filter_gain(hue, profile, gr->lum, gr->tint_gain);
  if(gr->rainbow != 0.0f)
    for(int k = 0; k <= RAINBOW_STEPS; k++)
      _filter_gain(hue + (float)k / RAINBOW_STEPS, profile, gr->lum, gr->rainbow_gain[k]);
}

static inline float _luminance(const _grade_t *gr, const float *const rgb)
{
  return gr->lum[0] * rgb[0] + gr->lum[1] * rgb[1] + gr->lum[2] * rgb[2];
}

// pull a color toward gray at its own luminance until no channel is negative
static inline void _gamut_clip(const _grade_t *gr, float *const rgb)
{
  const float y = fmaxf(_luminance(gr, rgb), 0.0f);
  const float lo = fminf(rgb[0], fminf(rgb[1], rgb[2]));
  if(lo < 0.0f)
  {
    const float f = y / fmaxf(y - lo, 1e-9f);
    for(int c = 0; c < 3; c++) rgb[c] = y + (rgb[c] - y) * f;
  }
}

// grade a pixel by amount m. theta is its angle around the focus, which the
// rainbow turns into a hue that cycles once around it. Hue and saturation work
// on the chroma around the gray axis and keep the luminance, so that they
// stay out of the way of exposure and contrast
static inline void _grade(const _grade_t *gr, const float m, const float theta, float *const rgb)
{
  if(m <= 0.0f) return;
  const float y0 = _luminance(gr, rgb);
  if(y0 <= 0.0f) return;

  if(gr->tint > 0.0f)
  {
    const float t = gr->tint * m;
    for(int c = 0; c < 3; c++) rgb[c] *= 1.0f + t * (gr->tint_gain[c] - 1.0f);
  }

  if(gr->rainbow != 0.0f)
  {
    // a gel whose hue goes once around the color wheel around the focus,
    // starting from the tint hue straight right of it
    float u = (gr->rainbow > 0.0f ? theta : -theta) / (2.0f * M_PI_F);
    u = (u - floorf(u)) * RAINBOW_STEPS;
    const int i = MIN((int)u, RAINBOW_STEPS - 1);
    const float f = u - i;
    const float t = fabsf(gr->rainbow) * m;
    for(int c = 0; c < 3; c++)
    {
      const float gain = gr->rainbow_gain[i][c] + f * (gr->rainbow_gain[i + 1][c] - gr->rainbow_gain[i][c]);
      rgb[c] *= 1.0f + t * (gain - 1.0f);
    }
  }

  const float angle = m * gr->hue_shift;
  if(angle != 0.0f)
  {
    // rotation about the gray axis, which leaves the channel mean alone
    const float mean = (rgb[0] + rgb[1] + rgb[2]) / 3.0f;
    const float c0 = rgb[0] - mean, c1 = rgb[1] - mean, c2 = rgb[2] - mean;
    const float ca = cosf(angle);
    const float sa = sinf(angle) * 0.57735027f;
    rgb[0] = mean + ca * c0 + sa * (c2 - c1);
    rgb[1] = mean + ca * c1 + sa * (c0 - c2);
    rgb[2] = mean + ca * c2 + sa * (c1 - c0);
  }

  // back to the original luminance: the tints are filters of luminance 1 and
  // the rotation keeps the mean, but none of them keeps the luminance exactly
  const float y1 = _luminance(gr, rgb);
  if(y1 > 1e-9f)
    for(int c = 0; c < 3; c++) rgb[c] *= y0 / y1;
  _gamut_clip(gr, rgb);

  if(gr->saturation != 0.0f)
  {
    const float k = 1.0f + gr->saturation * m;
    for(int c = 0; c < 3; c++) rgb[c] = y0 + (rgb[c] - y0) * k;
    _gamut_clip(gr, rgb);
  }

  // contrast around middle gray in log space, on the luminance only
  float gain = exp2f(gr->exposure * m);
  if(gr->contrast != 0.0f)
    gain *= powf(y0 / 0.1845f, 0.7f * gr->contrast * m);
  for(int c = 0; c < 3; c++) rgb[c] *= gain;
}

// the vignette's gain at an offset from the image center, in pixels
static inline float _vignette(const float dx, const float dy, const float S, const float amount)
{
  return 1.0f - _smoothstep(0.35f, 1.15f, sqrtf(dx * dx + dy * dy) / S) * amount;
}

static inline float _aspect(const dt_iop_creativeeffects_params_t *d)
{
  return 1.0f + 4.0f * d->elongation;
}

// distance from the focus spot or slice; du, dv in short-side units, y up,
// and (nx, ny) the normal of the angle. An elongated spot is an ellipse along
// the angle, of the same area as the round one
static inline float _focus_dist(const dt_iop_creativeeffects_params_t *d,
                                const float du,
                                const float dv,
                                const float nx,
                                const float ny)
{
  if(d->shape == DT_CFX_SHAPE_SLICE) return fabsf(du * nx + dv * ny);
  if(d->elongation <= 0.0f) return sqrtf(du * du + dv * dv);
  const float along = du * ny - dv * nx;
  const float across = du * nx + dv * ny;
  const float aspect = _aspect(d);
  return sqrtf(along * along / aspect + across * across * aspect);
}

// the weight of a disc sample by where it falls in the disc, t from its
// center (0) to its edge (1): positive profiles brighten the rim, as
// soap-bubble bokeh, negative ones fade toward it, as creamy bokeh
static inline float _bokeh_weight(const float profile, const float t)
{
  const float t2 = t * t;
  return profile > 0.0f ? 1.0f + profile * (5.0f * t2 * t2 - 0.85f)
                        : 1.0f - profile * (2.0f * sqf(1.0f - t2) - 1.0f);
}

// highlights at or above which the highlight boost weighs samples more
#define HIGHLIGHT_KNEE 0.5f

// the extra weight of a bright sample, so that highlights win over their
// surroundings in the blur and bloom into discs instead of washing out
static inline float _highlight_weight(const float *const lum, const float boost, const float *const rgb)
{
  const float y = lum[0] * rgb[0] + lum[1] * rgb[1] + lum[2] * rgb[2];
  return y > HIGHLIGHT_KNEE ? powf(y / HIGHLIGHT_KNEE, boost) : 1.0f;
}

// the edge direction at a point of the flow field, which holds the smoothed
// structure tensor as its doubled-angle vector (Jxx - Jyy, 2 Jxy): that one
// interpolates without the sign flips of a direction. The direction comes
// back aligned with (px, py), the previous step's; FALSE where the field is
// flat and has no direction
static inline gboolean _flow_dir(const float *const restrict fa,
                                 const float *const restrict fb,
                                 const int w,
                                 const int h,
                                 const float x,
                                 const float y,
                                 const float px,
                                 const float py,
                                 float *dx,
                                 float *dy)
{
  const float a = _bilinear1(fa, w, h, x, y);
  const float b = _bilinear1(fb, w, h, x, y);
  const float len = sqrtf(a * a + b * b);
  if(len < 1e-12f) return FALSE;
  // half the angle: the gradient, then the edge across it
  const float c = a / len;
  const float gx = sqrtf(fmaxf(0.5f * (1.0f + c), 0.0f));
  const float gy = copysignf(sqrtf(fmaxf(0.5f * (1.0f - c), 0.0f)), b);
  const float tx = -gy, ty = gx;
  const float sgn = tx * px + ty * py < 0.0f ? -1.0f : 1.0f;
  *dx = sgn * tx;
  *dy = sgn * ty;
  return TRUE;
}

// one sample of a streak kernel, sdist along the streak from the pixel
static inline void _streak_sample(const _level_t *const levels,
                                  const _level_t *const rlevels,
                                  const int nlev,
                                  const float sx,
                                  const float sy,
                                  const float sdist,
                                  const float lev,
                                  const float rc,
                                  const float rmax,
                                  const float scatter,
                                  const float soft,
                                  const float ref,
                                  const float norm,
                                  const gboolean use_ca,
                                  const float cax,
                                  const float cay,
                                  const float *const lum,
                                  const float boost,
                                  float *const accum,
                                  float *const total)
{
  const float rn = _fetch1(rlevels, nlev, sx, sy, lev) * rmax;
  const float reff = rc + (rn - rc) * scatter;
  const float inside = 1.0f - _smoothstep(reff - soft, reff + soft, sdist);
  if(inside <= 0.001f) return;
  // taper so that streaks do not end abruptly
  const float nd = sdist / fmaxf(reff, 0.5f * ref);
  const float taper = expf(-1.25f * nd * nd);
  dt_aligned_pixel_t sc;
  _fetch_ca(levels, nlev, sx, sy, lev, use_ca, cax, cay, sc);
  float wgt = norm * inside * taper / (reff / ref + 1.0f);
  if(boost > 0.0f) wgt *= _highlight_weight(lum, boost, sc);
  for_each_channel(k) accum[k] += sc[k] * wgt;
  *total += wgt;
}

// the prism ghost's channels are displaced by this much more or less than
// its distance, red the furthest, as a prism disperses
#define GHOST_DISPERSION 0.06f

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  if(!dt_iop_have_required_input_format(4, self, piece->colors, ivoid, ovoid, roi_in, roi_out))
    return;

  const dt_iop_creativeeffects_data_t *const d = piece->data;
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;

  dt_iop_creativeeffects_display_t display = DT_CFX_DISPLAY_NONE;
  if(self->dev->gui_attached && g && dt_pipe_is_full(piece->pipe))
  {
    dt_iop_gui_enter_critical_section(self);
    display = g->display;
    dt_iop_gui_leave_critical_section(self);
  }
  if(display != DT_CFX_DISPLAY_NONE)
    piece->pipe->mask_display = DT_DEV_PIXELPIPE_DISPLAY_PASSTHRU;

  const float *const restrict in = (const float *)ivoid;
  float *const restrict out = (float *)ovoid;
  const int w = roi_in->width;
  const int h = roi_in->height;
  const int ox = roi_out->x - roi_in->x;
  const int oy = roi_out->y - roi_in->y;
  const size_t npix = (size_t)w * h;

  _geometry_t geo;
  _get_geometry(d, piece, roi_in->scale, &geo);
  const float S = geo.short_side;
  const float ref = geo.ref;

  // the preview keeps the maps the pickers read
  const gboolean keep_maps = self->dev->gui_attached && g && dt_pipe_is_preview(piece->pipe);
  const gboolean need_detail = d->detail_weight != 0.0f || display == DT_CFX_DISPLAY_DETAIL || keep_maps;
  const gboolean motion = d->kernel != DT_CFX_KERNEL_DISC;
  const gboolean flow = d->kernel == DT_CFX_KERNEL_FLOW;
  const gboolean need_grad = need_detail || flow;
  const gboolean need_hue = d->hue_weight != 0.0f;

  float *const restrict luma = dt_alloc_align_float(npix);
  float *const restrict hue = dt_alloc_align_float(npix);
  float *const restrict sat = dt_alloc_align_float(npix);
  float *const restrict detail = dt_alloc_align_float(npix);
  float *const restrict smooth = dt_alloc_align_float(npix);
  float *const restrict rmap = dt_alloc_align_float(npix);
  // the edge flow field, see _flow_dir
  float *const restrict flow_a = flow ? dt_alloc_align_float(npix) : NULL;
  float *const restrict flow_b = flow ? dt_alloc_align_float(npix) : NULL;
  float *const restrict halo = d->halation > 0.0f ? dt_alloc_align_float(npix) : NULL;
  _level_t levels[MAX_LEVELS] = { { 0 } };
  _level_t rlevels[MAX_LEVELS] = { { 0 } };
  int nlev = 1;

  if(!luma || !hue || !sat || !detail || !smooth || !rmap || (flow && (!flow_a || !flow_b))
     || (d->halation > 0.0f && !halo))
  {
    dt_iop_copy_image_roi(out, in, 4, roi_in, roi_out);
    dt_iop_set_module_trouble_message(self, _("creative effects"),
                                      _("not enough memory, the effect was skipped"), NULL);
    goto cleanup;
  }

  // ---- pass 1: pixel properties --------------------------------------------
  const dt_iop_order_iccprofile_info_t *const profile = dt_ioppr_get_pipe_work_profile_info(piece->pipe);

  DT_OMP_FOR()
  for(size_t k = 0; k < npix; k++)
  {
    float l, hh, ss;
    _pixel_properties(in + 4 * k, profile, &l, &hh, &ss);
    luma[k] = _lightness(l);
    hue[k] = hh;
    sat[k] = ss;
    // perceptual lightness, unclipped, so that detail counts the same in
    // shadows and highlights
    if(need_grad) detail[k] = cbrtf(fmaxf(l, 0.0f));
  }

  // ---- pass 1b: detail, how busy the neighborhood is -----------------------
  if(need_grad)
  {
    // sample the gradient one reference pixel apart, on a lightness
    // prefiltered to that scale, so that the detail measure does not change
    // with the zoom level
    const float step = fmaxf(ref, 1.0f);
    const float gain = fminf(ref, 1.0f);
    const float maxv = 1e3f, minv = 0.0f;
    const float *src = detail;
    if(ref > 1.25f)
    {
      dt_gaussian_t *gauss = dt_gaussian_init(w, h, 1, &maxv, &minv, 0.5f * ref, DT_IOP_GAUSSIAN_ZERO);
      if(gauss)
      {
        dt_gaussian_blur(gauss, detail, smooth);
        dt_gaussian_free(gauss);
        src = smooth;
      }
    }

    // the blur map is not built yet: hold the gradient there
    float *const restrict grad = rmap;
    DT_OMP_FOR()
    for(int y = 0; y < h; y++)
      for(int x = 0; x < w; x++)
      {
        const float fx = x, fy = y;
        const float tl = _bilinear1(src, w, h, fx - step, fy - step);
        const float tc = _bilinear1(src, w, h, fx, fy - step);
        const float tr = _bilinear1(src, w, h, fx + step, fy - step);
        const float ml = _bilinear1(src, w, h, fx - step, fy);
        const float mr = _bilinear1(src, w, h, fx + step, fy);
        const float bl = _bilinear1(src, w, h, fx - step, fy + step);
        const float bc = _bilinear1(src, w, h, fx, fy + step);
        const float br = _bilinear1(src, w, h, fx + step, fy + step);
        const float gx = -tl - 2.0f * ml - bl + tr + 2.0f * mr + br;
        const float gy = -tl - 2.0f * tc - tr + bl + 2.0f * bc + br;
        const size_t k = (size_t)y * w + x;
        grad[k] = sqrtf(gx * gx + gy * gy) * gain;
        if(flow)
        {
          flow_a[k] = gx * gx - gy * gy;
          flow_b[k] = 2.0f * gx * gy;
        }
      }

    if(flow)
    {
      // the tensor averaged over a wider area than the detail is, or the
      // strokes wander with every bit of texture
      const float fmax = 1e9f, fmin = -1e9f;
      dt_gaussian_t *gauss = dt_gaussian_init(w, h, 1, &fmax, &fmin, geo.sigma_flow, DT_IOP_GAUSSIAN_ZERO);
      if(gauss)
      {
        dt_gaussian_blur(gauss, flow_a, flow_a);
        dt_gaussian_blur(gauss, flow_b, flow_b);
        dt_gaussian_free(gauss);
      }
    }
  }

  if(need_detail)
  {
    float *const restrict grad = rmap;
    const float maxv = 1e3f, minv = 0.0f;
    // average over a couple of reference pixels: a busy area reads busy
    // between its edges too, not only on them
    dt_gaussian_t *gauss = dt_gaussian_init(w, h, 1, &maxv, &minv, fmaxf(2.0f * ref, 0.5f), DT_IOP_GAUSSIAN_ZERO);
    if(gauss)
    {
      dt_gaussian_blur(gauss, grad, grad);
      dt_gaussian_free(gauss);
    }

    // log scale: a clear sky reads about 0.1, foliage 0.5 and fine
    // architecture near 1, so that the range markers spread over the slider
    const float g0 = 0.02f;
    const float norm = 1.0f / log1pf(0.6f / g0);
    DT_OMP_FOR()
    for(size_t k = 0; k < npix; k++)
      detail[k] = CLAMPF(log1pf(grad[k] / g0) * norm, 0.0f, 1.0f);
  }
  else
    memset(detail, 0, sizeof(float) * npix);

  if(keep_maps)
  {
    dt_iop_gui_enter_critical_section(self);
    if(!g->picker_maps || g->picker_roi.width != w || g->picker_roi.height != h)
    {
      dt_free_align(g->picker_maps);
      g->picker_maps = dt_alloc_align_float(DT_CFX_PLANES * npix);
    }
    if(g->picker_maps)
    {
      float *const restrict maps = g->picker_maps;
      memcpy(maps + DT_CFX_PLANE_DETAIL * npix, detail, sizeof(float) * npix);
      memcpy(maps + DT_CFX_PLANE_LUMA * npix, luma, sizeof(float) * npix);
      memcpy(maps + DT_CFX_PLANE_SAT * npix, sat, sizeof(float) * npix);
      DT_OMP_FOR_SIMD()
      for(size_t k = 0; k < npix; k++)
      {
        maps[DT_CFX_PLANE_HUE * npix + k] = _hue_pos(hue[k]);
        maps[DT_CFX_PLANE_HUE_WEIGHT * npix + k] = _hue_gate(sat[k]);
      }
      g->picker_roi = *roi_in;
    }
    dt_iop_gui_leave_critical_section(self);
  }

  // ---- pass 1c: the blur map r(x, y) ---------------------------------------
  const float fx_px = d->center_x * geo.img_w;
  const float fy_px = d->center_y * geo.img_h;
  const float slice = deg2radf(d->slice_angle);
  // normal of the slice in y-up coordinates
  const float nx = -sinf(slice);
  const float ny = cosf(slice);
  const float spatial_span = d->transition;

  DT_OMP_FOR()
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      const size_t k = (size_t)y * w + x;
      const float dist = _focus_dist(d, (roi_in->x + x - fx_px) / S, -(roi_in->y + y - fy_px) / S, nx, ny);
      const float spatial = powf(CLAMPF((dist - d->sweet_size) / spatial_span, 0.0f, 1.0f), d->falloff);

      const float spatial_match = _polarity(spatial, d->spatial_invert);
      const float luma_match = _polarity(_luma_select(luma[k], d), d->luma_invert);
      const float sat_match = _polarity(_sat_select(sat[k], d), d->sat_invert);
      const float hue_match = need_hue ? _polarity(_hue_select(hue[k], sat[k], d), d->hue_invert) : 0.0f;
      const float detail_match = _polarity(_detail_select(detail[k], d), d->detail_invert);

      float r;
      // added, the criteria unite. multiplied, they intersect as a parametric
      // mask's do, and the base amount is the blur where all of them are met:
      // with every weight at 0, both leave the image alone
      if(d->combine == DT_CFX_COMBINE_ADD)
        r = d->base_offset + d->spatial_weight * spatial_match + d->luma_weight * luma_match
            + d->sat_weight * sat_match + d->detail_weight * detail_match + d->hue_weight * hue_match;
      else
        r = d->base_offset * _scale_term(spatial_match, d->spatial_weight)
            * _scale_term(luma_match, d->luma_weight) * _scale_term(sat_match, d->sat_weight)
            * _scale_term(detail_match, d->detail_weight) * _scale_term(hue_match, d->hue_weight);
      rmap[k] = CLAMPF(r, 0.0f, 1.0f);
    }

  // ---- pass 2: smooth the map ----------------------------------------------
  if(geo.sigma_map >= 0.3f)
  {
    const float maxv = 1.0f, minv = 0.0f;
    dt_gaussian_t *gauss = dt_gaussian_init(w, h, 1, &maxv, &minv, geo.sigma_map, DT_IOP_GAUSSIAN_ZERO);
    if(gauss)
    {
      dt_gaussian_blur(gauss, rmap, rmap);
      dt_gaussian_free(gauss);
    }
  }

  if(d->map_brightness != 0.0f || d->map_contrast != 0.0f)
  {
    const float tone_b = d->map_brightness;
    const float tone_e = expf(3.0f * d->map_contrast);
    DT_OMP_FOR_SIMD()
    for(size_t k = 0; k < npix; k++) rmap[k] = _map_tone(rmap[k], tone_b, tone_e);
  }

  // content blur ramps up along the same falloff as the position blur, so
  // the zone eases into the blur. protecting after smoothing keeps the map
  // from bleeding into the zone; only the pixels' own radii drop, and blurry
  // neighbors still scatter onto them where the transition is narrow
  // a position weight of 0 leaves the focus shape without any effect. the
  // protection fades in over the lower half of the weight only: scaling it
  // all the way leaks content blur into the zone at the usual weights
  const float protect = d->protect * fminf(1.0f, 2.0f * d->spatial_weight);
  if(protect > 0.0f)
  {
    // an inverted position makes the area past the transition the sharp zone
    const gboolean inverted = d->spatial_invert;
    DT_OMP_FOR()
    for(int y = 0; y < h; y++)
      for(int x = 0; x < w; x++)
      {
        const float dist = _focus_dist(d, (roi_in->x + x - fx_px) / S, -(roi_in->y + y - fy_px) / S, nx, ny);
        const float spatial = powf(CLAMPF((dist - d->sweet_size) / spatial_span, 0.0f, 1.0f), d->falloff);
        const float gate = inverted ? 1.0f - spatial : spatial;
        rmap[(size_t)y * w + x] *= 1.0f - protect * (1.0f - gate);
      }
  }

  // ---- diagnostic displays -------------------------------------------------
  if(display != DT_CFX_DISPLAY_NONE)
  {
    DT_OMP_FOR()
    for(int j = 0; j < roi_out->height; j++)
      for(int i = 0; i < roi_out->width; i++)
      {
        const size_t ki = (size_t)(j + oy) * w + (i + ox);
        float *const o = out + 4 * ((size_t)j * roi_out->width + i);
        if(display == DT_CFX_DISPLAY_BLUR_MAP)
        {
          // the heat colors over a dim gray image, which shows where the map
          // lies on the picture: sharp areas read as plain gray
          dt_aligned_pixel_t heat;
          _heat_map(rmap[ki], heat);
          const float f = (luma[ki] + 0.16f) / 1.16f;
          const float gray = 0.4f * f * f * f;
          for(int c = 0; c < 3; c++) o[c] = gray + 0.55f * (heat[c] - gray);
        }
        else if(display == DT_CFX_DISPLAY_DETAIL)
        {
          // gray detail levels, the selected ones tinted amber
          const float v = sqf(detail[ki]);
          const float m = 0.65f * _polarity(_detail_select(detail[ki], d), d->detail_invert);
          const float amber[3] = { 1.0f, 0.45f, 0.05f };
          for(int c = 0; c < 3; c++)
            o[c] = v + m * (amber[c] * (0.15f + 0.85f * v) - v);
        }
        else
        {
          // the selected areas in color, the rest in dim gray
          const float m = display == DT_CFX_DISPLAY_HUE
                              ? _polarity(_hue_select(hue[ki], sat[ki], d), d->hue_invert)
                          : display == DT_CFX_DISPLAY_LUMA ? _polarity(_luma_select(luma[ki], d), d->luma_invert)
                                                           : _polarity(_sat_select(sat[ki], d), d->sat_invert);
          const float f = (luma[ki] + 0.16f) / 1.16f;
          const float gray = 0.4f * f * f * f;
          for(int c = 0; c < 3; c++)
            o[c] = gray + m * (in[4 * ki + c] - gray);
        }
        o[3] = in[4 * ki + 3];
      }
    goto cleanup;
  }

  // ---- pass 3: optical kernel ----------------------------------------------
  // a map without any blur leaves the image alone, but for the vignette: the
  // soft edges of the kernel's discs would still mix in a few neighbors
  _grade_t blur_grade, sharp_grade;
  _grade_init(_color_params(d, FALSE), profile, &blur_grade);
  _grade_init(_color_params(d, TRUE), profile, &sharp_grade);
  const float *const lum = blur_grade.lum;

  // halation: the light above the knee, spread wide and added back red, as
  // the light film's base reflects into its red layer
  const float hal_amount = 0.9f * d->halation;
  dt_aligned_pixel_t hal_gain = { 0.0f, 0.0f, 0.0f, 0.0f };
  if(halo)
  {
    _filter_gain(12.0f / 360.0f, profile, lum, hal_gain);
    DT_OMP_FOR()
    for(size_t k = 0; k < npix; k++)
    {
      const float *const px = in + 4 * k;
      halo[k] = fmaxf(lum[0] * px[0] + lum[1] * px[1] + lum[2] * px[2] - HIGHLIGHT_KNEE, 0.0f);
    }
    const float maxv = 1e9f, minv = 0.0f;
    dt_gaussian_t *gauss = dt_gaussian_init(w, h, 1, &maxv, &minv, fmaxf(geo.sigma_halo, 0.5f), DT_IOP_GAUSSIAN_ZERO);
    if(gauss)
    {
      dt_gaussian_blur(gauss, halo, halo);
      dt_gaussian_free(gauss);
    }
    // only the light spread beyond its source: added inside a bright area as
    // well, it would tint the whole area instead of glowing around it
    DT_OMP_FOR()
    for(size_t k = 0; k < npix; k++)
    {
      const float *const px = in + 4 * k;
      const float own = fmaxf(lum[0] * px[0] + lum[1] * px[1] + lum[2] * px[2] - HIGHLIGHT_KNEE, 0.0f);
      halo[k] = fmaxf(halo[k] - own, 0.0f);
    }
  }

  _backdrop_t bd;
  _backdrop_init(d, &geo, profile, lum, &bd);

  gboolean any_blur = FALSE;
  for(size_t k = 0; k < npix && !any_blur; k++) any_blur = rmap[k] > 0.0f;
  if(!any_blur)
  {
    const float amount = d->vignette * 0.85f;
    const float cx = 0.5f * geo.img_w - roi_in->x;
    const float cy = 0.5f * geo.img_h - roi_in->y;
    // with an empty map, the image is all sharp
    DT_OMP_FOR()
    for(int j = 0; j < roi_out->height; j++)
      for(int i = 0; i < roi_out->width; i++)
      {
        const float *const px = in + 4 * ((size_t)(j + oy) * w + (i + ox));
        float *const o = out + 4 * ((size_t)j * roi_out->width + i);
        const float vig = _vignette(i + ox - cx, j + oy - cy, S, amount);
        const float hal = halo ? hal_amount * halo[(size_t)(j + oy) * w + (i + ox)] : 0.0f;
        for(int c = 0; c < 3; c++) o[c] = (px[c] + hal * hal_gain[c]) * vig;
        if(sharp_grade.active)
          _grade(&sharp_grade, 1.0f, atan2f(-(roi_in->y + j + oy - fy_px), roi_in->x + i + ox - fx_px), o);
        _backdrop(&bd, roi_in->x + i + ox, roi_in->y + j + oy, 0.0f, o);
        o[3] = px[3];
      }
    goto cleanup;
  }

  const float rmax = geo.max_radius;
  const float stretch_max = motion ? 1.0f : 1.0f + fabsf(d->swirl) * 1.45f;

  // pyramid of 2x box-downsampled copies: kernels whose samples are further
  // apart than a pixel read from a prefiltered level instead of aliasing.
  // the blur map gets one too: read point-wise, a neighbor's disc switches
  // on and off as a sample crosses an edge of the map, which draws copies of
  // that edge one sample offset apart
  levels[0] = (_level_t){ in, w, h };
  rlevels[0] = (_level_t){ rmap, w, h };
  const gboolean use_ghost = d->ghost > 0.0f && d->ghost_shift > 0.0f;
  const float ghost_lev = log2f(fmaxf(geo.ghost_blur, 1.0f));
  const int wanted = MAX(1 + (int)ceilf(log2f(fmaxf(rmax * stretch_max / 4.0f, 1.0f))),
                         use_ghost ? 2 + (int)ceilf(ghost_lev) : 1);
  for(int l = 1; l < MIN(wanted, MAX_LEVELS); l++)
  {
    const int pw = levels[l - 1].w;
    const int ph = levels[l - 1].h;
    if(pw < 2 && ph < 2) break;
    const int lw = (pw + 1) / 2;
    const int lh = (ph + 1) / 2;
    float *buf = dt_alloc_align_float((size_t)4 * lw * lh);
    float *rbuf = dt_alloc_align_float((size_t)lw * lh);
    if(!buf || !rbuf)
    {
      dt_free_align(buf);
      dt_free_align(rbuf);
      break;
    }
    _downsample(levels[l - 1].buf, pw, ph, buf, lw, lh);
    _downsample1(rlevels[l - 1].buf, pw, ph, rbuf, lw, lh);
    levels[l] = (_level_t){ buf, lw, lh };
    rlevels[l] = (_level_t){ rbuf, lw, lh };
    nlev = l + 1;
  }

  // the golden-angle spiral directions are the same for every sample count
  float spiral[DISC_MAX_SAMPLES + 1][2];
  for(int s = 1; s <= DISC_MAX_SAMPLES; s++)
  {
    spiral[s][0] = cosf(s * GOLDEN_ANGLE);
    spiral[s][1] = sinf(s * GOLDEN_ANGLE);
  }

  const float scatter = d->scatter;
  // the center's share of the result rises steeply with its weight, so a
  // linear slider would put most of the visible change near 0
  const float glow = sqf(d->glow);
  const gboolean use_ca = d->ca > 0.005f;
  const float base_angle = deg2radf(d->motion_angle);
  const float hue_angle = deg2radf(d->hue_to_angle);
  const float vig_amount = d->vignette * 0.85f;
  const float vcx = 0.5f * geo.img_w;
  const float vcy = 0.5f * geo.img_h;
  const float bokeh = d->bokeh;
  const gboolean use_bokeh = bokeh != 0.0f;
  const float boost = 3.0f * d->highlights;
  const float ghost_amount = 0.5f * d->ghost;
  // the ghost reads from behind each pixel, which moves the copy ahead
  const float ghost_dx = -d->ghost_shift * S * cosf(deg2radf(d->ghost_angle));
  const float ghost_dy = d->ghost_shift * S * sinf(deg2radf(d->ghost_angle));
  // the noise of both textures is laid out in short sides of the full image,
  // so it looks the same in the preview, zoomed in and exported
  const gboolean use_glass = d->glass > 0.0f;
  const float glass_amp = GLASS_REACH * d->glass * S;
  const float glass_freq = 1.0f / fmaxf(d->glass_size * S, 1e-3f);
  // grains smaller than a pixel average out: their contrast falls with
  // their size, and the noise is read once per pixel
  const float grain_cell = GRAIN_SIZE * S;
  const float grain_freq = 1.0f / fmaxf(grain_cell, 1.0f);
  const float grain_amp = 0.75f * d->grain * fminf(grain_cell, 1.0f);

  DT_OMP_FOR()
  for(int j = 0; j < roi_out->height; j++)
    for(int i = 0; i < roi_out->width; i++)
    {
      const float xi = i + ox;
      const float yi = j + oy;
      // a per-pixel offset of the sample pattern, in image coordinates so that
      // it stays put while panning, turns the edge copies left by a fixed
      // pattern into fine dither
      const float jitter = _ign(roi_in->x + xi, roi_in->y + yi);
      const size_t kc = (size_t)(j + oy) * w + (i + ox);
      const float r01 = rmap[kc];
      const float rc = r01 * rmax;

      // glass: the whole kernel gathers from a displaced center, as if the
      // blurred image were seen through the glass. The blur map is still read
      // at the pixel itself, so the sharp areas stay in place
      float x = xi, y = yi;
      if(use_glass && r01 > 0.0f)
      {
        const float gu = (roi_in->x + xi) * glass_freq;
        const float gv = (roi_in->y + yi) * glass_freq;
        const float amp = glass_amp * r01;
        x = CLAMPF(xi + amp * _glass_noise(gu, gv, 1u), 0.0f, w - 1.0f);
        y = CLAMPF(yi + amp * _glass_noise(gu, gv, 2u), 0.0f, h - 1.0f);
      }

      // radial and tangential basis around the focus, y up
      const float du = (roi_in->x + xi - fx_px) / S;
      const float dv = -(roi_in->y + yi - fy_px) / S;
      const float dist = sqrtf(du * du + dv * dv);
      const float radx = dist > 1e-4f ? du / dist : 1.0f;
      const float rady = dist > 1e-4f ? dv / dist : 0.0f;
      const float tanx = -rady;
      const float tany = radx;

      const float swirl = d->swirl * r01;
      const float stretch = 1.0f + fabsf(swirl) * 1.45f;
      const float squeeze = 1.0f / (1.0f + fabsf(swirl) * 0.55f);

      // red sampled outward, blue inward
      const float ca_len = d->ca * r01 * dist * 0.022f * S;
      const float cax = radx * ca_len;
      const float cay = -rady * ca_len;

      const float rc_ref = rc / ref;
      const float c_energy = motion ? 1.0f / (rc_ref + 1.0f) : 1.0f / (rc_ref * rc_ref + 1.0f);
      dt_aligned_pixel_t col;
      if(use_glass)
        _bilinear4(&levels[0], x, y, col);
      else
        copy_pixel(col, in + 4 * kc);
      if(use_ca)
      {
        dt_aligned_pixel_t tmp;
        _bilinear4(&levels[0], x + cax, y + cay, tmp);
        col[0] = tmp[0];
        _bilinear4(&levels[0], x - cax, y - cay, tmp);
        col[2] = tmp[2];
      }

      // pure gather only needs rc; scatter-as-gather must look as far as
      // the largest radius a neighbor may have
      const float search = rc + (rmax - rc) * scatter;

      // the prototype weighs the center as one sample, however much area each
      // sample stands for, so the sharp pixel shines through wide blurs. glow 0
      // gives it the weight of one reference pixel of area instead, as a lens does
      float c_weight = c_energy;
      dt_aligned_pixel_t accum = { 0.0f, 0.0f, 0.0f, 0.0f };
      float total = 0.0f;

      if(search > 0.35f)
      {
        if(!motion)
        {
          const int n = CLAMP((int)ceilf(DISC_BASE_SAMPLES * sqf(search / (18.0f * ref))),
                              DISC_BASE_SAMPLES, DISC_MAX_SAMPLES);
          // more samples must not outweigh the center pixel
          const float norm = (float)DISC_BASE_SAMPLES / n;
          const float spacing = search * sqrtf(M_PI_F * stretch * squeeze / n);
          const float lev = CLAMPF(log2f(fmaxf(spacing, 1.0f)), 0.0f, nlev - 1.0f);
          const float soft = fmaxf(0.85f * ref, 0.5f * spacing);
          const float c_area = c_energy * norm * sqf(ref / spacing);
          c_weight = c_area + (c_energy - c_area) * glow;
          const float rot = swirl * 1.5f + jitter * 2.0f * M_PI_F;
          const float cr = cosf(rot);
          const float sr = sinf(rot);

          for(int s = 1; s <= n; s++)
          {
            const float frac = sqrtf(((float)s - jitter) / n);
            const float lx = (spiral[s][0] * cr - spiral[s][1] * sr) * frac;
            const float ly = (spiral[s][0] * sr + spiral[s][1] * cr) * frac;
            const float ux = radx * lx * squeeze + tanx * ly * stretch;
            const float uy = rady * lx * squeeze + tany * ly * stretch;
            const float sx = CLAMPF(x + ux * search, 0.0f, w - 1.0f);
            const float sy = CLAMPF(y - uy * search, 0.0f, h - 1.0f);
            const float sdist = frac * search;
            const float rn = _fetch1(rlevels, nlev, sx, sy, lev) * rmax;
            const float reff = rc + (rn - rc) * scatter;
            const float inside = 1.0f - _smoothstep(reff - soft, reff + soft, sdist);
            if(inside > 0.001f)
            {
              dt_aligned_pixel_t sc;
              _fetch_ca(levels, nlev, sx, sy, lev, use_ca, cax, cay, sc);
              float wgt = norm * inside / (sqf(reff / ref) + 1.0f);
              if(use_bokeh) wgt *= _bokeh_weight(bokeh, fminf(sdist / fmaxf(reff, 1e-3f), 1.0f));
              if(boost > 0.0f) wgt *= _highlight_weight(lum, boost, sc);
              for_each_channel(k) accum[k] += sc[k] * wgt;
              total += wgt;
            }
          }
        }
        else
        {
          const float a = base_angle + hue_angle * hue[kc];
          const float ca_ = cosf(a);
          const float sa_ = sinf(a);

          const int n = CLAMP((int)ceilf(search / (0.9f * ref)), LINE_BASE_SAMPLES, LINE_MAX_SAMPLES);
          const float norm = (float)LINE_BASE_SAMPLES / n;
          const float spacing = search / n;
          const float lev = CLAMPF(log2f(fmaxf(spacing, 1.0f)), 0.0f, nlev - 1.0f);
          const float soft = fmaxf(ref, 0.5f * spacing);
          const float c_area = c_energy * norm * ref / spacing;
          c_weight = c_area + (c_energy - c_area) * glow;

          if(flow)
          {
            // follow the edges: trace the flow field both ways from the
            // pixel, turned by the motion angle, one midpoint step a sample
            float ex = 1.0f, ey = 0.0f;
            _flow_dir(flow_a, flow_b, w, h, x, y, 1.0f, 0.0f, &ex, &ey);
            for(int side = -1; side <= 1; side += 2)
            {
              float px = x, py = y;
              float rx = side * ex, ry = side * ey;
              float travelled = 0.0f;
              for(int s = 1; s <= n; s++)
              {
                const float sdist = ((float)s - jitter) / n * search;
                const float step = sdist - travelled;
                travelled = sdist;
                const float mx = px + (rx * ca_ + ry * sa_) * 0.5f * step;
                const float my = py + (ry * ca_ - rx * sa_) * 0.5f * step;
                _flow_dir(flow_a, flow_b, w, h, mx, my, rx, ry, &rx, &ry);
                px = CLAMPF(px + (rx * ca_ + ry * sa_) * step, 0.0f, w - 1.0f);
                py = CLAMPF(py + (ry * ca_ - rx * sa_) * step, 0.0f, h - 1.0f);
                _streak_sample(levels, rlevels, nlev, px, py, sdist, lev, rc, rmax, scatter, soft, ref, norm,
                               use_ca, cax, cay, lum, boost, accum, &total);
              }
            }
          }
          else
          {
            float dirx, diry;
            if(d->kernel == DT_CFX_KERNEL_LINEAR)
            {
              dirx = ca_;
              diry = sa_;
            }
            else
            {
              const float bx = d->kernel == DT_CFX_KERNEL_ZOOM ? radx : tanx;
              const float by = d->kernel == DT_CFX_KERNEL_ZOOM ? rady : tany;
              dirx = bx * ca_ - by * sa_;
              diry = bx * sa_ + by * ca_;
            }

            for(int s = 1; s <= n; s++)
            {
              const float sdist = ((float)s - jitter) / n * search;
              for(int side = -1; side <= 1; side += 2)
              {
                const float sx = CLAMPF(x + dirx * sdist * side, 0.0f, w - 1.0f);
                const float sy = CLAMPF(y - diry * sdist * side, 0.0f, h - 1.0f);
                _streak_sample(levels, rlevels, nlev, sx, sy, sdist, lev, rc, rmax, scatter, soft, ref, norm,
                               use_ca, cax, cay, lum, boost, accum, &total);
              }
            }
          }
        }
      }

      if(boost > 0.0f) c_weight *= _highlight_weight(lum, boost, col);
      for_each_channel(k) accum[k] += col[k] * c_weight;
      total += c_weight;

      float *const o = out + 4 * ((size_t)j * roi_out->width + i);
      const float scale = 1.0f / fmaxf(total, 1e-5f);
      for(int k = 0; k < 3; k++) o[k] = accum[k] * scale;

      if(use_ghost && r01 > 0.0f)
      {
        // a blurred copy of the image from further along the ghost's
        // direction, each channel from a little further or closer. It
        // replaces part of the image, as a prism passes on less light where
        // it reflects more, or the sharp zone looks dark beside the ghost.
        // Past the image border there is nothing to reflect: the ghost fades
        // out instead of smearing the border pixels
        const float gxi = roi_in->x + xi + ghost_dx;
        const float gyi = roi_in->y + yi + ghost_dy;
        const float border = fminf(fminf(gxi, geo.img_w - gxi), fminf(gyi, geo.img_h - gyi));
        const float gk = ghost_amount * r01 * _smoothstep(-0.5f * geo.ghost_blur, geo.ghost_blur, border);
        if(gk > 0.0f)
          for(int c = 0; c < 3; c++)
          {
            const float f = 1.0f + (1 - c) * GHOST_DISPERSION;
            dt_aligned_pixel_t gc;
            _fetch(levels, nlev, x + ghost_dx * f, y + ghost_dy * f, ghost_lev, gc);
            o[c] += gk * (gc[c] - o[c]);
          }
      }
      if(halo)
        for(int k = 0; k < 3; k++) o[k] += hal_amount * halo[kc] * hal_gain[k];

      const float vig = _vignette(roi_in->x + xi - vcx, roi_in->y + yi - vcy, S, vig_amount);
      for(int k = 0; k < 3; k++) o[k] *= vig;
      const float theta = atan2f(dv, du);
      if(blur_grade.active) _grade(&blur_grade, r01, theta, o);
      if(sharp_grade.active) _grade(&sharp_grade, 1.0f - r01, theta, o);
      _backdrop(&bd, roi_in->x + xi, roi_in->y + yi, r01, o);
      // grain last, so that no grade sharpens or flattens it. A factor on all
      // three channels, as film grain is a density: even in every tone, and
      // the hue is left alone
      if(grain_amp > 0.0f && r01 > 0.0f)
      {
        const float n = _value_noise((roi_in->x + xi) * grain_freq, (roi_in->y + yi) * grain_freq, 3u);
        const float f = exp2f(grain_amp * r01 * n);
        for(int k = 0; k < 3; k++) o[k] *= f;
      }
      o[3] = in[4 * kc + 3];
    }

cleanup:
  for(int l = 1; l < MAX_LEVELS; l++)
  {
    dt_free_align((void *)levels[l].buf);
    dt_free_align((void *)rlevels[l].buf);
  }
  dt_free_align(luma);
  dt_free_align(hue);
  dt_free_align(sat);
  dt_free_align(detail);
  dt_free_align(smooth);
  dt_free_align(rmap);
  dt_free_align(flow_a);
  dt_free_align(flow_b);
  dt_free_align(halo);
}

// ---------------------------------------------------------------------------
// presets
// ---------------------------------------------------------------------------

#ifdef HAVE_OPENCL
// what every kernel reads: cfx_params_t in data/kernels/creativeeffects.cl,
// with the same members in the same order. Ints and floats only, so that
// both compilers lay it out alike
typedef struct _cl_params_t
{
  int w, h, ow, oh, ox, oy;
  float rx, ry, S, ref, img_w, img_h;
  int shape, spatial_invert;
  float fx, fy, nx, ny, elongation, aspect, sweet, transition, falloff, protect;
  int combine, need_hue, has_detail, display;
  int inv_luma, inv_sat, inv_detail, inv_hue;
  float base, w_spatial, w_luma, w_sat, w_detail, w_hue, tone_b, tone_e;
  float luma_r[4], sat_r[4], detail_r[4], hue_r[4];
  float to_srgb[9];
  float lum[3];
  float step, grad_gain, detail_g0, detail_norm;
  int kern, motion, flow, nlev, use_ca, use_bokeh, use_ghost, use_glass, use_halo, sharp_active, blur_active;
  int lv_off[MAX_LEVELS], lv_w[MAX_LEVELS], lv_h[MAX_LEVELS];
  float rmax, scatter, glow, swirl, bokeh, boost, base_angle, hue_angle, ca, vig_amount;
  float ghost_amount, ghost_dx, ghost_dy, ghost_lev, ghost_blur;
  float glass_amp, glass_freq, grain_amp, grain_freq;
  float hal_amount;
  float hal_gain[3];
  _backdrop_t bd;
} _cl_params_t;

// a grade as the kernels read it, see GRADE_SIZE there
static void _grade_pack(const _grade_t *gr, float *const out)
{
  float *const o = out;
  o[0] = gr->hue_shift;
  o[1] = gr->rainbow;
  o[2] = gr->saturation;
  o[3] = gr->exposure;
  o[4] = gr->contrast;
  o[5] = gr->tint;
  o[6] = 0.0f;
  o[7] = 0.0f;
  for(int c = 0; c < 4; c++) o[8 + c] = gr->tint_gain[c];
  for(int k = 0; k <= RAINBOW_STEPS; k++)
    for(int c = 0; c < 4; c++) o[12 + 4 * k + c] = gr->rainbow ? gr->rainbow_gain[k][c] : 0.0f;
}

static cl_int _gauss_cl(const int devid,
                        cl_mem in,
                        cl_mem out,
                        const int w,
                        const int h,
                        const float sigma,
                        const float minv,
                        const float maxv)
{
  dt_gaussian_cl_t *g = dt_gaussian_init_cl(devid, w, h, 1, &maxv, &minv, sigma, DT_IOP_GAUSSIAN_ZERO);
  if(!g) return DT_OPENCL_PROCESS_CL;
  const cl_int err = dt_gaussian_blur_cl_buffer(g, in, out);
  dt_gaussian_free_cl(g);
  return err;
}

int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  const dt_iop_creativeeffects_data_t *const d = piece->data;
  const dt_iop_creativeeffects_global_data_t *const gd = self->global_data;
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  if(piece->colors != 4) return DT_OPENCL_PROCESS_CL;

  // the kernels convert with the work profile's matrix alone: a profile with
  // a tone curve goes to process()
  const dt_iop_order_iccprofile_info_t *const profile = dt_ioppr_get_pipe_work_profile_info(piece->pipe);
  if(profile
     && (profile->nonlinearlut || dt_colorspaces_hdr_transfer(profile->type)
         || !dt_is_valid_colormatrix(profile->matrix_in[0][0])))
    return DT_OPENCL_PROCESS_CL;

  dt_iop_creativeeffects_display_t display = DT_CFX_DISPLAY_NONE;
  if(self->dev->gui_attached && g && dt_pipe_is_full(piece->pipe))
  {
    dt_iop_gui_enter_critical_section(self);
    display = g->display;
    dt_iop_gui_leave_critical_section(self);
  }
  if(display != DT_CFX_DISPLAY_NONE)
    piece->pipe->mask_display = DT_DEV_PIXELPIPE_DISPLAY_PASSTHRU;

  const int devid = piece->pipe->devid;
  const int w = roi_in->width;
  const int h = roi_in->height;
  const int ow = roi_out->width;
  const int oh = roi_out->height;
  const size_t npix = (size_t)w * h;
  const size_t fsize = sizeof(float) * npix;

  _geometry_t geo;
  _get_geometry(d, piece, roi_in->scale, &geo);
  const float S = geo.short_side;
  const float ref = geo.ref;

  const gboolean keep_maps = self->dev->gui_attached && g && dt_pipe_is_preview(piece->pipe);
  const gboolean need_detail = d->detail_weight != 0.0f || display == DT_CFX_DISPLAY_DETAIL || keep_maps;
  const gboolean motion = d->kernel != DT_CFX_KERNEL_DISC;
  const gboolean flow = d->kernel == DT_CFX_KERNEL_FLOW;
  const gboolean need_grad = need_detail || flow;
  const gboolean use_halo = d->halation > 0.0f;
  const gboolean smooth_src = need_grad && ref > 1.25f;

  _grade_t blur_grade, sharp_grade;
  _grade_init(_color_params(d, FALSE), profile, &blur_grade);
  _grade_init(_color_params(d, TRUE), profile, &sharp_grade);
  const float *const lum = blur_grade.lum;

  // ---- the parameters ----------------------------------------------------------
  _cl_params_t P;
  memset(&P, 0, sizeof(P));
  P.w = w;
  P.h = h;
  P.ow = ow;
  P.oh = oh;
  P.ox = roi_out->x - roi_in->x;
  P.oy = roi_out->y - roi_in->y;
  P.rx = roi_in->x;
  P.ry = roi_in->y;
  P.S = S;
  P.ref = ref;
  P.img_w = geo.img_w;
  P.img_h = geo.img_h;

  const float slice = deg2radf(d->slice_angle);
  P.shape = d->shape;
  P.spatial_invert = d->spatial_invert;
  P.fx = d->center_x * geo.img_w;
  P.fy = d->center_y * geo.img_h;
  P.nx = -sinf(slice);
  P.ny = cosf(slice);
  P.elongation = d->elongation;
  P.aspect = _aspect(d);
  P.sweet = d->sweet_size;
  P.transition = d->transition;
  P.falloff = d->falloff;
  P.protect = d->protect * fminf(1.0f, 2.0f * d->spatial_weight);

  P.combine = d->combine;
  P.need_hue = d->hue_weight != 0.0f;
  P.has_detail = need_detail;
  P.display = display;
  P.inv_luma = d->luma_invert;
  P.inv_sat = d->sat_invert;
  P.inv_detail = d->detail_invert;
  P.inv_hue = d->hue_invert;
  P.base = d->base_offset;
  P.w_spatial = d->spatial_weight;
  P.w_luma = d->luma_weight;
  P.w_sat = d->sat_weight;
  P.w_detail = d->detail_weight;
  P.w_hue = d->hue_weight;
  P.tone_b = d->map_brightness;
  P.tone_e = expf(3.0f * d->map_contrast);
  memcpy(P.luma_r, &d->luma_from, sizeof(P.luma_r));
  memcpy(P.sat_r, &d->sat_from, sizeof(P.sat_r));
  memcpy(P.detail_r, &d->detail_from, sizeof(P.detail_r));
  memcpy(P.hue_r, &d->hue_from, sizeof(P.hue_r));

  // work rgb to linear Rec709, through XYZ as _pixel_properties() goes
  if(profile)
    for(int c = 0; c < 3; c++)
    {
      const dt_aligned_pixel_t XYZ = { profile->matrix_in[0][c], profile->matrix_in[1][c],
                                       profile->matrix_in[2][c], 0.0f };
      dt_aligned_pixel_t rgb;
      dt_XYZ_to_Rec709_D50(XYZ, rgb);
      for(int r = 0; r < 3; r++) P.to_srgb[3 * r + c] = rgb[r];
    }
  else
    for(int r = 0; r < 3; r++) P.to_srgb[4 * r] = 1.0f;
  for(int c = 0; c < 3; c++) P.lum[c] = lum[c];

  P.step = fmaxf(ref, 1.0f);
  P.grad_gain = fminf(ref, 1.0f);
  P.detail_g0 = 0.02f;
  P.detail_norm = 1.0f / log1pf(0.6f / 0.02f);

  const float rmax = geo.max_radius;
  const float stretch_max = motion ? 1.0f : 1.0f + fabsf(d->swirl) * 1.45f;
  const gboolean use_ghost = d->ghost > 0.0f && d->ghost_shift > 0.0f;
  const float ghost_lev = log2f(fmaxf(geo.ghost_blur, 1.0f));
  const int wanted = MAX(1 + (int)ceilf(log2f(fmaxf(rmax * stretch_max / 4.0f, 1.0f))),
                         use_ghost ? 2 + (int)ceilf(ghost_lev) : 1);
  size_t atlas_pix = npix;
  P.nlev = 1;
  P.lv_w[0] = w;
  P.lv_h[0] = h;
  for(int l = 1; l < MIN(wanted, MAX_LEVELS); l++)
  {
    const int pw = P.lv_w[l - 1];
    const int ph = P.lv_h[l - 1];
    if(pw < 2 && ph < 2) break;
    P.lv_off[l] = atlas_pix;
    P.lv_w[l] = (pw + 1) / 2;
    P.lv_h[l] = (ph + 1) / 2;
    atlas_pix += (size_t)P.lv_w[l] * P.lv_h[l];
    P.nlev = l + 1;
  }

  P.kern = d->kernel;
  P.motion = motion;
  P.flow = flow;
  P.use_ca = d->ca > 0.005f;
  P.use_bokeh = d->bokeh != 0.0f;
  P.use_ghost = use_ghost;
  P.use_glass = d->glass > 0.0f;
  P.use_halo = use_halo;
  P.sharp_active = sharp_grade.active;
  P.blur_active = blur_grade.active;
  P.rmax = rmax;
  P.scatter = d->scatter;
  P.glow = sqf(d->glow);
  P.swirl = d->swirl;
  P.bokeh = d->bokeh;
  P.boost = 3.0f * d->highlights;
  P.base_angle = deg2radf(d->motion_angle);
  P.hue_angle = deg2radf(d->hue_to_angle);
  P.ca = d->ca;
  P.vig_amount = d->vignette * 0.85f;
  P.ghost_amount = 0.5f * d->ghost;
  P.ghost_dx = -d->ghost_shift * S * cosf(deg2radf(d->ghost_angle));
  P.ghost_dy = d->ghost_shift * S * sinf(deg2radf(d->ghost_angle));
  P.ghost_lev = ghost_lev;
  P.ghost_blur = geo.ghost_blur;
  P.glass_amp = GLASS_REACH * d->glass * S;
  P.glass_freq = 1.0f / fmaxf(d->glass_size * S, 1e-3f);
  const float grain_cell = GRAIN_SIZE * S;
  P.grain_freq = 1.0f / fmaxf(grain_cell, 1.0f);
  P.grain_amp = 0.75f * d->grain * fminf(grain_cell, 1.0f);
  P.hal_amount = 0.9f * d->halation;
  if(use_halo)
  {
    dt_aligned_pixel_t hal_gain;
    _filter_gain(12.0f / 360.0f, profile, lum, hal_gain);
    for(int c = 0; c < 3; c++) P.hal_gain[c] = hal_gain[c];
  }
  _backdrop_init(d, &geo, profile, lum, &P.bd);

  float grades[2][4 * (3 + RAINBOW_STEPS + 1)];
  _grade_pack(&blur_grade, grades[0]);
  _grade_pack(&sharp_grade, grades[1]);

  float spiral[DISC_MAX_SAMPLES + 1][2] = { { 0.0f } };
  for(int s = 1; s <= DISC_MAX_SAMPLES; s++)
  {
    spiral[s][0] = cosf(s * GOLDEN_ANGLE);
    spiral[s][1] = sinf(s * GOLDEN_ANGLE);
  }

  // ---- buffers -------------------------------------------------------------------
  cl_int err = DT_OPENCL_DEFAULT_ERROR;
  cl_mem dev_P = NULL, dev_grades = NULL, dev_spiral = NULL, dev_flag = NULL;
  cl_mem dev_luma = NULL, dev_hue = NULL, dev_sat = NULL, dev_detail = NULL, dev_smooth = NULL;
  cl_mem dev_ratlas = NULL, dev_atlas = NULL, dev_fa = NULL, dev_fb = NULL, dev_halo = NULL;

  dev_P = dt_opencl_copy_host_to_device_constant(devid, sizeof(P), &P);
  dev_grades = dt_opencl_copy_host_to_device_constant(devid, sizeof(grades), grades);
  dev_luma = dt_opencl_alloc_device_buffer(devid, fsize);
  dev_hue = dt_opencl_alloc_device_buffer(devid, fsize);
  dev_sat = dt_opencl_alloc_device_buffer(devid, fsize);
  dev_detail = dt_opencl_alloc_device_buffer(devid, fsize);
  // the blur map is the first level of its pyramid
  dev_ratlas = dt_opencl_alloc_device_buffer(devid, sizeof(float) * atlas_pix);
  if(!dev_P || !dev_grades || !dev_luma || !dev_hue || !dev_sat || !dev_detail || !dev_ratlas) goto cleanup;
  if(smooth_src && !(dev_smooth = dt_opencl_alloc_device_buffer(devid, fsize))) goto cleanup;
  if(flow
     && (!(dev_fa = dt_opencl_alloc_device_buffer(devid, fsize))
         || !(dev_fb = dt_opencl_alloc_device_buffer(devid, fsize))))
    goto cleanup;
  if(use_halo && !(dev_halo = dt_opencl_alloc_device_buffer(devid, fsize))) goto cleanup;
  // kernels take a buffer for every map, used or not
  cl_mem dev_fa_arg = dev_fa ? dev_fa : dev_luma;
  cl_mem dev_fb_arg = dev_fb ? dev_fb : dev_luma;
  cl_mem dev_halo_arg = dev_halo ? dev_halo : dev_luma;

  // ---- pass 1: pixel properties and detail -----------------------------------------
  const int need_grad_i = need_grad;
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_properties, w, h,
          CLARG(dev_in), CLARG(dev_luma), CLARG(dev_hue), CLARG(dev_sat), CLARG(dev_detail),
          CLARG(dev_P), CLARG(need_grad_i));
  if(err != CL_SUCCESS) goto cleanup;

  if(need_grad)
  {
    cl_mem src = dev_detail;
    if(smooth_src)
    {
      err = _gauss_cl(devid, dev_detail, dev_smooth, w, h, 0.5f * ref, 0.0f, 1e3f);
      if(err != CL_SUCCESS) goto cleanup;
      src = dev_smooth;
    }
    // the gradient goes where the blur map will be, as in process()
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_sobel, w, h,
            CLARG(src), CLARG(dev_ratlas), CLARG(dev_fa_arg), CLARG(dev_fb_arg), CLARG(dev_P));
    if(err != CL_SUCCESS) goto cleanup;
    if(flow)
    {
      err = _gauss_cl(devid, dev_fa, dev_fa, w, h, geo.sigma_flow, -1e9f, 1e9f);
      if(err == CL_SUCCESS) err = _gauss_cl(devid, dev_fb, dev_fb, w, h, geo.sigma_flow, -1e9f, 1e9f);
      if(err != CL_SUCCESS) goto cleanup;
    }
  }
  if(need_detail)
  {
    err = _gauss_cl(devid, dev_ratlas, dev_ratlas, w, h, fmaxf(2.0f * ref, 0.5f), 0.0f, 1e3f);
    if(err == CL_SUCCESS)
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_detail, w, h,
              CLARG(dev_ratlas), CLARG(dev_detail), CLARG(dev_P));
    if(err != CL_SUCCESS) goto cleanup;
  }

  if(keep_maps)
  {
    // the pickers read the maps on the cpu: copy them back, outside the lock
    float *host = dt_alloc_align_float(4 * npix);
    if(host)
    {
      err = dt_opencl_read_buffer_from_device(devid, host, dev_detail, 0, fsize, TRUE);
      if(err == CL_SUCCESS) err = dt_opencl_read_buffer_from_device(devid, host + npix, dev_luma, 0, fsize, TRUE);
      if(err == CL_SUCCESS) err = dt_opencl_read_buffer_from_device(devid, host + 2 * npix, dev_sat, 0, fsize, TRUE);
      if(err == CL_SUCCESS) err = dt_opencl_read_buffer_from_device(devid, host + 3 * npix, dev_hue, 0, fsize, TRUE);
      if(err == CL_SUCCESS)
      {
        dt_iop_gui_enter_critical_section(self);
        if(!g->picker_maps || g->picker_roi.width != w || g->picker_roi.height != h)
        {
          dt_free_align(g->picker_maps);
          g->picker_maps = dt_alloc_align_float(DT_CFX_PLANES * npix);
        }
        if(g->picker_maps)
        {
          float *const restrict maps = g->picker_maps;
          memcpy(maps + DT_CFX_PLANE_DETAIL * npix, host, fsize);
          memcpy(maps + DT_CFX_PLANE_LUMA * npix, host + npix, fsize);
          memcpy(maps + DT_CFX_PLANE_SAT * npix, host + 2 * npix, fsize);
          for(size_t k = 0; k < npix; k++)
          {
            maps[DT_CFX_PLANE_HUE * npix + k] = _hue_pos(host[3 * npix + k]);
            maps[DT_CFX_PLANE_HUE_WEIGHT * npix + k] = _hue_gate(host[2 * npix + k]);
          }
          g->picker_roi = *roi_in;
        }
        dt_iop_gui_leave_critical_section(self);
      }
      dt_free_align(host);
      if(err != CL_SUCCESS) goto cleanup;
    }
  }

  // ---- the blur map ----------------------------------------------------------------
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_map, w, h,
          CLARG(dev_luma), CLARG(dev_hue), CLARG(dev_sat), CLARG(dev_detail), CLARG(dev_ratlas), CLARG(dev_P));
  if(err != CL_SUCCESS) goto cleanup;
  if(geo.sigma_map >= 0.3f)
  {
    err = _gauss_cl(devid, dev_ratlas, dev_ratlas, w, h, geo.sigma_map, 0.0f, 1.0f);
    if(err != CL_SUCCESS) goto cleanup;
  }
  if(P.protect > 0.0f || P.tone_b != 0.0f || P.tone_e != 1.0f)
  {
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_refine, w, h, CLARG(dev_ratlas), CLARG(dev_P));
    if(err != CL_SUCCESS) goto cleanup;
  }

  if(display != DT_CFX_DISPLAY_NONE)
  {
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_display, ow, oh,
            CLARG(dev_in), CLARG(dev_out), CLARG(dev_ratlas), CLARG(dev_luma), CLARG(dev_hue), CLARG(dev_sat),
            CLARG(dev_detail), CLARG(dev_P));
    goto cleanup;
  }

  // ---- halation ----------------------------------------------------------------------
  if(use_halo)
  {
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_excess, w, h,
            CLARG(dev_in), CLARG(dev_halo), CLARG(dev_P));
    if(err == CL_SUCCESS) err = _gauss_cl(devid, dev_halo, dev_halo, w, h, fmaxf(geo.sigma_halo, 0.5f), 0.0f, 1e9f);
    if(err == CL_SUCCESS)
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_spread, w, h,
              CLARG(dev_in), CLARG(dev_halo), CLARG(dev_P));
    if(err != CL_SUCCESS) goto cleanup;
  }

  // ---- an empty map ------------------------------------------------------------------
  int any_blur = 0;
  dev_flag = dt_opencl_alloc_device_buffer(devid, sizeof(int));
  if(!dev_flag) goto cleanup;
  err = dt_opencl_write_buffer_to_device(devid, &any_blur, dev_flag, 0, sizeof(int), TRUE);
  if(err != CL_SUCCESS) goto cleanup;
  const int n = npix;
  err = dt_opencl_enqueue_kernel_1d_args(devid, gd->kernel_any, npix, CLARG(dev_ratlas), CLARG(dev_flag), CLARG(n));
  if(err == CL_SUCCESS) err = dt_opencl_read_buffer_from_device(devid, &any_blur, dev_flag, 0, sizeof(int), TRUE);
  if(err != CL_SUCCESS) goto cleanup;
  if(!any_blur)
  {
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_sharp, ow, oh,
            CLARG(dev_in), CLARG(dev_out), CLARG(dev_halo_arg), CLARG(dev_P), CLARG(dev_grades));
    goto cleanup;
  }

  // ---- pyramids ----------------------------------------------------------------------
  dev_atlas = dt_opencl_alloc_device_buffer(devid, 4 * sizeof(float) * atlas_pix);
  dev_spiral = dt_opencl_copy_host_to_device_constant(devid, sizeof(spiral), spiral);
  if(!dev_atlas || !dev_spiral)
  {
    err = DT_OPENCL_DEFAULT_ERROR;
    goto cleanup;
  }
  size_t origin[] = { 0, 0, 0 };
  size_t region[] = { w, h, 1 };
  err = dt_opencl_enqueue_copy_image_to_buffer(devid, dev_in, dev_atlas, origin, region, 0);
  if(err != CL_SUCCESS) goto cleanup;
  for(int l = 1; l < P.nlev; l++)
  {
    const int so = P.lv_off[l - 1], sw = P.lv_w[l - 1], sh = P.lv_h[l - 1];
    const int dof = P.lv_off[l], dw = P.lv_w[l], dh = P.lv_h[l];
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_down4, dw, dh,
            CLARG(dev_atlas), CLARG(so), CLARG(sw), CLARG(sh), CLARG(dof), CLARG(dw), CLARG(dh));
    if(err == CL_SUCCESS)
      err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_down1, dw, dh,
              CLARG(dev_ratlas), CLARG(so), CLARG(sw), CLARG(sh), CLARG(dof), CLARG(dw), CLARG(dh));
    if(err != CL_SUCCESS) goto cleanup;
  }

  // ---- the optical kernel --------------------------------------------------------------
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_main, ow, oh,
          CLARG(dev_out), CLARG(dev_atlas), CLARG(dev_ratlas), CLARG(dev_hue), CLARG(dev_fa_arg),
          CLARG(dev_fb_arg), CLARG(dev_halo_arg), CLARG(dev_P), CLARG(dev_spiral), CLARG(dev_grades));

cleanup:
  dt_opencl_release_mem_object(dev_P);
  dt_opencl_release_mem_object(dev_grades);
  dt_opencl_release_mem_object(dev_spiral);
  dt_opencl_release_mem_object(dev_flag);
  dt_opencl_release_mem_object(dev_luma);
  dt_opencl_release_mem_object(dev_hue);
  dt_opencl_release_mem_object(dev_sat);
  dt_opencl_release_mem_object(dev_detail);
  dt_opencl_release_mem_object(dev_smooth);
  dt_opencl_release_mem_object(dev_ratlas);
  dt_opencl_release_mem_object(dev_atlas);
  dt_opencl_release_mem_object(dev_fa);
  dt_opencl_release_mem_object(dev_fb);
  dt_opencl_release_mem_object(dev_halo);
  return err;
}
#endif

void init_global(dt_iop_module_so_t *self)
{
  const int program = 54; // creativeeffects.cl, from programs.conf
  dt_iop_creativeeffects_global_data_t *gd = malloc(sizeof(dt_iop_creativeeffects_global_data_t));
  self->data = gd;
  gd->kernel_properties = dt_opencl_create_kernel(program, "creativeeffects_properties");
  gd->kernel_sobel = dt_opencl_create_kernel(program, "creativeeffects_sobel");
  gd->kernel_detail = dt_opencl_create_kernel(program, "creativeeffects_detail");
  gd->kernel_map = dt_opencl_create_kernel(program, "creativeeffects_map");
  gd->kernel_refine = dt_opencl_create_kernel(program, "creativeeffects_refine");
  gd->kernel_any = dt_opencl_create_kernel(program, "creativeeffects_any");
  gd->kernel_display = dt_opencl_create_kernel(program, "creativeeffects_display");
  gd->kernel_excess = dt_opencl_create_kernel(program, "creativeeffects_excess");
  gd->kernel_spread = dt_opencl_create_kernel(program, "creativeeffects_spread");
  gd->kernel_sharp = dt_opencl_create_kernel(program, "creativeeffects_sharp");
  gd->kernel_down4 = dt_opencl_create_kernel(program, "creativeeffects_down4");
  gd->kernel_down1 = dt_opencl_create_kernel(program, "creativeeffects_down1");
  gd->kernel_main = dt_opencl_create_kernel(program, "creativeeffects_main");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  const dt_iop_creativeeffects_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_properties);
  dt_opencl_free_kernel(gd->kernel_sobel);
  dt_opencl_free_kernel(gd->kernel_detail);
  dt_opencl_free_kernel(gd->kernel_map);
  dt_opencl_free_kernel(gd->kernel_refine);
  dt_opencl_free_kernel(gd->kernel_any);
  dt_opencl_free_kernel(gd->kernel_display);
  dt_opencl_free_kernel(gd->kernel_excess);
  dt_opencl_free_kernel(gd->kernel_spread);
  dt_opencl_free_kernel(gd->kernel_sharp);
  dt_opencl_free_kernel(gd->kernel_down4);
  dt_opencl_free_kernel(gd->kernel_down1);
  dt_opencl_free_kernel(gd->kernel_main);
  free(self->data);
  self->data = NULL;
}

static void _preset_base(dt_iop_creativeeffects_params_t *p)
{
  memset(p, 0, sizeof(*p));
  p->shape = DT_CFX_SHAPE_SPOT;
  p->center_x = 0.5f;
  p->center_y = 0.5f;
  p->spatial_weight = 0.85f;
  p->sweet_size = 0.12f;
  p->falloff = 1.2f;
  p->transition = 0.3f;
  p->slice_angle = 25.0f;
  p->combine = DT_CFX_COMBINE_ADD;
  p->base_offset = 0.0f;
  p->luma_weight = 0.55f;
  p->luma_from = 0.5f;
  p->luma_low = 0.9f;
  p->luma_high = 1.0f;
  p->luma_to = 1.0f;
  p->detail_weight = 0.0f;
  p->detail_from = 0.25f;
  p->detail_low = 0.5f;
  p->detail_high = 1.0f;
  p->detail_to = 1.0f;
  p->sat_weight = 0.0f;
  p->sat_from = 0.1f;
  p->sat_low = 0.6f;
  p->sat_high = 1.0f;
  p->sat_to = 1.0f;
  p->hue_weight = 0.0f;
  p->hue_from = 0.45f;
  p->hue_low = 0.6f;
  p->hue_high = 0.75f;
  p->hue_to = 0.9f;
  p->map_smoothing = 0.0047f;
  p->kernel = DT_CFX_KERNEL_DISC;
  p->max_radius = 0.0265f;
  p->motion_angle = 0.0f;
  p->hue_to_angle = 0.0f;
  p->scatter = 0.85f;
  p->swirl = 0.25f;
  p->ca = 0.2f;
  p->vignette = 0.25f;
  p->glow = 1.0f;
  p->protect = 1.0f;
  p->ghost_shift = 0.08f;
  p->ghost_angle = 135.0f;
  p->halation_size = 0.012f;
  p->glass_size = 0.01f;
  p->blur_tint_hue = 30.0f;
  p->sharp_tint_hue = 30.0f;
  p->backdrop_area = DT_CFX_AREA_ALL;
  p->mottle_size = 0.35f;
  p->mottle_rough = 0.5f;
  p->mottle_color = 0.3f;
  p->folds_size = 0.2f;
  p->fabric_size = 0.006f;
  p->fabric_type = DT_CFX_FABRIC_CANVAS;
  p->fabric_irregular = 0.3f;
  p->variation = 0;
  p->floor_y = 1.0f;
  p->floor_depth = 0.5f;
  p->light_size = 0.5f;
  p->light_x = 0.5f;
  p->light_y = 0.4f;
  p->light_hue = 35.0f;
  p->surround_hue = 200.0f;
  p->tex_vignette_size = 0.5f;
  p->weave_size = 0.0035f;
}

// a backdrop preset's start: no blur and no lens effects, only the backdrop
static void _backdrop_base(dt_iop_creativeeffects_params_t *p)
{
  _preset_base(p);
  p->spatial_weight = 0.0f;
  p->luma_weight = 0.0f;
  p->max_radius = 0.0f;
  p->ca = 0.0f;
  p->vignette = 0.0f;
}

void init_presets(dt_iop_module_so_t *self)
{
  dt_iop_creativeeffects_params_t p;
  dt_database_start_transaction(darktable.db);

  _preset_base(&p);
  p.spatial_weight = 0.75f;
  p.base_offset = -0.1f;
  p.luma_weight = 0.65f;
  p.luma_from = 0.6f;
  p.max_radius = 0.0294f;
  p.scatter = 0.95f;
  p.swirl = 0.15f;
  p.transition = 0.3f;
  dt_gui_presets_add_generic(_("lens|sweet spot bloom"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.kernel = DT_CFX_KERNEL_ZOOM;
  p.spatial_weight = 0.55f;
  p.sweet_size = 0.14f;
  p.falloff = 1.25f;
  p.base_offset = -0.15f;
  p.luma_weight = 0.85f;
  p.luma_from = 0.7f;
  p.luma_low = 0.95f;
  p.max_radius = 0.0412f;
  p.scatter = 0.95f;
  p.swirl = 0.0f;
  p.ca = 0.25f;
  p.transition = 0.3f;
  dt_gui_presets_add_generic(_("motion|highlight zoom streaks"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.kernel = DT_CFX_KERNEL_SWIRL;
  p.sweet_size = 0.16f;
  p.falloff = 1.2f;
  p.base_offset = 0.05f;
  p.luma_weight = 0.0f;
  p.detail_weight = 0.8f;
  p.detail_invert = TRUE;
  p.map_smoothing = 0.0025f;
  p.max_radius = 0.0382f;
  p.scatter = 0.55f;
  p.swirl = 0.0f;
  p.ca = 0.15f;
  p.vignette = 0.2f;
  p.transition = 0.3f;
  dt_gui_presets_add_generic(_("motion|edge-preserving swirl"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.kernel = DT_CFX_KERNEL_LINEAR;
  p.spatial_weight = 0.2f;
  p.sweet_size = 0.15f;
  p.falloff = 1.2f;
  p.base_offset = 0.1f;
  p.luma_weight = 0.2f;
  p.sat_weight = 0.7f;
  p.max_radius = 0.0382f;
  p.motion_angle = 25.0f;
  p.hue_to_angle = 180.0f;
  p.swirl = 0.0f;
  p.ca = 0.15f;
  p.vignette = 0.15f;
  p.protect = 0.0f;
  p.transition = 0.3f;
  dt_gui_presets_add_generic(_("motion|hue-directed shear"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.spatial_weight = 0.0f;
  p.sweet_size = 0.2f;
  p.falloff = 1.2f;
  p.base_offset = 0.0f;
  p.luma_weight = 0.0f;
  p.hue_weight = 1.0f;
  p.hue_invert = TRUE;
  // cyan to sky blue
  p.hue_from = 0.44f;
  p.hue_low = 0.6f;
  p.hue_high = 0.78f;
  p.hue_to = 0.94f;
  p.max_radius = 0.0294f;
  p.scatter = 0.5f;
  p.swirl = 0.3f;
  p.ca = 0.1f;
  p.vignette = 0.1f;
  p.protect = 0.0f;
  p.transition = 0.3f;
  dt_gui_presets_add_generic(_("selective blur|selective hue focus"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.spatial_weight = 0.15f;
  p.sweet_size = 0.2f;
  p.falloff = 1.2f;
  p.base_offset = -0.05f;
  p.luma_weight = 0.15f;
  p.sat_weight = 0.95f;
  p.max_radius = 0.0324f;
  p.scatter = 1.0f;
  p.swirl = 0.0f;
  p.ca = 0.25f;
  p.vignette = 0.15f;
  p.protect = 0.0f;
  p.transition = 0.3f;
  dt_gui_presets_add_generic(_("selective blur|chroma bleed"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);
  // the lens look the module started from
  _preset_base(&p);
  dt_gui_presets_add_generic(_("lens|sweet spot"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.spatial_weight = 0.9f;
  p.sweet_size = 0.14f;
  p.transition = 0.35f;
  p.falloff = 1.3f;
  p.luma_weight = 0.35f;
  p.max_radius = 0.03f;
  p.swirl = 0.8f;
  p.ca = 0.15f;
  p.vignette = 0.3f;
  dt_gui_presets_add_generic(_("lens|swirly bokeh"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.shape = DT_CFX_SHAPE_SLICE;
  p.slice_angle = 0.0f;
  p.spatial_weight = 1.0f;
  p.sweet_size = 0.06f;
  p.transition = 0.3f;
  p.falloff = 1.0f;
  p.luma_weight = 0.0f;
  p.max_radius = 0.025f;
  p.swirl = 0.0f;
  p.ca = 0.0f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("lens|tilt-shift miniature"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.kernel = DT_CFX_KERNEL_ZOOM;
  p.spatial_weight = 1.0f;
  p.sweet_size = 0.1f;
  p.transition = 0.35f;
  p.falloff = 1.0f;
  p.luma_weight = 0.0f;
  p.max_radius = 0.05f;
  p.scatter = 0.9f;
  p.swirl = 0.0f;
  p.ca = 0.15f;
  p.vignette = 0.15f;
  dt_gui_presets_add_generic(_("motion|zoom burst"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.kernel = DT_CFX_KERNEL_LINEAR;
  p.shape = DT_CFX_SHAPE_SLICE;
  p.slice_angle = 90.0f;
  p.spatial_weight = 1.0f;
  p.sweet_size = 0.12f;
  p.transition = 0.2f;
  p.falloff = 1.0f;
  p.luma_weight = 0.0f;
  p.max_radius = 0.045f;
  p.swirl = 0.0f;
  p.ca = 0.0f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("motion|panning streaks"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // a haze over the whole image, thickest in the highlights
  _preset_base(&p);
  p.spatial_weight = 0.0f;
  p.base_offset = 0.3f;
  p.luma_weight = 0.5f;
  p.luma_from = 0.55f;
  p.luma_low = 0.85f;
  p.max_radius = 0.015f;
  p.scatter = 1.0f;
  p.glow = 1.0f;
  p.swirl = 0.0f;
  p.ca = 0.0f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("lens|soft focus glow"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // blur only the busy areas outside the sharp zone
  _preset_base(&p);
  p.combine = DT_CFX_COMBINE_MULTIPLY;
  p.base_offset = 1.0f;
  p.spatial_weight = 1.0f;
  p.sweet_size = 0.14f;
  p.transition = 0.3f;
  p.luma_weight = 0.0f;
  p.detail_weight = 1.0f;
  p.detail_from = 0.35f;
  p.detail_low = 0.55f;
  p.max_radius = 0.03f;
  p.swirl = 0.1f;
  p.ca = 0.1f;
  p.vignette = 0.1f;
  dt_gui_presets_add_generic(_("selective blur|calm busy background"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // swirl the textured areas of one color, wherever they are
  _preset_base(&p);
  p.combine = DT_CFX_COMBINE_MULTIPLY;
  p.kernel = DT_CFX_KERNEL_SWIRL;
  p.base_offset = 1.0f;
  p.spatial_weight = 0.0f;
  p.luma_weight = 0.0f;
  p.hue_weight = 1.0f;
  p.detail_weight = 1.0f;
  p.detail_from = 0.55f;
  p.detail_low = 0.75f;
  p.map_smoothing = 0.0025f;
  p.max_radius = 0.04f;
  p.scatter = 0.6f;
  p.ca = 0.1f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("motion|color and texture swirl"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // keep the vivid colors sharp and blur the dull ones
  _preset_base(&p);
  p.spatial_weight = 0.0f;
  p.luma_weight = 0.0f;
  p.sat_weight = 1.0f;
  p.sat_invert = TRUE;
  p.sat_from = 0.15f;
  p.sat_low = 0.4f;
  p.max_radius = 0.03f;
  p.swirl = 0.0f;
  p.ca = 0.0f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("selective blur|blur muted colors"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // the color presets: the sweet spot's blur, with the color following it
  _preset_base(&p);
  p.blur_saturation = -1.0f;
  dt_gui_presets_add_generic(_("color|selective color"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.blur_exposure = -1.3f;
  p.blur_saturation = -0.3f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("color|spotlight"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.blur_rainbow = 0.5f;
  p.blur_tint_hue = 0.0f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("color|rainbow halo"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.blur_tint_hue = 210.0f;
  p.blur_tint = 0.5f;
  p.blur_contrast = -0.5f;
  p.blur_exposure = 0.3f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("color|cool dream"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _preset_base(&p);
  p.blur_tint_hue = 320.0f;
  p.blur_tint = 0.3f;
  p.blur_contrast = -0.7f;
  p.blur_exposure = 0.6f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("color|pastel haze"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // warm the sharp zone instead, as light leaking in around the subject
  _preset_base(&p);
  p.sharp_tint_hue = 35.0f;
  p.sharp_tint = 0.5f;
  p.sharp_saturation = 0.3f;
  p.sharp_exposure = 0.3f;
  dt_gui_presets_add_generic(_("color|warm light leak"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // no blur: keep the reds and turn everything else a cold gray
  _preset_base(&p);
  p.spatial_weight = 0.0f;
  p.luma_weight = 0.0f;
  p.hue_weight = 1.0f;
  p.hue_invert = TRUE;
  p.hue_from = 0.06f;
  p.hue_low = 0.12f;
  p.hue_high = 0.22f;
  p.hue_to = 0.28f;
  p.max_radius = 0.0f;
  p.ca = 0.0f;
  p.vignette = 0.0f;
  p.blur_saturation = -0.9f;
  p.blur_tint_hue = 200.0f;
  p.blur_tint = 0.4f;
  p.blur_contrast = -0.3f;
  dt_gui_presets_add_generic(_("color|red accent"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // a vivid subject on a gray, darker surround
  _preset_base(&p);
  p.blur_saturation = -1.0f;
  p.blur_exposure = -0.5f;
  p.sharp_saturation = 0.4f;
  p.sharp_exposure = 0.2f;
  p.sharp_contrast = 0.2f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("color|subject pop"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // complementary tints: a warm subject against a cool surround
  _preset_base(&p);
  p.blur_tint_hue = 200.0f;
  p.blur_tint = 0.4f;
  p.blur_contrast = -0.2f;
  p.sharp_tint_hue = 30.0f;
  p.sharp_tint = 0.3f;
  p.sharp_saturation = 0.2f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("color|warm subject, cool surround"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // bright rims on the highlights' discs, as some old lenses draw them
  _preset_base(&p);
  p.max_radius = 0.035f;
  p.swirl = 0.0f;
  p.ca = 0.1f;
  p.bokeh = 0.8f;
  p.highlights = 0.6f;
  dt_gui_presets_add_generic(_("lens|soap bubble bokeh"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // strokes along the contours outside a small sharp spot
  _preset_base(&p);
  p.kernel = DT_CFX_KERNEL_FLOW;
  p.sweet_size = 0.1f;
  p.spatial_weight = 0.9f;
  p.luma_weight = 0.0f;
  p.max_radius = 0.04f;
  p.ca = 0.0f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("motion|painterly"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // a rainbow-edged double of the scene beside the subject
  _preset_base(&p);
  p.sweet_size = 0.1f;
  p.max_radius = 0.03f;
  p.ca = 0.4f;
  p.ghost = 1.0f;
  p.ghost_shift = 0.18f;
  p.ghost_angle = 20.0f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("effects|prism ghost"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // no blur: only the red glow film shows around the highlights
  _preset_base(&p);
  p.spatial_weight = 0.0f;
  p.luma_weight = 0.0f;
  p.max_radius = 0.0f;
  p.ca = 0.0f;
  p.vignette = 0.0f;
  p.halation = 0.7f;
  dt_gui_presets_add_generic(_("effects|film halation"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // a fine glass texture and grain over a light blur
  _preset_base(&p);
  p.max_radius = 0.02f;
  p.swirl = 0.0f;
  p.ca = 0.1f;
  p.vignette = 0.0f;
  p.glass = 0.6f;
  p.glass_size = 0.003f;
  p.grain = 0.35f;
  dt_gui_presets_add_generic(_("effects|frosted glass"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // broad waves and almost no blur
  _preset_base(&p);
  p.max_radius = 0.008f;
  p.swirl = 0.0f;
  p.vignette = 0.0f;
  p.glass = 0.8f;
  p.glass_size = 0.05f;
  dt_gui_presets_add_generic(_("effects|rippled glass"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // an upright sharp ellipse, for a standing figure
  _preset_base(&p);
  p.elongation = 0.6f;
  p.slice_angle = 90.0f;
  p.sweet_size = 0.15f;
  p.transition = 0.3f;
  p.swirl = 0.0f;
  p.vignette = 0.0f;
  dt_gui_presets_add_generic(_("lens|portrait ellipse"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  // backdrops: over the whole image, for a mask in the masking panel to keep
  // off the subject
  _backdrop_base(&p);
  p.mottle = 0.6f;
  dt_gui_presets_add_generic(_("backdrop|painted backdrop"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _backdrop_base(&p);
  p.mottle = 0.5f;
  p.light = 0.8f;
  p.surround = 1.0f;
  p.light_x = 0.45f;
  p.light_y = 0.3f;
  dt_gui_presets_add_generic(_("backdrop|painted and lit"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _backdrop_base(&p);
  p.mottle = 0.35f;
  p.light = 0.6f;
  p.surround = 1.0f;
  p.light_x = 0.45f;
  p.light_y = 0.3f;
  p.light_tint = 0.35f;
  p.surround_tint = 0.45f;
  dt_gui_presets_add_generic(_("backdrop|complementary gels"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _backdrop_base(&p);
  p.mottle = 0.3f;
  p.folds = 0.6f;
  dt_gui_presets_add_generic(_("backdrop|muslin"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _backdrop_base(&p);
  p.mottle = 0.25f;
  p.fabric = 0.6f;
  p.fabric_type = DT_CFX_FABRIC_BURLAP;
  p.fabric_irregular = 0.5f;
  dt_gui_presets_add_generic(_("backdrop|burlap"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _backdrop_base(&p);
  p.fabric = 0.7f;
  p.fabric_type = DT_CFX_FABRIC_VELVET;
  p.light = 0.5f;
  p.surround = 0.8f;
  p.light_x = 0.45f;
  p.light_y = 0.3f;
  dt_gui_presets_add_generic(_("backdrop|crushed velvet"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _backdrop_base(&p);
  p.tex_vignette = 0.6f;
  dt_gui_presets_add_generic(_("backdrop|texture vignette"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  _backdrop_base(&p);
  p.mottle = 0.45f;
  p.folds = 0.3f;
  p.light = 0.7f;
  p.surround = 0.9f;
  p.light_x = 0.45f;
  p.light_y = 0.3f;
  p.tex_vignette = 0.5f;
  p.weave = 0.5f;
  dt_gui_presets_add_generic(_("backdrop|fine art"), self->op, self->version(),
                             &p, sizeof(p), TRUE, DEVELOP_BLEND_CS_RGB_SCENE);

  dt_database_release_transaction(darktable.db);
}

// ---------------------------------------------------------------------------
// canvas interaction
// ---------------------------------------------------------------------------

// the module's input coordinates in the preview pipe, and their extent
static dt_dev_pixelpipe_iop_t *_preview_piece(dt_iop_module_t *self, float *bw, float *bh)
{
  dt_dev_pixelpipe_iop_t *piece = dt_dev_distort_get_iop_pipe(self->dev, self->dev->preview_pipe, self);
  if(!piece || piece->buf_in.width <= 0 || piece->buf_in.height <= 0) return NULL;
  *bw = piece->buf_in.width;
  *bh = piece->buf_in.height;
  return piece;
}

static gboolean _to_module(dt_iop_module_t *self, const float pzx, const float pzy, float *mx, float *my)
{
  float wd, ht;
  dt_dev_get_preview_size(self->dev, &wd, &ht);
  float pts[2] = { pzx * wd, pzy * ht };
  if(!dt_dev_distort_backtransform_plus(self->dev, self->dev->preview_pipe, self->iop_order,
                                        DT_DEV_TRANSFORM_DIR_FORW_EXCL, pts, 1))
    return FALSE;
  *mx = pts[0];
  *my = pts[1];
  return TRUE;
}

// distance of a module-space point from the focus, in short-side units,
// measured the way the blur map measures it
static float _focus_distance(const dt_iop_creativeeffects_params_t *p,
                             const float bw,
                             const float bh,
                             const float mx,
                             const float my)
{
  const float S = fminf(bw, bh);
  const float du = (mx - p->center_x * bw) / S;
  const float dv = -(my - p->center_y * bh) / S;
  const float a = deg2radf(p->slice_angle);
  return _focus_dist(p, du, dv, -sinf(a), cosf(a));
}

// direction of a module-space point seen from the focus center, in degrees
// counterclockwise, as the slice angle counts them
static float _focus_bearing(const dt_iop_creativeeffects_params_t *p,
                            const float bw,
                            const float bh,
                            const float mx,
                            const float my)
{
  return rad2degf(atan2f(-(my - p->center_y * bh), mx - p->center_x * bw));
}

#define CURVE_POINTS 72

// draw a curve given in module coordinates, following later distortions
static void _stroke_module_path(dt_iop_module_t *self, cairo_t *cr, float *pts, const int n,
                                const gboolean closed)
{
  if(!dt_dev_distort_transform_plus(self->dev, self->dev->preview_pipe, self->iop_order,
                                    DT_DEV_TRANSFORM_DIR_FORW_EXCL, pts, n))
    return;
  cairo_move_to(cr, pts[0], pts[1]);
  for(int k = 1; k < n; k++) cairo_line_to(cr, pts[2 * k], pts[2 * k + 1]);
  if(closed) cairo_close_path(cr);
}

static void _draw_iso_line(dt_iop_module_t *self, cairo_t *cr, const dt_iop_creativeeffects_params_t *p,
                           const float bw, const float bh, const float distance)
{
  const float S = fminf(bw, bh);
  const float cx = p->center_x * bw;
  const float cy = p->center_y * bh;
  float pts[2 * CURVE_POINTS];

  if(p->shape == DT_CFX_SHAPE_SPOT)
  {
    // the ellipse's semi-axes along the angle and across it, y up
    const float r = distance * S;
    const float a = deg2radf(p->slice_angle);
    const float ca = cosf(a), sa = sinf(a);
    const float ra = r * sqrtf(_aspect(p));
    const float rb = r / sqrtf(_aspect(p));
    for(int k = 0; k < CURVE_POINTS; k++)
    {
      const float t = 2.0f * M_PI_F * k / CURVE_POINTS;
      const float u = ra * cosf(t), v = rb * sinf(t);
      pts[2 * k] = cx + u * ca - v * sa;
      pts[2 * k + 1] = cy - (u * sa + v * ca);
    }
    _stroke_module_path(self, cr, pts, CURVE_POINTS, TRUE);
  }
  else
  {
    // slice direction and normal, converted from y-up to image coordinates
    const float a = deg2radf(p->slice_angle);
    const float dx = cosf(a), dy = -sinf(a);
    const float nx = -sinf(a), ny = -cosf(a);
    const float len = sqrtf(bw * bw + bh * bh);
    for(int side = -1; side <= 1; side += 2)
    {
      const float off = side * distance * S;
      for(int k = 0; k < CURVE_POINTS; k++)
      {
        const float t = len * (2.0f * k / (CURVE_POINTS - 1) - 1.0f);
        pts[2 * k] = cx + nx * off + dx * t;
        pts[2 * k + 1] = cy + ny * off + dy * t;
      }
      _stroke_module_path(self, cr, pts, CURVE_POINTS, FALSE);
    }
  }
}

static void _draw_overlay(dt_iop_module_t *self, cairo_t *cr, const dt_iop_creativeeffects_params_t *p,
                          const dt_iop_creativeeffects_gui_data_t *g, const float bw, const float bh,
                          const float zoom_scale, const double base_width)
{
  const double highlight = 2.0;

  // sharp zone border
  cairo_set_line_width(cr, base_width * (g->grab == DT_CFX_GRAB_SIZE ? highlight : 1.0));
  _draw_iso_line(self, cr, p, bw, bh, p->sweet_size);
  cairo_stroke(cr);

  // end of the falloff
  const double dashes = DT_PIXEL_APPLY_DPI(4.0) / zoom_scale;
  cairo_set_dash(cr, &dashes, 1, 0);
  cairo_set_line_width(cr, base_width * (g->grab == DT_CFX_GRAB_TRANSITION ? highlight : 1.0));
  _draw_iso_line(self, cr, p, bw, bh, p->sweet_size + p->transition);
  cairo_stroke(cr);
  cairo_set_dash(cr, NULL, 0, 0);

  // focus crosshair
  float c[2] = { p->center_x * bw, p->center_y * bh };
  if(!dt_dev_distort_transform_plus(self->dev, self->dev->preview_pipe, self->iop_order,
                                    DT_DEV_TRANSFORM_DIR_FORW_EXCL, c, 1))
    return;
  const float arm = DT_PIXEL_APPLY_DPI(12.0) / zoom_scale;
  const float dot = DT_PIXEL_APPLY_DPI(g->grab == DT_CFX_GRAB_CENTER ? 5.0 : 3.0) / zoom_scale;
  cairo_set_line_width(cr, base_width);
  cairo_move_to(cr, c[0] - arm, c[1]);
  cairo_line_to(cr, c[0] - dot, c[1]);
  cairo_move_to(cr, c[0] + dot, c[1]);
  cairo_line_to(cr, c[0] + arm, c[1]);
  cairo_move_to(cr, c[0], c[1] - arm);
  cairo_line_to(cr, c[0], c[1] - dot);
  cairo_move_to(cr, c[0], c[1] + dot);
  cairo_line_to(cr, c[0], c[1] + arm);
  cairo_stroke(cr);
  cairo_arc(cr, c[0], c[1], dot, 0.0, 2.0 * M_PI);
  cairo_stroke(cr);
}

void gui_post_expose(dt_iop_module_t *self,
                     cairo_t *cr,
                     const float wd,
                     const float ht,
                     const float pzx,
                     const float pzy,
                     const float zoom_scale)
{
  const dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  const dt_iop_creativeeffects_params_t *p = self->params;
  float bw, bh;
  // darkroom draws the focused module's overlay whether or not it is on
  if(!g || !g->show_overlay || !self->enabled || !_preview_piece(self, &bw, &bh)) return;

  cairo_save(cr);
  cairo_rectangle(cr, 0, 0, wd, ht);
  cairo_clip(cr);
  cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);
  const double lwidth = (dt_iop_canvas_not_sensitive(darktable.develop) ? 0.5 : 1.0) / zoom_scale;

  dt_draw_set_color_overlay(cr, FALSE, 0.8);
  _draw_overlay(self, cr, p, g, bw, bh, zoom_scale, DT_PIXEL_APPLY_DPI(3.0) * lwidth);
  dt_draw_set_color_overlay(cr, TRUE, 0.8);
  _draw_overlay(self, cr, p, g, bw, bh, zoom_scale, DT_PIXEL_APPLY_DPI(1.0) * lwidth);
  cairo_restore(cr);
}

gboolean canvas_overlay_active(dt_iop_module_t *self)
{
  const dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  return g && (g->grab != DT_CFX_GRAB_NONE || g->dragging);
}

int mouse_moved(dt_iop_module_t *self,
                const float x,
                const float y,
                const double pressure,
                const int which,
                const float zoom_scale)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  const dt_iop_creativeeffects_params_t *p = self->params;
  float bw, bh, mx, my;
  if(!g || !_preview_piece(self, &bw, &bh) || !_to_module(self, x, y, &mx, &my)) return 0;

  if(g->dragging)
  {
    if(g->grab == DT_CFX_GRAB_CENTER)
    {
      dt_bauhaus_slider_set(g->center_x, mx / bw);
      dt_bauhaus_slider_set(g->center_y, my / bh);
    }
    else if(g->grab == DT_CFX_GRAB_SIZE)
      dt_bauhaus_slider_set(g->sweet_size, _focus_distance(p, bw, bh, mx, my));
    else if(g->grab == DT_CFX_GRAB_TRANSITION)
      dt_bauhaus_slider_set(g->transition, _focus_distance(p, bw, bh, mx, my) - p->sweet_size);
    else if(g->grab == DT_CFX_GRAB_ROTATE)
    {
      const float turn = _focus_bearing(p, bw, bh, mx, my) - g->rotate_from_pointer;
      float angle = fmodf(g->rotate_from_angle + turn, 180.0f);
      if(angle < 0.0f) angle += 180.0f;
      dt_bauhaus_slider_set(g->slice_angle, angle);
    }
    dt_control_queue_redraw_center();
    return 1;
  }

  // hit tolerance in preview pixels, which the module space matches closely
  // as long as no later module rescales the image
  const float tol = DT_PIXEL_APPLY_DPI(8.0) / zoom_scale;
  const float S = fminf(bw, bh);
  const float to_center = hypotf(mx - p->center_x * bw, my - p->center_y * bh);

  const float fdist = _focus_distance(p, bw, bh, mx, my);
  dt_iop_creativeeffects_grab_t grab = DT_CFX_GRAB_NONE;
  // a hidden overlay has no handles to grab; scroll and rotation still work
  if(g->show_overlay && self->enabled)
  {
    if(to_center < tol)
      grab = DT_CFX_GRAB_CENTER;
    else if(fabsf(fdist - p->sweet_size) * S < tol)
      grab = DT_CFX_GRAB_SIZE;
    else if(fabsf(fdist - p->sweet_size - p->transition) * S < tol)
      grab = DT_CFX_GRAB_TRANSITION;
  }

  if(grab != g->grab)
  {
    g->grab = grab;
    dt_control_change_cursor(grab == DT_CFX_GRAB_CENTER ? "move"
                             : grab != DT_CFX_GRAB_NONE ? "pointer"
                                                        : "default");
    dt_control_queue_redraw_center();
  }
  return 0;
}

int button_pressed(dt_iop_module_t *self,
                   const float x,
                   const float y,
                   const double pressure,
                   const int which,
                   const int type,
                   const uint32_t state,
                   const float zoom_scale)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  const dt_iop_creativeeffects_params_t *p = self->params;
  if(!g || !self->enabled || which != GDK_BUTTON_PRIMARY) return 0;

  // shift+ctrl+drag anywhere turns the slice or the spot, by as much as the
  // pointer turns around the center
  float bw, bh, mx, my;
  if(dt_modifier_is(state, GDK_SHIFT_MASK | GDK_CONTROL_MASK)
     && _preview_piece(self, &bw, &bh) && _to_module(self, x, y, &mx, &my))
  {
    g->grab = DT_CFX_GRAB_ROTATE;
    g->dragging = TRUE;
    g->rotate_from_pointer = _focus_bearing(p, bw, bh, mx, my);
    g->rotate_from_angle = p->slice_angle;
    return 1;
  }

  if(g->grab == DT_CFX_GRAB_NONE) return 0;

  if(type == GDK_2BUTTON_PRESS && g->grab == DT_CFX_GRAB_CENTER)
  {
    dt_bauhaus_widget_reset(g->center_x);
    dt_bauhaus_widget_reset(g->center_y);
    return 1;
  }
  g->dragging = TRUE;
  return 1;
}

int button_released(dt_iop_module_t *self,
                    const float x,
                    const float y,
                    const int which,
                    const uint32_t state,
                    const float zoom_scale)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  if(!g || !g->dragging) return 0;
  g->dragging = FALSE;
  return 1;
}

// scale a slider's value by one scroll step, the step masks use for their size
static void _scroll_slider(GtkWidget *slider, const int up)
{
  // a size of 0 would never grow
  const float v = dt_bauhaus_slider_get(slider);
  dt_bauhaus_slider_set(slider, up ? fmaxf(v, 0.005f) / 0.97f : v * 0.97f);
}

int scrolled(dt_iop_module_t *self,
             const float x,
             const float y,
             const int up,
             const uint32_t state)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  // a module that is off leaves scrolling to the darkroom, which zooms
  if(!g || !self->enabled || g->dragging) return 0;

  if(dt_modifier_is(state, 0))
    _scroll_slider(g->sweet_size, up);
  else if(dt_modifier_is(state, GDK_SHIFT_MASK))
    _scroll_slider(g->transition, up);
  else if(dt_modifier_is(state, GDK_CONTROL_MASK))
    _scroll_slider(g->falloff, up);
  else
    return 0;
  return 1;
}

int mouse_leave(dt_iop_module_t *self)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  if(g && !g->dragging && g->grab != DT_CFX_GRAB_NONE)
  {
    g->grab = DT_CFX_GRAB_NONE;
    dt_control_change_cursor("default");
    dt_control_queue_redraw_center();
  }
  return 0;
}

// ---------------------------------------------------------------------------
// gui
// ---------------------------------------------------------------------------

static void _set_display(dt_iop_module_t *self, const dt_iop_creativeeffects_display_t display)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  dt_iop_gui_enter_critical_section(self);
  const gboolean changed = g->display != display;
  g->display = display;
  dt_iop_gui_leave_critical_section(self);

  dt_bauhaus_widget_set_quad_active(g->max_radius, display == DT_CFX_DISPLAY_BLUR_MAP);
  dt_bauhaus_widget_set_quad_active(g->luma_weight, display == DT_CFX_DISPLAY_LUMA);
  dt_bauhaus_widget_set_quad_active(g->sat_weight, display == DT_CFX_DISPLAY_SAT);
  dt_bauhaus_widget_set_quad_active(g->detail_weight, display == DT_CFX_DISPLAY_DETAIL);
  dt_bauhaus_widget_set_quad_active(g->hue_weight, display == DT_CFX_DISPLAY_HUE);
  if(changed) dt_iop_refresh_center(self);
}

static void _overlay_callback(GtkWidget *quad, dt_iop_module_t *self)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  g->show_overlay = dt_bauhaus_widget_get_quad_active(quad);
  dt_conf_set_bool("plugins/darkroom/creativeeffects/hide_overlay", !g->show_overlay);
  g->grab = DT_CFX_GRAB_NONE;
  dt_control_change_cursor("default");
  dt_control_queue_redraw_center();
}

// an inverted range selects what lies outside it: flip the markers so the
// slider draws the selection that way, as blending's polarity toggle does
static void _range_set_polarity(GtkWidget *slider, const gboolean inverted)
{
  const gint open = inverted ? GRADIENT_SLIDER_MARKER_UPPER_OPEN_BIG : GRADIENT_SLIDER_MARKER_LOWER_OPEN_BIG;
  const gint filled = inverted ? GRADIENT_SLIDER_MARKER_LOWER_FILLED_BIG : GRADIENT_SLIDER_MARKER_UPPER_FILLED_BIG;
  gint markers[4] = { open, filled, filled, open };
  dtgtk_gradient_slider_multivalue_set_markers(DTGTK_GRADIENT_SLIDER(slider), markers);
}

static void _invert_toggled(GtkToggleButton *button, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  dt_iop_creativeeffects_params_t *p = self->params;
  const gboolean on = gtk_toggle_button_get_active(button);
  GtkWidget *b = GTK_WIDGET(button);
  if(b == g->luma_invert)
    p->luma_invert = on;
  else if(b == g->sat_invert)
    p->sat_invert = on;
  else if(b == g->detail_invert)
    p->detail_invert = on;
  else
    p->hue_invert = on;
  _range_set_polarity(b == g->luma_invert    ? g->luma_range
                      : b == g->sat_invert    ? g->sat_range
                      : b == g->detail_invert ? g->detail_range
                                              : g->hue_range, on);
  dt_dev_add_history_item(darktable.develop, self, TRUE);
}

static void _spatial_invert_callback(GtkWidget *quad, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  dt_iop_creativeeffects_params_t *p = self->params;
  p->spatial_invert = dt_bauhaus_widget_get_quad_active(quad);
  dt_dev_add_history_item(darktable.develop, self, TRUE);
}

static void _display_callback(GtkWidget *quad, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;

  if(self->request_mask_display)
  {
    dt_control_log(_("cannot display maps when the blending mask is displayed"));
    dt_bauhaus_widget_set_quad_active(quad, FALSE);
    return;
  }

  dt_iop_creativeeffects_display_t display = DT_CFX_DISPLAY_NONE;
  if(dt_bauhaus_widget_get_quad_active(quad))
  {
    dt_iop_request_focus(self);
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(self->off), TRUE);
    display = quad == g->max_radius    ? DT_CFX_DISPLAY_BLUR_MAP
            : quad == g->luma_weight   ? DT_CFX_DISPLAY_LUMA
            : quad == g->sat_weight    ? DT_CFX_DISPLAY_SAT
            : quad == g->hue_weight    ? DT_CFX_DISPLAY_HUE
                                       : DT_CFX_DISPLAY_DETAIL;
  }
  _set_display(self, display);
}

void gui_focus(dt_iop_module_t *self, const gboolean in)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  if(!in && g)
  {
    g->grab = DT_CFX_GRAB_NONE;
    g->dragging = FALSE;
    _set_display(self, DT_CFX_DISPLAY_NONE);
  }
}

// set a range from the values under the picker, read from a map the preview
// pipe kept: the pipe's own picker only samples colors. The hue map is
// weighted by how much each pixel's hue counts, so that grays do not widen
// the range
static void _pick_range(dt_iop_module_t *self,
                        GtkWidget *slider,
                        const dt_iop_creativeeffects_picker_plane_t plane)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  const dt_colorpicker_sample_t *const sample = darktable.lib->proxy.colorpicker.primary_sample;
  if(!sample) return;

  enum { BINS = 256 };
  double hist[BINS] = { 0.0 };
  double total = 0.0, sum = 0.0;
  float vmin = 1.0f, vmax = 0.0f;

  dt_iop_gui_enter_critical_section(self);
  int box[4];
  if(g->picker_maps && !dt_color_picker_box(self, &g->picker_roi, sample, PIXELPIPE_PICKER_INPUT, box))
  {
    const size_t npix = (size_t)g->picker_roi.width * g->picker_roi.height;
    const float *const values = g->picker_maps + plane * npix;
    const float *const weights = plane == DT_CFX_PLANE_HUE ? g->picker_maps + DT_CFX_PLANE_HUE_WEIGHT * npix : NULL;
    for(int y = box[1]; y < box[3]; y++)
      for(int x = box[0]; x < box[2]; x++)
      {
        const size_t k = (size_t)y * g->picker_roi.width + x;
        const float wt = weights ? weights[k] : 1.0f;
        if(wt < 0.01f) continue;
        const float v = values[k];
        hist[MIN((int)(v * BINS), BINS - 1)] += wt;
        total += wt;
        sum += wt * v;
        vmin = fminf(vmin, v);
        vmax = fmaxf(vmax, v);
      }
  }
  dt_iop_gui_leave_critical_section(self);
  if(total <= 0.0)
  {
    if(plane == DT_CFX_PLANE_HUE) dt_control_log(_("no color under the picker to take a hue from"));
    return;
  }

  // the 5th to 95th percentile is the core of the range, so that a few
  // stray pixels in the area do not stretch it
  float lo = vmin, hi = vmax;
  double acc = 0.0;
  gboolean have_lo = FALSE;
  for(int b = 0; b < BINS; b++)
  {
    acc += hist[b];
    if(!have_lo && acc >= 0.05 * total)
    {
      lo = fmaxf((float)b / BINS, vmin);
      have_lo = TRUE;
    }
    if(acc >= 0.95 * total)
    {
      hi = fminf((float)(b + 1) / BINS, vmax);
      break;
    }
  }

  dtgtk_gradient_slider_multivalue_set_picker_meanminmax(DTGTK_GRADIENT_SLIDER(slider), sum / total, vmin, vmax);
  const float taper = plane == DT_CFX_PLANE_HUE ? 0.08f : 0.1f;
  double values[4] = { fmaxf(lo - taper, 0.0f), lo, hi, fminf(hi + taper, 1.0f) };
  // emits value-changed, which commits the range
  dtgtk_gradient_slider_multivalue_set_values(DTGTK_GRADIENT_SLIDER(slider), values);
}

void color_picker_apply(dt_iop_module_t *self, GtkWidget *picker, dt_dev_pixelpipe_t *pipe)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  if(picker == g->luma_picker)
    _pick_range(self, g->luma_range, DT_CFX_PLANE_LUMA);
  else if(picker == g->sat_picker)
    _pick_range(self, g->sat_range, DT_CFX_PLANE_SAT);
  else if(picker == g->detail_picker)
    _pick_range(self, g->detail_range, DT_CFX_PLANE_DETAIL);
  else if(picker == g->hue_picker)
    _pick_range(self, g->hue_range, DT_CFX_PLANE_HUE);
}

static const char *_tab_names[DT_CFX_TABS] = { N_("focus"), N_("map"), N_("blur"), N_("effects"), N_("color"),
                                               N_("backdrop") };

// mark the tabs whose settings change the image, so that a preset or an old
// edit shows where it acts without opening every tab
static void _mark_tabs(dt_iop_creativeeffects_gui_data_t *g, const dt_iop_creativeeffects_params_t *p)
{
  const gboolean map = p->base_offset != 0.0f || p->luma_weight > 0.0f || p->sat_weight > 0.0f
                       || p->detail_weight > 0.0f || p->hue_weight > 0.0f || p->map_brightness != 0.0f
                       || p->map_contrast != 0.0f;
  // without a blur map there are no blurred areas for the blur and most
  // effects to act on
  const gboolean blurred = p->spatial_weight > 0.0f || p->base_offset > 0.0f || p->luma_weight > 0.0f
                           || p->sat_weight > 0.0f || p->detail_weight > 0.0f || p->hue_weight > 0.0f;
  gboolean color = FALSE;
  for(int k = 0; k < 2; k++)
  {
    const _color_params_t *c = _color_params(p, k);
    color |= c->hue_shift != 0.0f || c->rainbow != 0.0f || c->saturation != 0.0f || c->exposure != 0.0f
             || c->contrast != 0.0f || c->tint > 0.0f;
  }

  gboolean active[DT_CFX_TABS];
  active[DT_CFX_TAB_FOCUS] = p->spatial_weight > 0.0f;
  active[DT_CFX_TAB_MAP] = map;
  active[DT_CFX_TAB_BLUR] = blurred && p->max_radius > 0.0f;
  active[DT_CFX_TAB_EFFECTS] = p->halation > 0.0f || p->vignette > 0.0f
                               || (blurred && (p->ghost > 0.0f || p->glass > 0.0f || p->grain > 0.0f
                                               || p->ca > 0.005f));
  active[DT_CFX_TAB_COLOR] = color;
  active[DT_CFX_TAB_BACKDROP] = p->mottle > 0.0f || p->folds > 0.0f || p->fabric > 0.0f || p->light != 0.0f
                                || p->surround > 0.0f
                                || p->light_tint > 0.0f || p->surround_tint > 0.0f || p->tex_vignette > 0.0f
                                || p->weave > 0.0f;

  for(int t = 0; t < DT_CFX_TABS; t++)
  {
    if(active[t] == g->tab_active[t]) continue;
    g->tab_active[t] = active[t];
    GtkWidget *label = gtk_notebook_get_tab_label(g->notebook, g->pages[t]);
    gchar *text = active[t] ? g_strdup_printf("%s •", _(_tab_names[t])) : g_strdup(_(_tab_names[t]));
    gtk_label_set_text(GTK_LABEL(label), text);
    g_free(text);
  }
}

void gui_changed(dt_iop_module_t *self, GtkWidget *w, void *previous)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  const dt_iop_creativeeffects_params_t *p = self->params;

  const gboolean motion = p->kernel != DT_CFX_KERNEL_DISC;
  const gboolean spot = p->shape == DT_CFX_SHAPE_SPOT;
  gtk_widget_set_visible(g->elongation, spot);
  // a round spot has no orientation
  gtk_widget_set_visible(g->slice_angle, !spot || p->elongation > 0.0f);
  gtk_widget_set_visible(g->motion_angle, motion);
  gtk_widget_set_visible(g->hue_to_angle, motion);
  gtk_widget_set_visible(g->swirl, !motion);
  gtk_widget_set_visible(g->bokeh, !motion);
  gtk_widget_set_visible(g->ghost_shift, p->ghost > 0.0f);
  gtk_widget_set_visible(g->ghost_angle, p->ghost > 0.0f);
  gtk_widget_set_visible(g->halation_size, p->halation > 0.0f);
  gtk_widget_set_visible(g->glass_size, p->glass > 0.0f);

  _mark_tabs(g, p);

  // the gel strength sliders show their gel color
  for(int k = 0; k < 2; k++)
    if(!w || w == g->gel_hue[k])
    {
      const dt_aligned_pixel_t HSV = { (k ? p->surround_hue : p->light_hue) / 360.0f, 0.75f, 1.0f, 0.0f };
      dt_aligned_pixel_t RGB;
      dt_HSV_2_RGB(HSV, RGB);
      dt_bauhaus_slider_clear_stops(g->gel[k]);
      dt_bauhaus_slider_set_stop(g->gel[k], 0.0f, 0.5f, 0.5f, 0.5f);
      dt_bauhaus_slider_set_stop(g->gel[k], 1.0f, RGB[0], RGB[1], RGB[2]);
      gtk_widget_queue_draw(g->gel[k]);
    }

  // the tint strength sliders show their tint color
  for(int k = 0; k < 2; k++)
    if(!w || w == g->tint_hue[k])
    {
      const dt_aligned_pixel_t HSV = { _color_params(p, k)->tint_hue / 360.0f, 0.75f, 1.0f, 0.0f };
      dt_aligned_pixel_t RGB;
      dt_HSV_2_RGB(HSV, RGB);
      dt_bauhaus_slider_clear_stops(g->tint[k]);
      dt_bauhaus_slider_set_stop(g->tint[k], 0.0f, 0.5f, 0.5f, 0.5f);
      dt_bauhaus_slider_set_stop(g->tint[k], 1.0f, RGB[0], RGB[1], RGB[2]);
      gtk_widget_queue_draw(g->tint[k]);
    }

  if(!w || w == g->shape || w == g->center_x || w == g->center_y || w == g->sweet_size
     || w == g->transition || w == g->slice_angle || w == g->elongation)
    dt_control_queue_redraw_center();
}

// the four params of a range slider, which are consecutive in the params
static float *_range_params(dt_iop_module_t *self, GtkWidget *slider)
{
  dt_iop_creativeeffects_params_t *p = self->params;
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  return slider == g->luma_range ? &p->luma_from
       : slider == g->sat_range  ? &p->sat_from
       : slider == g->hue_range  ? &p->hue_from
                                 : &p->detail_from;
}

static void _range_to_slider(dt_iop_module_t *self, GtkWidget *slider)
{
  const float *const r = _range_params(self, slider);
  double values[4] = { r[0], r[1], r[2], r[3] };
  dtgtk_gradient_slider_multivalue_set_values(DTGTK_GRADIENT_SLIDER(slider), values);
}

static void _range_changed(GtkDarktableGradientSlider *slider, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  float *const r = _range_params(self, GTK_WIDGET(slider));
  double values[4];
  dtgtk_gradient_slider_multivalue_get_values(slider, values);
  for(int k = 0; k < 4; k++) r[k] = values[k];
  dt_dev_add_history_item(darktable.develop, self, TRUE);
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  const dt_iop_creativeeffects_params_t *p = self->params;
  dt_bauhaus_widget_set_quad_active(g->spatial_weight, p->spatial_invert);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->luma_invert), p->luma_invert);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->sat_invert), p->sat_invert);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->detail_invert), p->detail_invert);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(g->hue_invert), p->hue_invert);
  _range_to_slider(self, g->luma_range);
  _range_to_slider(self, g->sat_range);
  _range_to_slider(self, g->detail_range);
  _range_to_slider(self, g->hue_range);
  _range_set_polarity(g->luma_range, p->luma_invert);
  _range_set_polarity(g->sat_range, p->sat_invert);
  _range_set_polarity(g->detail_range, p->detail_invert);
  _range_set_polarity(g->hue_range, p->hue_invert);
  gui_changed(self, NULL, NULL);
}

void gui_cleanup(dt_iop_module_t *self)
{
  dt_iop_creativeeffects_gui_data_t *g = self->gui_data;
  dt_iop_gui_enter_critical_section(self);
  dt_free_align(g->picker_maps);
  g->picker_maps = NULL;
  dt_iop_gui_leave_critical_section(self);
}

// a four-marker range slider with an invert toggle and a picker beside it,
// added to box. The outer markers start the tapers, the inner ones bound the
// fully selected range
static GtkWidget *_range_slider_new(dt_iop_module_t *self,
                                    GtkBox *box,
                                    const char *name,
                                    const char *invert_action,
                                    const float *defaults,
                                    const dt_iop_color_picker_flags_t picker_kind,
                                    GtkWidget **invert,
                                    GtkWidget **picker)
{
  GtkWidget *slider = dtgtk_gradient_slider_multivalue_new_with_name(4, (gchar *)name);
  GtkDarktableGradientSlider *gs = DTGTK_GRADIENT_SLIDER(slider);
  _range_set_polarity(slider, FALSE);
  double reset[4] = { defaults[0], defaults[1], defaults[2], defaults[3] };
  dtgtk_gradient_slider_multivalue_set_resetvalues(gs, reset);
  dtgtk_gradient_slider_multivalue_set_increment(gs, 0.01);
  g_signal_connect(G_OBJECT(slider), "value-changed", G_CALLBACK(_range_changed), self);

  *invert = dtgtk_togglebutton_new(dtgtk_cairo_paint_invert, 0, NULL);
  g_signal_connect(G_OBJECT(*invert), "toggled", G_CALLBACK(_invert_toggled), self);
  dt_action_define_iop(self, N_("map"), invert_action, *invert, &dt_action_def_toggle);

  GtkWidget *row = dt_gui_hbox(dt_gui_expand(slider), *invert);
  *picker = dt_color_picker_new(self, picker_kind, row);
  dt_gui_box_add(box, row);
  return slider;
}

// a collapsible section of color sliders for the params with the given
// prefix, so that the blurred and the sharp areas can be graded side by side
static void _color_section(dt_iop_module_t *self,
                           GtkWidget *page,
                           dt_gui_collapsible_section_t *cs,
                           const char *prefix,
                           const char *label,
                           const char *tooltip,
                           const gboolean expanded,
                           GtkWidget **tint_hue,
                           GtkWidget **tint)
{
  gchar *confname = g_strdup_printf("plugins/darkroom/creativeeffects/expand_%s", prefix);
  if(!dt_conf_key_exists(confname)) dt_conf_set_bool(confname, expanded);

  // the section packs itself at the end of its parent: give each one its own
  // box, or they stack in reverse order
  GtkWidget *box = dt_gui_vbox();
  dt_gui_box_add(page, box);
  dt_gui_new_collapsible_section(cs, confname, _(label), GTK_BOX(box), DT_ACTION(self));
  gtk_widget_set_tooltip_text(cs->label, tooltip);
  g_free(confname);

  dt_iop_module_t *sect = DT_IOP_SECTION_FOR_PARAMS(self, label, cs->container);
  char field[32];

  g_snprintf(field, sizeof(field), "%s_hue_shift", prefix);
  GtkWidget *w = dt_bauhaus_slider_from_params(sect, field);
  dt_bauhaus_slider_set_format(w, "°");
  for(int i = 0; i <= 12; i++)
  {
    const float pos = i / 12.0f;
    const dt_aligned_pixel_t HSV = { pos < 0.5f ? pos + 0.5f : pos - 0.5f, 0.75f, 0.9f, 0.0f };
    dt_aligned_pixel_t RGB;
    dt_HSV_2_RGB(HSV, RGB);
    dt_bauhaus_slider_set_stop(w, pos, RGB[0], RGB[1], RGB[2]);
  }
  gtk_widget_set_tooltip_text(w, _("rotate the hues, red toward yellow and green for positive values"));

  g_snprintf(field, sizeof(field), "%s_rainbow", prefix);
  w = dt_bauhaus_slider_from_params(sect, field);
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("a colored gel whose color goes once around the color wheel\n"
                                   "around the focus, starting from the tint hue.\n"
                                   "negative values go around the other way."));

  g_snprintf(field, sizeof(field), "%s_saturation", prefix);
  w = dt_bauhaus_slider_from_params(sect, field);
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("-100% turns the areas gray, for selective color"));

  g_snprintf(field, sizeof(field), "%s_exposure", prefix);
  w = dt_bauhaus_slider_from_params(sect, field);
  dt_bauhaus_slider_set_format(w, _(" EV"));
  dt_bauhaus_slider_set_soft_range(w, -2.0f, 2.0f);
  gtk_widget_set_tooltip_text(w, _("brighten or darken, for a spotlight or a glowing surround"));

  g_snprintf(field, sizeof(field), "%s_contrast", prefix);
  w = dt_bauhaus_slider_from_params(sect, field);
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("contrast around middle gray: lower it for a hazy, dreamy look"));

  g_snprintf(field, sizeof(field), "%s_tint_hue", prefix);
  *tint_hue = dt_bauhaus_slider_from_params(sect, field);
  dt_bauhaus_slider_set_format(*tint_hue, "°");
  for(int i = 0; i <= 12; i++)
  {
    const float pos = i / 12.0f;
    const dt_aligned_pixel_t HSV = { pos, 0.75f, 0.9f, 0.0f };
    dt_aligned_pixel_t RGB;
    dt_HSV_2_RGB(HSV, RGB);
    dt_bauhaus_slider_set_stop(*tint_hue, pos, RGB[0], RGB[1], RGB[2]);
  }
  gtk_widget_set_tooltip_text(*tint_hue, _("the color of the tint"));

  g_snprintf(field, sizeof(field), "%s_tint", prefix);
  *tint = dt_bauhaus_slider_from_params(sect, field);
  dt_bauhaus_slider_set_format(*tint, "%");
  dt_bauhaus_slider_set_factor(*tint, 100.0f);
  gtk_widget_set_tooltip_text(*tint, _("filter the light through the tint color, as a colored gel on the lens"));
}

static void _tab_switched(GtkNotebook *notebook, GtkWidget *page, guint page_num, dt_iop_module_t *self)
{
  dt_conf_set_int("plugins/darkroom/creativeeffects/gui_page", page_num);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_creativeeffects_gui_data_t *g = IOP_GUI_ALLOC(creativeeffects);
  g->display = DT_CFX_DISPLAY_NONE;
  g->grab = DT_CFX_GRAB_NONE;
  g->dragging = FALSE;
  g->show_overlay = !dt_conf_get_bool("plugins/darkroom/creativeeffects/hide_overlay");

  self->widget = dt_gui_vbox();

  // ---- above the tabs: the two controls every tab works with, and the two
  // displays a change on any tab is checked against
  g->shape = dt_bauhaus_combobox_from_params(self, "shape");
  gtk_widget_set_tooltip_text(g->shape, _("sharp zone around a point, or along a line through it.\n"
                                          "on the image: drag the center or the border of the sharp zone,\n"
                                          "scroll to change its size, shift+scroll the transition width,\n"
                                          "ctrl+scroll the falloff gamma, shift+ctrl+drag to turn the slice\n"
                                          "or an elongated spot.\n"
                                          "toggle the button to show or hide the focus overlay."));
  dt_bauhaus_widget_set_quad(g->shape, self, dtgtk_cairo_paint_eye_toggle, TRUE, _overlay_callback,
                             _("show the focus overlay on the image"));
  dt_bauhaus_widget_set_quad_active(g->shape, g->show_overlay);

  g->max_radius = dt_bauhaus_slider_from_params(self, "max_radius");
  dt_bauhaus_slider_set_format(g->max_radius, "%");
  dt_bauhaus_slider_set_digits(g->max_radius, 2);
  dt_bauhaus_slider_set_factor(g->max_radius, 100.0f);
  dt_bauhaus_slider_set_soft_max(g->max_radius, 0.05f);
  gtk_widget_set_tooltip_text(g->max_radius, _("blur radius where the blur map is at its maximum,\n"
                                               "relative to the short side of the image.\n"
                                               "toggle the button to display the blur map over the image,\n"
                                               "from sharp (plain gray) through purple and orange to full blur (yellow)."));
  dt_bauhaus_widget_set_quad(g->max_radius, self, dtgtk_cairo_paint_showmask, TRUE, _display_callback,
                             _("display the blur map"));

  static dt_action_def_t notebook_def = { };
  g->notebook = dt_ui_notebook_new(&notebook_def);
  dt_action_define_iop(self, NULL, N_("page"), GTK_WIDGET(g->notebook), &notebook_def);
  dt_gui_box_add(self->widget, GTK_WIDGET(g->notebook));

  // ---- focus -----------------------------------------------------------------
  GtkWidget *page = g->pages[DT_CFX_TAB_FOCUS]
    = dt_ui_notebook_page(g->notebook, _tab_names[DT_CFX_TAB_FOCUS], _("where the image stays sharp"));
  dt_iop_module_t *sect = DT_IOP_SECTION_FOR_PARAMS(self, N_("focus"), page);

  g->spatial_weight = dt_bauhaus_slider_from_params(sect, "spatial_weight");
  dt_bauhaus_slider_set_format(g->spatial_weight, "%");
  dt_bauhaus_slider_set_factor(g->spatial_weight, 100.0f);
  gtk_widget_set_tooltip_text(g->spatial_weight, _("how much the distance from the focus counts toward the blur:\n"
                                                   "at 0 the focus has no effect.\n"
                                                   "toggle the button to invert it: blur the sharp zone\n"
                                                   "instead of the outside."));
  dt_bauhaus_widget_set_quad(g->spatial_weight, self, dtgtk_cairo_paint_invert, TRUE, _spatial_invert_callback,
                             _("blur the sharp zone instead of the outside"));

  g->sweet_size = dt_bauhaus_slider_from_params(sect, "sweet_size");
  dt_bauhaus_slider_set_format(g->sweet_size, "%");
  dt_bauhaus_slider_set_factor(g->sweet_size, 100.0f);
  gtk_widget_set_tooltip_text(g->sweet_size, _("radius of the sharp spot, or half width of the sharp slice,\n"
                                               "relative to the short side of the image"));

  g->transition = dt_bauhaus_slider_from_params(sect, "transition");
  dt_bauhaus_slider_set_format(g->transition, "%");
  dt_bauhaus_slider_set_factor(g->transition, 100.0f);
  gtk_widget_set_tooltip_text(g->transition, _("distance from the border of the sharp zone to full blur,\n"
                                               "relative to the short side of the image.\n"
                                               "drag the dashed line on the image to change it."));

  g->falloff = dt_bauhaus_slider_from_params(sect, "falloff");
  gtk_widget_set_tooltip_text(g->falloff, _("shape of the transition from sharp to blurry.\n"
                                            "above 1 the image stays sharp longer, below 1 it blurs sooner."));

  g->elongation = dt_bauhaus_slider_from_params(sect, "elongation");
  dt_bauhaus_slider_set_format(g->elongation, "%");
  dt_bauhaus_slider_set_factor(g->elongation, 100.0f);
  gtk_widget_set_tooltip_text(g->elongation, _("stretch the sharp spot into an ellipse along the angle,\n"
                                               "up to five times as long as it is wide, keeping its area"));

  g->slice_angle = dt_bauhaus_slider_from_params(sect, "slice_angle");
  dt_bauhaus_slider_set_format(g->slice_angle, "°");
  gtk_widget_set_tooltip_text(g->slice_angle, _("orientation of the sharp slice, or of the long axis of an elongated spot.\n"
                                                "shift+ctrl+drag on the image to turn it."));

  GtkWidget *w = dt_bauhaus_slider_from_params(sect, "protect");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("keep brightness, detail and color from blurring the sharp zone,\n"
                                   "and ramp their blur up across the transition.\n"
                                   "blur from outside spills in where the transition is narrow.\n"
                                   "fades out as the position weight drops below 50%: at 0 the sharp zone has no effect."));

  // dragging on the image is the usual way to place the focus
  g->center_x = dt_bauhaus_slider_from_params(sect, "center_x");
  dt_bauhaus_slider_set_format(g->center_x, "%");
  dt_bauhaus_slider_set_digits(g->center_x, 1);
  dt_bauhaus_slider_set_factor(g->center_x, 100.0f);
  gtk_widget_set_tooltip_text(g->center_x, _("horizontal position of the focus.\n"
                                             "double-click the center on the image to reset it."));

  g->center_y = dt_bauhaus_slider_from_params(sect, "center_y");
  dt_bauhaus_slider_set_format(g->center_y, "%");
  dt_bauhaus_slider_set_digits(g->center_y, 1);
  dt_bauhaus_slider_set_factor(g->center_y, 100.0f);
  gtk_widget_set_tooltip_text(g->center_y, _("vertical position of the focus"));

  // ---- map -------------------------------------------------------------------
  page = g->pages[DT_CFX_TAB_MAP]
    = dt_ui_notebook_page(g->notebook, _tab_names[DT_CFX_TAB_MAP], _("make the blur depend on image content"));
  sect = DT_IOP_SECTION_FOR_PARAMS(self, N_("map"), page);
  GtkBox *box = GTK_BOX(page);

  w = dt_bauhaus_combobox_from_params(sect, "combine");
  gtk_widget_set_tooltip_text(w, _("additive: each criterion adds its weight of blur where it is met,\n"
                                   "so the blur goes where any of them is met.\n"
                                   "multiplicative: the blur goes only where all the criteria are met,\n"
                                   "up to the base amount: select a color and a detail level at once.\n"
                                   "a criterion at weight 0 is ignored, the position included.\n"
                                   "invert a criterion to select what its range leaves out."));

  g->base_offset = dt_bauhaus_slider_from_params(sect, "base_offset");
  dt_bauhaus_slider_set_format(g->base_offset, "%");
  dt_bauhaus_slider_set_factor(g->base_offset, 100.0f);
  gtk_widget_set_tooltip_text(g->base_offset, _("additive: blur everywhere, which the criteria add to.\n"
                                                "multiplicative: the blur where all the criteria are met."));

  const dt_iop_creativeeffects_params_t *dp = self->default_params;

  g->luma_weight = dt_bauhaus_slider_from_params(sect, "luma_weight");
  dt_bauhaus_slider_set_format(g->luma_weight, "%");
  dt_bauhaus_slider_set_factor(g->luma_weight, 100.0f);
  gtk_widget_set_tooltip_text(g->luma_weight, _("how much the selected tones count toward the blur.\n"
                                                "toggle the button to display the selected tones in color,\n"
                                                "and their range to pick it before raising the weight."));
  dt_bauhaus_widget_set_quad(g->luma_weight, self, dtgtk_cairo_paint_showmask, TRUE, _display_callback,
                             _("display the selected tones"));

  g->luma_range = _range_slider_new(self, box, "creativeeffects-lightness-range", N_("invert lightness"),
                                    &dp->luma_from, DT_COLOR_PICKER_AREA | DT_COLOR_PICKER_DEFERRED_AREA,
                                    &g->luma_invert, &g->luma_picker);
  GtkDarktableGradientSlider *range = DTGTK_GRADIENT_SLIDER(g->luma_range);
  dtgtk_gradient_slider_multivalue_set_stop(range, 0.0f, (GdkRGBA){ 0.0, 0.0, 0.0, 1.0 });
  dtgtk_gradient_slider_multivalue_set_stop(range, 1.0f, (GdkRGBA){ 1.0, 1.0, 1.0, 1.0 });
  gtk_widget_set_tooltip_text(g->luma_range, _("the tones the lightness weight acts on, from black to white.\n"
                                               "the filled markers bound the fully selected tones,\n"
                                               "the open ones end the tapers around them."));
  gtk_widget_set_tooltip_text(g->luma_invert, _("invert the selection: act on the tones outside the range"));
  gtk_widget_set_tooltip_text(g->luma_picker, _("set the lightness range from the tones in an area you drag on the image"));

  g->sat_weight = dt_bauhaus_slider_from_params(sect, "sat_weight");
  dt_bauhaus_slider_set_format(g->sat_weight, "%");
  dt_bauhaus_slider_set_factor(g->sat_weight, 100.0f);
  gtk_widget_set_tooltip_text(g->sat_weight, _("how much the selected saturation levels count toward the blur.\n"
                                               "toggle the button to display the selected areas in color,\n"
                                               "and their range to pick it before raising the weight."));
  dt_bauhaus_widget_set_quad(g->sat_weight, self, dtgtk_cairo_paint_showmask, TRUE, _display_callback,
                             _("display the selected saturation levels"));

  g->sat_range = _range_slider_new(self, box, "creativeeffects-saturation-range", N_("invert saturation"),
                                   &dp->sat_from, DT_COLOR_PICKER_AREA | DT_COLOR_PICKER_DEFERRED_AREA,
                                   &g->sat_invert, &g->sat_picker);
  range = DTGTK_GRADIENT_SLIDER(g->sat_range);
  dtgtk_gradient_slider_multivalue_set_stop(range, 0.0f, (GdkRGBA){ 0.5, 0.5, 0.5, 1.0 });
  dtgtk_gradient_slider_multivalue_set_stop(range, 1.0f, (GdkRGBA){ 0.9, 0.35, 0.1, 1.0 });
  gtk_widget_set_tooltip_text(g->sat_range, _("the saturation levels the saturation weight acts on, from gray to vivid.\n"
                                              "the filled markers bound the fully selected levels,\n"
                                              "the open ones end the tapers around them."));
  gtk_widget_set_tooltip_text(g->sat_invert, _("invert the selection: act on the saturation levels outside the range"));
  gtk_widget_set_tooltip_text(g->sat_picker, _("set the saturation range from the colors in an area you drag on the image"));

  g->detail_weight = dt_bauhaus_slider_from_params(sect, "detail_weight");
  dt_bauhaus_slider_set_format(g->detail_weight, "%");
  dt_bauhaus_slider_set_factor(g->detail_weight, 100.0f);
  gtk_widget_set_tooltip_text(g->detail_weight, _("how much the selected detail levels count toward the blur.\n"
                                                  "toggle the button to display the detail map,\n"
                                                  "with the selected levels tinted, and their range\n"
                                                  "to pick it before raising the weight."));
  dt_bauhaus_widget_set_quad(g->detail_weight, self, dtgtk_cairo_paint_showmask, TRUE, _display_callback,
                             _("display the detail map"));

  g->detail_range = _range_slider_new(self, box, "creativeeffects-detail-range", N_("invert detail"),
                                      &dp->detail_from, DT_COLOR_PICKER_POINT_AREA,
                                      &g->detail_invert, &g->detail_picker);
  range = DTGTK_GRADIENT_SLIDER(g->detail_range);
  // a ripple that grows finer and stronger from left to right, so that the
  // bar reads as smooth to busy rather than as a second lightness scale
  for(int i = 0; i <= 64; i++)
  {
    const float pos = powf(i / 64.0f, 0.6f);
    const float v = 0.5f + ((i & 1) ? 0.4f : -0.4f) * pos;
    dtgtk_gradient_slider_multivalue_set_stop(range, pos, (GdkRGBA){ v, v, v, 1.0 });
  }
  gtk_widget_set_tooltip_text(g->detail_range, _("the detail levels the detail weight acts on, from smooth to busy.\n"
                                                 "the filled markers bound the fully selected levels,\n"
                                                 "the open ones end the tapers around them."));
  gtk_widget_set_tooltip_text(g->detail_invert, _("invert the selection: act on the detail levels outside the range"));
  gtk_widget_set_tooltip_text(g->detail_picker, _("set the detail range from an area of the image"));

  g->hue_weight = dt_bauhaus_slider_from_params(sect, "hue_weight");
  dt_bauhaus_slider_set_format(g->hue_weight, "%");
  dt_bauhaus_slider_set_factor(g->hue_weight, 100.0f);
  gtk_widget_set_tooltip_text(g->hue_weight, _("how much the selected hues count toward the blur.\n"
                                               "toggle the button to display the selected hues in color,\n"
                                               "and their range to pick it before raising the weight."));
  dt_bauhaus_widget_set_quad(g->hue_weight, self, dtgtk_cairo_paint_showmask, TRUE, _display_callback,
                             _("display the selected hues"));

  g->hue_range = _range_slider_new(self, box, "creativeeffects-hue-range", N_("invert hue"),
                                   &dp->hue_from, DT_COLOR_PICKER_AREA | DT_COLOR_PICKER_DEFERRED_AREA,
                                   &g->hue_invert, &g->hue_picker);
  range = DTGTK_GRADIENT_SLIDER(g->hue_range);
  for(int i = 0; i <= 24; i++)
  {
    const float pos = i / 24.0f;
    const float hue = pos + HUE_ORIGIN;
    const dt_aligned_pixel_t HSV = { hue < 1.0f ? hue : hue - 1.0f, 0.75f, 0.9f, 0.0f };
    dt_aligned_pixel_t RGB;
    dt_HSV_2_RGB(HSV, RGB);
    dtgtk_gradient_slider_multivalue_set_stop(range, pos, (GdkRGBA){ RGB[0], RGB[1], RGB[2], 1.0 });
  }
  gtk_widget_set_tooltip_text(g->hue_range, _("the hues the hue weight acts on.\n"
                                              "the filled markers bound the fully selected hues,\n"
                                              "the open ones end the tapers around them.\n"
                                              "grays never match, or always do when inverted."));
  gtk_widget_set_tooltip_text(g->hue_invert, _("invert the selection: act on the hues outside the range"));
  gtk_widget_set_tooltip_text(g->hue_picker, _("set the hue range from the colors in an area you drag on the image"));

  g->map_smoothing = dt_bauhaus_slider_from_params(sect, "map_smoothing");
  dt_bauhaus_slider_set_format(g->map_smoothing, "%");
  dt_bauhaus_slider_set_digits(g->map_smoothing, 2);
  dt_bauhaus_slider_set_factor(g->map_smoothing, 100.0f);
  dt_bauhaus_slider_set_soft_max(g->map_smoothing, 0.02f);
  gtk_widget_set_tooltip_text(g->map_smoothing, _("blur the blur map, so that it follows image content less closely"));

  w = dt_bauhaus_slider_from_params(sect, "map_brightness");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("raise or lower the blur where it is partial, as mask brightness does:\n"
                                   "the unblurred and fully blurred areas stay as they are"));

  w = dt_bauhaus_slider_from_params(sect, "map_contrast");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("push the partial blur toward none or full, as mask contrast does,\n"
                                   "or spread it out with negative values"));

  // ---- blur ------------------------------------------------------------------
  page = g->pages[DT_CFX_TAB_BLUR]
    = dt_ui_notebook_page(g->notebook, _tab_names[DT_CFX_TAB_BLUR], _("the shape of the blur"));
  sect = DT_IOP_SECTION_FOR_PARAMS(self, N_("blur"), page);

  g->kernel = dt_bauhaus_combobox_from_params(sect, "kernel");
  gtk_widget_set_tooltip_text(g->kernel, _("disc: round lens blur.\n"
                                           "linear motion: streaks in one direction.\n"
                                           "radial zoom: streaks pointing away from the focus.\n"
                                           "tangential swirl: streaks circling the focus.\n"
                                           "edge flow: strokes that follow the edges and contours, for a painterly look."));

  g->motion_angle = dt_bauhaus_slider_from_params(sect, "motion_angle");
  dt_bauhaus_slider_set_format(g->motion_angle, "°");
  gtk_widget_set_tooltip_text(g->motion_angle, _("direction of linear streaks,\n"
                                                 "or twist of radial, tangential and edge flow ones:\n"
                                                 "at 90° edge flow strokes cross the edges"));

  g->hue_to_angle = dt_bauhaus_slider_from_params(sect, "hue_to_angle");
  dt_bauhaus_slider_set_format(g->hue_to_angle, "°");
  gtk_widget_set_tooltip_text(g->hue_to_angle, _("rotate the streaks of each pixel according to its hue"));

  g->swirl = dt_bauhaus_slider_from_params(sect, "swirl");
  dt_bauhaus_slider_set_format(g->swirl, "%");
  dt_bauhaus_slider_set_factor(g->swirl, 100.0f);
  gtk_widget_set_tooltip_text(g->swirl, _("stretch the disc around the focus, for a swirly bokeh"));

  g->bokeh = dt_bauhaus_slider_from_params(sect, "bokeh");
  dt_bauhaus_slider_set_format(g->bokeh, "%");
  dt_bauhaus_slider_set_factor(g->bokeh, 100.0f);
  gtk_widget_set_tooltip_text(g->bokeh, _("brightness across each blur disc.\n"
                                          "positive values brighten the rims, for soap-bubble bokeh,\n"
                                          "negative ones soften them, for creamy bokeh."));

  w = dt_bauhaus_slider_from_params(sect, "scatter");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("let blurry neighbors spill onto sharp areas, as a real lens does.\n"
                                   "at 0 each pixel only gathers within its own radius."));

  w = dt_bauhaus_slider_from_params(sect, "glow");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("let the sharp image shine through the blur, for a dreamy soft focus.\n"
                                   "at 0 the blur is as clean as a real lens makes it."));

  w = dt_bauhaus_slider_from_params(sect, "highlights");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("let bright points outweigh their surroundings in the blur,\n"
                                   "so that they bloom into bright discs and streaks instead of washing out"));

  // ---- effects ---------------------------------------------------------------
  page = g->pages[DT_CFX_TAB_EFFECTS]
    = dt_ui_notebook_page(g->notebook, _tab_names[DT_CFX_TAB_EFFECTS],
                          _("light, texture and lens effects, mostly in the blurred areas"));
  sect = DT_IOP_SECTION_FOR_PARAMS(self, N_("effects"), page);

  dt_gui_box_add(page, dt_ui_section_label_new(C_("section", "light")));

  w = dt_bauhaus_slider_from_params(sect, "ghost");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("add a soft, faintly rainbow-edged copy of the image in the blurred areas,\n"
                                   "as a prism held before the lens reflects one"));

  g->ghost_shift = dt_bauhaus_slider_from_params(sect, "ghost_shift");
  dt_bauhaus_slider_set_format(g->ghost_shift, "%");
  dt_bauhaus_slider_set_factor(g->ghost_shift, 100.0f);
  dt_bauhaus_slider_set_soft_max(g->ghost_shift, 0.2f);
  gtk_widget_set_tooltip_text(g->ghost_shift, _("how far the ghost is displaced, relative to the short side of the image"));

  g->ghost_angle = dt_bauhaus_slider_from_params(sect, "ghost_angle");
  dt_bauhaus_slider_set_format(g->ghost_angle, "°");
  gtk_widget_set_tooltip_text(g->ghost_angle, _("the direction the ghost is displaced toward, counterclockwise from the right"));

  w = dt_bauhaus_slider_from_params(sect, "halation");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("a red glow around the highlights, as film without an anti-halation layer shows"));

  g->halation_size = dt_bauhaus_slider_from_params(sect, "halation_size");
  dt_bauhaus_slider_set_format(g->halation_size, "%");
  dt_bauhaus_slider_set_digits(g->halation_size, 2);
  dt_bauhaus_slider_set_factor(g->halation_size, 100.0f);
  dt_bauhaus_slider_set_soft_max(g->halation_size, 0.03f);
  gtk_widget_set_tooltip_text(g->halation_size, _("how far the halation spreads, relative to the short side of the image"));

  dt_gui_box_add(page, dt_ui_section_label_new(C_("section", "texture")));

  w = dt_bauhaus_slider_from_params(sect, "glass");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("show the blurred areas as if through textured glass,\n"
                                   "as strong as the blur"));

  g->glass_size = dt_bauhaus_slider_from_params(sect, "glass_size");
  dt_bauhaus_slider_set_format(g->glass_size, "%");
  dt_bauhaus_slider_set_digits(g->glass_size, 2);
  dt_bauhaus_slider_set_factor(g->glass_size, 100.0f);
  dt_bauhaus_slider_set_soft_max(g->glass_size, 0.05f);
  gtk_widget_set_tooltip_text(g->glass_size, _("the size of the glass texture, relative to the short side of the image:\n"
                                               "small for frosted glass, large for rippled glass"));

  w = dt_bauhaus_slider_from_params(sect, "grain");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("add fine grain to the blurred areas, as strong as the blur"));

  dt_gui_box_add(page, dt_ui_section_label_new(C_("section", "lens")));

  w = dt_bauhaus_slider_from_params(sect, "ca");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("radial color fringing in the blurry areas"));

  w = dt_bauhaus_slider_from_params(sect, "vignette");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("darken the corners"));

  // ---- color -----------------------------------------------------------------
  page = g->pages[DT_CFX_TAB_COLOR]
    = dt_ui_notebook_page(g->notebook, _tab_names[DT_CFX_TAB_COLOR], _("color changes that follow the blur map"));
  _color_section(self, page, &g->color_section[0], "blur", N_("blurred"),
                 _("color changes in the blurred areas, as strong as the blur"), TRUE,
                 &g->tint_hue[0], &g->tint[0]);
  _color_section(self, page, &g->color_section[1], "sharp", N_("sharp"),
                 _("color changes in the sharp areas, as strong as the sharpness.\n"
                   "with the max blur radius at 0, there is no blur, and the blur map\n"
                   "only decides which areas count as sharp"), FALSE,
                 &g->tint_hue[1], &g->tint[1]);

  // ---- backdrop ----------------------------------------------------------------
  page = g->pages[DT_CFX_TAB_BACKDROP]
    = dt_ui_notebook_page(g->notebook, _tab_names[DT_CFX_TAB_BACKDROP], _("light and texture for a plain backdrop"));
  sect = DT_IOP_SECTION_FOR_PARAMS(self, N_("backdrop"), page);

  w = dt_bauhaus_combobox_from_params(sect, "backdrop_area");
  gtk_widget_set_tooltip_text(w, _("where the surface textures and the light go.\n"
                                   "whole image: keep them off the subject with a drawn\n"
                                   "or object mask in the masking panel, inverted.\n"
                                   "blurred areas: follow the blur map, with no mask."));

  w = dt_bauhaus_slider_from_params(sect, "variation");
  gtk_widget_set_tooltip_text(w, _("a different random pattern for the mottle, the folds,\n"
                                   "the fabric and the texture vignette"));

  dt_gui_box_add(page, dt_ui_section_label_new(C_("section", "surface")));

  w = dt_bauhaus_slider_from_params(sect, "mottle");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("soft, uneven patches of light and dark, as on a hand-painted backdrop"));

  w = dt_bauhaus_slider_from_params(sect, "mottle_size");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("the size of the largest patches, relative to the short side of the image"));

  w = dt_bauhaus_slider_from_params(sect, "mottle_rough");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("how much smaller, finer patches break up the large ones"));

  w = dt_bauhaus_slider_from_params(sect, "mottle_color");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("let the patches drift between warm and cool"));

  w = dt_bauhaus_slider_from_params(sect, "folds");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("soft vertical folds, as a hanging muslin backdrop has"));

  w = dt_bauhaus_slider_from_params(sect, "folds_size");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("how wide the folds are, relative to the short side of the image"));

  w = dt_bauhaus_slider_from_params(sect, "fabric");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("the weave of the backdrop cloth, as burlap or canvas has.\n"
                                   "unlike the print texture, it stays on the backdrop.\n"
                                   "it fades out where the threads get too fine to show"));

  w = dt_bauhaus_combobox_from_params(sect, "fabric_type");
  gtk_widget_set_tooltip_text(w, _("canvas: an even plain weave.\n"
                                   "linen: finer threads with slubs, thick spots along them.\n"
                                   "burlap: coarse, wandering threads with gaps between them.\n"
                                   "twill: diagonal ribs, as in denim.\n"
                                   "basket weave: threads crossing in pairs.\n"
                                   "crushed velvet: no threads, but a pile pressed in all directions"));

  w = dt_bauhaus_slider_from_params(sect, "fabric_size");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_digits(w, 2);
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("the spacing of the threads, relative to the short side of the image.\n"
                                   "crushed velvet's creases are about ten times as far apart"));

  w = dt_bauhaus_slider_from_params(sect, "fabric_irregular");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("how uneven the threads are: thickness, slubs and wandering.\n"
                                   "for crushed velvet, how finely the creases break up"));

  dt_gui_box_add(page, dt_ui_section_label_new(C_("section", "floor")));

  w = dt_bauhaus_slider_from_params(sect, "floor_y");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("where the backdrop sweeps from the wall into the floor, from the top of the image.\n"
                                   "below it, the textures and the light lie on the floor in perspective.\n"
                                   "at 100%, there is no floor"));

  w = dt_bauhaus_slider_from_params(sect, "floor_depth");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("how low the camera is: more perspective squeezes the floor\n"
                                   "near the floor line and makes it recede faster"));

  dt_gui_box_add(page, dt_ui_section_label_new(C_("section", "light")));

  w = dt_bauhaus_slider_from_params(sect, "light");
  dt_bauhaus_slider_set_format(w, _(" EV"));
  gtk_widget_set_tooltip_text(w, _("a soft pool of light on the backdrop, as a background light makes"));

  w = dt_bauhaus_slider_from_params(sect, "light_size");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("the radius of the pool of light, relative to the short side of the image"));

  w = dt_bauhaus_slider_from_params(sect, "light_x");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("horizontal position of the light"));

  w = dt_bauhaus_slider_from_params(sect, "light_y");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("vertical position of the light"));

  w = dt_bauhaus_slider_from_params(sect, "surround");
  dt_bauhaus_slider_set_format(w, _(" EV"));
  gtk_widget_set_tooltip_text(w, _("darken the backdrop away from the light"));

  for(int k = 0; k < 2; k++)
  {
    g->gel_hue[k] = dt_bauhaus_slider_from_params(sect, k ? "surround_hue" : "light_hue");
    dt_bauhaus_slider_set_format(g->gel_hue[k], "°");
    for(int i = 0; i <= 12; i++)
    {
      const float pos = i / 12.0f;
      const dt_aligned_pixel_t HSV = { pos, 0.75f, 0.9f, 0.0f };
      dt_aligned_pixel_t RGB;
      dt_HSV_2_RGB(HSV, RGB);
      dt_bauhaus_slider_set_stop(g->gel_hue[k], pos, RGB[0], RGB[1], RGB[2]);
    }
    gtk_widget_set_tooltip_text(g->gel_hue[k], k ? _("the color of the gel away from the light")
                                                 : _("the color of the gel on the light"));
    g->gel[k] = dt_bauhaus_slider_from_params(sect, k ? "surround_tint" : "light_tint");
    dt_bauhaus_slider_set_format(g->gel[k], "%");
    dt_bauhaus_slider_set_factor(g->gel[k], 100.0f);
    gtk_widget_set_tooltip_text(g->gel[k], k ? _("color the backdrop away from the light.\n"
                                                 "a color opposite the subject's makes it stand out")
                                             : _("color the pool of light"));
  }

  dt_gui_box_add(page, dt_ui_section_label_new(C_("section", "frame")));

  w = dt_bauhaus_slider_from_params(sect, "tex_vignette");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("uneven, textured darkening toward the edges of the frame,\n"
                                   "over the whole image whatever the area chosen above"));

  w = dt_bauhaus_slider_from_params(sect, "tex_vignette_size");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("how much of the middle the texture vignette leaves alone"));

  w = dt_bauhaus_slider_from_params(sect, "weave");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("a fine weave over the whole image, as a print on canvas has.\n"
                                   "it only shows at 100% and in the export"));

  w = dt_bauhaus_slider_from_params(sect, "weave_size");
  dt_bauhaus_slider_set_format(w, "%");
  dt_bauhaus_slider_set_digits(w, 2);
  dt_bauhaus_slider_set_factor(w, 100.0f);
  gtk_widget_set_tooltip_text(w, _("the spacing of the threads, relative to the short side of the image"));

  // gtk does not switch to a hidden page, and the pages are not shown yet
  const int active_page = CLAMP(dt_conf_get_int("plugins/darkroom/creativeeffects/gui_page"), 0, DT_CFX_TABS - 1);
  gtk_widget_show(g->pages[active_page]);
  gtk_notebook_set_current_page(g->notebook, active_page);
  g_signal_connect(G_OBJECT(g->notebook), "switch-page", G_CALLBACK(_tab_switched), self);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
