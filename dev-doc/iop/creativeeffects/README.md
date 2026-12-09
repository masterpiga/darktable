# creative effects

Notes for follow-up work on the `creative-effects` branch: how the module is built, the invariants a change must keep, how to verify a change, and what is still open. For what the module does from a user's point of view, start with the comment at the top of `src/iop/creativeeffects.c`.

## Files

| file | what it holds |
|------|---------------|
| `src/iop/creativeeffects.c` | the module: params, geometry, `process()`, `process_cl()`, presets, GUI |
| `data/kernels/creativeeffects.cl` | the OpenCL kernels, program 54 |
| `data/kernels/programs.conf` | registers program 54 |
| `src/iop/CMakeLists.txt` | adds the module to the build |
| `src/common/iop_order.c` | places the module right after `blurs` in every order list (`_insert_before_after(..., "blurs", "creativeeffects", FALSE)` for existing edits) |

The module works in linear, scene-referred RGB (`default_colorspace()` returns `IOP_CS_RGB`) and supports blending and tiling.

## Parameters

`dt_iop_creativeeffects_params_t` is at version 1 and has no `legacy_params()`. This is deliberate while the branch is for personal use: any change to the struct breaks older edits and presets of this module, and that is accepted. If the module is ever upstreamed, freeze the struct first and add `legacy_params()` from then on.

Groups of fields, in struct order:

- **focus**: shape (sweet spot or slice), center, position weight and its invert, sharp zone size, falloff gamma, transition width, angle, elongation (stretches the spot into an ellipse of the same area), protect
- **map**: combine mode (additive or multiplicative), base amount, and four content criteria (lightness, detail, saturation, hue), each with a weight, an invert flag and a four-point range `from <= low <= high <= to`, then map smoothing, map brightness and map contrast
- **blur**: kernel (disc, linear motion, radial zoom, tangential swirl, edge flow), max radius, motion angle, hue to angle, scatter, glow, disc swirl, bokeh profile, highlight boost, chromatic aberration, vignette
- **light**: prism ghost (amount, distance, direction) and halation (amount, size)
- **texture**: glass (amount, size) and grain
- **backdrop**: the area it applies to (whole image or the blurred areas), a variation that reseeds the textures, surface: painted mottle (amount, size, roughness, color), muslin folds (amount, width) and fabric weave (amount, type, thread spacing, irregularity); floor: floor line and floor perspective; light: background light (strength, size, position, gel hue and strength), darken surround (with its own gel), frame: texture vignette (amount, clean center) and print texture (amount, thread spacing)
- **color**: two grades of seven fields each, `blur_*` then `sharp_*`. `_color_params()` reads either set through one struct, so both sets must keep the same field order

Every length is a fraction of the image's short side, so the preview, a zoomed view and the export agree. Constants inherited from the prototype are in "reference pixels": pixels of the image scaled to a short side of `REF_SHORT_SIDE` (680).

Several tools outside the module write the params blob byte by byte (see Verifying below). A struct change must be mirrored there too.

## Processing (`process()`)

All passes run on `roi_in`, which `modify_roi_in()` pads by `_geometry_t.pad`. `_get_geometry()` is the single place that turns the parameters into pixel sizes and the padding, and `modify_roi_in()`, `tiling_callback()` and `process()` all call it. A new effect that reads further from the pixel must grow `pad` there, or tiles show seams.

1. **pixel properties**: lightness, hue and saturation per pixel, from the pipe's work profile.
2. **detail**: a Sobel gradient of cube-root lightness, sampled one reference pixel apart on a prefiltered copy, so the measure does not change with zoom. Then gaussian-averaged and mapped to 0..1 on a log scale. The edge flow kernel also builds a structure tensor here and smooths it with `sigma_flow`. The gradient is held in `rmap`, which is free until step 3.
3. **blur map** `r(x, y)`: the focus shape's distance, shaped by sweet size, transition and falloff, plus the four content criteria. Additive mode sums them with the base amount; multiplicative mode intersects them like a parametric mask. The result is clamped to 0..1.
4. **smoothing** of the map with `map_smoothing`, then the **tone curve** of `map_brightness` and `map_contrast` (`_map_tone()`, the mask tone curve of `src/develop/blend.c`, which keeps 0 and 1 in place), then **protection**: the sharp zone's own radii are scaled down, after smoothing, so the content blur cannot bleed into it. Protection fades in over the lower half of the position weight.
5. **diagnostic displays** replace the output when a map display is on (full pipe only; `g->display` is read under the GUI lock).
6. **halation**: the light above `HIGHLIGHT_KNEE`, blurred with `sigma_halo`, minus each pixel's own excess, added back through a red filter gain.
7. **empty map**: if no pixel has `r > 0`, only halation, the vignette and the sharp grade are applied, and the module returns.
8. **pyramids**: 2x box-downsampled copies of the image and of the blur map (`MAX_LEVELS` at most), so sparse kernel samples read a prefiltered level instead of aliasing. The blur map needs its own pyramid, or neighbors' discs switch on and off at map edges.
9. **the gather loop**, per output pixel:
   - a per-pixel offset of the sample pattern (interleaved gradient noise, `_ign`), in image coordinates so it stays put while panning
   - glass moves the whole kernel's center by value noise (`_glass_noise`, seeds 1 and 2), but the blur map is read at the undisplaced pixel, so sharp areas stay put
   - disc: a golden-angle spiral. Linear, zoom, swirl and flow: a line of samples along the motion direction, the radial or tangential direction, or the traced flow field
   - scatter-as-gather: each neighbor is weighted by its own radius, so blurry highlights spill onto sharp surroundings; glow sets the center pixel's weight
   - chromatic aberration samples red outward and blue inward
   - then, in order: ghost, halation, vignette, the blur grade (weighted by `r`), the sharp grade (weighted by `1 - r`), the backdrop (`_backdrop()`), and grain last, so no grade sharpens or flattens it

The two noises are laid out in short sides of the full image, so the texture looks the same at every zoom level and in the export. Grain is a multiplicative density, `exp2(amp * r * noise)` with seed 3, and its contrast falls once grains get smaller than a pixel.

The backdrop is per pixel, so it needs no padding. `_backdrop_init()` turns the params into `_backdrop_t`, with lengths in pixels of the full image at the current scale, once per call for both paths. `_backdrop()` sums exposure in EV from the painted mottle (`_fbm()`, five octaves), the folds (`_folds_noise()`, stretched along y and shaded from the side), the fabric weave (`_fabric()`), the light pool (a gaussian) and the surround, weighted by the area: 1 for the whole image, `r` for the blurred areas. These lie on the backdrop surface: `_backdrop_surface()` maps the pixel to surface coordinates, the identity above the floor line and, below it, a floor seen in perspective from a camera of focal length 2.5 times the short side, with the horizon above the floor line by 2 to 0.2 times the short side as the perspective goes from 0 to 1. The floor shrinks toward the floor line and converges on the middle of the image; a smoothstep over 0.12 of the short side bends the wall into the floor, as a paper sweep does, so the textures show no crease. The light's position goes through the same map, so the pool spills onto the floor foreshortened. The texture vignette and the print texture stay in image coordinates and are added regardless of the area, as a print's texture would be. The gels and the mottle's color drift are gains of unit luminance from `_filter_gain()`. Both weaves fade out when their threads get closer than about 4 pixels (`_weave_fade()`), the fabric by the local compression of the floor, so the print texture shows at 100% and in the export but not in a small preview, and the fabric vanishes near a steep floor line instead of aliasing. It also runs in the empty-map shortcut, with `r = 0`, so a backdrop preset with no blur still works. Seeds 21 to 25 and 30 to 32 are the backdrop's noises, 41 and 42 the print texture's thread thicknesses and 43 to 50 the fabric's; the variation adds `101 * variation` to every seed but the print texture's.

`_fabric()` gives the height of the cloth at a point counted in threads. Each type is a row of `cloth[]` in `_backdrop_init()`: the crossing rule (plain, 2/2 twill, 2x2 basket, or none for crushed velvet, which is ridged `_fbm()` with creases about ten threads apart), an exponent that thins the threads and leaves gaps, how much a float dips where it passes a crossing thread, and its own slubs and wander, to which the irregularity adds. Since the types differ in mean and contrast, `_backdrop_init()` samples 48 x 48 points of the pattern and subtracts the mean and divides by the deviation, so the amount looks alike for every type.

Pixel-wise effects like these are equivalent to blending, so the intended setup is the whole image and an inverted subject mask in the masking panel. That gives an exact edge, where the blur map leaves a light outline around the subject once the surround is darkened.

## OpenCL (`process_cl()`)

The `.cl` file mirrors `process()` pass by pass, with one kernel per pass: `properties`, `sobel`, `detail`, `map`, `refine` (the tone curve and protection), `display`, `excess` and `spread` (halation), `any` (the empty-map test), `sharp` (the empty-map output), `down4` and `down1` (pyramids), and `main` (the gather loop). The four gaussians use `dt_gaussian_blur_cl_buffer`.

Invariants:

- **Two copies of every helper.** Each helper in the `.cl` file (`cfx_*`) follows a C counterpart (`_*`). A change to one needs the same change in the other, or CPU and GPU renders drift apart.
- **One parameter struct, twice.** `_cl_params_t` in the C file and `cfx_params_t` in the `.cl` file have the same members in the same order, ints and floats only, so both compilers lay them out alike. A comment at each says so. Do not name a member `kernel`: it is reserved in OpenCL C (the field is `kern`).
- **Grades** are packed by `_grade_pack()` into `GRADE_SIZE` float4s each (`3 + RAINBOW_STEPS + 1`); the layout must match `cfx_grade()`.
- **Pyramids** live in one buffer each (a four-channel atlas and a one-channel atlas), with per-level offset and size tables. Level 0 of the image atlas is a copy of the input; level 0 of the blur map atlas is the map itself.
- **Color conversion** uses the work profile's matrix only. A profile with a tone curve (`nonlinearlut`), an HDR transfer or no valid matrix makes `process_cl()` return `DT_OPENCL_PROCESS_CL`, and the pipe runs `process()` instead. The XYZ-to-sRGB matrix for the grades is built with the same `dt_XYZ_to_Rec709_D50()` the CPU uses, so both paths convert identically.
- **Pickers**: on the preview pipe the maps the range pickers read are copied back to the host, outside the GUI lock, then stored in `g->picker_maps` under it.
- **Tiling**: `tiling_callback()` sets `factor_cl` and `maxbuf_cl` separately from the CPU values, because the device keeps its own copy of the input in the atlas plus scratch buffers for the gaussian. A new device buffer must be counted there.

## GUI

The GUI is a header (focus shape and max radius, with the blur map display on the max radius quad) above a notebook of six tabs: focus, map, blur, effects, color, backdrop. The last open tab is kept in the conf key `plugins/darkroom/creativeeffects/gui_page`. The color tab holds two collapsible sections, "blurred" and "sharp", which remember their state in `plugins/darkroom/creativeeffects/expand_<prefix>`.

- `_mark_tabs()` adds a dot to a tab's label when anything on it changes the image. Keep its conditions in step with what the processing actually reads.
- The gel strength sliders show their gel's color, as the tint ones do (`gui_changed()`).
- `gui_changed()` hides controls that do nothing at their current settings (the angle of a round spot, ghost distance and direction at ghost 0, halation and glass size at amount 0).
- The range sliders are always shown, whatever their weight: hiding them at weight 0 proved more confusing than helpful.
- On-canvas: `gui_post_expose()` draws the focus shape. Dragging moves the center, size and transition, or rotates the shape. Scrolling changes the sharp zone size, with shift the transition, with ctrl the falloff.
- `g->display` and `g->picker_maps` are shared with the pipe and only touched under `dt_iop_gui_enter_critical_section()`.

## Presets

`init_presets()` adds 39 built-in presets in six submenus, named `group|name`: lens, motion, selective blur, color, effects and backdrop. The built-in presets are deleted and added again at every start (`src/common/presets.c`), so renaming one leaves no stale copy. Each starts from `_preset_base()`, which sets the neutral values every preset shares, and then changes only what makes the look. When adding a field, give it a neutral default in `_preset_base()` so existing presets stay as they were. The backdrop presets start from `_backdrop_base()`, which turns off the blur and the lens effects, so the map is empty and only the backdrop shows.

## Verifying a change

There is no integration test for this module yet. The checks used so far, all headless with `darktable-cli`:

- **CPU against GPU.** Render the same edit twice, once with `--disable-opencl` and once with `--conf opencl=TRUE -d perf -d opencl`, each with `--library :memory:` and a scratch `--configdir`. Grep each log for `creativeeffects' on CPU` or `on GPU`, to make sure the module ran where intended, then compare the two images. All 18 test looks (each kernel, every effect, both combine modes, slice and elongated shapes, both grades, the no-blur path) matched within one 8-bit level at 800 px (long side); at 4000 px a few scattered pixels (under 0.01 %) differed by up to 8 levels.
- **A no-op.** Defaults, with every weight at 0, must leave the image unchanged.
- **The effect is applied.** Compare each look against the no-op render too: two identical renders also match when the module did nothing.
- **Scale invariance.** Render at several widths (600, 1200, 2400 px) and compare crops: textures and radii must look the same.

To build a test edit, append a history entry to an XMP whose `darktable:params` is the hex of the params struct packed little-endian, field by field in struct order (`i` for enums and gboolean, `f` for floats). The scratch scripts that did this lived in `/tmp/creative-effects` (`mkxmp.py`, `cmp.sh`, `cmp_looks.txt`) and are not kept in the tree.

On this Mac's GPU, 4000 px renders took about 0.2 s against 4.5 to 6 s on the CPU (22 to 27 times faster).

## Open items

Not verified yet:

- the map displays and the picker readback on the GPU, which only the GUI exercises
- a GPU export large enough to tile
- the CPU fallback with a non-matrix or HDR work profile
- any GPU other than Apple's
- the tabbed GUI as a whole has only been checked by building it, not by using it

Possible follow-ups:

- tone down the "rainbow halo", "cool dream" and "pastel haze" presets, and raise the radius of "tilt-shift miniature"
- an integration test in `src/tests/integration`, if the module is ever upstreamed, together with a frozen params version and `legacy_params()`
- the up-to-8-level GPU differences at 4000 px were not traced; rounding at a near-tie is the likely cause

## Alternative: the blur map from a mask

The focus and map tabs duplicate what the masking panel already does: the range criteria with their tapers, the pickers, and smoothing, brightness and contrast are a parametric mask and its refinements built a second time. Driving the blur map from a mask instead would reuse the mask element tree. The blend mask has to stay independent of it, and the masking system should not change.

Why the map is not just the blend mask: the blend mask is applied after `process()` (`dt_develop_blend_process()`, called after `process()` in `src/develop/pixelpipe_hb.c`) and mixes the output with the input, so 50% is a ghost of the full blur over the sharp image. The map sets the radius per pixel, so 50% is a half-radius blur, blurry neighbors scatter onto sharp pixels, and the sharp subject does not bleed into the background.

Why not a second mask in one instance:

- the element tree is not a standalone widget: the panel finds its group through the module's blend params (`dt_masks_gui_module_mask_group()` in `src/develop/blend_gui.c`), so a module has one tree, and it is the blend mask
- forms survive only while some module's blend params reference them (`_masks_cleanup_unused()` in `src/develop/masks/masks.c`), so a group referenced only from this module's params would be purged

Retouch and spots keep two groups (`mask_id` and `blend_mask_id`, see `dt_develop_blend_mask_group_id()` in `src/develop/blend.c`), but the panel only ever edits the blend one, so copying that would mean changing the panel.

The route that leaves the masking system alone is two instances:

- an earlier instance, at its no-op defaults, carries the effect mask: its masking panel is the element tree, with shapes, AI objects, parametric channels, raster elements and refinements
- the working instance reads that mask as its blur map with `dt_dev_get_raster_mask()`, as raster elements in groups do (`src/develop/masks/raster.c`), and its own masking panel stays its blend mask

What it takes:

- a "map source" param naming the source operation and instance, defaulting to the built-in focus and map so that the presets keep working, and a combobox listing the earlier modules
- registering the module as a user of the source's raster mask, or the source does not publish it. `_reconcile_raster_form_users()` in `src/develop/imageop.c` rebuilds the registrations from blend masks at every commit and would unregister the module; it needs an exception like the one it has for classic raster mode, a few lines
- extending the mask to the padded input: `dt_dev_get_raster_mask()` returns it at the module's output roi, so the border is edge-extended, slightly wrong where a large blur reaches past the viewport or a tile
- uploading the map on the OpenCL path

What is lost: the detail criterion, which parametric masks have no channel for (only the details threshold refinement), and the tuned focus shape: falloff gamma, slice, sharp zone protection and the scroll gestures. An ellipse with feathering comes close.

Estimated at 2–3 days. The focus and map tabs could be removed once the mask route proves itself.
