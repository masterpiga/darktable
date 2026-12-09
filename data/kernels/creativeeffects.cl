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

// the passes of process() in src/iop/creativeeffects.c, one kernel each. The
// helpers follow their C twins there line by line, so that the two paths
// render alike: change both together

#include "common.h"

#define DISC_BASE_SAMPLES 48
#define DISC_MAX_SAMPLES 128
#define LINE_BASE_SAMPLES 20
#define LINE_MAX_SAMPLES 64
#define MAX_LEVELS 10
#define HUE_ORIGIN (300.0f / 360.0f)
#define HIGHLIGHT_KNEE 0.5f
#define GHOST_DISPERSION 0.06f
#define RAINBOW_STEPS 72
// a grade's float4s: (hue shift, rainbow, saturation, exposure),
// (contrast, tint, -, -), the tint gain, then the rainbow gains
#define GRADE_SIZE (3 + RAINBOW_STEPS + 1)

// _backdrop_t in creativeeffects.c: same members, same order
typedef struct cfx_backdrop_t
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
} cfx_backdrop_t;

// _cl_params_t in creativeeffects.c: same members, same order
typedef struct cfx_params_t
{
  int w, h, ow, oh, ox, oy;
  float rx, ry, S, ref, img_w, img_h;
  // focus
  int shape, spatial_invert;
  float fx, fy, nx, ny, elongation, aspect, sweet, transition, falloff, protect;
  // map
  int combine, need_hue, has_detail, display;
  int inv_luma, inv_sat, inv_detail, inv_hue;
  float base, w_spatial, w_luma, w_sat, w_detail, w_hue, tone_b, tone_e;
  float luma_r[4], sat_r[4], detail_r[4], hue_r[4];
  // pixel properties and detail
  float to_srgb[9];
  float lum[3];
  float step, grad_gain, detail_g0, detail_norm;
  // optics
  int kern, motion, flow, nlev, use_ca, use_bokeh, use_ghost, use_glass, use_halo, sharp_active, blur_active;
  int lv_off[MAX_LEVELS], lv_w[MAX_LEVELS], lv_h[MAX_LEVELS];
  float rmax, scatter, glow, swirl, bokeh, boost, base_angle, hue_angle, ca, vig_amount;
  float ghost_amount, ghost_dx, ghost_dy, ghost_lev, ghost_blur;
  float glass_amp, glass_freq, grain_amp, grain_freq;
  float hal_amount;
  float hal_gain[3];
  cfx_backdrop_t bd;
} cfx_params_t;

#define DT_CFX_SHAPE_SLICE 1
#define DT_CFX_COMBINE_ADD 0
#define DT_CFX_KERNEL_LINEAR 1
#define DT_CFX_KERNEL_ZOOM 2
#define DT_CFX_DISPLAY_BLUR_MAP 1
#define DT_CFX_DISPLAY_LUMA 2
#define DT_CFX_DISPLAY_DETAIL 4
#define DT_CFX_DISPLAY_HUE 5

static inline float cfx_smoothstep(const float e0, const float e1, const float x)
{
  const float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

static inline float cfx_range(const float v, constant const float *const r)
{
  if(v < r[1])
    return r[1] > r[0] ? cfx_smoothstep(r[0], r[1], v) : 0.0f;
  if(v > r[2])
    return r[3] > r[2] ? 1.0f - cfx_smoothstep(r[2], r[3], v) : 0.0f;
  return 1.0f;
}

static inline float cfx_lightness(const float Y)
{
  const float y = fmax(Y, 0.0f);
  const float f = y > 216.0f / 24389.0f ? cbrt(y) : (24389.0f / 27.0f * y + 16.0f) / 116.0f;
  return clamp(1.16f * f - 0.16f, 0.0f, 1.0f);
}

static inline float cfx_hue_pos(const float hue)
{
  const float u = hue - HUE_ORIGIN;
  return u < 0.0f ? u + 1.0f : u;
}

static inline float cfx_hue_gate(const float sat)
{
  return cfx_smoothstep(0.05f, 0.25f, sat);
}

static inline float cfx_polarity(const float match, const int invert)
{
  return invert ? 1.0f - match : match;
}

static inline float cfx_scale_term(const float match, const float weight)
{
  return 1.0f - weight + weight * match;
}

static inline float cfx_hue_select(const float hue, const float sat, constant const cfx_params_t *const P)
{
  return cfx_range(cfx_hue_pos(hue), P->hue_r) * cfx_hue_gate(sat);
}

static inline float cfx_bilinear1(global const float *const buf, const int w, const int h, float x, float y)
{
  x = clamp(x, 0.0f, (float)(w - 1));
  y = clamp(y, 0.0f, (float)(h - 1));
  const int x0 = (int)x;
  const int y0 = (int)y;
  const int x1 = min(x0 + 1, w - 1);
  const int y1 = min(y0 + 1, h - 1);
  const float fx = x - x0;
  const float fy = y - y0;
  const float a = buf[y0 * w + x0];
  const float b = buf[y0 * w + x1];
  const float c = buf[y1 * w + x0];
  const float e = buf[y1 * w + x1];
  return (a + (b - a) * fx) * (1.0f - fy) + (c + (e - c) * fx) * fy;
}

static inline float4 cfx_bilinear4(global const float4 *const buf, const int w, const int h, float x, float y)
{
  x = clamp(x, 0.0f, (float)(w - 1));
  y = clamp(y, 0.0f, (float)(h - 1));
  const int x0 = (int)x;
  const int y0 = (int)y;
  const int x1 = min(x0 + 1, w - 1);
  const int y1 = min(y0 + 1, h - 1);
  const float fx = x - x0;
  const float fy = y - y0;
  const float4 a = buf[y0 * w + x0];
  const float4 b = buf[y0 * w + x1];
  const float4 c = buf[y1 * w + x0];
  const float4 e = buf[y1 * w + x1];
  const float4 top = a + (b - a) * fx;
  const float4 bot = c + (e - c) * fx;
  return top + (bot - top) * fy;
}

// the pyramid levels lie one after the other in one buffer
static inline float4 cfx_fetch(global const float4 *const atlas,
                               constant const cfx_params_t *const P,
                               const float x,
                               const float y,
                               const float lev)
{
  const int l0 = min((int)lev, P->nlev - 1);
  const float t = lev - l0;
  const float s0 = 1.0f / (float)(1 << l0);
  float4 out = cfx_bilinear4(atlas + P->lv_off[l0], P->lv_w[l0], P->lv_h[l0],
                             (x + 0.5f) * s0 - 0.5f, (y + 0.5f) * s0 - 0.5f);
  if(t > 0.01f && l0 + 1 < P->nlev)
  {
    const float s1 = 0.5f * s0;
    const float4 up = cfx_bilinear4(atlas + P->lv_off[l0 + 1], P->lv_w[l0 + 1], P->lv_h[l0 + 1],
                                    (x + 0.5f) * s1 - 0.5f, (y + 0.5f) * s1 - 0.5f);
    out += (up - out) * t;
  }
  return out;
}

static inline float4 cfx_fetch_ca(global const float4 *const atlas,
                                  constant const cfx_params_t *const P,
                                  const float x,
                                  const float y,
                                  const float lev,
                                  const float cax,
                                  const float cay)
{
  float4 out = cfx_fetch(atlas, P, x, y, lev);
  if(P->use_ca)
  {
    out.x = cfx_fetch(atlas, P, x + cax, y + cay, lev).x;
    out.z = cfx_fetch(atlas, P, x - cax, y - cay, lev).z;
  }
  return out;
}

static inline float cfx_fetch1(global const float *const atlas,
                               constant const cfx_params_t *const P,
                               const float x,
                               const float y,
                               const float lev)
{
  const int l0 = min((int)lev, P->nlev - 1);
  const float t = lev - l0;
  const float s0 = 1.0f / (float)(1 << l0);
  float v = cfx_bilinear1(atlas + P->lv_off[l0], P->lv_w[l0], P->lv_h[l0],
                          (x + 0.5f) * s0 - 0.5f, (y + 0.5f) * s0 - 0.5f);
  if(t > 0.01f && l0 + 1 < P->nlev)
  {
    const float s1 = 0.5f * s0;
    v += (cfx_bilinear1(atlas + P->lv_off[l0 + 1], P->lv_w[l0 + 1], P->lv_h[l0 + 1],
                        (x + 0.5f) * s1 - 0.5f, (y + 0.5f) * s1 - 0.5f) - v) * t;
  }
  return v;
}

static inline float cfx_ign(const float x, const float y)
{
  const float v = 0.06711056f * x + 0.00583715f * y;
  const float f = 52.9829189f * (v - floor(v));
  return f - floor(f);
}

static inline float cfx_lattice(const int x, const int y, const uint seed)
{
  uint h = ((uint)x * 0x8da6b343u) ^ ((uint)y * 0xd8163841u) ^ (seed * 0xcb1ab31fu);
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return (float)h * (2.0f / 4294967296.0f) - 1.0f;
}

static inline float cfx_value_noise(const float x, const float y, const uint seed)
{
  const float fx = floor(x);
  const float fy = floor(y);
  const int ix = (int)fx;
  const int iy = (int)fy;
  const float tx = x - fx;
  const float ty = y - fy;
  const float sx = tx * tx * (3.0f - 2.0f * tx);
  const float sy = ty * ty * (3.0f - 2.0f * ty);
  const float a = cfx_lattice(ix, iy, seed);
  const float b = cfx_lattice(ix + 1, iy, seed);
  const float c = cfx_lattice(ix, iy + 1, seed);
  const float e = cfx_lattice(ix + 1, iy + 1, seed);
  const float top = a + (b - a) * sx;
  const float bottom = c + (e - c) * sx;
  return top + (bottom - top) * sy;
}

static inline float cfx_glass_noise(const float x, const float y, const uint seed)
{
  const float n1 = cfx_value_noise(x, y, seed);
  const float n2 = cfx_value_noise(2.1f * (0.6f * x - 0.8f * y), 2.1f * (0.8f * x + 0.6f * y), seed + 7u);
  return (n1 + 0.5f * n2) * (1.0f / 1.5f);
}

static inline float cfx_luminance(constant const cfx_params_t *const P, const float4 rgb)
{
  return P->lum[0] * rgb.x + P->lum[1] * rgb.y + P->lum[2] * rgb.z;
}

static inline float4 cfx_gamut_clip(constant const cfx_params_t *const P, float4 rgb)
{
  const float y = fmax(cfx_luminance(P, rgb), 0.0f);
  const float lo = fmin(rgb.x, fmin(rgb.y, rgb.z));
  if(lo < 0.0f)
  {
    const float f = y / fmax(y - lo, 1e-9f);
    rgb.xyz = y + (rgb.xyz - y) * f;
  }
  return rgb;
}

static inline float4 cfx_grade(constant const float4 *const gr,
                               constant const cfx_params_t *const P,
                               const float m,
                               const float theta,
                               float4 rgb)
{
  if(m <= 0.0f) return rgb;
  const float y0 = cfx_luminance(P, rgb);
  if(y0 <= 0.0f) return rgb;
  const float hue_shift = gr[0].x, rainbow = gr[0].y, saturation = gr[0].z, exposure = gr[0].w;
  const float contrast = gr[1].x, tint = gr[1].y;

  if(tint > 0.0f)
  {
    const float t = tint * m;
    rgb.xyz *= 1.0f + t * (gr[2].xyz - 1.0f);
  }

  if(rainbow != 0.0f)
  {
    float u = (rainbow > 0.0f ? theta : -theta) / (2.0f * M_PI_F);
    u = (u - floor(u)) * RAINBOW_STEPS;
    const int i = min((int)u, RAINBOW_STEPS - 1);
    const float f = u - i;
    const float t = fabs(rainbow) * m;
    const float4 gain = gr[3 + i] + f * (gr[4 + i] - gr[3 + i]);
    rgb.xyz *= 1.0f + t * (gain.xyz - 1.0f);
  }

  const float angle = m * hue_shift;
  if(angle != 0.0f)
  {
    const float mean = (rgb.x + rgb.y + rgb.z) / 3.0f;
    const float c0 = rgb.x - mean, c1 = rgb.y - mean, c2 = rgb.z - mean;
    const float ca = cos(angle);
    const float sa = sin(angle) * 0.57735027f;
    rgb.x = mean + ca * c0 + sa * (c2 - c1);
    rgb.y = mean + ca * c1 + sa * (c0 - c2);
    rgb.z = mean + ca * c2 + sa * (c1 - c0);
  }

  const float y1 = cfx_luminance(P, rgb);
  if(y1 > 1e-9f) rgb.xyz *= y0 / y1;
  rgb = cfx_gamut_clip(P, rgb);

  if(saturation != 0.0f)
  {
    const float k = 1.0f + saturation * m;
    rgb.xyz = y0 + (rgb.xyz - y0) * k;
    rgb = cfx_gamut_clip(P, rgb);
  }

  float gain = exp2(exposure * m);
  if(contrast != 0.0f) gain *= pow(y0 / 0.1845f, 0.7f * contrast * m);
  rgb.xyz *= gain;
  return rgb;
}

static inline float cfx_vignette(const float dx, const float dy, const float S, const float amount)
{
  return 1.0f - cfx_smoothstep(0.35f, 1.15f, sqrt(dx * dx + dy * dy) / S) * amount;
}

// _fbm in creativeeffects.c
static inline float cfx_fbm(float x, float y, const int octaves, const float rough, const uint seed)
{
  float sum = 0.0f, amp = 1.0f, norm = 0.0f;
  for(int o = 0; o < octaves; o++)
  {
    sum += amp * cfx_value_noise(x, y, seed + 13u * (uint)o);
    norm += amp * amp;
    const float nx = 2.03f * (0.6f * x - 0.8f * y) + 17.1f;
    y = 2.03f * (0.8f * x + 0.6f * y) + 5.3f;
    x = nx;
    amp *= rough;
  }
  return sum * (2.3f / sqrt(norm));
}

// _folds_noise in creativeeffects.c
static inline float cfx_folds_noise(const float u, const float v, const uint sd)
{
  return (cfx_value_noise(u, v, 24u + sd) + 0.35f * cfx_value_noise(2.03f * u + 5.1f, 2.03f * v + 3.7f, 25u + sd))
         * (2.3f / 1.06f);
}

// _backdrop_surface in creativeeffects.c
static inline float2 cfx_backdrop_surface(constant const cfx_backdrop_t *const b, const float X, const float Y,
                                          float *comp)
{
  *comp = 1.0f;
  const float dy = Y - b->fl_y;
  if(!b->fl_on || dy <= 0.0f) return (float2)(X, Y);
  const float s = b->fl_a / (dy + b->fl_a);
  const float t = cfx_smoothstep(0.0f, b->fl_w, dy);
  *comp = 1.0f + t * (fmax(s, b->fl_f * s * s / b->fl_a) - 1.0f);
  return (float2)(X + t * (X - b->fl_cx) * (s - 1.0f), Y + t * (b->fl_y + b->fl_f * (1.0f - s) - Y));
}

// _weave in creativeeffects.c
static inline float cfx_weave(const float uu, const float vv, const uint seed_u, const uint seed_v)
{
  const float fu = floor(uu);
  const float fv = floor(vv);
  const int iu = (int)fu;
  const int iv = (int)fv;
  const float su = sin(M_PI_F * (uu - fu));
  const float sv = sin(M_PI_F * (vv - fv));
  const float col = 0.875f + 0.125f * cfx_lattice(iu, 0, seed_u);
  const float row = 0.875f + 0.125f * cfx_lattice(0, iv, seed_v);
  return ((iu + iv) & 1) ? su * col * (0.75f + 0.25f * sv) : sv * row * (0.75f + 0.25f * su);
}

// _fabric in creativeeffects.c, with its CFX_WEAVE_* rules
#define CFX_WEAVE_TWILL 1
#define CFX_WEAVE_BASKET 2
#define CFX_WEAVE_NONE 3
static inline float cfx_fabric(constant const cfx_backdrop_t *const b, float uu, float vv)
{
  const uint sd = (uint)b->sd;
  if(b->fb_rule == CFX_WEAVE_NONE)
  {
    const float n = cfx_fbm(0.1f * uu, 0.1f * vv, 4, 0.45f + 0.25f * b->fb_irr, 45u + sd);
    return 0.5f + 0.3f * tanh(1.5f * n) + 0.5f * exp(-4.0f * n * n);
  }
  const float wu = b->fb_wander * cfx_value_noise(0.5f * uu, 0.1f * vv, 47u + sd);
  const float wv = b->fb_wander * cfx_value_noise(0.1f * uu, 0.5f * vv, 48u + sd);
  uu += wu;
  vv += wv;
  const float fu = floor(uu);
  const float fv = floor(vv);
  const int iu = (int)fu;
  const int iv = (int)fv;
  const float tu = 1.0f + b->fb_thick * cfx_lattice(iu, 0, 43u + sd)
                   + b->fb_slub * fmax(cfx_value_noise(13.1f * iu, 0.15f * vv, 49u + sd), 0.0f);
  const float tv = 1.0f + b->fb_thick * cfx_lattice(0, iv, 44u + sd)
                   + b->fb_slub * fmax(cfx_value_noise(0.15f * uu, 13.1f * iv, 50u + sd), 0.0f);
  const float pu = tu * pow(fmax(sin(M_PI_F * (uu - fu)), 0.0f), b->fb_g / tu);
  const float pv = tv * pow(fmax(sin(M_PI_F * (vv - fv)), 0.0f), b->fb_g / tv);
  const int warp_up = b->fb_rule == CFX_WEAVE_TWILL ? ((iu - iv) & 3) < 2
                    : b->fb_rule == CFX_WEAVE_BASKET ? ((iu >> 1) + (iv >> 1)) & 1
                    : (iu + iv) & 1;
  return warp_up ? pu * (b->fb_dip + (1.0f - b->fb_dip) * pv) : pv * (b->fb_dip + (1.0f - b->fb_dip) * pu);
}

// _backdrop in creativeeffects.c
static inline float4 cfx_backdrop(constant const cfx_backdrop_t *const b, const float X, const float Y,
                                  const float r01, float4 o)
{
  float ev = 0.0f;
  float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
  const float wgt = b->all ? 1.0f : r01;
  if(b->on && wgt > 0.0f)
  {
    float comp;
    const float2 uv = cfx_backdrop_surface(b, X, Y, &comp);
    const float U = uv.x, V = uv.y;
    float bev = 0.0f;
    if(b->mottle > 0.0f)
    {
      bev += b->mottle * cfx_fbm(U * b->m_freq, V * b->m_freq, 5, b->m_rough, 21u + (uint)b->sd);
      const float c = b->c_amount * cfx_fbm(U * b->c_freq, V * b->c_freq, 3, 0.5f, 22u + (uint)b->sd);
      g0 += c * b->mdiff[0];
      g1 += c * b->mdiff[1];
      g2 += c * b->mdiff[2];
    }
    if(b->folds > 0.0f)
    {
      const float fu = U * b->f_freq + 0.6f * cfx_value_noise(U * b->f_warp, V * b->f_warp, 23u + (uint)b->sd);
      const float fv = V * b->f_freq * 0.2f;
      const float shade = cfx_folds_noise(fu + 0.15f, fv, (uint)b->sd) - cfx_folds_noise(fu - 0.15f, fv, (uint)b->sd);
      bev += b->folds * (0.35f * tanh(1.5f * shade) + 0.1f * cfx_folds_noise(fu, fv, (uint)b->sd));
    }
    if(b->fb_amount > 0.0f)
    {
      const float span = b->fb_rule == CFX_WEAVE_NONE ? 10.0f : 1.0f;
      const float fade = clamp((span / (b->fb_freq * comp) - 1.5f) / 2.5f, 0.0f, 1.0f);
      bev += b->fb_amount * fade * (cfx_fabric(b, U * b->fb_freq, V * b->fb_freq) - b->fb_mean);
    }
    if(b->light_on)
    {
      const float dx = (U - b->lx) * b->l_freq;
      const float dy = (V - b->ly) * b->l_freq;
      const float pool = exp(-(dx * dx + dy * dy));
      bev += b->light * pool - b->surround * (1.0f - pool);
      g0 += pool * b->lgain[0] + (1.0f - pool) * b->sgain[0];
      g1 += pool * b->lgain[1] + (1.0f - pool) * b->sgain[1];
      g2 += pool * b->lgain[2] + (1.0f - pool) * b->sgain[2];
    }
    ev += wgt * bev;
    g0 = 1.0f + wgt * (g0 - 1.0f);
    g1 = 1.0f + wgt * (g1 - 1.0f);
    g2 = 1.0f + wgt * (g2 - 1.0f);
  }
  if(b->tv_on)
  {
    const float ex = (X - b->tv_cx) * b->tv_ix;
    const float ey = (Y - b->tv_cy) * b->tv_iy;
    const float dn = sqrt(ex * ex + 0.8f * ey * ey) + 0.18f * cfx_fbm(X * b->tv_f0, Y * b->tv_f0, 3, 0.5f, 30u + (uint)b->sd);
    const float edge = cfx_smoothstep(b->tv_start, b->tv_start + 0.7f, dn);
    if(edge > 0.0f)
    {
      const float tex = 0.55f * cfx_fbm(X * b->tv_f1, Y * b->tv_f1, 4, 0.5f, 32u + (uint)b->sd)
                        + 0.35f * cfx_fbm(X * b->tv_f2, Y * b->tv_f2, 5, 0.65f, 31u + (uint)b->sd);
      ev -= b->tv_amount * edge * (1.3f - 0.9f * tanh(tex));
    }
  }
  if(b->wv_amount > 0.0f)
    ev += b->wv_amount * (cfx_weave(X * b->wv_freq, Y * b->wv_freq, 41u, 42u) - 0.5f);
  const float f = exp2(ev);
  o.x *= f * g0;
  o.y *= f * g1;
  o.z *= f * g2;
  return o;
}

static inline float cfx_focus_dist(constant const cfx_params_t *const P, const float du, const float dv)
{
  if(P->shape == DT_CFX_SHAPE_SLICE) return fabs(du * P->nx + dv * P->ny);
  if(P->elongation <= 0.0f) return sqrt(du * du + dv * dv);
  const float along = du * P->ny - dv * P->nx;
  const float across = du * P->nx + dv * P->ny;
  return sqrt(along * along / P->aspect + across * across * P->aspect);
}

static inline float cfx_spatial(constant const cfx_params_t *const P, const int x, const int y)
{
  const float dist = cfx_focus_dist(P, (P->rx + x - P->fx) / P->S, -(P->ry + y - P->fy) / P->S);
  return pow(clamp((dist - P->sweet) / P->transition, 0.0f, 1.0f), P->falloff);
}

static inline float cfx_bokeh_weight(const float profile, const float t)
{
  const float t2 = t * t;
  return profile > 0.0f ? 1.0f + profile * (5.0f * t2 * t2 - 0.85f)
                        : 1.0f - profile * (2.0f * (1.0f - t2) * (1.0f - t2) - 1.0f);
}

static inline float cfx_highlight_weight(constant const cfx_params_t *const P, const float4 rgb)
{
  const float y = cfx_luminance(P, rgb);
  return y > HIGHLIGHT_KNEE ? pow(y / HIGHLIGHT_KNEE, P->boost) : 1.0f;
}

static inline int cfx_flow_dir(global const float *const fa,
                               global const float *const fb,
                               const int w,
                               const int h,
                               const float x,
                               const float y,
                               const float px,
                               const float py,
                               float *dx,
                               float *dy)
{
  const float a = cfx_bilinear1(fa, w, h, x, y);
  const float b = cfx_bilinear1(fb, w, h, x, y);
  const float len = sqrt(a * a + b * b);
  if(len < 1e-12f) return 0;
  const float c = a / len;
  const float gx = sqrt(fmax(0.5f * (1.0f + c), 0.0f));
  const float gy = copysign(sqrt(fmax(0.5f * (1.0f - c), 0.0f)), b);
  const float tx = -gy, ty = gx;
  const float sgn = tx * px + ty * py < 0.0f ? -1.0f : 1.0f;
  *dx = sgn * tx;
  *dy = sgn * ty;
  return 1;
}

static inline void cfx_streak_sample(global const float4 *const atlas,
                                     global const float *const ratlas,
                                     constant const cfx_params_t *const P,
                                     const float sx,
                                     const float sy,
                                     const float sdist,
                                     const float lev,
                                     const float rc,
                                     const float soft,
                                     const float norm,
                                     const float cax,
                                     const float cay,
                                     float4 *accum,
                                     float *total)
{
  const float rn = cfx_fetch1(ratlas, P, sx, sy, lev) * P->rmax;
  const float reff = rc + (rn - rc) * P->scatter;
  const float inside = 1.0f - cfx_smoothstep(reff - soft, reff + soft, sdist);
  if(inside <= 0.001f) return;
  const float nd = sdist / fmax(reff, 0.5f * P->ref);
  const float taper = exp(-1.25f * nd * nd);
  const float4 sc = cfx_fetch_ca(atlas, P, sx, sy, lev, cax, cay);
  float wgt = norm * inside * taper / (reff / P->ref + 1.0f);
  if(P->boost > 0.0f) wgt *= cfx_highlight_weight(P, sc);
  *accum += sc * wgt;
  *total += wgt;
}

// ---- pass 1: pixel properties ------------------------------------------------
kernel void creativeeffects_properties(read_only image2d_t in,
                                       global float *const luma,
                                       global float *const hue,
                                       global float *const sat,
                                       global float *const dsrc,
                                       constant const cfx_params_t *const P,
                                       const int need_grad)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= P->w || y >= P->h) return;
  const int k = y * P->w + x;

  const float4 px = read_imagef(in, sampleri, (int2)(x, y));
  const float l = cfx_luminance(P, px);
  float s[3];
  for(int c = 0; c < 3; c++)
    s[c] = pow(fmax(P->to_srgb[3 * c] * px.x + P->to_srgb[3 * c + 1] * px.y + P->to_srgb[3 * c + 2] * px.z, 0.0f),
               1.0f / 2.2f);

  const float mx = fmax(s[0], fmax(s[1], s[2]));
  const float mn = fmin(s[0], fmin(s[1], s[2]));
  const float delta = mx - mn;
  float H = 0.0f, S = 0.0f;
  if(fabs(mx) > 1e-6f && fabs(delta) > 1e-6f)
  {
    S = delta / mx;
    float hh;
    if(s[0] == mx)
      hh = (s[1] - s[2]) / delta;
    else if(s[1] == mx)
      hh = 2.0f + (s[2] - s[0]) / delta;
    else
      hh = 4.0f + (s[0] - s[1]) / delta;
    hh /= 6.0f;
    const float f = hh - floor(hh);
    H = f < 1.0f ? f : 0.0f;
  }

  luma[k] = cfx_lightness(l);
  hue[k] = H;
  sat[k] = clamp(S, 0.0f, 1.0f);
  if(need_grad) dsrc[k] = cbrt(fmax(l, 0.0f));
}

// ---- pass 1b: gradient and edge flow -------------------------------------------
kernel void creativeeffects_sobel(global const float *const src,
                                  global float *const grad,
                                  global float *const fa,
                                  global float *const fb,
                                  constant const cfx_params_t *const P)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  const int w = P->w, h = P->h;
  if(x >= w || y >= h) return;
  const float step = P->step;
  const float fx = x, fy = y;
  const float tl = cfx_bilinear1(src, w, h, fx - step, fy - step);
  const float tc = cfx_bilinear1(src, w, h, fx, fy - step);
  const float tr = cfx_bilinear1(src, w, h, fx + step, fy - step);
  const float ml = cfx_bilinear1(src, w, h, fx - step, fy);
  const float mr = cfx_bilinear1(src, w, h, fx + step, fy);
  const float bl = cfx_bilinear1(src, w, h, fx - step, fy + step);
  const float bc = cfx_bilinear1(src, w, h, fx, fy + step);
  const float br = cfx_bilinear1(src, w, h, fx + step, fy + step);
  const float gx = -tl - 2.0f * ml - bl + tr + 2.0f * mr + br;
  const float gy = -tl - 2.0f * tc - tr + bl + 2.0f * bc + br;
  const int k = y * w + x;
  grad[k] = sqrt(gx * gx + gy * gy) * P->grad_gain;
  if(P->flow)
  {
    fa[k] = gx * gx - gy * gy;
    fb[k] = 2.0f * gx * gy;
  }
}

kernel void creativeeffects_detail(global const float *const grad,
                                   global float *const detail,
                                   constant const cfx_params_t *const P)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= P->w || y >= P->h) return;
  const int k = y * P->w + x;
  detail[k] = clamp(log1p(grad[k] / P->detail_g0) * P->detail_norm, 0.0f, 1.0f);
}

// ---- pass 1c: the blur map -----------------------------------------------------
kernel void creativeeffects_map(global const float *const luma,
                                global const float *const hue,
                                global const float *const sat,
                                global const float *const detail,
                                global float *const rmap,
                                constant const cfx_params_t *const P)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= P->w || y >= P->h) return;
  const int k = y * P->w + x;

  const float spatial_match = cfx_polarity(cfx_spatial(P, x, y), P->spatial_invert);
  const float luma_match = cfx_polarity(cfx_range(luma[k], P->luma_r), P->inv_luma);
  const float sat_match = cfx_polarity(cfx_range(sat[k], P->sat_r), P->inv_sat);
  const float hue_match = P->need_hue ? cfx_polarity(cfx_hue_select(hue[k], sat[k], P), P->inv_hue) : 0.0f;
  const float detail_match = cfx_polarity(cfx_range(P->has_detail ? detail[k] : 0.0f, P->detail_r), P->inv_detail);

  float r;
  if(P->combine == DT_CFX_COMBINE_ADD)
    r = P->base + P->w_spatial * spatial_match + P->w_luma * luma_match + P->w_sat * sat_match
        + P->w_detail * detail_match + P->w_hue * hue_match;
  else
    r = P->base * cfx_scale_term(spatial_match, P->w_spatial) * cfx_scale_term(luma_match, P->w_luma)
        * cfx_scale_term(sat_match, P->w_sat) * cfx_scale_term(detail_match, P->w_detail)
        * cfx_scale_term(hue_match, P->w_hue);
  rmap[k] = clamp(r, 0.0f, 1.0f);
}

// _map_tone in creativeeffects.c
static inline float cfx_map_tone(const float v, const float brightness, const float e)
{
  float x = 2.0f * v - 1.0f;
  if(brightness >= 1.0f)
    x = v > 0.0f ? 1.0f : -1.0f;
  else if(brightness <= -1.0f)
    x = v < 1.0f ? -1.0f : 1.0f;
  else if(brightness > 0.0f)
    x = fmin((x + brightness) / (1.0f - brightness), 1.0f);
  else
    x = fmax((x + brightness) / (1.0f + brightness), -1.0f);
  return clamp(0.5f * x * e / (1.0f + (e - 1.0f) * fabs(x)) + 0.5f, 0.0f, 1.0f);
}

// the map's tone curve, then the protection of the sharp zone
kernel void creativeeffects_refine(global float *const rmap, constant const cfx_params_t *const P)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= P->w || y >= P->h) return;
  const int k = y * P->w + x;
  float r = rmap[k];
  if(P->tone_b != 0.0f || P->tone_e != 1.0f) r = cfx_map_tone(r, P->tone_b, P->tone_e);
  if(P->protect > 0.0f)
  {
    const float spatial = cfx_spatial(P, x, y);
    const float gate = P->spatial_invert ? 1.0f - spatial : spatial;
    r *= 1.0f - P->protect * (1.0f - gate);
  }
  rmap[k] = r;
}

// sets the flag where the map has any blur; every write is the same value
kernel void creativeeffects_any(global const float *const rmap, global int *const flag, const int n)
{
  const int k = get_global_id(0);
  if(k >= n) return;
  if(rmap[k] > 0.0f) flag[0] = 1;
}

// ---- diagnostic displays -------------------------------------------------------
static inline float4 cfx_heat_map(const float v)
{
  const float4 c[4] = { (float4)(0.05f, 0.03f, 0.12f, 0.0f), (float4)(0.45f, 0.10f, 0.45f, 0.0f),
                        (float4)(0.88f, 0.38f, 0.12f, 0.0f), (float4)(0.99f, 0.92f, 0.55f, 0.0f) };
  const float t = clamp(v, 0.0f, 1.0f) * 3.0f;
  const int i = min((int)t, 2);
  const float f = t - i;
  const float4 m = c[i] + (c[i + 1] - c[i]) * f;
  return (float4)(pow(m.x, 2.2f), pow(m.y, 2.2f), pow(m.z, 2.2f), 0.0f);
}

kernel void creativeeffects_display(read_only image2d_t in,
                                    write_only image2d_t out,
                                    global const float *const rmap,
                                    global const float *const luma,
                                    global const float *const hue,
                                    global const float *const sat,
                                    global const float *const detail,
                                    constant const cfx_params_t *const P)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= P->ow || j >= P->oh) return;
  const int xi = i + P->ox, yi = j + P->oy;
  const int ki = yi * P->w + xi;
  const float4 px = read_imagef(in, sampleri, (int2)(xi, yi));
  float4 o = px;

  if(P->display == DT_CFX_DISPLAY_BLUR_MAP)
  {
    const float4 heat = cfx_heat_map(rmap[ki]);
    const float f = (luma[ki] + 0.16f) / 1.16f;
    const float gray = 0.4f * f * f * f;
    o.xyz = gray + 0.55f * (heat.xyz - gray);
  }
  else if(P->display == DT_CFX_DISPLAY_DETAIL)
  {
    const float d = P->has_detail ? detail[ki] : 0.0f;
    const float v = d * d;
    const float m = 0.65f * cfx_polarity(cfx_range(d, P->detail_r), P->inv_detail);
    const float4 amber = (float4)(1.0f, 0.45f, 0.05f, 0.0f);
    o.xyz = v + m * (amber.xyz * (0.15f + 0.85f * v) - v);
  }
  else
  {
    const float m = P->display == DT_CFX_DISPLAY_HUE
                        ? cfx_polarity(cfx_hue_select(hue[ki], sat[ki], P), P->inv_hue)
                    : P->display == DT_CFX_DISPLAY_LUMA ? cfx_polarity(cfx_range(luma[ki], P->luma_r), P->inv_luma)
                                                        : cfx_polarity(cfx_range(sat[ki], P->sat_r), P->inv_sat);
    const float f = (luma[ki] + 0.16f) / 1.16f;
    const float gray = 0.4f * f * f * f;
    o.xyz = gray + m * (px.xyz - gray);
  }
  write_imagef(out, (int2)(i, j), o);
}

// ---- halation ------------------------------------------------------------------
kernel void creativeeffects_excess(read_only image2d_t in, global float *const halo, constant const cfx_params_t *const P)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= P->w || y >= P->h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(x, y));
  halo[y * P->w + x] = fmax(cfx_luminance(P, px) - HIGHLIGHT_KNEE, 0.0f);
}

kernel void creativeeffects_spread(read_only image2d_t in, global float *const halo, constant const cfx_params_t *const P)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= P->w || y >= P->h) return;
  const float4 px = read_imagef(in, sampleri, (int2)(x, y));
  const float own = fmax(cfx_luminance(P, px) - HIGHLIGHT_KNEE, 0.0f);
  const int k = y * P->w + x;
  halo[k] = fmax(halo[k] - own, 0.0f);
}

// ---- an empty map: no blur, but the vignette, the halation and the sharp grade -
kernel void creativeeffects_sharp(read_only image2d_t in,
                                  write_only image2d_t out,
                                  global const float *const halo,
                                  constant const cfx_params_t *const P,
                                  constant const float4 *const grades)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= P->ow || j >= P->oh) return;
  const int xi = i + P->ox, yi = j + P->oy;
  const float4 px = read_imagef(in, sampleri, (int2)(xi, yi));
  const float cx = 0.5f * P->img_w - P->rx;
  const float cy = 0.5f * P->img_h - P->ry;
  const float vig = cfx_vignette(xi - cx, yi - cy, P->S, P->vig_amount);
  const float hal = P->use_halo ? P->hal_amount * halo[yi * P->w + xi] : 0.0f;
  float4 o = px;
  o.x = (px.x + hal * P->hal_gain[0]) * vig;
  o.y = (px.y + hal * P->hal_gain[1]) * vig;
  o.z = (px.z + hal * P->hal_gain[2]) * vig;
  if(P->sharp_active)
    o = cfx_grade(grades + GRADE_SIZE, P, 1.0f, atan2(-(P->ry + yi - P->fy), P->rx + xi - P->fx), o);
  o = cfx_backdrop(&P->bd, P->rx + xi, P->ry + yi, 0.0f, o);
  o.w = px.w;
  write_imagef(out, (int2)(i, j), o);
}

// ---- pyramid -------------------------------------------------------------------
kernel void creativeeffects_down4(global float4 *const atlas,
                                  const int src_off,
                                  const int sw,
                                  const int sh,
                                  const int dst_off,
                                  const int dw,
                                  const int dh)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= dw || y >= dh) return;
  const int ya = min(2 * y, sh - 1);
  const int yb = min(2 * y + 1, sh - 1);
  const int xa = min(2 * x, sw - 1);
  const int xb = min(2 * x + 1, sw - 1);
  global const float4 *const src = atlas + src_off;
  atlas[dst_off + y * dw + x] = 0.25f * (src[ya * sw + xa] + src[ya * sw + xb] + src[yb * sw + xa] + src[yb * sw + xb]);
}

kernel void creativeeffects_down1(global float *const atlas,
                                  const int src_off,
                                  const int sw,
                                  const int sh,
                                  const int dst_off,
                                  const int dw,
                                  const int dh)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);
  if(x >= dw || y >= dh) return;
  const int ya = min(2 * y, sh - 1);
  const int yb = min(2 * y + 1, sh - 1);
  const int xa = min(2 * x, sw - 1);
  const int xb = min(2 * x + 1, sw - 1);
  global const float *const src = atlas + src_off;
  atlas[dst_off + y * dw + x] = 0.25f * (src[ya * sw + xa] + src[ya * sw + xb] + src[yb * sw + xa] + src[yb * sw + xb]);
}

// ---- pass 3: the optical kernel -----------------------------------------------
kernel void creativeeffects_main(write_only image2d_t out,
                                 global const float4 *const atlas,
                                 global const float *const ratlas,
                                 global const float *const hue,
                                 global const float *const flow_a,
                                 global const float *const flow_b,
                                 global const float *const halo,
                                 constant const cfx_params_t *const P,
                                 constant const float2 *const spiral,
                                 constant const float4 *const grades)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if(i >= P->ow || j >= P->oh) return;

  const int w = P->w, h = P->h;
  const float S = P->S, ref = P->ref, rmax = P->rmax, scatter = P->scatter;
  const float xi = i + P->ox;
  const float yi = j + P->oy;
  const float jitter = cfx_ign(P->rx + xi, P->ry + yi);
  const int kc = (j + P->oy) * w + (i + P->ox);
  const float r01 = ratlas[kc];
  const float rc = r01 * rmax;

  float x = xi, y = yi;
  if(P->use_glass && r01 > 0.0f)
  {
    const float gu = (P->rx + xi) * P->glass_freq;
    const float gv = (P->ry + yi) * P->glass_freq;
    const float amp = P->glass_amp * r01;
    x = clamp(xi + amp * cfx_glass_noise(gu, gv, 1u), 0.0f, w - 1.0f);
    y = clamp(yi + amp * cfx_glass_noise(gu, gv, 2u), 0.0f, h - 1.0f);
  }

  const float du = (P->rx + xi - P->fx) / S;
  const float dv = -(P->ry + yi - P->fy) / S;
  const float dist = sqrt(du * du + dv * dv);
  const float radx = dist > 1e-4f ? du / dist : 1.0f;
  const float rady = dist > 1e-4f ? dv / dist : 0.0f;
  const float tanx = -rady;
  const float tany = radx;

  const float swirl = P->swirl * r01;
  const float stretch = 1.0f + fabs(swirl) * 1.45f;
  const float squeeze = 1.0f / (1.0f + fabs(swirl) * 0.55f);

  const float ca_len = P->ca * r01 * dist * 0.022f * S;
  const float cax = radx * ca_len;
  const float cay = -rady * ca_len;

  const float rc_ref = rc / ref;
  const float c_energy = P->motion ? 1.0f / (rc_ref + 1.0f) : 1.0f / (rc_ref * rc_ref + 1.0f);
  global const float4 *const level0 = atlas;
  float4 col = P->use_glass ? cfx_bilinear4(level0, w, h, x, y) : level0[kc];
  if(P->use_ca)
  {
    col.x = cfx_bilinear4(level0, w, h, x + cax, y + cay).x;
    col.z = cfx_bilinear4(level0, w, h, x - cax, y - cay).z;
  }

  const float search = rc + (rmax - rc) * scatter;
  float c_weight = c_energy;
  float4 accum = (float4)(0.0f);
  float total = 0.0f;

  if(search > 0.35f)
  {
    if(!P->motion)
    {
      const float q = search / (18.0f * ref);
      const int n = clamp((int)ceil(DISC_BASE_SAMPLES * q * q), DISC_BASE_SAMPLES, DISC_MAX_SAMPLES);
      const float norm = (float)DISC_BASE_SAMPLES / n;
      const float spacing = search * sqrt(M_PI_F * stretch * squeeze / n);
      const float lev = clamp(log2(fmax(spacing, 1.0f)), 0.0f, P->nlev - 1.0f);
      const float soft = fmax(0.85f * ref, 0.5f * spacing);
      const float sr_ = ref / spacing;
      const float c_area = c_energy * norm * sr_ * sr_;
      c_weight = c_area + (c_energy - c_area) * P->glow;
      const float rot = swirl * 1.5f + jitter * 2.0f * M_PI_F;
      const float cr = cos(rot);
      const float sr = sin(rot);

      for(int s = 1; s <= n; s++)
      {
        const float frac = sqrt(((float)s - jitter) / n);
        const float2 sp = spiral[s];
        const float lx = (sp.x * cr - sp.y * sr) * frac;
        const float ly = (sp.x * sr + sp.y * cr) * frac;
        const float ux = radx * lx * squeeze + tanx * ly * stretch;
        const float uy = rady * lx * squeeze + tany * ly * stretch;
        const float sx = clamp(x + ux * search, 0.0f, w - 1.0f);
        const float sy = clamp(y - uy * search, 0.0f, h - 1.0f);
        const float sdist = frac * search;
        const float rn = cfx_fetch1(ratlas, P, sx, sy, lev) * rmax;
        const float reff = rc + (rn - rc) * scatter;
        const float inside = 1.0f - cfx_smoothstep(reff - soft, reff + soft, sdist);
        if(inside > 0.001f)
        {
          const float4 sc = cfx_fetch_ca(atlas, P, sx, sy, lev, cax, cay);
          const float rr = reff / ref;
          float wgt = norm * inside / (rr * rr + 1.0f);
          if(P->use_bokeh) wgt *= cfx_bokeh_weight(P->bokeh, fmin(sdist / fmax(reff, 1e-3f), 1.0f));
          if(P->boost > 0.0f) wgt *= cfx_highlight_weight(P, sc);
          accum += sc * wgt;
          total += wgt;
        }
      }
    }
    else
    {
      const float a = P->base_angle + P->hue_angle * hue[kc];
      const float ca_ = cos(a);
      const float sa_ = sin(a);

      const int n = clamp((int)ceil(search / (0.9f * ref)), LINE_BASE_SAMPLES, LINE_MAX_SAMPLES);
      const float norm = (float)LINE_BASE_SAMPLES / n;
      const float spacing = search / n;
      const float lev = clamp(log2(fmax(spacing, 1.0f)), 0.0f, P->nlev - 1.0f);
      const float soft = fmax(ref, 0.5f * spacing);
      const float c_area = c_energy * norm * ref / spacing;
      c_weight = c_area + (c_energy - c_area) * P->glow;

      if(P->flow)
      {
        float ex = 1.0f, ey = 0.0f;
        cfx_flow_dir(flow_a, flow_b, w, h, x, y, 1.0f, 0.0f, &ex, &ey);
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
            cfx_flow_dir(flow_a, flow_b, w, h, mx, my, rx, ry, &rx, &ry);
            px = clamp(px + (rx * ca_ + ry * sa_) * step, 0.0f, w - 1.0f);
            py = clamp(py + (ry * ca_ - rx * sa_) * step, 0.0f, h - 1.0f);
            cfx_streak_sample(atlas, ratlas, P, px, py, sdist, lev, rc, soft, norm, cax, cay, &accum, &total);
          }
        }
      }
      else
      {
        float dirx, diry;
        if(P->kern == DT_CFX_KERNEL_LINEAR)
        {
          dirx = ca_;
          diry = sa_;
        }
        else
        {
          const float bx = P->kern == DT_CFX_KERNEL_ZOOM ? radx : tanx;
          const float by = P->kern == DT_CFX_KERNEL_ZOOM ? rady : tany;
          dirx = bx * ca_ - by * sa_;
          diry = bx * sa_ + by * ca_;
        }

        for(int s = 1; s <= n; s++)
        {
          const float sdist = ((float)s - jitter) / n * search;
          for(int side = -1; side <= 1; side += 2)
          {
            const float sx = clamp(x + dirx * sdist * side, 0.0f, w - 1.0f);
            const float sy = clamp(y - diry * sdist * side, 0.0f, h - 1.0f);
            cfx_streak_sample(atlas, ratlas, P, sx, sy, sdist, lev, rc, soft, norm, cax, cay, &accum, &total);
          }
        }
      }
    }
  }

  if(P->boost > 0.0f) c_weight *= cfx_highlight_weight(P, col);
  accum += col * c_weight;
  total += c_weight;

  const float scale = 1.0f / fmax(total, 1e-5f);
  float4 o = accum * scale;

  if(P->use_ghost && r01 > 0.0f)
  {
    const float gxi = P->rx + xi + P->ghost_dx;
    const float gyi = P->ry + yi + P->ghost_dy;
    const float border = fmin(fmin(gxi, P->img_w - gxi), fmin(gyi, P->img_h - gyi));
    const float gk = P->ghost_amount * r01 * cfx_smoothstep(-0.5f * P->ghost_blur, P->ghost_blur, border);
    if(gk > 0.0f)
    {
      const float gr = cfx_fetch(atlas, P, x + P->ghost_dx * (1.0f + GHOST_DISPERSION),
                                 y + P->ghost_dy * (1.0f + GHOST_DISPERSION), P->ghost_lev).x;
      const float gg = cfx_fetch(atlas, P, x + P->ghost_dx, y + P->ghost_dy, P->ghost_lev).y;
      const float gb = cfx_fetch(atlas, P, x + P->ghost_dx * (1.0f - GHOST_DISPERSION),
                                 y + P->ghost_dy * (1.0f - GHOST_DISPERSION), P->ghost_lev).z;
      o.x += gk * (gr - o.x);
      o.y += gk * (gg - o.y);
      o.z += gk * (gb - o.z);
    }
  }
  if(P->use_halo)
  {
    const float hv = P->hal_amount * halo[kc];
    o.x += hv * P->hal_gain[0];
    o.y += hv * P->hal_gain[1];
    o.z += hv * P->hal_gain[2];
  }

  const float vig = cfx_vignette(P->rx + xi - 0.5f * P->img_w, P->ry + yi - 0.5f * P->img_h, S, P->vig_amount);
  o.xyz *= vig;
  const float theta = atan2(dv, du);
  if(P->blur_active) o = cfx_grade(grades, P, r01, theta, o);
  if(P->sharp_active) o = cfx_grade(grades + GRADE_SIZE, P, 1.0f - r01, theta, o);
  o = cfx_backdrop(&P->bd, P->rx + xi, P->ry + yi, r01, o);
  if(P->grain_amp > 0.0f && r01 > 0.0f)
  {
    const float nz = cfx_value_noise((P->rx + xi) * P->grain_freq, (P->ry + yi) * P->grain_freq, 3u);
    o.xyz *= exp2(P->grain_amp * r01 * nz);
  }
  o.w = level0[kc].w;
  write_imagef(out, (int2)(i, j), o);
}
