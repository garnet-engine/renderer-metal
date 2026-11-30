
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; float2 uv; float2 mask_uv; float2 paint; float4 light; float3 dark; };
vertex Out vertex_main(uint i [[vertex_id]], const device float2 *positions [[buffer(0)]],
 const device float2 *uvs [[buffer(1)]], constant float *p [[buffer(2)]], constant uint &hasTint [[buffer(3)]], texture2d<float> tint [[texture(0)]]) {
 float4x4 matrix(float4(p[0],p[1],p[2],p[3]),float4(p[4],p[5],p[6],p[7]),
                 float4(p[8],p[9],p[10],p[11]),float4(p[12],p[13],p[14],p[15]));
 float2 uv = uvs[i];
 if (p[24] != 0) uv = float2(1-uv.y,uv.x);
 Out o;
 o.light = float4(1);
 o.dark = float3(0);
 if (hasTint) {
   uint2 at(i % tint.get_width(), i / tint.get_width());
   o.light = tint.read(at);
   o.dark = tint.read(at + uint2(0,tint.get_height()/2)).rgb;
 }
 o.mask_uv = uvs[i];
 o.paint = positions[i];
 o.position = matrix * float4(positions[i],0,1);
 // Generic clip depth is OpenGL-style [-w,w]; Metal accepts [0,w].
 o.position.z = (o.position.z + o.position.w) * 0.5;
 o.uv = float2(p[16],p[17]) + uv * float2(p[18],p[19]);
 return o;
}
      float gradientEncode(float c) { return c <= 0.0031308 ? 12.92*c : 1.055*pow(c,1.0/2.4)-0.055; }
      float gradientDecode(float c) { return c <= 0.04045 ? c/12.92 : pow((c+0.055)/1.055,2.4); }
      float4 gradientStop(float4 c, float mode) {
        if (mode == 0.0) c.rgb *= c.a;
        if (mode == 2.0) c.rgb = float3(gradientEncode(c.r),gradientEncode(c.g),gradientEncode(c.b));
        return c;
      }
      float4 gradientOutput(float4 c, float mode) {
        if (mode == 2.0) c.rgb = float3(gradientDecode(c.r),gradientDecode(c.g),gradientDecode(c.b));
        if (mode != 0.0) c.rgb *= c.a;
        return c;
      }

      float4 gradientColor(float2 local, constant float4 *g) {
        float2 q = float2(dot(g[2].xyz,float3(local,1.0)),dot(g[3].xyz,float3(local,1.0)));
        float2 v = g[1].zw-g[1].xy;
        float t = g[0].x == 1.0 ? dot(q-g[1].xy,v)/dot(v,v) : length(q-g[1].xy)/g[1].z;
        if (g[0].x == 3.0) {
          float2 origin = float2(g[2].w,g[3].w);
          float2 delta = g[1].xy-origin;
          float2 p = q-origin;
          float r = g[1].w, dr = g[1].z-r;
          float scale = max(max(length(delta),length(p)),max(r,abs(dr)));
          delta /= scale; p /= scale; r /= scale; dr /= scale;
          float a = dot(delta,delta)-dr*dr;
          float b = -2.0*(dot(p,delta)+r*dr);
          float c0 = dot(p,p)-r*r;
          if (abs(a) < 0.000001) {
            if (abs(b) < 0.000001) {
              if (abs(c0) > 0.000001) return float4(0.0);
              t = 0.0;
            } else t = -c0/b;
            if (r+t*dr < 0.0) return float4(0.0);
          } else {
            float d = b*b-4.0*a*c0;
            if (d < 0.0) return float4(0.0);
            float root = -0.5*(b+(b >= 0.0 ? sqrt(d) : -sqrt(d)));
            float t0 = root/a;
            float t1 = root == 0.0 ? t0 : c0/root;
            bool valid0 = r+t0*dr >= 0.0, valid1 = r+t1*dr >= 0.0;
            if (!valid0 && !valid1) return float4(0.0);
            t = valid0 && valid1 ? max(t0,t1) : (valid0 ? t0 : t1);
          }
        }
        if (g[0].y == 1.0) t = t-floor(t);
        if (g[0].y == 2.0) { t = t-2.0*floor(t/2.0); t = 1.0-abs(t-1.0); }
        int count = int(g[0].z);
        float4 previous = gradientStop(g[4],g[0].w);
        float start = g[20].x;
        if (t < start) return gradientOutput(previous,g[0].w);
        for (int i=1; i<16; i++) {
          if (i >= count) break;
          float end = g[20+i/4][i%4];
          float4 nextColor = gradientStop(g[4+i],g[0].w);
          if (t < end) return gradientOutput(mix(previous,nextColor,(t-start)/(end-start)),g[0].w);
          previous = nextColor;
          start = end;
        }
        return gradientOutput(previous,g[0].w);
      }

float patternAddress(float index, float size, float mode) {
  if (mode == 1.0) return index-size*floor(index/size);
  if (mode == 2.0) {
    float r = index-2.0*size*floor(index/(2.0*size));
    return r < size ? r : 2.0*size-1.0-r;
  }
  return clamp(index,0.0,size-1.0);
}
float4 patternTap(float2 index, texture2d<float> tex, constant float *p, constant float4 *g) {
  float2 size = g[27].xy;
  if ((g[24].z == 3.0 && (index.x < 0.0 || index.x >= size.x)) ||
      (g[24].w == 3.0 && (index.y < 0.0 || index.y >= size.y))) return float4(0.0);
  index = float2(patternAddress(index.x,size.x,g[24].z),patternAddress(index.y,size.y,g[24].w));
  index -= g[27].zw;
  float2 packedSize = float4(p[16],p[17],p[18],p[19]).zw*g[28].xy;
  float2 contentSize = (p[24] != 0.0) ? packedSize.yx : packedSize;
  if (any(index < float2(0.0)) || any(index >= contentSize)) return float4(0.0);
  if ((p[24] != 0.0)) index = float2(packedSize.x-1.0-index.y,index.x);
  index += float4(p[16],p[17],p[18],p[19]).xy*g[28].xy;
  float4 value = tex.read(uint2(round(index)),0);
  if (!(p[25] != 0.0)) value.rgb *= value.a;
  return value;
}
float4 patternColor(float2 local, texture2d<float> tex, constant float *p, constant float4 *g) {
  float2 q = float2(dot(g[25].xyz,float3(local,1.0)),dot(g[26].xyz,float3(local,1.0)));
  q = q/g[24].xy*g[27].xy;
  if (g[28].w == 0.0) return patternTap(floor(q),tex,p,g);
  float2 base = floor(q-0.5);
  float2 f = q-0.5-base;
  return mix(mix(patternTap(base,tex,p,g),patternTap(base+float2(1.0,0.0),tex,p,g),f.x),
             mix(patternTap(base+float2(0.0,1.0),tex,p,g),patternTap(base+float2(1.0,1.0),tex,p,g),f.x),f.y);
}


float blendChannel(float b, float s, float mode) {
  if (mode == 1.0) return b*s;
  if (mode == 2.0) return b+s-b*s;
  if (mode == 3.0) return b <= 0.5 ? 2.0*b*s : 1.0-2.0*(1.0-b)*(1.0-s);
  if (mode == 4.0) return min(b,s);
  if (mode == 5.0) return max(b,s);
  if (mode == 6.0) return b == 0.0 ? 0.0 : (s == 1.0 ? 1.0 : min(1.0,b/(1.0-s)));
  if (mode == 7.0) return b == 1.0 ? 1.0 : (s == 0.0 ? 0.0 : 1.0-min(1.0,(1.0-b)/s));
  if (mode == 8.0) return s <= 0.5 ? 2.0*b*s : 1.0-2.0*(1.0-b)*(1.0-s);
  if (mode == 9.0) {
    float d = b <= 0.25 ? ((16.0*b-12.0)*b+4.0)*b : sqrt(b);
    return s <= 0.5 ? b-(1.0-2.0*s)*b*(1.0-b) : b+(2.0*s-1.0)*(d-b);
  }
  if (mode == 10.0) return abs(b-s);
  if (mode == 11.0) return b+s-2.0*b*s;
  return s;
}
float blendLum(float3 c) { return dot(c,float3(0.3,0.59,0.11)); }
float blendSat(float3 c) { return max(c.r,max(c.g,c.b))-min(c.r,min(c.g,c.b)); }
float3 blendSetLum(float3 c, float l) {
  c += l-blendLum(c);
  float n = min(c.r,min(c.g,c.b)), x = max(c.r,max(c.g,c.b));
  if (n < 0.0) c = l+(c-l)*l/(l-n);
  if (x > 1.0) c = l+(c-l)*(1.0-l)/(x-l);
  return c;
}
float3 blendSetSat(float3 c, float s) {
  float n = min(c.r,min(c.g,c.b));
  float d = blendSat(c);
  return d > 0.0 ? (c-n)*s/d : float3(0.0);
}
float4 blendColors(float4 source, float4 backdrop, float mode) {
  if (mode == 16.0) return min(source+backdrop,float4(1.0));
  float3 s = source.a > 0.0 ? clamp(source.rgb/source.a,0.0,1.0) : float3(0.0);
  float3 b = backdrop.a > 0.0 ? clamp(backdrop.rgb/backdrop.a,0.0,1.0) : float3(0.0);
  float3 blended = float3(blendChannel(b.r,s.r,mode),blendChannel(b.g,s.g,mode),blendChannel(b.b,s.b,mode));
  if (mode == 12.0) blended = blendSetLum(blendSetSat(s,blendSat(b)),blendLum(b));
  if (mode == 13.0) blended = blendSetLum(blendSetSat(b,blendSat(s)),blendLum(b));
  if (mode == 14.0) blended = blendSetLum(s,blendLum(b));
  if (mode == 15.0) blended = blendSetLum(b,blendLum(s));
  return float4((1.0-source.a)*backdrop.rgb+(1.0-backdrop.a)*source.rgb+source.a*backdrop.a*blended,
    source.a+backdrop.a*(1.0-source.a));
}

float4 effectColor(float4 c, float2 uv, texture2d<float> tex, texture2d<float> backdrop, sampler s, constant float *p, constant float4 *g) {
  if (g[29].x == 3.0 || g[29].x == 4.0) {
    float4 b = backdrop.sample(s,uv);
    if (p[27] == 0) b.rgb *= b.a;
    if (g[29].x == 3.0) return blendColors(c,b,g[29].y);
    if (c.a <= 0.0) return b;
    float2 displacement = 2.0*c.rg/c.a-1.0;
    float2 at = uv + displacement.x*g[29].yz + displacement.y*float2(g[29].w,g[30].x);
    float4 shifted = backdrop.sample(s,at);
    if (p[27] == 0) shifted.rgb *= shifted.a;
    return mix(b,shifted,c.a);
  }
  if (g[29].x == 1.0) {
    float4 straight = float4(c.a > 0.0 ? c.rgb/c.a : float3(0.0),c.a);
    float4 result = float4(0.0);
    for (int row=0; row<4; row++) {
      for (int column=0; column<5; column++) {
        int index = row*5+column;
        result[row] += g[30+index/4][index%4]*(column == 4 ? 1.0 : straight[column]);
      }
    }
    result = clamp(result,0.0,1.0);
    return float4(result.rgb*result.a,result.a);
  }
  if (g[29].x == 2.0 && g[29].y > 0.0) {
    float sigma = g[29].y;
    int radius = int(ceil(3.0*sigma));
    float2 size = float2(tex.get_width(),tex.get_height());
    float2 direction = g[29].z == 1.0 ? float2(1.0/size.x,0.0) : float2(0.0,1.0/size.y);
    float4 result = float4(0.0);
    float total = 0.0;
    for (int i=-radius; i<=radius; i++) {
      float weight = exp(-0.5*(float(i)/sigma)*(float(i)/sigma));
      float2 at = uv+direction*float(i);
      total += weight;
      if (at.x < 0.0 || at.y < 0.0 || at.x > 1.0 || at.y > 1.0) continue;
      float4 tap = tex.sample(s,at);
      if (p[25] == 0) tap.rgb *= tap.a;
      result += tap*weight;
    }
    return result/total;
  }
  if (g[29].x == 5.0) {
    if (c.a <= 0.0) return float4(0.0);
    float3 exposed = max(c.rgb / c.a, float3(0.0)) * g[29].y;
    float3 mapped;
    if (g[29].z > 1.5) {
      mapped = clamp((exposed * (2.51 * exposed + 0.03)) / (exposed * (2.43 * exposed + 0.59) + 0.14), 0.0, 1.0);
    } else if (g[29].z > 0.5) {
      float luma = dot(exposed, float3(0.2126, 0.7152, 0.0722));
      float mappedLuma = luma / (1.0 + luma * 0.55);
      mapped = clamp(exposed * (mappedLuma / max(luma, 1e-5)), 0.0, 1.0);
    } else {
      mapped = 1.0 - 1.0 / (1.0 + exposed);
    }
    return float4(c.a * mapped, c.a);
  }
  if (g[29].x == 6.0) {
    // Antialias: a fast approximate pass (after Lottes' FXAA) blending
    // along each edge's direction, found from the luma of the corners.
    float2 px = 1.0/float2(tex.get_width(),tex.get_height());
    float3 weights = float3(0.299,0.587,0.114);
    float nw = dot(tex.sample(s,uv+float2(-1.0,-1.0)*px).rgb,weights);
    float ne = dot(tex.sample(s,uv+float2(1.0,-1.0)*px).rgb,weights);
    float sw = dot(tex.sample(s,uv+float2(-1.0,1.0)*px).rgb,weights);
    float se = dot(tex.sample(s,uv+float2(1.0,1.0)*px).rgb,weights);
    float m = dot(c.rgb,weights);
    float low = min(m,min(min(nw,ne),min(sw,se)));
    float high = max(m,max(max(nw,ne),max(sw,se)));
    float2 dir = float2(-((nw+ne)-(sw+se)),(nw+sw)-(ne+se));
    float reduce = max((nw+ne+sw+se)*(0.25*0.125),1.0/128.0);
    float scale = 1.0/(min(abs(dir.x),abs(dir.y))+reduce);
    dir = clamp(dir*scale,float2(-8.0),float2(8.0))*px;
    float4 a = 0.5*(tex.sample(s,uv+dir*(1.0/3.0-0.5))+tex.sample(s,uv+dir*(2.0/3.0-0.5)));
    float4 b = a*0.5+0.25*(tex.sample(s,uv-dir*0.5)+tex.sample(s,uv+dir*0.5));
    float lb = dot(b.rgb,weights);
    return (lb < low || lb > high) ? a : b;
  }
  if (g[29].x == 7.0) {
    float3 straight = c.a > 0.0 ? max(c.rgb / c.a, float3(0.0)) : float3(0.0);
    float luma = dot(straight, float3(0.2126, 0.7152, 0.0722));
    float threshold = g[29].y;
    float knee = g[29].z;
    float soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    soft = knee > 0.0 ? (soft * soft) / (4.0 * knee + 1e-5) : 0.0;
    float contribution = max(soft, luma - threshold);
    float scale = luma > 1e-5 ? contribution / luma : 0.0;
    return float4(straight * scale * c.a, c.a);
  }
  if (g[29].x == 8.0) {
    float4 b = backdrop.sample(s, uv);
    if (p[27] == 0) b.rgb *= b.a;
    float3 added = max(b.rgb, float3(0.0)) * g[29].y;
    float peak = clamp(max(added.r, max(added.g, added.b)), 0.0, 1.0);
    return float4(c.rgb + added, max(c.a, peak));
  }
  if (g[29].x == 9.0) {
    float focusDist = g[29].y, focusRange = g[29].z, nearP = g[29].w;
    float farP = g[30].x, nearRad = g[30].y, farRad = g[30].z, ortho = g[30].w;
    float2 texSize = float2(tex.get_width(), tex.get_height());
    int2 dSize = int2(backdrop.get_width(), backdrop.get_height());
    int2 dCoord0 = clamp(int2(floor(uv * float2(dSize))), int2(0), dSize - 1);
    float3 dEnc0 = backdrop.read(uint2(dCoord0)).rgb;
    float raw0 = dot(dEnc0, float3(1.0, 1.0 / 255.0, 1.0 / 65025.0));
    float centerDepth = ortho > 0.5 ? (nearP + raw0 * (farP - nearP)) : (nearP * farP) / max(farP - raw0 * (farP - nearP), 1e-6f);
    float delta0 = centerDepth - focusDist;
    float t0 = clamp(abs(delta0) / focusRange, 0.0, 1.0);
    float m0 = t0 * t0 * (3.0 - 2.0 * t0);
    float centerCoC = delta0 < 0.0 ? -m0 * nearRad : m0 * farRad;
    float centerRadius = abs(centerCoC);
    float gatherRadius = max(centerRadius, nearRad);
    if (gatherRadius < 0.25) return c;
    float4 bgColor = c;
    float bgWeight = 1.0;
    float4 fgColor = float4(0.0);
    float fgWeight = 0.0;
    float fgCoverage = 0.0;
    float depthEps = max(0.01 * centerDepth, 0.001);
    for (int i = 0; i < 32; i++) {
      float dist = sqrt((float(i) + 0.5) / 32.0) * gatherRadius;
      float angle = float(i) * 2.39996323;
      float2 sampleUV = clamp(uv + float2(cos(angle), sin(angle)) * (dist / texSize), float2(0.0), float2(1.0));
      int2 dCoord = clamp(int2(floor(sampleUV * float2(dSize))), int2(0), dSize - 1);
      float3 dEnc = backdrop.read(uint2(dCoord)).rgb;
      float raw = dot(dEnc, float3(1.0, 1.0 / 255.0, 1.0 / 65025.0));
      float sampleDepth = ortho > 0.5 ? (nearP + raw * (farP - nearP)) : (nearP * farP) / max(farP - raw * (farP - nearP), 1e-6f);
      float delta = sampleDepth - focusDist;
      float ts = clamp(abs(delta) / focusRange, 0.0, 1.0);
      float ms = ts * ts * (3.0 - 2.0 * ts);
      float sampleCoC = delta < 0.0 ? -ms * nearRad : ms * farRad;
      float sampleRadius = abs(sampleCoC);
      float4 tap = tex.sample(s, sampleUV);
      if (p[25] == 0) tap.rgb *= tap.a;
      if (sampleDepth < centerDepth - depthEps) {
        if (sampleCoC < 0.0) {
          float fw = smoothstep(dist - 0.5, dist + 0.5, sampleRadius);
          if (fw > 0.0) {
            float norm = (gatherRadius * gatherRadius) / max(sampleRadius * sampleRadius, 1.0);
            fgColor += tap * fw;
            fgWeight += fw;
            fgCoverage += fw * norm / 32.0;
          }
        } else {
          float w = smoothstep(dist - 0.5, dist + 0.5, sampleRadius);
          bgColor += tap * w;
          bgWeight += w;
        }
      } else {
        float effective = min(sampleRadius, centerRadius);
        float w = smoothstep(dist - 0.5, dist + 0.5, effective);
        bgColor += tap * w;
        bgWeight += w;
      }
    }
    float4 bg = bgColor / bgWeight;
    if (fgWeight > 0.0) {
      return mix(bg, fgColor / fgWeight, clamp(fgCoverage, 0.0, 1.0));
    }
    return bg;
  }
  if (g[29].x == 10.0) {
    float intensity = g[29].z;
    if (intensity <= 0.0 || c.a <= 0.0) return c;
    float size = g[29].y;
    float3 straight = clamp(c.rgb / c.a, 0.0, 1.0);
    float3 coord = g[29].w > 0.5
      ? float3(gradientEncode(straight.r), gradientEncode(straight.g), gradientEncode(straight.b))
      : straight;
    float maxIdx = size - 1.0;
    float blue = coord.b * maxIdx;
    float slice0 = floor(blue);
    float slice1 = min(slice0 + 1.0, maxIdx);
    float frac = blue - slice0;
    float uBase = (0.5 + coord.r * maxIdx) / (size * size);
    float v = (0.5 + coord.g * maxIdx) / size;
    float3 tap0 = backdrop.sample(s, float2(slice0 / size + uBase, v)).rgb;
    float3 tap1 = backdrop.sample(s, float2(slice1 / size + uBase, v)).rgb;
    float3 graded = mix(tap0, tap1, frac);
    return float4(mix(straight, graded, intensity) * c.a, c.a);
  }
  if (g[29].x == 11.0) {
    if (c.a <= 0.0) return c;
    float2 p = (uv - 0.5) * 2.0;
    p.x *= g[29].w;
    float vig = smoothstep(1.0 - g[29].z, 1.45, length(p)) * g[29].y;
    float3 straight = c.rgb / c.a;
    return float4(mix(straight, g[30].rgb, clamp(vig, 0.0, 1.0)) * c.a, c.a);
  }
  return c;
}

fragment float4 fragment_main(Out in [[stage_in]], texture2d<float> tex [[texture(0)]], texture2d<float> mask [[texture(1)]],
 sampler s [[sampler(0)]], constant float *p [[buffer(0)]], constant float4 *g [[buffer(1)]]) {
 float4 c = tex.sample(s,in.uv);
 if (p[25] == 0) c.rgb *= c.a;
 c = effectColor(c,in.uv,tex,mask,s,p,g);
 if (g[28].z != 0.0) c = patternColor(in.paint,tex,p,g);
 if (g[0].x != 0) c *= gradientColor(in.paint,g);
 float coverage = 1;
 if (p[26] != 0) {
   float4 m = mask.sample(s,in.mask_uv);
   if (p[27] == 0) m.rgb *= m.a;
   coverage = (p[26] == 2 || p[26] == 4) ? dot(m.rgb,float3(0.2126,0.7152,0.0722)) : m.a;
   if (p[26] == 5 || p[26] == 6) {
          float3 straight = m.a > 0.0 ? clamp(m.rgb/m.a,0.0,1.0) : float3(0.0);
          float3 encoded = float3(gradientEncode(straight.r),gradientEncode(straight.g),gradientEncode(straight.b));
          coverage = dot(encoded,float3(0.2126,0.7152,0.0722))*m.a;
        }
        if (p[26] == 3 || p[26] == 4 || p[26] == 6) coverage = 1-coverage;
 }
 c.rgb = c.rgb * in.light.rgb + (c.a - c.rgb) * in.dark;
 c *= in.light.a;
 return coverage * c * float4(p[20]*p[23],p[21]*p[23],p[22]*p[23],p[23]);
}

struct PresentVertex {
  float4 position [[position]];
  float2 uv;
};

vertex PresentVertex present_vertex(uint index [[vertex_id]]) {
  float2 uv = float2((index << 1) & 2, index & 2);
  return {float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv};
}

fragment float4 present_fragment(PresentVertex in [[stage_in]], texture2d<float> source [[texture(0)]], sampler filter [[sampler(0)]]) {
  return source.sample(filter, in.uv);
}
