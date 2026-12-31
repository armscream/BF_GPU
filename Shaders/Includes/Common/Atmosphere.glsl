#ifndef BF_GPU_INCLUDES_COMMON_ATMOSPHERE_GLSL
#define BF_GPU_INCLUDES_COMMON_ATMOSPHERE_GLSL

#include "Wind.glsl"
#include "Weather.glsl"

// Physically based atmosphere following Hillaire's LUT-driven model:
//   * transmittance LUT (precomputed per atmosphere)
//   * multiple-scattering LUT (isotropic 2nd+ order approximation)
//   * sky-view LUT (parameterised around the sun/view zenith, camera altitude)
//   * camera aerial-perspective LUT (3D, transmittance + in-scatter)
// plus a layered procedural FBM cloud deck evaluated in the sky pass.
//
// Nothing here accumulates history. LUTs are rebuilt on the CPU-driven cache
// key changes only (atmosphere coefficients/sun for transmittance and
// multiscatter, plus altitude/sun elevation for sky-view); the camera volume
// is rebuilt only when its camera pose or atmosphere inputs change.

struct Bf_Atmosphere {
    vec3 sunDir;
    vec3 sunRadiance;
    // Moon direction from the CPU day clock and lunar phase (world space).
    vec3 moonDir;
    float rayleigh;
    float mie;
    float ozone;
    float haze;
    float sunIntensity;
    float cloudCoverage;
    float cloudDensity;
    float cloudAltitude;
    float groundAlbedo;
    float time;
    // Three configurable cloud layers: A = coverage, density, altitude,
    // speed; B = scale, kind, seed, unused.
    vec4 cloudA[3];
    vec4 cloudB[3];
    // Macro wind vector (world XZ, metres/second).
    vec2 wind;
    float timeOfDay;
    uint flags;
    // Day-seed moon brightness and phase (legacy phase uses timeOfDay).
    float moonIntensity;
    float moonPhase;
    // Day-seed visibility [0,1]; murky/overcast days dim stars.
    float visibility;
    // Weather overcast driver [0,1], dust intensity and spectral aerosol tint
    // (RGB multiplier; 1 = neutral).
    float overcast;
    vec3 aerosolTint;
    float dust;
};

const float BF_PLANET_RADIUS = 6360000.0;
const float BF_ATMOSPHERE_HEIGHT = 100000.0;
const float BF_ATMOSPHERE_TOP_RADIUS = BF_PLANET_RADIUS + BF_ATMOSPHERE_HEIGHT;
// Minimum observer altitude for atmosphere ray integration. A ray starting
// exactly on the planet sphere has a zero-length ground intersection, which
// collapses the sky-view LUT and SH probe to zero for any camera near ground
// level (the CPU quantises altitude to 0 below 16 m). One metre is far below
// any authored geometry and keeps the planet intersection well-conditioned.
const float BF_ATMO_MIN_ALTITUDE = 1.0;
const float BF_RAYLEIGH_HEIGHT = 8000.0;
const float BF_MIE_HEIGHT = 1200.0;
// Haze is a taller, broadly scattering aerosol veil, distinct from the low,
// strongly forward-peaked Mie layer so the Haze control reads as visibility.
const float BF_HAZE_HEIGHT = 2600.0;
const float BF_HAZE_PHASE_G = 0.35;
const float BF_OZONE_CENTER = 25000.0;
const float BF_OZONE_WIDTH = 15000.0;
const float BF_MIE_PHASE_G = 0.76;

// The scene is authored in arbitrary scene-referred units. The Hillaire LUTs
// are per unit solar irradiance while the key light is a normalised radiance;
// this scale maps the unit-irradiance sky to the same scene-referred range as
// the sun key so direct lighting, sky radiance and clouds expose together.
const float BF_ATMO_SUN_SCALE = 16.0;

// Sunlit cloud radiance relative to the scaled solar irradiance. Kept separate
// from the sky/disc scale because clouds scatter the incoming irradiance
// (albedo/pi), not the sun's radiance.
const float BF_ATMO_CLOUD_SUN_SCALE = 0.05;
// Moonlit cloud radiance relative to bf_atmo_moon_radiance. Calibrated so a
// full moon shows a dim blue-grey deck; denser overcast and weaker moons fall
// back to a dark slate sky instead of matching daylight cloud brightness.
const float BF_ATMO_MOON_CLOUD_SCALE = 0.03;
// Midnight fog follows the moonlit night sky instead of staying unlit dark. The
// moon key/ambient is calibrated so fog, geometry and precipitation expose
// together; this trims fog so distant mist stays below the moonlit sky.
const float BF_ATMO_NIGHT_FOG_SCALE = 0.22;
// Scene-referred moon key luminance per unit illuminated moon factor. The
// weather model already scales moonIntensity by phase, clarity, overcast and
// murk, so this is the full-moon clear-sky key level.
const float BF_ATMO_MOON_KEY_LUMINANCE = 1.6;
// Moonlight is compressed so a cloud-veiled or gibbous moon still lights the
// ground and medium readably under a fixed gameplay exposure, matching the CPU
// atmosphere_moon_ambient curve instead of collapsing to black.
const float BF_ATMO_MOON_CURVE = 0.65;
const float BF_ATMO_MOON_FLOOR = 0.17;
// Dense cloud cover blocks the moon from lighting the ground; mirrors
// ATMOSPHERE_MOON_OVERCAST_FLOOR in Core.atmosphere.
const float BF_ATMO_MOON_OVERCAST_FLOOR = 0.30;
const vec3 BF_ATMO_MOON_COLOUR = vec3(0.50, 0.57, 0.84);
const vec3 BF_ATMO_NIGHT_SKY_TINT = vec3(0.58, 0.72, 1.00);
// Moonlit night dome radiance relative to bf_atmo_moon_radiance. Kept low so
// the clear night sky stays a dark blue below the moon-lit ground and clouds
// instead of reading as daylight blue.
const float BF_ATMO_NIGHT_SKY_SCALE = 0.13;
// Direct-light extinction through a cloud deck, in units of the cloud optical
// depth. The visual coverage uses 1 - exp(-optical); sources behind the deck
// (sun disc, stars, moon) use exp(-optical * K) so even a default cumulus deck
// fully hides the sun at normal density while thin edges still transmit.
const float BF_ATMO_CLOUD_EXTINCTION = 6.0;

// Camera aerial volume covers these view distances. The z axis is square-root
// distributed: w = sqrt(distance / (sliceCount * BF_AERIAL_SLICE_METERS)).
const float BF_AERIAL_SLICE_METERS = 4000.0;
const float BF_AERIAL_MAX_DISTANCE = 128000.0;

// Sun disc brightness relative to the scaled sun radiance. The disc is a few
// thousand times brighter than the sky so it saturates and drives bloom.
const float BF_ATMO_SUN_DISC_SCALE = 60.0;

const vec3 BF_BETA_RAYLEIGH = vec3(5.8e-6, 13.5e-6, 33.1e-6);
const vec3 BF_BETA_MIE = vec3(21.0e-6);
const vec3 BF_BETA_HAZE = vec3(18.0e-6);
// Slightly above Earth's vertical column so the Ozone slider is clearly visible
// at every sun elevation while still keeping blue-hour colour shifts natural.
const vec3 BF_BETA_OZONE = vec3(0.975e-6, 2.8215e-6, 0.1275e-6);

Bf_Atmosphere bf_atmosphere_from_ctx(FrameContextBuffer ctx) {
    Bf_Atmosphere a;
    vec3 s = vec3(ctx.data.sunDirX, ctx.data.sunDirY, ctx.data.sunDirZ);
    a.sunDir = dot(s, s) > 1e-4 ? normalize(s) : normalize(vec3(0.55, 0.55, -0.45));
    a.sunRadiance = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
    vec3 moon = vec3(ctx.data.skyMoonDirX, ctx.data.skyMoonDirY, ctx.data.skyMoonDirZ);
    float moonLen = length(moon);
    a.moonDir = moonLen > 1e-4 ? moon / moonLen : vec3(0.0, 1.0, 0.0);
    // Non-procedural skies without a resolved sun radiance still need unit
    // irradiance for their LUT/cloud scaling. Procedural skies supply their own
    // smoothly fading twilight radiance from Core.atmosphere_resolve_sun, so
    // does not replace a below-horizon sun with white light.
    bool proceduralSky = (ctx.data.skyFlags & 2u) != 0u;
    if (!proceduralSky && dot(a.sunRadiance, a.sunRadiance) < 1e-6 && a.sunDir.y > -0.12) {
        a.sunRadiance = vec3(1.0);
    }
    a.rayleigh = max(ctx.data.skyRayleigh, 0.0);
    a.mie = max(ctx.data.skyMie, 0.0);
    a.ozone = max(ctx.data.skyOzone, 0.0);
    a.haze = max(ctx.data.skyHaze, 0.0);
    a.sunIntensity = max(ctx.data.skySunIntensity, 0.0);
    a.cloudCoverage = clamp(ctx.data.skyCloudCoverage, 0.0, 1.0);
    a.cloudDensity = max(ctx.data.skyCloudDensity, 0.0);
    a.cloudAltitude = max(ctx.data.skyCloudAltitude, 10.0);
    a.groundAlbedo = clamp(ctx.data.skyGroundAlbedo, 0.0, 1.0);
    a.time = ctx.data.skyTime;
    a.cloudA = ctx.data.skyCloudLayerA;
    a.cloudB = ctx.data.skyCloudLayerB;
    a.wind = vec2(ctx.data.skyWindX, ctx.data.skyWindZ);
    a.timeOfDay = ctx.data.skyTimeOfDay;
    a.flags = ctx.data.skyFlags;
    a.moonIntensity = max(ctx.data.skyMoonIntensity, 0.0);
    a.moonPhase = ctx.data.skyMoonPhase;
    a.visibility = ctx.data.skyVisibility > 0.0 ? clamp(ctx.data.skyVisibility, 0.0, 1.0) : 1.0;
    a.overcast = clamp(ctx.data.weatherOvercast, 0.0, 1.0);
    a.aerosolTint = vec3(
        ctx.data.weatherAerosolR > 0.0 ? ctx.data.weatherAerosolR : 1.0,
        ctx.data.weatherAerosolG > 0.0 ? ctx.data.weatherAerosolG : 1.0,
        ctx.data.weatherAerosolB > 0.0 ? ctx.data.weatherAerosolB : 1.0);
    a.dust = clamp(ctx.data.weatherDustIntensity, 0.0, 1.0);
    return a;
}

vec3 bf_atmo_scaled_sun_radiance(Bf_Atmosphere a) {
    // sunRadiance already carries the resolved sun intensity (Core.atmosphere_
    // resolve_sun applies it once); do not multiply by sunIntensity again.
    return a.sunRadiance * BF_ATMO_SUN_SCALE;
}

vec3 bf_atmo_moon_dir(Bf_Atmosphere a) {
    return a.moonDir;
}

// 0..1 ramp as the moon clears the geometric horizon. Directional moonlight
// and the moon halo fade out while the moon is below the horizon.
float bf_atmo_moon_up(Bf_Atmosphere a) {
    return smoothstep(-0.02, 0.06, a.moonDir.y);
}

float bf_atmo_moon_phase_angle(Bf_Atmosphere a) {
    if ((a.flags & 8u) != 0u) return a.moonPhase * 6.28318530718;
    return (a.timeOfDay / 24.0) * 6.28318530718;
}

float bf_atmo_night_factor(Bf_Atmosphere a) {
    return 1.0 - smoothstep(-0.10, 0.12, a.sunDir.y);
}

// Maps a world-space view direction into the star-fixed celestial frame that
// shares the sun's daily arc. The star field therefore sweeps across the sky
// with time of day along with the moon instead of staying world-locked.
vec3 bf_atmo_celestial_dir(vec3 dir, Bf_Atmosphere a) {
    float el = asin(clamp(a.sunDir.y, -1.0, 1.0));
    float az = atan(a.sunDir.z, a.sunDir.x);
    float ca = cos(az), sa = sin(az);
    vec3 d = vec3(dir.x * ca + dir.z * sa, dir.y, -dir.x * sa + dir.z * ca);
    float ce = cos(el), se = sin(el);
    return vec3(d.x * ce + d.y * se, -d.x * se + d.y * ce, d.z);
}

// Mirrors Core.atmosphere_cloud_overcast: cirrus ice clouds do not close the
// sky like water cloud decks do.
float bf_atmo_cloud_overcast(Bf_Atmosphere a) {
    float total = 0.0;
    for (int i = 0; i < 3; ++i) {
        int kind = int(a.cloudB[i].y + 0.5);
        float kindWeight = kind == 2 ? 0.15 : (kind == 3 ? 0.85 : 1.0);
        total += clamp(a.cloudA[i].x, 0.0, 1.0) * clamp(a.cloudA[i].y, 0.0, 2.0) *
                 kindWeight * (1.0 - 0.18 * float(i));
    }
    float t = clamp((total - 0.25) / 0.75, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Effective overcast: the weather driver or a fully closed authored deck.
float bf_atmo_overcast(Bf_Atmosphere a) {
    return clamp(max(a.overcast, bf_atmo_cloud_overcast(a)), 0.0, 1.0);
}

// Mirrors Core.atmosphere_cloud_attenuation: direct sun through full overcast
// drops to 0.18, while the diffuse dome below keeps the scene lit.
float bf_atmo_cloud_attenuation(Bf_Atmosphere a) {
    return 1.0 - 0.82 * bf_atmo_cloud_overcast(a);
}

float bf_atmo_cloud_diffuse_scale(Bf_Atmosphere a) {
    return 1.0 + 0.15 * bf_atmo_overcast(a);
}

// The frame sun radiance carries cloud-cover attenuation for direct lighting;
// sky and clouds need the unattenuated solar illuminance so an overcast ceiling
// stays bright instead of dimming with the hidden sun.
float bf_atmo_sky_sun_scale(Bf_Atmosphere a) {
    float atten = max(bf_atmo_cloud_attenuation(a), 0.05);
    float day = smoothstep(0.02, 0.15, a.sunDir.y);
    return BF_ATMO_SUN_SCALE * mix(1.0, 1.0 / atten, day);
}

vec3 bf_atmo_solar_radiance(Bf_Atmosphere a) {
    return a.sunRadiance * bf_atmo_sky_sun_scale(a);
}

// Per unit scaled solar radiance overcast dome: flat grey ceiling brighter at
// the horizon, slightly warm when the sun is low, spectral tinted by aerosols.
vec3 bf_atmo_overcast_dome_transfer(vec3 dir, Bf_Atmosphere a) {
    float horizon = 1.0 - clamp(dir.y, 0.0, 1.0);
    float lum = mix(0.34, 0.78, pow(horizon, 1.6));
    float warm = 1.0 - smoothstep(0.0, 0.45, a.sunDir.y);
    vec3 tint = mix(vec3(0.90, 0.94, 1.00), vec3(1.06, 0.97, 0.88), warm * 0.55);
    tint /= max(a.aerosolTint, vec3(0.2));
    tint /= max(dot(tint, vec3(0.3333333)), 1e-3);
    return tint * (BF_ATMO_CLOUD_SUN_SCALE * lum * bf_atmo_cloud_diffuse_scale(a));
}

float bf_atmo_moon_illum(Bf_Atmosphere a) {
    float m = max(a.moonIntensity, 0.0);
    float illum = max(pow(m, BF_ATMO_MOON_CURVE), BF_ATMO_MOON_FLOOR);
    float overcast = bf_atmo_overcast(a);
    return illum * mix(1.0, BF_ATMO_MOON_OVERCAST_FLOOR, overcast);
}

vec3 bf_atmo_moon_radiance(Bf_Atmosphere a) {
    return BF_ATMO_MOON_COLOUR * (BF_ATMO_MOON_KEY_LUMINANCE * bf_atmo_moon_illum(a));
}

bool bf_atmo_moon_key(Bf_Atmosphere a) {
    return (a.flags & 2u) != 0u && a.sunDir.y <= 0.02 && a.moonDir.y > 0.0;
}

// Analytic moonlit night sky radiance. Fills the base sky behind clouds (and
// clear night pixels) with a dim blue moon-scattered dome that matches the CPU
// moon ambient instead of leaving midnight procedural sky at zero.
vec3 bf_atmo_night_sky(vec3 dir, Bf_Atmosphere a) {
    float night = bf_atmo_night_factor(a);
    if (night <= 0.0) return vec3(0.0);
    vec3 nd = normalize(dir);
    vec3 moonDir = bf_atmo_moon_dir(a);
    float mu = clamp(dot(nd, moonDir), 0.0, 1.0);
    float moonGlow = 0.55 + 0.45 * mu * mu * bf_atmo_moon_up(a);
    float horizon = mix(0.55, 1.0, pow(1.0 - clamp(nd.y, 0.0, 1.0), 1.5));
    float clarity = mix(0.55, 1.0, clamp(a.visibility, 0.0, 1.0));
    float overcast = bf_atmo_overcast(a);
    // Overcast diffuses the moon into a flat grey-blue dome instead of hiding it.
    vec3 tint = mix(BF_ATMO_NIGHT_SKY_TINT, vec3(0.70, 0.74, 0.82), overcast);
    tint /= max(a.aerosolTint, vec3(0.2));
    float scale = night * clarity * moonGlow * horizon *
                  mix(BF_ATMO_NIGHT_SKY_SCALE, 0.5 * BF_ATMO_NIGHT_SKY_SCALE, overcast);
    return bf_atmo_moon_radiance(a) * tint * scale;
}

// Shared precipitation illumination: ambient sky fill plus the resolved sun/moon
// key in scene-referred units, so rain/snow dim with the scene instead of
// staying as bright as an emissive overlay when geometry goes dark.
// Fog / aerial in-scatter illumination shared by the analytic height fog, the
// froxel grid and the camera aerial-perspective volume. Produces the same
// night-scaled sky+key radiance everywhere so media never glow or go black
// relative to lit geometry.
vec3 bf_atmo_fog_inscatter_colour(FrameContextBuffer ctx, Bf_Atmosphere a, vec3 keyRadiance) {
    vec3 skyAmbient = vec3(ctx.data.skyAmbientR, ctx.data.skyAmbientG, ctx.data.skyAmbientB);
    float nightF = bf_atmo_night_factor(a);
    float nightScale = mix(1.0, BF_ATMO_NIGHT_FOG_SCALE, nightF);
    // Lightning lights the medium like a brief blue-white flash instead of
    // letting the bolt read as a flat overlay.
    vec3 flash = bf_weather_lightning_colour(ctx.data.weatherLightningSeed) *
                 (clamp(ctx.data.weatherLightning, 0.0, 1.0) * BF_WEATHER_LIGHTNING_FOG_SCALE);
    return (skyAmbient * 0.55 + keyRadiance * 0.06) * nightScale + flash;
}

float bf_atmo_precip_light_scale(FrameContextBuffer ctx) {
    Bf_Atmosphere a = bf_atmosphere_from_ctx(ctx);
    vec3 skyAmbient = vec3(ctx.data.skyAmbientR, ctx.data.skyAmbientG, ctx.data.skyAmbientB);
    vec3 key = vec3(ctx.data.sunRadianceX, ctx.data.sunRadianceY, ctx.data.sunRadianceZ);
    if (bf_atmo_moon_key(a)) {
        key = bf_atmo_moon_radiance(a) * bf_atmo_night_factor(a) * bf_atmo_moon_up(a);
    }
    float lum = dot(skyAmbient * 0.55 + key * 0.12, vec3(0.2126, 0.7152, 0.0722));
    lum += clamp(ctx.data.weatherLightning, 0.0, 1.0) * BF_WEATHER_LIGHTNING_PRECIP_SCALE;
    bool proceduralSky = (ctx.data.skyFlags & 2u) != 0u;
    if (!proceduralSky) lum = max(lum, 0.37 * max(ctx.data.ambientStrength, 0.25));
    return clamp(lum * 0.75, 0.02, 1.35);
}

// ---------------------------------------------------------------------------
// Participating media
// ---------------------------------------------------------------------------

struct Bf_Medium {
    vec3 scattering;
    vec3 rayleighScatter;
    vec3 mieScatter;
    vec3 hazeScatter;
    vec3 extinction;
    vec3 extinctionMie;
    vec3 extinctionHaze;
    vec3 extinctionRay;
    vec3 extinctionOzo;
    float densityRay;
    float densityMie;
    float densityHaze;
    float densityOzo;
};

Bf_Medium bf_atmo_medium(float radiusFromCenter, Bf_Atmosphere a) {
    float altitude = max(radiusFromCenter - BF_PLANET_RADIUS, 0.0);
    float densityRay = exp(-altitude / BF_RAYLEIGH_HEIGHT);
    float densityMie = exp(-altitude / BF_MIE_HEIGHT);
    float densityHaze = exp(-altitude / BF_HAZE_HEIGHT);
    float x = (altitude - BF_OZONE_CENTER) / BF_OZONE_WIDTH;
    float densityOzo = max(1.0 - x * x, 0.0);

    Bf_Medium m;
    m.densityRay = densityRay;
    m.densityMie = densityMie;
    m.densityHaze = densityHaze;
    m.densityOzo = densityOzo;
    vec3 tint = max(a.aerosolTint, vec3(0.2));
    vec3 hazeBase = BF_BETA_HAZE * (a.haze * densityHaze);
    m.rayleighScatter = BF_BETA_RAYLEIGH * (a.rayleigh * densityRay);
    m.mieScatter = BF_BETA_MIE * (a.mie * densityMie);
    // Spectral aerosol extinction: blue is attenuated faster than red under
    // dust, while the scattered light is weighted toward the warm channels.
    m.hazeScatter = hazeBase / tint;
    m.extinctionMie = m.mieScatter * 1.11;
    m.extinctionHaze = hazeBase * 1.11 * tint;
    m.extinctionRay = m.rayleighScatter;
    m.extinctionOzo = BF_BETA_OZONE * (a.ozone * densityOzo);
    m.scattering = m.rayleighScatter + m.mieScatter + m.hazeScatter;
    m.extinction = m.extinctionRay + m.extinctionMie + m.extinctionHaze + m.extinctionOzo;
    return m;
}

float bf_atmo_rayleigh_phase(float mu) {
    return (3.0 / (16.0 * PI)) * (1.0 + mu * mu);
}

float bf_atmo_hg_phase(float mu, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * mu, 1e-4);
    return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
}

float bf_atmo_mie_phase(float mu) {
    return bf_atmo_hg_phase(mu, BF_MIE_PHASE_G);
}

// Two-lobe Henyey-Greenstein phase (broad low-g + strong forward g): separates
// the forward halo/shaft from overall in-scatter brightness. Mirrors
// BF_GPU.fog_phase_two_lobe and shared with cloud edge forward scatter.
float bf_atmo_two_lobe_phase(float mu, float g) {
    float gBroad = clamp(g * 0.45, -0.45, 0.45);
    float gForward = clamp(0.50 + 0.45 * max(g, 0.0), 0.35, 0.95);
    return 0.65 * bf_atmo_hg_phase(mu, gBroad) + 0.35 * bf_atmo_hg_phase(mu, gForward);
}

// Aerosol shaft medium shared by the froxel and analytic fog paths. Scaled by
// atmosphere haze so hazy sun shows shafts without raising base fog density.
const float BF_ATMO_AEROSOL_SHAFT_DENSITY = 0.0016;
const float BF_ATMO_AEROSOL_SHAFT_FALLOFF = 1.0 / 700.0;

vec3 bf_atmo_overcast_fog_colour(vec3 colour, float overcast) {
    float grey = dot(colour, vec3(0.2126, 0.7152, 0.0722));
    return mix(colour, vec3(grey) * vec3(0.94, 0.97, 1.0), clamp(0.55 * overcast, 0.0, 1.0));
}

// Scatter tint for fog in-scatter during hazy/dusty days (brown dust glow).
vec3 bf_atmo_aerosol_scatter_tint(Bf_Atmosphere a) {
    vec3 inv = 1.0 / max(a.aerosolTint, vec3(0.2));
    float strength = clamp(0.45 * a.haze + a.dust, 0.0, 1.0);
    return mix(vec3(1.0), inv, strength);
}

// ---------------------------------------------------------------------------
// Ray / sphere helpers (planet-centred, Y up)
// ---------------------------------------------------------------------------

float bf_ray_sphere_nearest(vec3 r0, vec3 rd, float radius) {
    float b = dot(rd, r0);
    float c = dot(r0, r0) - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0) return -1.0;
    float sq = sqrt(disc);
    float sol0 = -b - sq;
    float sol1 = -b + sq;
    if (sol0 < 0.0 && sol1 < 0.0) return -1.0;
    if (sol0 < 0.0) return max(sol1, 0.0);
    if (sol1 < 0.0) return max(sol0, 0.0);
    return max(min(sol0, sol1), 0.0);
}

// ---------------------------------------------------------------------------
// LUT parameterisation (mirrors Hillaire / Bruneton 2017)
// ---------------------------------------------------------------------------

void bf_lut_transmittance_params_to_uv(float viewRadius, float zenithCos, out vec2 uv) {
    float H = sqrt(max(BF_ATMOSPHERE_TOP_RADIUS * BF_ATMOSPHERE_TOP_RADIUS -
                       BF_PLANET_RADIUS * BF_PLANET_RADIUS, 0.0));
    float rho = sqrt(max(viewRadius * viewRadius - BF_PLANET_RADIUS * BF_PLANET_RADIUS, 0.0));
    float discriminant = viewRadius * viewRadius * (zenithCos * zenithCos - 1.0) +
                         BF_ATMOSPHERE_TOP_RADIUS * BF_ATMOSPHERE_TOP_RADIUS;
    float d = max(0.0, -viewRadius * zenithCos + sqrt(max(discriminant, 0.0)));
    float dMin = BF_ATMOSPHERE_TOP_RADIUS - viewRadius;
    float dMax = rho + H;
    float xMu = dMax > dMin ? (d - dMin) / (dMax - dMin) : 0.0;
    float xR = H > 0.0 ? rho / H : 0.0;
    uv = vec2(clamp(xMu, 0.0, 1.0), clamp(xR, 0.0, 1.0));
}

void bf_uv_to_lut_transmittance_params(vec2 uv, out float viewRadius, out float zenithCos) {
    float H = sqrt(max(BF_ATMOSPHERE_TOP_RADIUS * BF_ATMOSPHERE_TOP_RADIUS -
                       BF_PLANET_RADIUS * BF_PLANET_RADIUS, 0.0));
    float rho = H * clamp(uv.y, 0.0, 1.0);
    viewRadius = sqrt(rho * rho + BF_PLANET_RADIUS * BF_PLANET_RADIUS);
    float dMin = BF_ATMOSPHERE_TOP_RADIUS - viewRadius;
    float dMax = rho + H;
    float d = dMin + clamp(uv.x, 0.0, 1.0) * (dMax - dMin);
    zenithCos = d > 1e-4 ? (H * H - rho * rho - d * d) / (2.0 * viewRadius * d) : 1.0;
    zenithCos = clamp(zenithCos, -1.0, 1.0);
}

float bf_from_unit_to_sub_u(float u, float res) {
    return (u + 0.5 / res) * (res / (res + 1.0));
}

float bf_from_sub_u_to_unit(float u, float res) {
    return (u - 0.5 / res) * (res / (res - 1.0));
}

vec2 bf_ms_uv(float sunZenithCos, float altitude) {
    float v = clamp(altitude / BF_ATMOSPHERE_HEIGHT, 0.0, 1.0);
    return vec2(clamp(sunZenithCos * 0.5 + 0.5, 0.0, 1.0), v);
}

// Sky-view LUT: y half maps above the horizon, the other half below.
void bf_skyview_uv_to_params(
    vec2 uv, vec2 res, float viewRadius,
    out float viewZenithCos, out float lightViewCos
) {
    vec2 u = vec2(
        bf_from_sub_u_to_unit(uv.x, res.x),
        bf_from_sub_u_to_unit(uv.y, res.y)
    );
    u = clamp(u, vec2(0.0), vec2(1.0));

    float vHorizon = sqrt(max(viewRadius * viewRadius - BF_PLANET_RADIUS * BF_PLANET_RADIUS, 0.0));
    float cosBeta = clamp(vHorizon / max(viewRadius, 1.0), 0.0, 1.0);
    float beta = acos(cosBeta);
    float zenithHorizonAngle = PI - beta;

    if (u.y < 0.5) {
        float coord = 2.0 * u.y;
        coord = 1.0 - coord;
        coord *= coord;
        coord = 1.0 - coord;
        viewZenithCos = cos(zenithHorizonAngle * coord);
    } else {
        float coord = u.y * 2.0 - 1.0;
        coord *= coord;
        viewZenithCos = cos(zenithHorizonAngle + beta * coord);
    }
    float coordX = u.x;
    coordX *= coordX;
    lightViewCos = -(coordX * 2.0 - 1.0);
}

void bf_skyview_params_to_uv(
    vec2 res, bool intersectGround, float viewZenithCos, float lightViewCos,
    float viewRadius, out vec2 uv
) {
    float vHorizon = sqrt(max(viewRadius * viewRadius - BF_PLANET_RADIUS * BF_PLANET_RADIUS, 0.0));
    float cosBeta = clamp(vHorizon / max(viewRadius, 1.0), 0.0, 1.0);
    float beta = acos(cosBeta);
    float zenithHorizonAngle = PI - beta;

    if (!intersectGround) {
        float coord = acos(clamp(viewZenithCos, -1.0, 1.0)) / max(zenithHorizonAngle, 1e-4);
        coord = 1.0 - coord;
        coord = sqrt(max(coord, 0.0));
        coord = 1.0 - coord;
        uv.y = coord * 0.5;
    } else {
        float coord = (acos(clamp(viewZenithCos, -1.0, 1.0)) - zenithHorizonAngle) / max(beta, 1e-4);
        coord = sqrt(max(coord, 0.0));
        uv.y = coord * 0.5 + 0.5;
    }
    float coordX = clamp(-lightViewCos * 0.5 + 0.5, 0.0, 1.0);
    coordX = sqrt(coordX);
    uv.x = coordX;
    uv = vec2(
        bf_from_unit_to_sub_u(clamp(uv.x, 0.0, 1.0), res.x),
        bf_from_unit_to_sub_u(clamp(uv.y, 0.0, 1.0), res.y)
    );
}

vec2 bf_skyview_uv(vec3 dir, vec3 sunDir, float cameraAltitude, vec2 res) {
    float cameraRadius = BF_PLANET_RADIUS + max(cameraAltitude, BF_ATMO_MIN_ALTITUDE);
    vec3 origin = vec3(0.0, cameraRadius, 0.0);
    bool ground = bf_ray_sphere_nearest(origin, dir, BF_PLANET_RADIUS) >= 0.0;
    float viewZenithCos = clamp(dir.y, -1.0, 1.0);
    float hLen = length(dir.xz);
    float sLen = length(sunDir.xz);
    float lightViewCos = 1.0;
    if (hLen > 1e-4 && sLen > 1e-4) {
        lightViewCos = dot(dir.xz / hLen, sunDir.xz / sLen);
    }
    vec2 uv;
    bf_skyview_params_to_uv(res, ground, viewZenithCos, lightViewCos, cameraRadius, uv);
    return uv;
}

vec3 bf_transmittance_lookup(sampler2D transLut, float viewRadius, float sunZenithCos) {
    if (viewRadius >= BF_ATMOSPHERE_TOP_RADIUS) return vec3(1.0);
    vec2 uv;
    bf_lut_transmittance_params_to_uv(viewRadius, sunZenithCos, uv);
    return textureLod(transLut, uv, 0.0).rgb;
}

vec3 bf_multiscatter_lookup(sampler2D multiLut, float sunZenithCos, float altitude) {
    return textureLod(multiLut, bf_ms_uv(sunZenithCos, altitude), 0.0).rgb;
}

// Planet-centred origin for an observer at `altitude` metres above the surface.
vec3 bf_atmo_planet_origin(float altitude) {
    return vec3(0.0, BF_PLANET_RADIUS + max(altitude, BF_ATMO_MIN_ALTITUDE), 0.0);
}

// True when a unit view direction lies below the local geometric horizon for an
// observer at `altitude`. Unlike a generic ray/sphere test this stays correct
// when the observer is exactly at sea level (the ray starts on the sphere).
bool bf_atmo_view_hits_planet(float altitude, vec3 dir) {
    if (dir.y >= 0.0) return false;
    float radius = BF_PLANET_RADIUS + max(altitude, BF_ATMO_MIN_ALTITUDE);
    float horizonSin = sqrt(max(1.0 - (BF_PLANET_RADIUS / radius) * (BF_PLANET_RADIUS / radius), 0.0));
    return dir.y < -horizonSin;
}

// Optical depth along a ray (transmittance LUT bake). Stops at the ground or
// the top of the atmosphere, matching Hillaire's IntegrationScatteredLuminance
// with scattering disabled.
vec3 bf_atmo_optical_depth(vec3 origin, vec3 dir, Bf_Atmosphere a, int sampleCount) {
    float tBottom = bf_ray_sphere_nearest(origin, dir, BF_PLANET_RADIUS);
    float tTop = bf_ray_sphere_nearest(origin, dir, BF_ATMOSPHERE_TOP_RADIUS);
    float tMax = 0.0;
    // A ray starting exactly on the planet surface reports a zero-length
    // ground hit even when it points outward; only block rays heading into
    // the planet.
    bool leavesSurface = tBottom == 0.0 && dot(origin, dir) >= 0.0;
    if (tBottom < 0.0 || leavesSurface) {
        if (tTop < 0.0) return vec3(0.0);
        tMax = tTop;
    } else if (tTop > 0.0) {
        tMax = min(tTop, tBottom);
    }
    if (!(tMax > 0.0)) return vec3(0.0);

    int count = clamp(sampleCount, 1, 64);
    float dt = tMax / float(count);
    vec3 od = vec3(0.0);
    for (int i = 0; i < 64; ++i) {
        if (i >= count) break;
        float t = (float(i) + 0.3) * dt;
        Bf_Medium m = bf_atmo_medium(length(origin + dir * t), a);
        od += m.extinction * dt;
    }
    return od;
}

// Solar disc angular radii (radians) used by the sky pass to project a
// screen-space circular disc. Slightly larger than the true 0.27 deg radius so
// the disc reads clearly at gameplay FOVs.
const float BF_ATMO_SUN_INNER_RADIUS = 0.0110;
const float BF_ATMO_SUN_OUTER_RADIUS = 0.0155;
// Minimum on-screen disc radius so tiny render scales still show a sun.
const float BF_ATMO_SUN_MIN_RADIUS_PX = 4.0;
// Circular analytic aureole (angular radii, radians) that replaces the LUT's
// near-sun Mie peak in the sky pass. Its radiance stays below clipping so only
// the disc itself reads as a hard white shape.
const float BF_ATMO_SUN_HALO_CORE_RADIUS = 0.022;
const float BF_ATMO_SUN_HALO_WIDE_RADIUS = 0.085;
const float BF_ATMO_SUN_HALO_SCALE = 0.10;
// Angular radius over which the sky-view LUT's near-sun term is capped. The
// LUT's vertical resolution is too coarse there to shape a halo, and its peak
// can otherwise clip to an irregular white blob. The cap is relative to the
// LUT radiance at this radius (so it follows exposure and time of day) and
// relaxes to the original trace at the boundary.
const float BF_ATMO_SUN_LUT_MUTE_RADIUS = 0.15;
const float BF_ATMO_SUN_LUT_CAP = 0.75;
const float BF_ATMO_SUN_LUT_CAP_EDGE = 4.0;

// Solar disc radiance before the circular screen-space shape is applied.
vec3 bf_atmo_sun_disc_radiance(
    vec3 sunDir, float altitude, Bf_Atmosphere a, sampler2D transLut
) {
    // The disc is clipped per pixel by the planet horizon in the sky pass, so
    // it can sink into the horizon instead of vanishing when its centre does.
    // Use the horizon transmittance while the centre is still below the sky.
    float cameraRadius = BF_PLANET_RADIUS + max(altitude, BF_ATMO_MIN_ALTITUDE);
    vec3 trans = bf_transmittance_lookup(transLut, cameraRadius, max(sunDir.y, 0.0));
    return bf_atmo_scaled_sun_radiance(a) * trans * BF_ATMO_SUN_DISC_SCALE;
}

// ---------------------------------------------------------------------------
// Single + multiple scattering integrator
// ---------------------------------------------------------------------------

struct Bf_Integrate {
    vec3 L;
    vec3 transmittance;
    vec3 multiAs1;
};

Bf_Integrate bf_atmo_integrate(
    vec3 origin, vec3 dir, vec3 sunDir, Bf_Atmosphere a,
    sampler2D transLut, sampler2D multiLut,
    bool useMiePhase, bool useMultiScat, bool groundBounce,
    int sampleCount, float maxDistance
) {
    Bf_Integrate result;
    result.L = vec3(0.0);
    result.transmittance = vec3(1.0);
    result.multiAs1 = vec3(0.0);

    float tBottom = bf_ray_sphere_nearest(origin, dir, BF_PLANET_RADIUS);
    float tTop = bf_ray_sphere_nearest(origin, dir, BF_ATMOSPHERE_TOP_RADIUS);
    float tMax = 0.0;
    // A ray starting exactly on the planet surface reports a zero-length
    // ground hit even when it points outward; only block rays heading into
    // the planet.
    bool leavesSurface = tBottom == 0.0 && dot(origin, dir) >= 0.0;
    if (tBottom < 0.0 || leavesSurface) {
        if (tTop < 0.0) return result;
        tMax = tTop;
    } else {
        if (tTop > 0.0) tMax = min(tTop, tBottom);
    }
    if (maxDistance > 0.0) tMax = min(tMax, maxDistance);
    if (!(tMax > 0.0)) return result;

    float invCount = 1.0 / float(sampleCount);
    float prevT = 0.0;
    vec3 throughput = vec3(1.0);
    vec3 L = vec3(0.0);

    for (int i = 0; i < 64; ++i) {
        if (i >= sampleCount) break;
        // Quadratic sample distribution keeps near-camera density resolved.
        float u0 = float(i) * invCount;
        float u1 = float(i + 1) * invCount;
        float t0 = tMax * u0 * u0;
        float t1 = tMax * u1 * u1;
        float dt = max(t1 - t0, 1e-4);
        float t = t0 + dt * 0.3;
        vec3 P = origin + dir * t;
        float pRadius = length(P);
        Bf_Medium m = bf_atmo_medium(pRadius, a);

        vec3 sampleOpticalDepth = m.extinction * dt;
        vec3 sampleTransmittance = exp(-sampleOpticalDepth);

        vec3 up = P / max(pRadius, 1.0);
        float sunZenithCos = dot(sunDir, up);
        vec3 transToSun = bf_transmittance_lookup(transLut, pRadius, sunZenithCos);
        float earthShadow = bf_ray_sphere_nearest(P, sunDir, BF_PLANET_RADIUS) >= 0.0 ? 0.0 : 1.0;

        float mu = dot(dir, sunDir);
        vec3 phaseTimesScatter;
        if (useMiePhase) {
            phaseTimesScatter = m.rayleighScatter * bf_atmo_rayleigh_phase(mu) +
                                m.mieScatter * bf_atmo_mie_phase(mu) +
                                m.hazeScatter * bf_atmo_hg_phase(mu, BF_HAZE_PHASE_G);
        } else {
            phaseTimesScatter = m.scattering * (1.0 / (4.0 * PI));
        }

        vec3 multi = vec3(0.0);
        if (useMultiScat) {
            float altitude = max(pRadius - BF_PLANET_RADIUS, 0.0);
            multi = bf_multiscatter_lookup(multiLut, sunZenithCos, altitude);
        }

        vec3 S = earthShadow * transToSun * phaseTimesScatter + multi * m.scattering;
        vec3 extSafe = max(m.extinction, vec3(1e-7));
        vec3 Sint = (S - S * sampleTransmittance) / extSafe;
        L += throughput * Sint;

        vec3 ms = m.scattering;
        vec3 msInt = (ms - ms * sampleTransmittance) / extSafe;
        result.multiAs1 += throughput * msInt;

        throughput *= sampleTransmittance;
        prevT = t;
    }

    if (groundBounce && tBottom > 0.0 && abs(tMax - tBottom) < 1e-2) {
        vec3 P = origin + dir * tBottom;
        float pRadius = length(P);
        vec3 up = P / max(pRadius, 1.0);
        float sunZenithCos = dot(sunDir, up);
        vec3 transToSun = bf_transmittance_lookup(transLut, pRadius, sunZenithCos);
        float nDotL = max(dot(up, sunDir), 0.0);
        L += transToSun * throughput * nDotL * a.groundAlbedo / PI;
    }

    result.L = L;
    result.transmittance = throughput;
    return result;
}

// ---------------------------------------------------------------------------
// Layered procedural FBM cloud deck (evaluated in the sky pass)
// ---------------------------------------------------------------------------

float bf_cloud_hash(ivec2 p) {
    // Integer lattice hash: exact and bit-identical for the same corner from
    // neighbouring cells. Float/sin hashes let compiler reassociation perturb
    // the argument, which multiplies and shows up as seams along cell borders.
    uint x = uint(p.x);
    uint y = uint(p.y);
    uint h = x * 1597334677u ^ y * 3812015801u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return float(h) * (1.0 / 4294967296.0);
}

float bf_cloud_noise(vec2 p) {
    vec2 fl = floor(p);
    vec2 f = p - fl;
    ivec2 i = ivec2(fl);
    // Quintic interpolation removes the derivative discontinuities that show up
    // as visible grid facets when the octave count is limited.
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = bf_cloud_hash(i);
    float b = bf_cloud_hash(i + ivec2(1, 0));
    float c = bf_cloud_hash(i + ivec2(0, 1));
    float d = bf_cloud_hash(i + ivec2(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// `octaves` is fractional so the last octave can fade out smoothly instead of
// popping in along a horizon contour.
float bf_cloud_fbm(vec2 p, float octaves, float amp) {
    float v = 0.0;
    float norm = 0.0;
    mat2 rot = mat2(0.82, 0.57, -0.57, 0.82);
    for (int i = 0; i < 6; ++i) {
        float w = clamp(octaves - float(i), 0.0, 1.0);
        if (w <= 0.0) break;
        float a = amp * w;
        v += a * bf_cloud_noise(p);
        norm += a;
        p = rot * p * 2.03 + vec2(13.7, 7.3);
        amp *= 0.5;
    }
    return v / max(norm, 1e-4);
}

// Cloud deck on a plane at `altitude`; returns rgb radiance and coverage.
// `kind` selects the shape/lighting family: 0 cumulus, 1 stratus, 2 cirrus,
// 3 altocumulus. `wind` is the world-space wind vector (metres/second) scaled
// by the layer's speed and the map's macro wind.
vec4 bf_cloud_layer(
    vec3 dir, vec3 eye, vec3 sunDir, vec3 sunColor,
    float altitude, float coverage, float density, float scale,
    vec2 wind, float time, int octaves, float stretch, int kind, float overcast, bool lowTier,
    out float transmittance
) {
    transmittance = 1.0;
    float oc = clamp(overcast, 0.0, 1.0);
    float minDirY = mix(0.015, 0.002, oc);
    if (dir.y <= minDirY || coverage <= 0.001 || density <= 0.001) return vec4(0.0);
    float t = min((altitude - eye.y) / dir.y, 250000.0);
    if (t <= 0.0) return vec4(0.0);
    // Per-type shaping. Cumulus is billowy, stratus is a flat soft sheet,
    // cirrus is heavily sheared wisps, altocumulus is small packed cells.
    float detail = 1.0;
    float edgeSoft = 0.22;
    float thicknessScale = 1.0;
    float alphaMul = 1.0;
    float warpAmt = 0.75;
    float cellMul = 1.0;
    vec3 litTint = vec3(1.0);
    if (kind == 1) {          // Stratus
        stretch *= 1.7;
        edgeSoft = 0.34;
        thicknessScale = 0.55;
        detail = 0.7;
        warpAmt = 0.35;
        litTint = vec3(0.86, 0.90, 0.96);
    } else if (kind == 2) {   // Cirrus
        stretch *= 3.6;
        edgeSoft = 0.40;
        thicknessScale = 0.35;
        alphaMul = 0.55;
        warpAmt = 1.4;
        detail = 0.85;
        litTint = vec3(1.05, 1.03, 1.0);
    } else if (kind == 3) {   // Altocumulus
        cellMul = 2.2;
        edgeSoft = 0.18;
        thicknessScale = 0.8;
        warpAmt = 0.55;
        litTint = vec3(0.98, 0.99, 1.02);
    }

    vec2 world_xz = eye.xz + dir.xz * t;
    // Low-frequency weather gate in altitude-normalised world space: keeps
    // macro gaps independent of the detail-scale slider and shapes each layer
    // into dense patches with clear sky in between.
    float alt_scale = max(altitude, 400.0);
    vec2 advect = bf_wind_advect(wind, time);
    vec2 macro_p = world_xz / alt_scale;
    vec2 macro_wind = advect / alt_scale;
    float macro_n = bf_cloud_fbm(macro_p * 0.55 + macro_wind * 0.55 + vec2(4.1, 9.7), 2.0, 0.5);
    float gate = smoothstep(0.20, 0.70, macro_n);
    // Solid overcast closes the macro gaps instead of reading as cloud puffs.
    gate = mix(gate, 1.0, 0.85 * oc);
    float localCoverage = clamp(coverage * 1.9 * gate, 0.0, 1.0);
    if (localCoverage <= 0.001) return vec4(0.0);

    vec2 p = world_xz * (scale * cellMul);
    vec2 windP = advect * (scale * cellMul);
    vec2 pw;
    if (lowTier) {
        float warp = bf_cloud_noise(p * 0.37 + windP * 0.5);
        pw = p + vec2(warp, warp * 0.7) * (warpAmt * 0.5) + windP;
    } else {
        // Domain warp makes the fbm read as billowing cloud rather than a grid.
        float warp = bf_cloud_fbm(p * 0.37 + windP * 0.5, 3.0, 0.55);
        pw = p + vec2(warp, warp * 0.7) * warpAmt + windP;
    }
    vec2 stretched = vec2(pw.x * stretch, pw.y);
    // High octaves alias near the horizon; fade the last ones out smoothly so
    // no contour pops when the octave count changes.
    float lod = float(octaves);
    if (lowTier) lod = min(lod, 4.0);
    lod = min(lod, mix(2.0, float(octaves), smoothstep(0.02, 0.22, dir.y)));
    float n = bf_cloud_fbm(stretched, lod, 0.55 * detail);
    // fbm is an amplitude-weighted mean of [0,1] noise, so it hovers around 0.5.
    // Map coverage to a threshold below that mean: 0 = clear, 1 = overcast.
    float threshold = mix(0.76, 0.14, localCoverage);
    float edge = smoothstep(threshold, threshold + edgeSoft, n);
    // Solid overcast forms a continuous ceiling with a base slab; cirrus is
    // thin ice cloud and never closes the sky the same way.
    float slab = oc * (kind == 2 ? 0.15 : 0.65);
    if (edge <= 0.001 && slab <= 0.0) return vec4(0.0);

    // Fine-scale erosion breaks smooth contours into ragged wisps so the detail
    // scale slider stays visible at close range.
    float fine = bf_cloud_fbm(stretched * 3.1 + vec2(11.3, 5.9), 2.0, 0.5);
    edge = max(edge * mix(0.70, 1.0, fine), slab);

    vec3 viewDir = normalize(dir);
    float mu = clamp(dot(viewDir, sunDir), -1.0, 1.0);
    float rim = pow(max(mu * 0.5 + 0.5, 0.0), 3.0);
    float d = clamp(density, 0.0, 4.0);
    float thickness = clamp(smoothstep(0.0, 1.0, n) * thicknessScale, 0.0, 1.0);
    // One short sun-direction sample gives a cheap self-shadow term: cloud
    // ridges whose sun-side neighbour is thinner read lifted, deep bases stay dark.
    vec2 sunStep = normalize(vec2(sunDir.x, sunDir.z) + vec2(1e-4)) * (0.12 + 0.22 * thickness);
    float sun_n = bf_cloud_fbm(stretched - sunStep, lowTier ? 1.0 : 2.0, 0.5 * detail);
    float selfLit = clamp(0.55 + (n - sun_n) * 2.4, 0.0, 1.0);
    float baseDepth = clamp(thickness * d * 0.65, 0.0, 1.0);
    // Overcast extends the deck down to the horizon instead of leaving a blue band.
    float horizon = smoothstep(minDirY, mix(0.09, 0.025, oc), dir.y);
    // Coverage decides where the deck exists; density only controls optical
    // thickness/opacity, so both sliders have an independent visible effect.
    float optical = edge * horizon * (0.35 + 0.9 * thickness) * d * 1.6;
    float alpha = clamp(1.0 - exp(-optical), 0.0, 1.0) * alphaMul;
    // Light behind the deck is extinguished by the cloud's optical depth.
    // Cirrus is thin ice cloud, so it dims rather than blocks.
    transmittance = exp(-optical * BF_ATMO_CLOUD_EXTINCTION * (kind == 2 ? 0.30 : 1.0));
    if (alpha <= 0.002) return vec4(0.0);

    // Thick cloud bases toward the sun darken the underside of the deck.
    vec3 shadowTint = mix(vec3(0.36, 0.43, 0.58), vec3(0.20, 0.24, 0.32), baseDepth) * litTint;
    vec3 lit = mix(shadowTint, vec3(1.0) * litTint, clamp(rim * 0.65 + selfLit * 0.55, 0.0, 1.0));
    lit *= mix(1.0 - 0.55 * clamp(thickness * d, 0.0, 1.0), 1.0, clamp(rim * 0.6 + selfLit * 0.5, 0.0, 1.0));
    // View-dependent edge forward scatter / silver lining: a two-lobe HG lobe
    // centred on the sun, strongest on thin edges and ice cirrus.
    float forwardPhase = 4.0 * PI * bf_atmo_two_lobe_phase(mu, 0.55);
    float thin = clamp(1.0 - thickness, 0.0, 1.0) * clamp(1.0 - optical * 0.5, 0.0, 1.0);
    float ice = kind == 2 ? 1.8 : 1.0;
    lit += vec3(1.0) * litTint * forwardPhase * thin * thin * ice * 0.16;
    // Multiple-scattering overcast approximation: a flat ceiling shaded by gap
    // distance (brighter toward the horizon) and cloud base darkening.
    if (oc > 0.0) {
        float elev = clamp(sunDir.y, 0.0, 1.0);
        vec3 domeTint = mix(vec3(0.98, 0.94, 0.88), vec3(0.82, 0.88, 0.96), smoothstep(0.05, 0.5, elev));
        float gradient = mix(0.62, 0.95, clamp(1.0 - dir.y, 0.0, 1.0));
        vec3 flatLit = domeTint * gradient * (1.0 - 0.35 * baseDepth);
        lit = mix(lit, flatLit, oc);
    }
    return vec4(sunColor * lit, alpha);
}

// Cheap directional cloud shadow for one cloud layer at a world position:
// projects the ray along `lightDir` onto the layer and evaluates the same
// weather gate, domain warp and density threshold as bf_cloud_layer. Returns
// the fraction of light that layer transmits (1 = clear).
float bf_atmo_cloud_layer_shadow(
    vec3 worldPos, vec3 lightDir, Bf_Atmosphere a,
    vec4 la, vec4 lb, float oc, bool lowTier
) {
    float coverage = clamp(la.x, 0.0, 1.0);
    float density = max(la.y, 0.0);
    if (coverage <= 0.0001 || density <= 0.0001) return 1.0;
    float altitude = max(la.z, 10.0);
    float speed = max(la.w, 0.0);
    float t = (altitude - worldPos.y) / lightDir.y;
    if (t <= 0.0 || t > 40000.0) return 1.0;
    vec3 hit = worldPos + lightDir * t;

    float altScale = max(altitude, 400.0);
    int kind = int(lb.y + 0.5);
    float cellMul = kind == 3 ? 2.2 : 1.0;
    float stretch = kind == 1 ? 1.7 : (kind == 2 ? 3.6 : 1.0);
    float edgeSoft = kind == 1 ? 0.34 : (kind == 2 ? 0.40 : (kind == 3 ? 0.18 : 0.22));
    float alphaMul = kind == 2 ? 0.55 : 1.0;
    float thicknessScale = kind == 1 ? 0.55 : (kind == 2 ? 0.35 : (kind == 3 ? 0.8 : 1.0));
    float warpAmt = kind == 0 ? 0.75 : (kind == 1 ? 0.35 : (kind == 2 ? 1.4 : 0.55));
    float detail = kind == 1 ? 0.7 : (kind == 2 ? 0.85 : 1.0);
    float scale = max(lb.x, 0.01) / max(altitude * 0.55, 10.0);
    vec2 layerWind = a.wind * speed;
    float layerTime = a.time + lb.z;
    vec2 advect = bf_wind_advect(layerWind, layerTime);

    vec2 macro_p = hit.xz / altScale;
    vec2 macro_wind = advect / altScale;
    float macro_n = bf_cloud_fbm(
        macro_p * 0.55 + macro_wind * 0.55 + vec2(4.1, 9.7),
        lowTier ? 1.0 : 2.0, 0.5);
    float gate = smoothstep(0.20, 0.70, macro_n);
    gate = mix(gate, 1.0, 0.85 * oc);
    float localCoverage = clamp(coverage * 1.9 * gate, 0.0, 1.0);
    if (localCoverage <= 0.001) return 1.0;

    vec2 p = hit.xz * (scale * cellMul);
    vec2 windP = advect * (scale * cellMul);
    float warp = bf_cloud_noise(p * 0.37 + windP * 0.5);
    vec2 pw = p + vec2(warp, warp * 0.7) * (lowTier ? warpAmt * 0.5 : warpAmt) + windP;
    vec2 stretched = vec2(pw.x * stretch, pw.y);
    float n = bf_cloud_fbm(stretched, lowTier ? 1.0 : 2.0, 0.55 * detail);
    float threshold = mix(0.76, 0.14, localCoverage);
    float edge = smoothstep(threshold, threshold + edgeSoft, n);
    edge = max(edge, oc * (kind == 2 ? 0.15 : 0.65));
    if (edge <= 0.001) return 1.0;

    float thickness = clamp(smoothstep(0.0, 1.0, n) * thicknessScale, 0.0, 1.0);
    float d = clamp(density, 0.0, 4.0);
    float optical = edge * (0.35 + 0.9 * thickness) * d * 1.6;
    float alpha = clamp(1.0 - exp(-optical), 0.0, 1.0) * alphaMul;
    return 1.0 - clamp(alpha * 0.85, 0.0, 0.92);
}

// Composite cloud shadow across all layers so multi-deck gaps reach the surface
// and feed the froxel/god-ray shafts. Returns the fraction of light that
// reaches the surface (1 = unshadowed). Intended for sun/moon directional
// lights; point and spot lights skip it.
float bf_atmo_cloud_shadow_visibility(vec3 worldPos, vec3 lightDir, Bf_Atmosphere a) {
    if ((a.flags & 4u) == 0u) return 1.0;
    if (lightDir.y <= 0.01) return 1.0;
    bool lowTier = (a.flags & 1u) != 0u;
    float oc = bf_atmo_overcast(a);
    float visibility = 1.0;
    for (int i = 0; i < 3; ++i) {
        visibility *= bf_atmo_cloud_layer_shadow(
            worldPos, lightDir, a, a.cloudA[i], a.cloudB[i], oc, lowTier);
    }
    return clamp(visibility, 0.04, 1.0);
}

vec4 bf_atmo_clouds(vec3 dir, vec3 eye, Bf_Atmosphere a, vec3 sunColor, out float transmittance) {
    vec3 nd = normalize(dir);
    transmittance = 1.0;
    bool lowTier = (a.flags & 1u) != 0u;
    // Night clouds are moon-lit (and moon-shaded) instead of lit by the
    // below-horizon sun direction, but only while the moon is actually up.
    vec3 moonDir = bf_atmo_moon_dir(a);
    vec3 cloudLightDir = (a.sunDir.y <= 0.02 && moonDir.y > 0.02) ? moonDir : a.sunDir;
    int layers = 3;
    // Composite far/high layers first, then nearer/lower decks over them.
    vec3 premul = vec3(0.0);
    float accA = 0.0;
    for (int i = layers - 1; i >= 0; --i) {
        vec4 la = a.cloudA[i];
        vec4 lb = a.cloudB[i];
        float coverage = clamp(la.x, 0.0, 1.0);
        float density = max(la.y, 0.0);
        float altitude = max(la.z, 10.0);
        float speed = max(la.w, 0.0);
        // Noise frequency is tied to the deck altitude (like the original deck)
        // and scaled by the layer's relative scale.
        float scale = max(lb.x, 0.01) / max(altitude * 0.55, 10.0);
        int kind = int(lb.y + 0.5);
        int octaves = 5;
        if (kind == 1) octaves = 4;
        else if (kind == 2) octaves = 4;
        else if (kind == 3) octaves = 5;
        if (lowTier) {
            octaves = min(octaves, 4);
            if (i == layers - 1) octaves = min(octaves, 3);
        }
        // Layer drift shares the map's macro wind direction; per-layer speed
        // and the layer seed offset keep levels moving independently.
        vec2 layerWind = a.wind * speed;
        float layerTime = a.time + lb.z;
        float layerTrans = 1.0;
        float layerOvercast = bf_atmo_overcast(a) * (kind == 2 ? 0.15 : 1.0);
        vec4 c = bf_cloud_layer(
            nd, eye, cloudLightDir, sunColor * (1.0 - 0.12 * float(i)),
            altitude, coverage, density, scale,
            layerWind, layerTime, octaves, 1.0, kind, layerOvercast, lowTier, layerTrans
        );
        transmittance *= layerTrans;
        // Premultiplied "over": high layer behind, lower layer over it.
        premul = c.rgb * c.a + premul * (1.0 - c.a);
        accA = c.a + accA * (1.0 - c.a);
    }
    if (accA <= 1e-4) return vec4(0.0);
    return vec4(premul / accA, accA);
}

#endif
