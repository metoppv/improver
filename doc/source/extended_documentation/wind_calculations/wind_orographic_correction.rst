Scientific Background
=====================

Numerical weather prediction (NWP) models represent terrain using a smoothed
orography field. Some smoothing arises from the finite model resolution, and
additional smoothing is typically applied to maintain numerical stability and
avoid errors associated with steep terrain gradients. Consequently, terrain
features such as hills, ridges and escarpments are not fully resolved by the
model.

These unresolved terrain features can locally increase or reduce near-surface
wind speeds. This plugin applies an unresolved-orography
correction based on the linear theory of neutral flow over hills described by
Howard and Clark (2007).

The method uses information describing the unresolved terrain together with the
forecast wind profile to estimate the terrain-induced wind-speed perturbation.
At a high level, the workflow is::

    select the source grid point
        -> describe the unresolved terrain
        -> describe the wind profile
        -> calculate the expected terrain effect
        -> apply the correction

The unresolved terrain is approximated as a sinusoidal ridge-trough system
derived from model orography parameters. The resulting terrain-induced
perturbation decays with height and is applied to the model wind field through
a multiplicative correction factor.


Method Overview
===============

1. Select the source grid point
-------------------------------

The first step is to establish how well the terrain elevation at each grid point
is represented by the NWP model. In some cases, the model terrain elevation at
an immediate neighbour may better represent the unsmoothed terrain elevation at
the location of interest. A source grid point is therefore selected from the
target grid point and its immediate neighbours, based on which has a model
terrain elevation closest to the unsmoothed terrain elevation at the target
grid point. If the target grid point ties for the closest match, it remains the
source.

Information describing the terrain, including model orography, orography
standard deviation, silhouette roughness and effective roughness length, is
taken from the source grid point. Wind speeds come from the NWP profile at the
target grid point, not the source. The target profile's near-surface shear is
adjusted to match the source's effective roughness length; at and above 300 m,
the target profile is unchanged.

2. Describe the unresolved terrain
----------------------------------

The unresolved-terrain height is calculated at each grid point as:

.. math::

   \Delta h = h_{\mathrm{unsmoothed}} - h_{\mathrm{model,source}}.

This difference describes how much higher or lower the true (e.g. unsmoothed)
terrain at the grid point is than the terrain represented by the source in the
NWP model.

The horizontal scale of the unresolved terrain must also be estimated. The
same terrain-height difference spread across a broad hill will affect the flow
differently from one occurring across a narrow ridge. Following Howard and
Clark (2007), the model-orography standard deviation and silhouette roughness
are combined to estimate a characteristic terrain wavenumber. Large
wavenumbers represent short-scale terrain; small wavenumbers represent broader
terrain features.

The half peak-to-trough amplitude is estimated from the orography standard
deviation by assuming sinusoidal terrain. The inverse length scale is then
constrained to the configured bounds before conversion to a wavenumber:

.. math::

   A = \sqrt{2}\,\sigma,
   \qquad
   k = \pi\,\operatorname{clip}\!\left(
       \frac{r}{\max(A, A_{\min})},
       \frac{1}{\ell_{\max}},
       \frac{1}{\ell_{\min}}
   \right),

where :math:`\sigma` is the sub-grid orography standard deviation, :math:`r` is the
dimensionless silhouette roughness, and :math:`A_{\min}` is a minimum amplitude
that avoids division by very small values. The defaults are :math:`A_{\min}=1` m,
:math:`\ell_{\min}=500` m, and :math:`\ell_{\max}=4000` m. The calculation is masked
where standard deviation is below 2 m or silhouette roughness is negative.

The unresolved-orography height and characteristic wavenumber together describe
the amplitude and horizontal scale of the terrain not represented by the
model.

3. Describe the model wind profile
----------------------------------

The model provides wind speeds at a series of heights above ground level. At
each grid point, a Piecewise Cubic Hermite Interpolating Polynomial (PCHIP) is
fitted through the model wind profile. PCHIP provides a smooth,
shape-preserving representation of the profile, avoiding the overshoots that
can occur with conventional cubic interpolation.

The spline provides a continuous representation of the model wind profile and
is used to evaluate wind speeds at arbitrary heights within the forecast
profile. If target output heights are requested, it interpolates wind speeds
from the model levels onto those heights. It does not extrapolate beyond the
input height range.

4. Calculate a reference wind speed
-----------------------------------

The terrain effect depends on the strength of the wind flowing over it. A
representative background wind is therefore required to scale the terrain
response.

For each grid point, the reference height is calculated from the characteristic
terrain wavenumber of the source:

.. math::

   z_s = \frac{1}{k}.

The grid point's PCHIP spline is evaluated at this height to obtain the
reference wind speed, which is then adjusted for roughness as described in the
next section. Broad terrain features have smaller wavenumbers and therefore larger
reference heights; short-scale terrain features have larger wavenumbers and
lower reference heights. The reference wind represents the model wind at the
height scale associated with the unresolved terrain.

5. Estimate an effective roughness length
-----------------------------------------

The flow-over-terrain calculation requires an estimate of aerodynamic
roughness length, which describes the influence of surface friction on the
near-surface flow.

At each grid point, an effective roughness length is estimated by fitting a
neutral logarithmic wind profile to positive model wind speeds between the
surface and 300 m above ground level:

.. math::

   U(z) = \frac{u_*}{\kappa}\,
          \ln\!\left(\frac{z + z_0}{z_0}\right),

where :math:`U(z)` is wind speed at height :math:`z`, :math:`u_*` is friction velocity,
:math:`\kappa=0.4` is the von Karman constant, and :math:`z_0` is effective roughness
length.

This is different to the legacy system, which needed an explicitly provided
roughness-length ancillary.

The wind profile of the grid point is then adjusted so that its near-surface
shear corresponds to the source's effective roughness length
:math:`z_{0,\mathrm{source}}`, rather than its own :math:`z_{0,\mathrm{native}}`.
With the neutral profile shape normalised to 1 at 300 m,

.. math::

   R(z, z_0) = \frac{\ln(1 + z/z_0)}{\ln(1 + 300/z_0)},
   \qquad
   U_{\mathrm{background}}(z) = U_{\mathrm{PCHIP}}(z)\,
       \frac{R(z, z_{0,\mathrm{source}})}{R(z, z_{0,\mathrm{native}})},

where heights above 300 m are treated as 300 m. Wind speeds at and above 300 m
are therefore unchanged, and the adjustment is the identity when the source is
the grid point itself. The same adjustment is applied to the reference wind
speed, evaluated at :math:`\min(z_s, 300\,\mathrm{m})`.

6. Calculate the terrain effect
--------------------------------

The flow-over-terrain calculation combines unresolved-orography height,
characteristic wavenumber, reference wind speed, effective roughness length,
and target height. Surface friction is represented by an inner-layer response
calculated using modified Bessel functions. The terrain response also decays
with height, with shorter-scale terrain decaying more rapidly.

In the implementation, the terrain-induced perturbation at target height :math:`z`
is:

.. math::

   \Delta U(z) = U(z_s)\,F(z)\,e^{-kz}\,\tanh(k\Delta h),

where :math:`F(z)` is the inner-layer response. The perturbation describes the
expected wind-speed change due to terrain unresolved by the NWP model.

7. Apply the correction
-----------------------

The perturbation is expressed relative to the background wind to produce a
multiplicative correction factor:

.. math::

   f(z) = \operatorname{clip}\!\left(
       \frac{\Delta U(z)}{U_{\mathrm{background}}(z)}, -1, 1
   \right),
   \qquad
   U_{\mathrm{corrected}}(z) =
       U_{\mathrm{background}}(z)\,[1 + f(z)].

The correction factor is therefore between 0 and 2. It exceeds 1 where the
unsmoothed terrain is higher than the source's model terrain and is below 1
where it is lower. Invalid ancillary values receive a neutral
correction factor of 1, while masked target winds remain masked.

Corrected winds are returned on either the original forecast height levels or
user-specified target heights if these are supplied.

Known limitations
=================

The correction factor can reach 0, which sets the corrected wind speed to 0.
This happens when the terrain-induced reduction is as large as the background
wind and the perturbation reaches its lower limit of -1. It is most likely in
light background winds, and at grid points where the model orography is much
higher than the unsmoothed orography, such as valley floors in high, rugged
terrain. Over the UK, this effect is rare and intermittent. The method is
intended for hub height wind applications over the UK, where this has little
impact, but a corrected wind of 0 should be treated with caution in very steep
terrain.

Input Requirements
==================

Wind forecast:

* Height coordinates must be in metres above ground level.
* At least two height levels must lie strictly above 0 m and at or below 300 m for roughness-length fitting.
* Ensemble forecasts are supported; each realization is processed independently.

Orography ancillaries:

* Unsmoothed (e.g. true) orography, in metres.
* Model orography, in metres.
* Sub-grid orography standard deviation, in metres.
* Sub-grid silhouette roughness, dimensionless.

Ancillary inputs must be on the same horizontal grid as the wind forecast. If
the wind forecast has been regridded from its native model grid (e.g. by StaGE),
the ancillary fields should be regridded consistently.