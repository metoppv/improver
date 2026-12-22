#!/usr/bin/env python
# (C) Crown Copyright, Met Office. All rights reserved.
#
# This file is part of 'IMPROVER' and is released under the BSD 3-Clause license.
# See LICENSE in the root of the repository for full licensing details.
"""Script to calculate orographic correction using splines."""

from improver import cli


@cli.clizefy
@cli.with_output
def process(
    diagnostic: cli.inputcube,
    orography: cli.inputcube,
    new_orography: cli.inputcube,
    *,
    nbhood_radius: int = 7,
    weighted: bool = True,
):
    """Calculate orographic correction using splines.

    Uses the OrographyCorrectionSpline plugin to calculate the expected value of the diagnostic
    at each point in the new orography using a spline fit to the diagnostic data from a specified
    neighbourhood relative to the source orography.

    Args:
        diagnostic (iris.cube.Cube):
            Cube containing the diagnostic data to be corrected.
        orography (iris.cube.Cube):
            Cube containing height of orography above sea level which diagnostic represents.
        new_orography (iris.cube.Cube):
            Cube containing height of orography above sea level at which the diagnostic is to be estimated.
        nbhood_radius (int):
            Radius of the neighbourhood to use for fitting the spline (grid lengths).
        weighted (bool):
            Whether to apply spatial weighting to the spline fit so that nearby points have a higher influence.

    Returns:
        iris.cube.Cube:
            Cube containing the orographically corrected diagnostic data.
    """
    from improver.orographic_adjustment.spline import OrographyCorrectionSpline

    return OrographyCorrectionSpline(nbhood_radius, weighted)(
        diagnostic, orography, new_orography
    )
