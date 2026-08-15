import numpy as np
from scipy.stats import linregress


class MolecularWeightEstimator:

    def __init__(self):
        self.slope = None
        self.intercept = None

    def fit_ladder(self,
                   ladder_distances,
                   ladder_bp):
        """
        ladder_distances = detected ladder band positions
        ladder_bp = known ladder sizes

        Example:
        [120,180,250,320,410]
        [1500,1000,750,500,250]
        """

        log_bp = np.log10(ladder_bp)

        slope, intercept, _, _, _ = linregress(
            ladder_distances,
            log_bp
        )

        self.slope = slope
        self.intercept = intercept

        return slope, intercept

    def estimate_bp(self,
                    band_distance):

        if self.slope is None:
            raise ValueError(
                "Run fit_ladder() first"
            )

        log_bp = (
            self.slope *
            band_distance +
            self.intercept
        )

        bp = 10 ** log_bp

        return round(bp, 2)

    def estimate_multiple(self,
                          band_distances):

        results = []

        for distance in band_distances:

            results.append(
                self.estimate_bp(distance)
            )

        return results