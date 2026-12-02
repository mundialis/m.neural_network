#!/usr/bin/env python3
"""############################################################################
#
# MODULE:       m.neural_network.apply
# AUTHOR(S):    Victoria-Leandra Brunn
# PURPOSE:      Applies a neural network for semantic segmentation on a
#               untrained data set based on a smp framework and scripts.
# SPDX-FileCopyrightText: (c) 2025 by mundialis GmbH & Co. KG and the
#               GRASS Development Team
# SPDX-License-Identifier: GPL-3.0-or-later.
#
#############################################################################
"""

# %Module
# % description: Applies a neural network for semantic segmentation.
# % keyword: raster
# % keyword: apply
# % keyword: neural network
# % keyword: classification
# % keyword: semantic segmentation
# %end

# %option G_OPT_M_DIR
# % key: data_dir
# % label: Name of the input data directory containing subfolder with unlabled images
# % guisection: Input
# %end

# %option G_OPT_M_DIR
# % key: input_model_path
# % required: yes
# % label: Name of the input model directory
# % guisection: Input
# %end

# %option
# % key: num_classes
# % type: integer
# % required: no
# % answer: 2
# % label: Number of classes for classification (default 2)
# %end

# %option
# % key: output_path
# % type: string
# % required: yes
# % label: Name of the output directory for discrete classification
# %end

# %option
# % key: output_path_prob
# % type: string
# % required: no
# % label: Name of the output directory for class probabilities
# %end

import os
import pathlib

import grass.script as grass

# pylint: disable=C0413
from geo_neural_network.smp_lib.smp_inference import smp_infer


def main():
    """Run inference."""
    # variables
    kwargs = {}
    kwargs["data_dir"] = os.path.join(options["data_dir"], "apply_images")
    kwargs["input_model_path"] = options["input_model_path"]
    if options["num_classes"]:
        kwargs["num_classes"] = int(options["num_classes"])
    output_path = options["output_path"]
    kwargs["output_path"] = output_path
    if not pathlib.Path(output_path).is_dir():
        pathlib.Path(output_path).mkdir(parents=True)
    # optional class probabilities
    output_path_prob = options["output_path_prob"]
    if output_path_prob:
        kwargs["output_path_prob"] = output_path_prob
        if not pathlib.Path(output_path_prob).is_dir():
            pathlib.Path(output_path_prob).mkdir(parents=True)

    grass.message("Applying classification model...")
    smp_infer(**kwargs)

    grass.message(
        f"Applying model completed. Results in {kwargs['output_path']}.",
    )


if __name__ == "__main__":
    options, flags = grass.parser()
    main()
