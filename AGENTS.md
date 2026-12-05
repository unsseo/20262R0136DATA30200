# Video experiments and submissions

Apply the same algorithm, parameter values, thresholds, and candidate selection and acceptance criteria to all six videos in every experiment and submission candidate.

The shared rule may select different frames, poses, or corrections from each video's input and intermediate results. Do not add video-specific branches, hard-coded frame ranges, manual overrides, or per-video parameters. A submission candidate must come from one shared pipeline configuration, without mixing outputs from separate configurations. Video-specific diagnostics may identify failure cases, but any resulting fix must be evaluated with the same rule across all six videos.
