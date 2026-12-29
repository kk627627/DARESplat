window.BENCHMARK = {
  "protocol": {
    "gpu": "NVIDIA GeForce RTX 4090",
    "seed": 0,
    "iterations": 30000,
    "backwardPasses": 30000,
    "refinementStart": 15001,
    "skipGS": false,
    "timeUnit": "s",
    "psnrUnit": "dB",
    "timing": "Training loop only, with per-iteration CUDA synchronization. Excludes data loading, initialization, warm-up, export and evaluation.",
    "averaging": "Unweighted mean across scenes. Time saved is calculated per scene before averaging. PSNR, SSIM, and LPIPS are scene-level means over held-out views. FPS uses the native renderer."
  },
  "overall": {
    "count": 13,
    "testViews": 378,
    "fastgs": {
      "time": 137.864674,
      "psnr": 27.302409,
      "ssim": 0.817863,
      "lpips": 0.256293,
      "fps": 521.179354,
      "gaussians": 329817.461538,
      "densification": 70.922801,
      "refinement": 66.941874
    },
    "daresplat": {
      "time": 121.179028,
      "psnr": 27.298669,
      "ssim": 0.818261,
      "lpips": 0.256424,
      "fps": 519.042972,
      "gaussians": 330321.769231,
      "densification": 67.220989,
      "refinement": 53.958039
    },
    "savedPct": 12.160375,
    "densificationSavedPct": 5.20362,
    "refinementSavedPct": 19.506128,
    "deltaPSNR": -0.00374,
    "refinementSharePct": 77.814394,
    "faster": 13
  },
  "datasets": {
    "Mip-NeRF 360": {
      "count": 9,
      "testViews": 246,
      "fastgs": {
        "time": 140.57382,
        "psnr": 27.448023,
        "ssim": 0.795435,
        "lpips": 0.263614,
        "fps": 513.539991,
        "gaussians": 373880.888889,
        "densification": 72.260703,
        "refinement": 68.313117
      },
      "daresplat": {
        "time": 123.37062,
        "psnr": 27.443047,
        "ssim": 0.795427,
        "lpips": 0.263454,
        "fps": 511.633863,
        "gaussians": 374807.666667,
        "densification": 67.962682,
        "refinement": 55.407938
      },
      "savedPct": 12.340088,
      "densificationSavedPct": 5.976149,
      "refinementSavedPct": 19.033376,
      "deltaPSNR": -0.004976,
      "refinementSharePct": 75.016155,
      "faster": 9
    },
    "Tanks and Temples": {
      "count": 2,
      "testViews": 70,
      "fastgs": {
        "time": 133.201993,
        "psnr": 24.083917,
        "ssim": 0.838189,
        "lpips": 0.2102,
        "fps": 519.12116,
        "gaussians": 242172,
        "densification": 68.1301,
        "refinement": 65.071893
      },
      "daresplat": {
        "time": 116.472604,
        "psnr": 24.097473,
        "ssim": 0.838403,
        "lpips": 0.210668,
        "fps": 516.678181,
        "gaussians": 242194.5,
        "densification": 65.505052,
        "refinement": 50.967552
      },
      "savedPct": 12.533806,
      "densificationSavedPct": 3.83589,
      "refinementSavedPct": 21.641712,
      "deltaPSNR": 0.013556,
      "refinementSharePct": 84.308763,
      "faster": 2
    },
    "Deep Blending": {
      "count": 2,
      "testViews": 62,
      "fastgs": {
        "time": 130.336201,
        "psnr": 29.86564,
        "ssim": 0.898466,
        "lpips": 0.269441,
        "fps": 557.614682,
        "gaussians": 219177.5,
        "densification": 67.694941,
        "refinement": 62.64126
      },
      "daresplat": {
        "time": 116.02329,
        "psnr": 29.850163,
        "ssim": 0.900875,
        "lpips": 0.270546,
        "fps": 554.748754,
        "gaussians": 218262.5,
        "densification": 65.599306,
        "refinement": 50.423983
      },
      "savedPct": 10.978238,
      "densificationSavedPct": 3.094968,
      "refinementSavedPct": 19.497931,
      "deltaPSNR": -0.015477,
      "refinementSharePct": 85.358432,
      "faster": 2
    }
  },
  "scenes": [
    {
      "id": "bicycle",
      "name": "Bicycle",
      "dataset": "Mip-NeRF 360",
      "testViews": 25,
      "fastgs": {
        "time": 135.55425,
        "psnr": 24.795653,
        "ssim": 0.720613,
        "lpips": 0.300249,
        "fps": 524.620924,
        "gaussians": 480033,
        "densification": 68.365114,
        "refinement": 67.189136
      },
      "daresplat": {
        "time": 117.013786,
        "psnr": 24.801876,
        "ssim": 0.720975,
        "lpips": 0.299706,
        "fps": 527.953678,
        "gaussians": 481992,
        "densification": 64.760051,
        "refinement": 52.253735
      },
      "savedPct": 13.677523,
      "densificationSavedPct": 5.273251,
      "refinementSavedPct": 22.228892,
      "deltaPSNR": 0.006223,
      "pair": {
        "view": 6,
        "width": 1237,
        "height": 822
      }
    },
    {
      "id": "bonsai",
      "name": "Bonsai",
      "dataset": "Mip-NeRF 360",
      "testViews": 37,
      "fastgs": {
        "time": 143.810663,
        "psnr": 32.106569,
        "ssim": 0.935784,
        "lpips": 0.214908,
        "fps": 504.781071,
        "gaussians": 279039,
        "densification": 74.150251,
        "refinement": 69.660412
      },
      "daresplat": {
        "time": 121.801763,
        "psnr": 32.09735,
        "ssim": 0.935989,
        "lpips": 0.214572,
        "fps": 512.526499,
        "gaussians": 279760,
        "densification": 67.445409,
        "refinement": 54.356354
      },
      "savedPct": 15.304081,
      "densificationSavedPct": 9.042238,
      "refinementSavedPct": 21.96952,
      "deltaPSNR": -0.009219,
      "pair": {
        "view": 28,
        "width": 1559,
        "height": 1039
      }
    },
    {
      "id": "counter",
      "name": "Counter",
      "dataset": "Mip-NeRF 360",
      "testViews": 30,
      "fastgs": {
        "time": 136.190661,
        "psnr": 29.081331,
        "ssim": 0.898583,
        "lpips": 0.221675,
        "fps": 507.541446,
        "gaussians": 211092,
        "densification": 70.549126,
        "refinement": 65.641535
      },
      "daresplat": {
        "time": 121.225729,
        "psnr": 29.060214,
        "ssim": 0.898433,
        "lpips": 0.221537,
        "fps": 510.759649,
        "gaussians": 211107,
        "densification": 66.222235,
        "refinement": 55.003494
      },
      "savedPct": 10.988222,
      "densificationSavedPct": 6.133161,
      "refinementSavedPct": 16.206264,
      "deltaPSNR": -0.021117,
      "pair": {
        "view": 10,
        "width": 1558,
        "height": 1038
      }
    },
    {
      "id": "flowers",
      "name": "Flowers",
      "dataset": "Mip-NeRF 360",
      "testViews": 22,
      "fastgs": {
        "time": 138.105403,
        "psnr": 21.287364,
        "ssim": 0.572112,
        "lpips": 0.392374,
        "fps": 516.512231,
        "gaussians": 439983,
        "densification": 70.626414,
        "refinement": 67.478989
      },
      "daresplat": {
        "time": 118.60369,
        "psnr": 21.279017,
        "ssim": 0.572305,
        "lpips": 0.391867,
        "fps": 513.012426,
        "gaussians": 442306,
        "densification": 65.104827,
        "refinement": 53.498863
      },
      "savedPct": 14.120891,
      "densificationSavedPct": 7.81802,
      "refinementSavedPct": 20.717747,
      "deltaPSNR": -0.008347,
      "pair": {
        "view": 10,
        "width": 1256,
        "height": 828
      }
    },
    {
      "id": "garden",
      "name": "Garden",
      "dataset": "Mip-NeRF 360",
      "testViews": 24,
      "fastgs": {
        "time": 147.546121,
        "psnr": 27.166126,
        "ssim": 0.842297,
        "lpips": 0.16085,
        "fps": 488.761634,
        "gaussians": 649759,
        "densification": 75.356799,
        "refinement": 72.189322
      },
      "daresplat": {
        "time": 132.409584,
        "psnr": 27.190166,
        "ssim": 0.842658,
        "lpips": 0.1598,
        "fps": 487.029635,
        "gaussians": 654757,
        "densification": 72.214794,
        "refinement": 60.194791
      },
      "savedPct": 10.258851,
      "densificationSavedPct": 4.169505,
      "refinementSavedPct": 16.615381,
      "deltaPSNR": 0.024041,
      "pair": {
        "view": 0,
        "width": 1297,
        "height": 840
      }
    },
    {
      "id": "kitchen",
      "name": "Kitchen",
      "dataset": "Mip-NeRF 360",
      "testViews": 35,
      "fastgs": {
        "time": 156.257091,
        "psnr": 31.655672,
        "ssim": 0.922234,
        "lpips": 0.137075,
        "fps": 460.761811,
        "gaussians": 388507,
        "densification": 81.984807,
        "refinement": 74.272284
      },
      "daresplat": {
        "time": 147.486801,
        "psnr": 31.669865,
        "ssim": 0.922589,
        "lpips": 0.136805,
        "fps": 459.277066,
        "gaussians": 387911,
        "densification": 78.945321,
        "refinement": 68.541479
      },
      "savedPct": 5.612731,
      "densificationSavedPct": 3.707376,
      "refinementSavedPct": 7.71594,
      "deltaPSNR": 0.014193,
      "pair": {
        "view": 1,
        "width": 1558,
        "height": 1039
      }
    },
    {
      "id": "room",
      "name": "Room",
      "dataset": "Mip-NeRF 360",
      "testViews": 39,
      "fastgs": {
        "time": 138.446313,
        "psnr": 31.660618,
        "ssim": 0.910607,
        "lpips": 0.241413,
        "fps": 536.196182,
        "gaussians": 212788,
        "densification": 71.147147,
        "refinement": 67.299167
      },
      "daresplat": {
        "time": 117.764011,
        "psnr": 31.645164,
        "ssim": 0.910597,
        "lpips": 0.24079,
        "fps": 529.890807,
        "gaussians": 213130,
        "densification": 65.838578,
        "refinement": 51.925433
      },
      "savedPct": 14.938861,
      "densificationSavedPct": 7.461393,
      "refinementSavedPct": 22.843869,
      "deltaPSNR": -0.015453,
      "pair": {
        "view": 2,
        "width": 1557,
        "height": 1038
      }
    },
    {
      "id": "stump",
      "name": "Stump",
      "dataset": "Mip-NeRF 360",
      "testViews": 16,
      "fastgs": {
        "time": 134.79696,
        "psnr": 26.463907,
        "ssim": 0.749779,
        "lpips": 0.284174,
        "fps": 544.768153,
        "gaussians": 343884,
        "densification": 69.104061,
        "refinement": 65.6929
      },
      "daresplat": {
        "time": 114.885631,
        "psnr": 26.470977,
        "ssim": 0.749385,
        "lpips": 0.285182,
        "fps": 543.738197,
        "gaussians": 342199,
        "densification": 64.275622,
        "refinement": 50.610009
      },
      "savedPct": 14.771349,
      "densificationSavedPct": 6.9872,
      "refinementSavedPct": 22.959696,
      "deltaPSNR": 0.00707,
      "pair": {
        "view": 3,
        "width": 1245,
        "height": 825
      }
    },
    {
      "id": "treehill",
      "name": "Treehill",
      "dataset": "Mip-NeRF 360",
      "testViews": 18,
      "fastgs": {
        "time": 134.456918,
        "psnr": 22.814965,
        "ssim": 0.606903,
        "lpips": 0.419804,
        "fps": 537.916463,
        "gaussians": 359843,
        "densification": 69.062608,
        "refinement": 65.39431
      },
      "daresplat": {
        "time": 119.144582,
        "psnr": 22.772793,
        "ssim": 0.605908,
        "lpips": 0.42083,
        "fps": 520.516812,
        "gaussians": 360107,
        "densification": 66.857303,
        "refinement": 52.287279
      },
      "savedPct": 11.388284,
      "densificationSavedPct": 3.193197,
      "refinementSavedPct": 20.043076,
      "deltaPSNR": -0.042172,
      "pair": {
        "view": 6,
        "width": 1267,
        "height": 832
      }
    },
    {
      "id": "train",
      "name": "Train",
      "dataset": "Tanks and Temples",
      "testViews": 38,
      "fastgs": {
        "time": 135.371042,
        "psnr": 22.534794,
        "ssim": 0.804494,
        "lpips": 0.241533,
        "fps": 500.279587,
        "gaussians": 231040,
        "densification": 68.905949,
        "refinement": 66.465093
      },
      "daresplat": {
        "time": 116.275083,
        "psnr": 22.47365,
        "ssim": 0.80419,
        "lpips": 0.242238,
        "fps": 501.078445,
        "gaussians": 231346,
        "densification": 65.227924,
        "refinement": 51.047159
      },
      "savedPct": 14.106384,
      "densificationSavedPct": 5.337747,
      "refinementSavedPct": 23.19704,
      "deltaPSNR": -0.061144,
      "pair": {
        "view": 17,
        "width": 980,
        "height": 545
      }
    },
    {
      "id": "truck",
      "name": "Truck",
      "dataset": "Tanks and Temples",
      "testViews": 32,
      "fastgs": {
        "time": 131.032943,
        "psnr": 25.633041,
        "ssim": 0.871885,
        "lpips": 0.178867,
        "fps": 537.962733,
        "gaussians": 253304,
        "densification": 67.354251,
        "refinement": 63.678693
      },
      "daresplat": {
        "time": 116.670125,
        "psnr": 25.721297,
        "ssim": 0.872616,
        "lpips": 0.179099,
        "fps": 532.277917,
        "gaussians": 253043,
        "densification": 65.78218,
        "refinement": 50.887946
      },
      "savedPct": 10.961227,
      "densificationSavedPct": 2.334034,
      "refinementSavedPct": 20.086385,
      "deltaPSNR": 0.088256,
      "pair": {
        "view": 7,
        "width": 979,
        "height": 546
      }
    },
    {
      "id": "drjohnson",
      "name": "Dr. Johnson",
      "dataset": "Deep Blending",
      "testViews": 33,
      "fastgs": {
        "time": 131.344278,
        "psnr": 29.543631,
        "ssim": 0.897962,
        "lpips": 0.274666,
        "fps": 550.918316,
        "gaussians": 250392,
        "densification": 67.836921,
        "refinement": 63.507357
      },
      "daresplat": {
        "time": 116.365618,
        "psnr": 29.543769,
        "ssim": 0.898056,
        "lpips": 0.274458,
        "fps": 548.708816,
        "gaussians": 251278,
        "densification": 65.499522,
        "refinement": 50.866095
      },
      "savedPct": 11.404121,
      "densificationSavedPct": 3.445614,
      "refinementSavedPct": 19.905193,
      "deltaPSNR": 0.000138,
      "pair": {
        "view": 6,
        "width": 1332,
        "height": 876
      }
    },
    {
      "id": "playroom",
      "name": "Playroom",
      "dataset": "Deep Blending",
      "testViews": 29,
      "fastgs": {
        "time": 129.328124,
        "psnr": 30.18765,
        "ssim": 0.898971,
        "lpips": 0.264217,
        "fps": 564.311049,
        "gaussians": 187963,
        "densification": 67.552961,
        "refinement": 61.775163
      },
      "daresplat": {
        "time": 115.680962,
        "psnr": 30.156558,
        "ssim": 0.903694,
        "lpips": 0.266634,
        "fps": 560.788692,
        "gaussians": 185247,
        "densification": 65.699091,
        "refinement": 49.981871
      },
      "savedPct": 10.552355,
      "densificationSavedPct": 2.744322,
      "refinementSavedPct": 19.090668,
      "deltaPSNR": -0.031092,
      "pair": {
        "view": 11,
        "width": 1264,
        "height": 832
      }
    }
  ]
};
