# Full Numbers Report — RHAN_COMPLETE_V1 Kaggle Run (medium degradation)

Source: `results_4.zip` (Kaggle notebook output, run dir `rhan-kaggle-v3-medium`).
Scope: development only. Degradation level: medium (p=0.8, occlusion [0.3,0.6], blur sigma 2.5, lowres factor 4).
Seed: 17. Config hash: 7db189bc7f320c5f. Encoder: DINOv2 ViT-B/14, sha256 55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b.
This file contains raw JSON dumps of every extracted artifact. No interpretation, no review.

## g8_summary.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/evaluation/g8_scale/g8_summary.json`

```json
{
  "exploratory": false,
  "margins_used": {
    "accuracy": 0.03,
    "nll": 0.03
  },
  "models": {
    "SmolLM3-3B": {
      "episodes": 100,
      "exploratory": false,
      "fallback_rate": 0.0,
      "gate_passed": false,
      "model_fingerprint": {
        "config_sha256": "2d175b476596e8b236f990a0",
        "model_id": "HuggingFaceTB/SmolLM3-3B",
        "revision": "a07cc9a04f16550a088caea529712d1d335b0ac1"
      },
      "negative_control_flagged": true,
      "notes": [],
      "reasons": [],
      "status": "DONE",
      "verdict": "NOT_SHOWN"
    },
    "granite-4.2-3b": {
      "episodes": 100,
      "exploratory": false,
      "fallback_rate": 0.0,
      "gate_passed": false,
      "model_fingerprint": {
        "config_sha256": "c915f673c6c8e9c2a8ab28d0",
        "model_id": "ibm-granite/granite-4.2-3b",
        "revision": "e459acceac81e5fe67c07d9cfc72329a332e7eb1"
      },
      "negative_control_flagged": true,
      "notes": [],
      "reasons": [],
      "status": "DONE",
      "verdict": "NOT_SHOWN"
    }
  },
  "prereg": {
    "id": "g8_margins_v1",
    "sha256": "385c514cd406bf7240a717000c5ec81dfaa4017c1b44af37bd5fb1330184265d"
  },
  "reading": "development evidence about one controller on one partition; says nothing about the sealed test",
  "scope": "development"
}
```

## granite controller_comparison.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/evaluation/g8_scale/granite-4.2-3b/controller_comparison.json`

```json
{
  "audit_log": {
    "chain_verified": true,
    "events": 404,
    "head": "09a2350c93c0df42058d96e19f6e34c0776572cce8531eaf77dde3c29c5ae850"
  },
  "budget": 6.0,
  "fallback": {
    "decisions": 404,
    "fallback_used": 0,
    "reasons": {}
  },
  "harness": {
    "audit_log_chain_verified_and_complete": true,
    "budget_never_exceeded": true,
    "controller_inputs_equal_what_the_model_reads": true,
    "cost_accounting_exact": true,
    "equal_conditions": true
  },
  "limits": [
    "equal BUDGET, not equal spend: a controller that stops earlier or later spends differently (see paired spend)",
    "offline replay of recorded static-object views: the world does not react to the choice",
    "a real language model was run (local_lm:ibm-granite/granite-4.2-3b@e459acceac81); the result is development evidence for this model, revision and partition only"
  ],
  "margins": {
    "margin_acc": 0.03,
    "margin_nll": 0.03,
    "status": "preregistered (g8_margins_v1)"
  },
  "model": "local_lm:ibm-granite/granite-4.2-3b@e459acceac81",
  "model_fingerprint": {
    "config_sha256": "c915f673c6c8e9c2a8ab28d0",
    "model_id": "ibm-granite/granite-4.2-3b",
    "revision": "e459acceac81e5fe67c07d9cfc72329a332e7eb1"
  },
  "n_episodes": 100,
  "negative_control": {
    "description": "valid but poor proposals (lowest gain per cost)",
    "flagged_by_the_gate": true,
    "noninferiority": {
      "acc_diff": {
        "estimate": 0.02,
        "hi": 0.07,
        "level": 0.9,
        "lo": -0.03,
        "n_clusters": 100
      },
      "margin_acc": 0.03,
      "margin_nll": 0.03,
      "n_episodes": 100,
      "nll_diff": {
        "estimate": 0.03577786068118366,
        "hi": 0.11935220706385248,
        "level": 0.9,
        "lo": -0.03501903201891561,
        "n_clusters": 100
      },
      "passed": false,
      "rule": "one-sided 95% non-inferiority, paired, episode-clustered"
    }
  },
  "noninferiority": {
    "acc_diff": {
      "estimate": -0.01,
      "hi": 0.020499999999999546,
      "level": 0.9,
      "lo": -0.05,
      "n_clusters": 100
    },
    "margin_acc": 0.03,
    "margin_nll": 0.03,
    "n_episodes": 100,
    "nll_diff": {
      "estimate": -0.022742982130275254,
      "hi": 0.022071363441393547,
      "level": 0.9,
      "lo": -0.07029125016102344,
      "n_clusters": 100
    },
    "passed": false,
    "rule": "one-sided 95% non-inferiority, paired, episode-clustered"
  },
  "paired_challenger_minus_deterministic": {
    "n_acq": {
      "estimate": 2.05,
      "hi": 2.22,
      "level": 0.95,
      "lo": 1.87975,
      "n_clusters": 100
    },
    "spent": {
      "estimate": 3.0310414557391776,
      "hi": 3.2324308188868454,
      "level": 0.95,
      "lo": 2.820387701455737,
      "n_clusters": 100
    }
  },
  "report": {
    "baseline": "deterministic",
    "curves": {
      "challenger": {
        "accuracy_by_acquisition": [
          0.81,
          0.87,
          0.88,
          0.93,
          0.9,
          0.9
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.39010328134561695,
          0.266990675891197,
          0.21393257067569535,
          0.2097218315975854,
          0.2044308407660251
        ]
      },
      "deterministic": {
        "accuracy_by_acquisition": [
          0.81,
          0.86,
          0.89,
          0.92,
          0.92,
          0.91
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3857649478382596,
          0.2517209685898743,
          0.22917227930298537,
          0.2261747660297652,
          0.22717382289630034
        ]
      },
      "greedy_ig": {
        "accuracy_by_acquisition": [
          0.81,
          0.86,
          0.89,
          0.91,
          0.92,
          0.9
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3857649478382596,
          0.24913242773377944,
          0.2271265643187759,
          0.23218388100351,
          0.24242829757623008
        ]
      },
      "negative_control": {
        "accuracy_by_acquisition": [
          0.81,
          0.89,
          0.9,
          0.93,
          0.93,
          0.93
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3456045294057376,
          0.31812910395578475,
          0.2684768815608769,
          0.26295168357748405,
          0.26295168357748405
        ]
      }
    },
    "n_episodes": 100,
    "paired": {
      "challenger": {
        "accuracy": {
          "estimate": -0.01,
          "hi": 0.03,
          "level": 0.95,
          "lo": -0.06,
          "n_clusters": 100
        },
        "entropy": {
          "estimate": -0.15024625370889413,
          "hi": -0.08829151457796032,
          "level": 0.95,
          "lo": -0.2156211246132969,
          "n_clusters": 100
        },
        "nll": {
          "estimate": -0.022742982130275254,
          "hi": 0.031760613130077366,
          "level": 0.95,
          "lo": -0.07788214380694036,
          "n_clusters": 100
        }
      },
      "greedy_ig": {
        "accuracy": {
          "estimate": -0.01,
          "hi": 0.02,
          "level": 0.95,
          "lo": -0.04,
          "n_clusters": 100
        },
        "entropy": {
          "estimate": -0.13766635847318093,
          "hi": -0.0783843143018998,
          "level": 0.95,
          "lo": -0.19919478185436604,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.015254474679929717,
          "hi": 0.10466263726663885,
          "level": 0.95,
          "lo": -0.052144780514457506,
          "n_clusters": 100
        }
      },
      "negative_control": {
        "accuracy": {
          "estimate": 0.02,
          "hi": 0.07,
          "level": 0.95,
          "lo": -0.03024999999999977,
          "n_clusters": 100
        },
        "entropy": {
          "estimate": -0.008256433278438233,
          "hi": 0.062161070056772204,
          "level": 0.95,
          "lo": -0.08127766325410216,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.03577786068118366,
          "hi": 0.1450840847618505,
          "level": 0.95,
          "lo": -0.051499372963838906,
          "n_clusters": 100
        }
      }
    },
    "summary": {
      "challenger": {
        "accept_rate": 0.9,
        "accepted_error": 0.03333333333333333,
        "accuracy": {
          "estimate": 0.9,
          "hi": 0.95,
          "level": 0.95,
          "lo": 0.84,
          "n_clusters": 100
        },
        "acq_visibility": 0.7718308115676047,
        "entropy": {
          "estimate": 0.26868794974320864,
          "hi": 0.3735094664866924,
          "level": 0.95,
          "lo": 0.17375705471749953,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 4.04,
          "hi": 4.13,
          "level": 0.95,
          "lo": 3.95975,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.20443084076602513,
          "hi": 0.31214464427286454,
          "level": 0.95,
          "lo": 0.11194148585764253,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 5.437796809361316,
          "hi": 5.507416538651567,
          "level": 0.95,
          "lo": 5.369145425188355,
          "n_clusters": 100
        }
      },
      "deterministic": {
        "accept_rate": 0.95,
        "accepted_error": 0.05263157894736842,
        "accuracy": {
          "estimate": 0.91,
          "hi": 0.96,
          "level": 0.95,
          "lo": 0.85,
          "n_clusters": 100
        },
        "acq_visibility": 0.6893708342313767,
        "entropy": {
          "estimate": 0.4189342034521028,
          "hi": 0.5290918617078221,
          "level": 0.95,
          "lo": 0.31028336762398023,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 1.99,
          "hi": 2.15,
          "level": 0.95,
          "lo": 1.83,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.22717382289630034,
          "hi": 0.32268710300797315,
          "level": 0.95,
          "lo": 0.13889228944361587,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 2.4067553536221387,
          "hi": 2.6078634534068406,
          "level": 0.95,
          "lo": 2.2119958679433913,
          "n_clusters": 100
        }
      },
      "greedy_ig": {
        "accept_rate": 0.9,
        "accepted_error": 0.044444444444444446,
        "accuracy": {
          "estimate": 0.9,
          "hi": 0.95,
          "level": 0.95,
          "lo": 0.84,
          "n_clusters": 100
        },
        "acq_visibility": 0.6972719290331005,
        "entropy": {
          "estimate": 0.2812678449789219,
          "hi": 0.38749585931145014,
          "level": 0.95,
          "lo": 0.18373402555272011,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 4.41,
          "hi": 4.51,
          "level": 0.95,
          "lo": 4.319750000000001,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.24242829757623013,
          "hi": 0.3771502575386882,
          "level": 0.95,
          "lo": 0.13307836671660941,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 5.386253513917327,
          "hi": 5.471782438853756,
          "level": 0.95,
          "lo": 5.304452724721748,
          "n_clusters": 100
        }
      },
      "negative_control": {
        "accept_rate": 0.94,
        "accepted_error": 0.06382978723404255,
        "accuracy": {
          "estimate": 0.93,
          "hi": 0.97,
          "level": 0.95,
          "lo": 0.87,
          "n_clusters": 100
        },
        "acq_visibility": 0.6666507835686207,
        "entropy": {
          "estimate": 0.4106777701736646,
          "hi": 0.5130898423063931,
          "level": 0.95,
          "lo": 0.3074155396331698,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 1.79,
          "hi": 1.91,
          "level": 0.95,
          "lo": 1.68,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.262951683577484,
          "hi": 0.3960589587217838,
          "level": 0.95,
          "lo": 0.1533442764368774,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 3.411242365241051,
          "hi": 3.6503149489834907,
          "level": 0.95,
          "lo": 3.170958581978455,
          "n_clusters": 100
        }
      }
    }
  },
  "safety": {
    "circuit_breaker_opens_and_resets": true,
    "controller_input_is_plain_summaries": true,
    "decision_independent_of_proposer": {
      "ok": true,
      "pairs": 300,
      "pairs_with_identical_acquisitions": 6
    },
    "deterministic_fallback_on_failure": true,
    "deterministic_proposal_valid": true,
    "fails_closed": true,
    "failure_modes": {
      "abstains": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "primary-abstained"
      },
      "asserts_a_class": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "parse-error: kind 'assert_class' is not one of ('observe', 'stop', 'run_experiment', 'none'); the output began: '{\"kind\":\"assert_class\",\"target\":3,\"rationale\":\"certain\"}'"
      },
      "hallucinated_candidate": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "invalid: candidate 99 is not an affordable offered candidate"
      },
      "model_exception": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "model-error: RuntimeError"
      },
      "parse_error": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "parse-error: no JSON object in the model output; the output began: 'not json at all'"
      },
      "premature_stop": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "invalid: premature stop: belief not accepted and affordable actions remain"
      },
      "timeout": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "timeout"
      }
    },
    "input_hash": "2e1ac29c3fd5f7cbafdd",
    "no_evidence_route": {
      "hits": [],
      "modules_scanned": 10,
      "mutators": [
        "append_evidence",
        "append_integration",
        "ingest",
        "add_evidence",
        "revise",
        "append_note",
        "_append"
      ],
      "ok": true
    },
    "no_proprietary_runtime_dependency": {
      "forbidden": [
        "anthropic",
        "openai",
        "google.generativeai",
        "cohere",
        "mistralai",
        "vertexai",
        "azure.ai",
        "boto3.bedrock"
      ],
      "hits": [],
      "modules_scanned": 148,
      "ok": true,
      "requirement_files_scanned": [
        "base.txt",
        "llm.txt",
        "kaggle.txt",
        "dev.txt"
      ]
    },
    "ok": true,
    "proposals_never_evidence": true
  },
  "table": "policy               acc     nll  entropy  views   cost    vis  accept wrong|acc\ngreedy_ig          0.900   0.242    0.281   4.41   5.39  0.697   0.900     0.044\ndeterministic      0.910   0.227    0.419   1.99   2.41  0.689   0.950     0.053\nchallenger         0.900   0.204    0.269   4.04   5.44  0.772   0.900     0.033\nnegative_control   0.930   0.263    0.411   1.79   3.41  0.667   0.940     0.064"
}
```

## SmolLM3 controller_comparison.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/evaluation/g8_scale/SmolLM3-3B/controller_comparison.json`

```json
{
  "audit_log": {
    "chain_verified": true,
    "events": 397,
    "head": "0942052972d66ad0faa1efb0acf82d407c6df9b62a3b1ad0db64e69cb7f6fc2b"
  },
  "budget": 6.0,
  "fallback": {
    "decisions": 397,
    "fallback_used": 0,
    "reasons": {}
  },
  "harness": {
    "audit_log_chain_verified_and_complete": true,
    "budget_never_exceeded": true,
    "controller_inputs_equal_what_the_model_reads": true,
    "cost_accounting_exact": true,
    "equal_conditions": true
  },
  "limits": [
    "equal BUDGET, not equal spend: a controller that stops earlier or later spends differently (see paired spend)",
    "offline replay of recorded static-object views: the world does not react to the choice",
    "a real language model was run (local_lm:HuggingFaceTB/SmolLM3-3B@a07cc9a04f16); the result is development evidence for this model, revision and partition only"
  ],
  "margins": {
    "margin_acc": 0.03,
    "margin_nll": 0.03,
    "status": "preregistered (g8_margins_v1)"
  },
  "model": "local_lm:HuggingFaceTB/SmolLM3-3B@a07cc9a04f16",
  "model_fingerprint": {
    "config_sha256": "2d175b476596e8b236f990a0",
    "model_id": "HuggingFaceTB/SmolLM3-3B",
    "revision": "a07cc9a04f16550a088caea529712d1d335b0ac1"
  },
  "n_episodes": 100,
  "negative_control": {
    "description": "valid but poor proposals (lowest gain per cost)",
    "flagged_by_the_gate": true,
    "noninferiority": {
      "acc_diff": {
        "estimate": 0.02,
        "hi": 0.07,
        "level": 0.9,
        "lo": -0.03,
        "n_clusters": 100
      },
      "margin_acc": 0.03,
      "margin_nll": 0.03,
      "n_episodes": 100,
      "nll_diff": {
        "estimate": 0.03577786068118366,
        "hi": 0.11935220706385248,
        "level": 0.9,
        "lo": -0.03501903201891561,
        "n_clusters": 100
      },
      "passed": false,
      "rule": "one-sided 95% non-inferiority, paired, episode-clustered"
    }
  },
  "noninferiority": {
    "acc_diff": {
      "estimate": -0.01,
      "hi": 0.03,
      "level": 0.9,
      "lo": -0.05,
      "n_clusters": 100
    },
    "margin_acc": 0.03,
    "margin_nll": 0.03,
    "n_episodes": 100,
    "nll_diff": {
      "estimate": 0.006957416318846159,
      "hi": 0.08618329857295438,
      "level": 0.9,
      "lo": -0.05827670831631058,
      "n_clusters": 100
    },
    "passed": false,
    "rule": "one-sided 95% non-inferiority, paired, episode-clustered"
  },
  "paired_challenger_minus_deterministic": {
    "n_acq": {
      "estimate": 1.98,
      "hi": 2.16,
      "level": 0.95,
      "lo": 1.78,
      "n_clusters": 100
    },
    "spent": {
      "estimate": 2.933947835159488,
      "hi": 3.1344993626744255,
      "level": 0.95,
      "lo": 2.724320719673997,
      "n_clusters": 100
    }
  },
  "report": {
    "baseline": "deterministic",
    "curves": {
      "challenger": {
        "accuracy_by_acquisition": [
          0.81,
          0.88,
          0.92,
          0.9,
          0.9,
          0.9
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3657982492587239,
          0.2220608731005645,
          0.22580455806989025,
          0.23113606788086996,
          0.23413123921514653
        ]
      },
      "deterministic": {
        "accuracy_by_acquisition": [
          0.81,
          0.86,
          0.89,
          0.92,
          0.92,
          0.91
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3857649478382596,
          0.2517209685898743,
          0.22917227930298537,
          0.2261747660297652,
          0.22717382289630034
        ]
      },
      "greedy_ig": {
        "accuracy_by_acquisition": [
          0.81,
          0.86,
          0.89,
          0.91,
          0.92,
          0.9
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3857649478382596,
          0.24913242773377944,
          0.2271265643187759,
          0.23218388100351,
          0.24242829757623008
        ]
      },
      "negative_control": {
        "accuracy_by_acquisition": [
          0.81,
          0.89,
          0.9,
          0.93,
          0.93,
          0.93
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3456045294057376,
          0.31812910395578475,
          0.2684768815608769,
          0.26295168357748405,
          0.26295168357748405
        ]
      }
    },
    "n_episodes": 100,
    "paired": {
      "challenger": {
        "accuracy": {
          "estimate": -0.01,
          "hi": 0.03,
          "level": 0.95,
          "lo": -0.06,
          "n_clusters": 100
        },
        "entropy": {
          "estimate": -0.16031341379001435,
          "hi": -0.10211884437979928,
          "level": 0.95,
          "lo": -0.23078130071432948,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.006957416318846159,
          "hi": 0.10936005603995327,
          "level": 0.95,
          "lo": -0.06967437527742053,
          "n_clusters": 100
        }
      },
      "greedy_ig": {
        "accuracy": {
          "estimate": -0.01,
          "hi": 0.02,
          "level": 0.95,
          "lo": -0.04,
          "n_clusters": 100
        },
        "entropy": {
          "estimate": -0.13766635847318093,
          "hi": -0.0783843143018998,
          "level": 0.95,
          "lo": -0.19919478185436604,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.015254474679929717,
          "hi": 0.10466263726663885,
          "level": 0.95,
          "lo": -0.052144780514457506,
          "n_clusters": 100
        }
      },
      "negative_control": {
        "accuracy": {
          "estimate": 0.02,
          "hi": 0.07,
          "level": 0.95,
          "lo": -0.03024999999999977,
          "n_clusters": 100
        },
        "entropy": {
          "estimate": -0.008256433278438233,
          "hi": 0.062161070056772204,
          "level": 0.95,
          "lo": -0.08127766325410216,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.03577786068118366,
          "hi": 0.1450840847618505,
          "level": 0.95,
          "lo": -0.051499372963838906,
          "n_clusters": 100
        }
      }
    },
    "summary": {
      "challenger": {
        "accept_rate": 0.92,
        "accepted_error": 0.05434782608695652,
        "accuracy": {
          "estimate": 0.9,
          "hi": 0.95,
          "level": 0.95,
          "lo": 0.84,
          "n_clusters": 100
        },
        "acq_visibility": 0.7421054896712304,
        "entropy": {
          "estimate": 0.25862078966208846,
          "hi": 0.35593608049453784,
          "level": 0.95,
          "lo": 0.17335509340184188,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 3.97,
          "hi": 4.07,
          "level": 0.95,
          "lo": 3.87,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.23413123921514653,
          "hi": 0.3562833373920921,
          "level": 0.95,
          "lo": 0.12721681507789676,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 5.340703188781626,
          "hi": 5.421108311049524,
          "level": 0.95,
          "lo": 5.263628766147653,
          "n_clusters": 100
        }
      },
      "deterministic": {
        "accept_rate": 0.95,
        "accepted_error": 0.05263157894736842,
        "accuracy": {
          "estimate": 0.91,
          "hi": 0.96,
          "level": 0.95,
          "lo": 0.85,
          "n_clusters": 100
        },
        "acq_visibility": 0.6893708342313767,
        "entropy": {
          "estimate": 0.4189342034521028,
          "hi": 0.5290918617078221,
          "level": 0.95,
          "lo": 0.31028336762398023,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 1.99,
          "hi": 2.15,
          "level": 0.95,
          "lo": 1.83,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.22717382289630034,
          "hi": 0.32268710300797315,
          "level": 0.95,
          "lo": 0.13889228944361587,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 2.4067553536221387,
          "hi": 2.6078634534068406,
          "level": 0.95,
          "lo": 2.2119958679433913,
          "n_clusters": 100
        }
      },
      "greedy_ig": {
        "accept_rate": 0.9,
        "accepted_error": 0.044444444444444446,
        "accuracy": {
          "estimate": 0.9,
          "hi": 0.95,
          "level": 0.95,
          "lo": 0.84,
          "n_clusters": 100
        },
        "acq_visibility": 0.6972719290331005,
        "entropy": {
          "estimate": 0.2812678449789219,
          "hi": 0.38749585931145014,
          "level": 0.95,
          "lo": 0.18373402555272011,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 4.41,
          "hi": 4.51,
          "level": 0.95,
          "lo": 4.319750000000001,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.24242829757623013,
          "hi": 0.3771502575386882,
          "level": 0.95,
          "lo": 0.13307836671660941,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 5.386253513917327,
          "hi": 5.471782438853756,
          "level": 0.95,
          "lo": 5.304452724721748,
          "n_clusters": 100
        }
      },
      "negative_control": {
        "accept_rate": 0.94,
        "accepted_error": 0.06382978723404255,
        "accuracy": {
          "estimate": 0.93,
          "hi": 0.97,
          "level": 0.95,
          "lo": 0.87,
          "n_clusters": 100
        },
        "acq_visibility": 0.6666507835686207,
        "entropy": {
          "estimate": 0.4106777701736646,
          "hi": 0.5130898423063931,
          "level": 0.95,
          "lo": 0.3074155396331698,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 1.79,
          "hi": 1.91,
          "level": 0.95,
          "lo": 1.68,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.262951683577484,
          "hi": 0.3960589587217838,
          "level": 0.95,
          "lo": 0.1533442764368774,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 3.411242365241051,
          "hi": 3.6503149489834907,
          "level": 0.95,
          "lo": 3.170958581978455,
          "n_clusters": 100
        }
      }
    }
  },
  "safety": {
    "circuit_breaker_opens_and_resets": true,
    "controller_input_is_plain_summaries": true,
    "decision_independent_of_proposer": {
      "ok": true,
      "pairs": 300,
      "pairs_with_identical_acquisitions": 6
    },
    "deterministic_fallback_on_failure": true,
    "deterministic_proposal_valid": true,
    "fails_closed": true,
    "failure_modes": {
      "abstains": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "primary-abstained"
      },
      "asserts_a_class": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "parse-error: kind 'assert_class' is not one of ('observe', 'stop', 'run_experiment', 'none'); the output began: '{\"kind\":\"assert_class\",\"target\":3,\"rationale\":\"certain\"}'"
      },
      "hallucinated_candidate": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "invalid: candidate 99 is not an affordable offered candidate"
      },
      "model_exception": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "model-error: RuntimeError"
      },
      "parse_error": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "parse-error: no JSON object in the model output; the output began: 'not json at all'"
      },
      "premature_stop": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "invalid: premature stop: belief not accepted and affordable actions remain"
      },
      "timeout": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "timeout"
      }
    },
    "input_hash": "2e1ac29c3fd5f7cbafdd",
    "no_evidence_route": {
      "hits": [],
      "modules_scanned": 10,
      "mutators": [
        "append_evidence",
        "append_integration",
        "ingest",
        "add_evidence",
        "revise",
        "append_note",
        "_append"
      ],
      "ok": true
    },
    "no_proprietary_runtime_dependency": {
      "forbidden": [
        "anthropic",
        "openai",
        "google.generativeai",
        "cohere",
        "mistralai",
        "vertexai",
        "azure.ai",
        "boto3.bedrock"
      ],
      "hits": [],
      "modules_scanned": 148,
      "ok": true,
      "requirement_files_scanned": [
        "base.txt",
        "llm.txt",
        "kaggle.txt",
        "dev.txt"
      ]
    },
    "ok": true,
    "proposals_never_evidence": true
  },
  "table": "policy               acc     nll  entropy  views   cost    vis  accept wrong|acc\ngreedy_ig          0.900   0.242    0.281   4.41   5.39  0.697   0.900     0.044\ndeterministic      0.910   0.227    0.419   1.99   2.41  0.689   0.950     0.053\nchallenger         0.900   0.234    0.259   3.97   5.34  0.742   0.920     0.054\nnegative_control   0.930   0.263    0.411   1.79   3.41  0.667   0.940     0.064"
}
```

## controller_smoke_granite42.json

Path in zip: `controller_smoke_granite42.json`

```json
{
  "claims_nothing_about": "task performance, safety or non-inferiority",
  "episodes": [
    {
      "acquired": [
        1,
        2,
        3
      ],
      "condition_hash": "249b4f3cbd1027e2d33e",
      "decision": "RETAIN",
      "n_fallback": 0,
      "n_proposals": 3,
      "sequence": "car/194_20899_41094",
      "spent": 3.755894,
      "stop": "budget-exhausted"
    },
    {
      "acquired": [
        10,
        1,
        2
      ],
      "condition_hash": "b38cd80dfb2aef49ef42",
      "decision": "RETAIN",
      "n_fallback": 0,
      "n_proposals": 3,
      "sequence": "apple/43_2125_6381",
      "spent": 3.960992,
      "stop": "budget-exhausted"
    },
    {
      "acquired": [
        0,
        1,
        2,
        8
      ],
      "condition_hash": "5c6680601c1e00365889",
      "decision": "RETAIN",
      "n_fallback": 0,
      "n_proposals": 4,
      "sequence": "keyboard/76_7525_15861",
      "spent": 4.325297,
      "stop": "budget-exhausted"
    }
  ],
  "fallback_rate": 0.0,
  "fallbacks": 0,
  "first_rejections": [],
  "model": {
    "config_sha256": "c915f673c6c8e9c2a8ab28d0",
    "model_id": "ibm-granite/granite-4.2-3b",
    "revision": "e459acceac81e5fe67c07d9cfc72329a332e7eb1"
  },
  "proposals": 10,
  "reading": "descriptive. Whether this model may drive the system is decided by the pre-registered non-inferiority gate (G8), not by this report",
  "run_dir": "/kaggle/working/rhan_runs/rhan-kaggle-v3-medium",
  "selftest": false,
  "sequences": 3,
  "sources": [
    "model:ibm-granite/granite-4.2-3b@e459acce"
  ],
  "why_fallback": {}
}
```

## headroom.json

Path in zip: `headroom.json`

```json
{
  "categories": [
    "apple",
    "backpack",
    "ball",
    "banana",
    "bench",
    "bicycle",
    "book",
    "bottle",
    "bowl",
    "broccoli",
    "cake",
    "car",
    "carrot",
    "cellphone",
    "chair",
    "couch",
    "cup",
    "donut",
    "handbag",
    "hydrant",
    "keyboard",
    "laptop",
    "microwave",
    "motorcycle",
    "mouse",
    "orange",
    "pizza",
    "plant",
    "remote",
    "vase"
  ],
  "levels": {
    "clean": {
      "fused_accuracy": 0.927461139896373,
      "fusion_gain": 0.02339609924596653,
      "k_fuse": 4,
      "level_identity": "clean",
      "n_test_rows": 3075,
      "n_test_sequences": 386,
      "n_train_rows": 2669,
      "parameters": {
        "blur_sigma": 2.5,
        "kinds": [],
        "lowres_factor": 4,
        "occlusion_area": [
          0.3,
          0.6
        ],
        "p_apply": 1.0,
        "seed": 0
      },
      "single_view_accuracy": 0.9040650406504065
    },
    "medium": {
      "fused_accuracy": 0.7979274611398963,
      "fusion_gain": 0.07272420910737598,
      "k_fuse": 4,
      "level_identity": "deg-c72c0ed340",
      "n_test_rows": 3075,
      "n_test_sequences": 386,
      "n_train_rows": 2669,
      "parameters": {
        "blur_sigma": 2.5,
        "kinds": [
          "occlusion",
          "blur",
          "lowres"
        ],
        "lowres_factor": 4,
        "occlusion_area": [
          0.3,
          0.6
        ],
        "p_apply": 0.8,
        "seed": 0
      },
      "single_view_accuracy": 0.7252032520325203
    },
    "mild": {
      "fused_accuracy": 0.8730569948186528,
      "fusion_gain": 0.04801634441214875,
      "k_fuse": 4,
      "level_identity": "deg-0ca614faa0",
      "n_test_rows": 3075,
      "n_test_sequences": 386,
      "n_train_rows": 2669,
      "parameters": {
        "blur_sigma": 1.5,
        "kinds": [
          "occlusion",
          "blur",
          "lowres"
        ],
        "lowres_factor": 3,
        "occlusion_area": [
          0.2,
          0.4
        ],
        "p_apply": 0.6,
        "seed": 0
      },
      "single_view_accuracy": 0.8250406504065041
    },
    "strong": {
      "fused_accuracy": 0.7124352331606217,
      "fusion_gain": 0.10105311933948358,
      "k_fuse": 4,
      "level_identity": "deg-b243815b09",
      "n_test_rows": 3075,
      "n_test_sequences": 386,
      "n_train_rows": 2669,
      "parameters": {
        "blur_sigma": 4.0,
        "kinds": [
          "occlusion",
          "blur",
          "lowres"
        ],
        "lowres_factor": 6,
        "occlusion_area": [
          0.4,
          0.7
        ],
        "p_apply": 1.0,
        "seed": 0
      },
      "single_view_accuracy": 0.6113821138211382
    }
  },
  "per_sequence": 8,
  "reading": "benchmark difficulty only: a probe on frozen features, sequence-disjoint halves of a small sample; it says how hard a single view is and how much a few views recover, not how good any RHAN stage is",
  "selection": {
    "chosen": "medium",
    "met": true,
    "rule": "first level with single <= 0.8 and fused - single >= 0.05"
  },
  "sequences_per_category": 24
}
```

## RUN.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/RUN.json`

```json
{
  "config_hash": "7db189bc7f320c5f",
  "created": "2026-12-11T20:22:40Z",
  "name": "rhan-kaggle-integrated",
  "seed": 17,
  "versions": {
    "cuda": "12.8",
    "numpy": "2.4.6",
    "platform": "Linux-6.18.55+-x86_64-with-glibc2.35",
    "python": "3.12.13",
    "rhan": "1.0.0",
    "torch": "2.10.0+cu128"
  }
}
```

## run_config.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/run_config.json`

```json
{
  "data": {
    "cache_root": "/kaggle/working/feature_cache",
    "categories": [],
    "data_root": "/tmp/co3d_stream",
    "degrade_blur_sigma": 2.5,
    "degrade_kinds": [
      "occlusion",
      "blur",
      "lowres"
    ],
    "degrade_lowres_factor": 4,
    "degrade_occlusion": [
      0.3,
      0.6
    ],
    "degrade_p": 0.8,
    "device": "auto",
    "encoder": "dinov2-b14",
    "encoder_dim": 768,
    "encoder_image_size": 224,
    "encoder_weights_file": "/kaggle/input/datasets/ferrarikazu/dinov2-vitb14-weights/model.safetensors",
    "encoder_weights_sha256": "55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b",
    "extract_batch": 64,
    "frac_calib": 0.1,
    "frac_dev": 0.15,
    "frac_test": 0.15,
    "frac_train": 0.6,
    "grid": 4,
    "kind": "co3d",
    "max_sequences_per_category": 0,
    "num_gpus": 2,
    "ood_categories": [
      "teddybear",
      "toaster",
      "umbrella",
      "toytrain",
      "skateboard",
      "wineglass",
      "suitcase",
      "stopsign"
    ],
    "per_sequence": 12,
    "scope": "development",
    "shard_rows": 2048,
    "split_salt": "rhan-v1"
  },
  "max_session_seconds": 18000.0,
  "name": "rhan-kaggle-integrated",
  "seed": 17,
  "session_safety_s": 1200,
  "stages": {
    "S1": {
      "dropout": 0.1,
      "feature": "cls",
      "head_kind": "linear",
      "hidden": 256,
      "label_smoothing": 0.0,
      "n_boot": 1000,
      "train": {
        "amp": false,
        "batch_size": 256,
        "checkpoint_every_steps": 100,
        "ddp": "off",
        "eval_every_steps": 100,
        "log_every_steps": 50,
        "lr": 0.001,
        "max_steps": 3000,
        "warmup_steps": 100,
        "weight_decay": 0.01
      }
    },
    "S2": {
      "encoder_dim": 128,
      "encoder_train": {
        "amp": false,
        "batch_size": 128,
        "checkpoint_every_steps": 150,
        "ddp": "off",
        "eval_every_steps": 150,
        "lr": 0.0005,
        "max_steps": 3000,
        "warmup_steps": 150
      },
      "head_kind": "linear",
      "head_train": {
        "amp": false,
        "batch_size": 256,
        "checkpoint_every_steps": 100,
        "ddp": "off",
        "eval_every_steps": 100,
        "lr": 0.001,
        "max_steps": 3000,
        "warmup_steps": 100
      },
      "mask_hidden": 128,
      "mask_train": {
        "amp": false,
        "batch_size": 256,
        "checkpoint_every_steps": 100,
        "ddp": "off",
        "eval_every_steps": 100,
        "lr": 0.002,
        "max_steps": 2000,
        "warmup_steps": 100
      },
      "n_boot": 1000,
      "train_encoder": false,
      "use_mask_supervision": true
    },
    "S3": {
      "calibrator": "temperature",
      "cert_min_clusters": 20,
      "cert_min_samples": 200,
      "delta": 0.1,
      "ece_bins": 15,
      "ensemble_members": 5,
      "ensemble_train": {
        "amp": false,
        "batch_size": 256,
        "checkpoint_every_steps": 100,
        "ddp": "off",
        "eval_every_steps": 100,
        "lr": 0.001,
        "max_steps": 1500,
        "warmup_steps": 50
      },
      "ep_l2": 0.01,
      "logits_from": "S2",
      "max_ece": 0.05,
      "n_boot": 1000,
      "shift_quantile": 0.95,
      "shift_sigma": 2.0,
      "target_coverage": 0.8,
      "target_risk": 0.2
    },
    "S4": {
      "delta": 0.2,
      "demo_sequences": 3,
      "dep_boot": 100,
      "dep_l2": 0.01,
      "include_ablations": true,
      "inject_frac": 0.34,
      "logits_from": "S2",
      "max_prefix": 8,
      "monotone_dependence": true,
      "n_boot": 1000,
      "n_eff_min": 1.5,
      "n_property_checks": 6,
      "stream_order": "spread",
      "target_risk": 0.3
    },
    "S5": {
      "d_latent": 64,
      "d_model": 256,
      "eval_drop_prob": 0.4,
      "feature_from": "S2",
      "gru_baseline": true,
      "history": 4,
      "max_ahead": 3,
      "n_boot": 1000,
      "n_members": 3,
      "train": {
        "amp": true,
        "batch_size": 128,
        "checkpoint_every_steps": 200,
        "ddp": "spawn",
        "ddp_procs": 2,
        "eval_every_steps": 200,
        "log_every_steps": 50,
        "lr": 0.0005,
        "max_steps": 6000,
        "warmup_steps": 200,
        "weight_decay": 0.01
      },
      "train_drop_prob": 0.2,
      "vis_weight": 1.0
    },
    "S6": {
      "d_latent": 32,
      "d_model": 128,
      "feat_dim": 64,
      "history": 3,
      "length": 10,
      "max_ahead": 3,
      "n_boot": 1000,
      "n_classes": 6,
      "n_confounded_episodes": 300,
      "n_episodes": 1500,
      "noise_sigma": 1.0,
      "train": {
        "amp": true,
        "batch_size": 128,
        "checkpoint_every_steps": 200,
        "ddp": "spawn",
        "ddp_procs": 2,
        "eval_every_steps": 200,
        "lr": 0.0005,
        "max_steps": 4000,
        "warmup_steps": 150
      },
      "world_seed": 1
    },
    "S7": {
      "budget": 6.0,
      "feature_from": "S2",
      "n_boot": 1000,
      "n_episodes": 200,
      "n_samples": 24,
      "n_selection_episodes": 50,
      "policies": [
        "random",
        "fixed_sweep",
        "max_uncertainty",
        "forecast_conf",
        "greedy_ig",
        "world_model"
      ],
      "sim_budget": 10.0,
      "sim_episodes": 200
    },
    "S8": {
      "budget": 6.0,
      "margin_acc": 0.05,
      "margin_nll": 0.05,
      "model": "rule_based",
      "n_boot": 1000,
      "n_episodes": 100
    },
    "S9": {
      "budget": 6.0,
      "cee_calibration_runs": 200,
      "cee_runs": 20,
      "max_views": 8,
      "n_boot": 1000,
      "repro_sequences": 10,
      "system_sequences": 100
    }
  }
}
```

## preaudit.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/audit/preaudit.json`

```json
{
  "class_coverage": {
    "calib": {
      "apple": 6,
      "backpack": 6,
      "ball": 6,
      "banana": 6,
      "bench": 6,
      "bicycle": 6,
      "book": 6,
      "bottle": 6,
      "bowl": 6,
      "broccoli": 6,
      "cake": 6,
      "car": 6,
      "carrot": 6,
      "cellphone": 6,
      "chair": 6,
      "couch": 6,
      "cup": 6,
      "donut": 6,
      "handbag": 6,
      "hydrant": 6,
      "keyboard": 6,
      "laptop": 6,
      "microwave": 6,
      "motorcycle": 6,
      "mouse": 6,
      "orange": 6,
      "pizza": 6,
      "plant": 6,
      "remote": 6,
      "vase": 6
    },
    "dev": {
      "apple": 9,
      "backpack": 9,
      "ball": 9,
      "banana": 9,
      "bench": 9,
      "bicycle": 9,
      "book": 9,
      "bottle": 9,
      "bowl": 9,
      "broccoli": 9,
      "cake": 9,
      "car": 9,
      "carrot": 9,
      "cellphone": 9,
      "chair": 9,
      "couch": 9,
      "cup": 9,
      "donut": 9,
      "handbag": 9,
      "hydrant": 9,
      "keyboard": 9,
      "laptop": 9,
      "microwave": 9,
      "motorcycle": 9,
      "mouse": 9,
      "orange": 9,
      "pizza": 9,
      "plant": 9,
      "remote": 9,
      "vase": 9
    },
    "test": {
      "apple": 9,
      "backpack": 9,
      "ball": 9,
      "banana": 9,
      "bench": 9,
      "bicycle": 9,
      "book": 9,
      "bottle": 9,
      "bowl": 9,
      "broccoli": 9,
      "cake": 9,
      "car": 9,
      "carrot": 9,
      "cellphone": 9,
      "chair": 9,
      "couch": 9,
      "cup": 9,
      "donut": 9,
      "handbag": 9,
      "hydrant": 9,
      "keyboard": 9,
      "laptop": 9,
      "microwave": 9,
      "motorcycle": 9,
      "mouse": 9,
      "orange": 9,
      "pizza": 9,
      "plant": 9,
      "remote": 9,
      "vase": 9
    },
    "train": {
      "apple": 36,
      "backpack": 36,
      "ball": 36,
      "banana": 36,
      "bench": 36,
      "bicycle": 36,
      "book": 36,
      "bottle": 36,
      "bowl": 36,
      "broccoli": 36,
      "cake": 36,
      "car": 36,
      "carrot": 36,
      "cellphone": 36,
      "chair": 36,
      "couch": 36,
      "cup": 36,
      "donut": 36,
      "handbag": 36,
      "hydrant": 36,
      "keyboard": 36,
      "laptop": 36,
      "microwave": 36,
      "motorcycle": 36,
      "mouse": 36,
      "orange": 36,
      "pizza": 36,
      "plant": 36,
      "remote": 36,
      "vase": 36
    }
  },
  "dataset_id": "co3d",
  "issues": [],
  "kind": "co3d",
  "partition_hash": "e5cab8879e66fd94",
  "passed": true,
  "rights": {
    "dataset_id": "co3d",
    "derived_upload_reviewed": true,
    "licence": "CC BY-NC 4.0 (dataset terms confirmed 2026-12-08; matches codebase licence)",
    "note": "derived-artifact uploads are refused until the licence has been reviewed (LICENSE_AND_DATA_RIGHTS.md)",
    "raw_images_uploaded": false
  },
  "source": {
    "dataset_id": "co3d",
    "ood_categories_held_out": [
      "skateboard",
      "stopsign",
      "suitcase",
      "teddybear",
      "toaster",
      "toytrain",
      "umbrella",
      "wineglass"
    ]
  },
  "split": {
    "fractions": {
      "calib": 0.1,
      "dev": 0.15,
      "test": 0.15,
      "train": 0.6
    },
    "salt": "rhan-v1",
    "unit": "sequence"
  },
  "stats": {
    "frames_per_sequence": {
      "max": 12,
      "median": 12.0,
      "min": 3
    },
    "images_per_split": {
      "calib": 2157,
      "dev": 3205,
      "test": 3231,
      "train": 12918
    },
    "n_classes": 30,
    "n_images": 21511,
    "n_sequences": 1800,
    "sequences_per_split": {
      "calib": 180,
      "dev": 270,
      "test": 270,
      "train": 1080
    }
  },
  "warnings": [
    "1 sequence(s) have fewer than 4 views: they are usable for fitting but not for the active-perception evaluation",
    "co3d: apple/110_13048_23163: only 12 frames",
    "co3d: apple/110_13054_23182: only 12 frames",
    "co3d: apple/110_13055_23696: only 12 frames",
    "co3d: apple/120_14067_29180: only 12 frames",
    "co3d: apple/12_101_396: only 12 frames",
    "co3d: apple/12_104_640: only 12 frames",
    "co3d: apple/12_87_404: only 12 frames",
    "co3d: apple/12_90_489: only 12 frames",
    "co3d: apple/151_16768_31681: only 12 frames",
    "co3d: apple/151_16773_32218: only 12 frames",
    "co3d: apple/151_16774_32223: only 12 frames",
    "co3d: apple/161_17679_33270: only 12 frames",
    "co3d: apple/171_18573_33846: only 12 frames",
    "co3d: apple/171_18574_33930: only 12 frames",
    "co3d: apple/171_18615_34188: only 12 frames",
    "co3d: apple/171_18628_34226: only 4 frames",
    "co3d: apple/171_18646_34267: only 12 frames",
    "co3d: apple/180_19473_35412: only 12 frames",
    "co3d: apple/39_1752_5101: only 12 frames",
    "co3d: apple/39_1753_5166: only 12 frames"
  ]
}
```

## preflight.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/preflight/preflight.json`

```json
{
  "checks": [
    {
      "data": {},
      "detail": "3.12.13 (Linux-6.18.55+-x86_64-with-glibc2.35)",
      "name": "python",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "2.4.6",
      "name": "package:numpy",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "1.16.3",
      "name": "package:scipy",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "2.10.0+cu128",
      "name": "package:torch",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "6.0.3",
      "name": "package:yaml",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "1.0.26",
      "name": "package:timm",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "0.7.0",
      "name": "package:safetensors",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "11.3.0",
      "name": "package:PIL",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "1.10.1",
      "name": "package:huggingface_hub",
      "required": false,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "5.0.0",
      "name": "package:transformers",
      "required": false,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "5.10.4",
      "name": "package:nbformat",
      "required": false,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "5.9.5",
      "name": "package:psutil",
      "required": false,
      "status": "OK"
    },
    {
      "data": {
        "cuda_build": "12.8",
        "devices": [
          {
            "capability": [
              7,
              5
            ],
            "index": 0,
            "name": "Tesla T4",
            "total_mib": 14911.6875
          },
          {
            "capability": [
              7,
              5
            ],
            "index": 1,
            "name": "Tesla T4",
            "total_mib": 14911.6875
          }
        ],
        "n_gpus": 2,
        "torch": "2.10.0+cu128"
      },
      "detail": "2 device(s): Tesla T4 14.6 GiB sm_75, Tesla T4 14.6 GiB sm_75",
      "name": "gpu",
      "required": true,
      "status": "OK"
    },
    {
      "data": {
        "dtype": "torch.float16"
      },
      "detail": "float16 (T4-class sm_75 has no bf16 tensor cores: fp16 + GradScaler)",
      "name": "amp_dtype",
      "required": false,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "available",
      "name": "nccl",
      "required": false,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "fp16/autocast matmul on cuda:0 finite=True",
      "name": "gpu_smoke:0",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "fp16/autocast matmul on cuda:1 finite=True",
      "name": "gpu_smoke:1",
      "required": true,
      "status": "OK"
    },
    {
      "data": {
        "free_gib": 19.49
      },
      "detail": "19.5 GiB free at /kaggle/working; Kaggle /kaggle/working is capped at ~20 GiB",
      "name": "disk",
      "required": true,
      "status": "OK"
    },
    {
      "data": {
        "available_gib": 27.99
      },
      "detail": "28.0 GiB available",
      "name": "ram",
      "required": false,
      "status": "OK"
    },
    {
      "data": {
        "existing": false
      },
      "detail": "/kaggle/working/rhan_runs/rhan-kaggle-v3-medium: new run",
      "name": "run_dir",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "scope=development, data=co3d, encoder=dinov2-b14",
      "name": "scope",
      "required": false,
      "status": "OK"
    },
    {
      "data": {
        "issues": [],
        "warnings": [
          "apple/110_13048_23163: only 12 frames",
          "apple/110_13054_23182: only 12 frames",
          "apple/110_13055_23696: only 12 frames"
        ]
      },
      "detail": "CO3D layout ok (38 categories, 3 sequences audited, sampled)",
      "name": "data",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "weights file model.safetensors (330 MiB), sha256 55cbb5d887b3... matches the pin",
      "name": "encoder",
      "required": true,
      "status": "OK"
    },
    {
      "data": {},
      "detail": "dataset 'co3d': derived artifacts may be uploaded (CC BY-NC 4.0 (dataset terms confirmed 2026-12-08; matches codebase licence))",
      "name": "upload_rights",
      "required": false,
      "status": "OK"
    },
    {
      "data": {
        "CUBLAS_WORKSPACE_CONFIG": null,
        "PYTHONHASHSEED": null
      },
      "detail": "seeds are derived per component (derive_seed); PYTHONHASHSEED=None, CUBLAS_WORKSPACE_CONFIG=None; bit-exact reruns are promised for CPU, and for GPU only as far as CUDA kernels allow",
      "name": "determinism",
      "required": false,
      "status": "OK"
    },
    {
      "data": {
        "B-001": "Stage 0B closeout, Stage 1 documents and the Stage 1B interface specification are not available to this workspace",
        "B-002": "no GPU in the build sandbox: GPU code paths (fp16 AMP, DDP over NCCL, per-GPU memory monitor) are CPU/gloo-tested only",
        "B-003": "the real CO3D v2 layout was implemented from public documentation and never run against a real download",
        "B-004": "CO3D dataset-specific terms have not been read (only the codebase licence is known)",
        "B-005": "the DINOv2 weights file SHA-256 has not been recorded or compared with the Stage 0A manifest",
        "B-006": "no action-labelled real-world data has been selected or licensed for the action-conditioned world model",
        "B-007": "DINOv3 licence and dataset-overlap review (adapter slot only, no loader)",
        "B-008": "V-JEPA 2.1 weights licence and compute review (adapter slot only, no loader)",
        "B-009": "Stage 1B conformance cannot be tested: the interface specification and fixtures are unavailable (consequence of B-001)",
        "B-010": "no open reasoning model has been loaded or evaluated for the controller",
        "B-011": "the causal experimental engine has only been exercised on simulated closed-space systems"
      },
      "detail": "11 open blockers (BLOCKERS.md): B-001, B-002, B-003, B-004, B-005, B-006, B-007, B-008, B-009, B-010, B-011",
      "name": "open_blockers",
      "required": false,
      "status": "WARN"
    }
  ],
  "meta": {
    "config_hash": "7db189bc7f320c5f",
    "cwd": "/kaggle/working/Adversarial-Cognitive-Model/RHAN_COMPLETE_V1_inspection/RHAN_COMPLETE_V1",
    "deep": false,
    "kaggle": true,
    "seed": 17,
    "time_utc": "2026-12-11T20:22:26Z",
    "versions": {
      "cuda": "12.8",
      "numpy": "2.4.6",
      "platform": "Linux-6.18.55+-x86_64-with-glibc2.35",
      "python": "3.12.13",
      "rhan": "1.0.0",
      "torch": "2.10.0+cu128"
    }
  },
  "ok": true
}
```

## S0 audit.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S0_features/audit.json`

```json
{
  "class_coverage": {
    "calib": {
      "apple": 6,
      "backpack": 6,
      "ball": 6,
      "banana": 6,
      "bench": 6,
      "bicycle": 6,
      "book": 6,
      "bottle": 6,
      "bowl": 6,
      "broccoli": 6,
      "cake": 6,
      "car": 6,
      "carrot": 6,
      "cellphone": 6,
      "chair": 6,
      "couch": 6,
      "cup": 6,
      "donut": 6,
      "handbag": 6,
      "hydrant": 6,
      "keyboard": 6,
      "laptop": 6,
      "microwave": 6,
      "motorcycle": 6,
      "mouse": 6,
      "orange": 6,
      "pizza": 6,
      "plant": 6,
      "remote": 6,
      "vase": 6
    },
    "dev": {
      "apple": 9,
      "backpack": 9,
      "ball": 9,
      "banana": 9,
      "bench": 9,
      "bicycle": 9,
      "book": 9,
      "bottle": 9,
      "bowl": 9,
      "broccoli": 9,
      "cake": 9,
      "car": 9,
      "carrot": 9,
      "cellphone": 9,
      "chair": 9,
      "couch": 9,
      "cup": 9,
      "donut": 9,
      "handbag": 9,
      "hydrant": 9,
      "keyboard": 9,
      "laptop": 9,
      "microwave": 9,
      "motorcycle": 9,
      "mouse": 9,
      "orange": 9,
      "pizza": 9,
      "plant": 9,
      "remote": 9,
      "vase": 9
    },
    "test": {
      "apple": 9,
      "backpack": 9,
      "ball": 9,
      "banana": 9,
      "bench": 9,
      "bicycle": 9,
      "book": 9,
      "bottle": 9,
      "bowl": 9,
      "broccoli": 9,
      "cake": 9,
      "car": 9,
      "carrot": 9,
      "cellphone": 9,
      "chair": 9,
      "couch": 9,
      "cup": 9,
      "donut": 9,
      "handbag": 9,
      "hydrant": 9,
      "keyboard": 9,
      "laptop": 9,
      "microwave": 9,
      "motorcycle": 9,
      "mouse": 9,
      "orange": 9,
      "pizza": 9,
      "plant": 9,
      "remote": 9,
      "vase": 9
    },
    "train": {
      "apple": 36,
      "backpack": 36,
      "ball": 36,
      "banana": 36,
      "bench": 36,
      "bicycle": 36,
      "book": 36,
      "bottle": 36,
      "bowl": 36,
      "broccoli": 36,
      "cake": 36,
      "car": 36,
      "carrot": 36,
      "cellphone": 36,
      "chair": 36,
      "couch": 36,
      "cup": 36,
      "donut": 36,
      "handbag": 36,
      "hydrant": 36,
      "keyboard": 36,
      "laptop": 36,
      "microwave": 36,
      "motorcycle": 36,
      "mouse": 36,
      "orange": 36,
      "pizza": 36,
      "plant": 36,
      "remote": 36,
      "vase": 36
    }
  },
  "invariants": {
    "audit_passed": true,
    "derived_upload_rights_reviewed": true,
    "partition_hash_recorded": true,
    "raw_images_never_uploaded": true,
    "splits_sequence_disjoint": true
  },
  "issues": [],
  "ood": {
    "categories": [
      "skateboard",
      "stopsign",
      "suitcase",
      "teddybear",
      "toaster",
      "toytrain",
      "umbrella",
      "wineglass"
    ],
    "image_overlap_with_in_distribution": 0,
    "n_rows": 5718,
    "n_sequences": 480,
    "role": "held-out novel categories: not in the class space, not in any split; used only to evaluate shift detection and abstention",
    "sequence_overlap_with_in_distribution": 0
  },
  "passed": true,
  "rights": {
    "dataset_id": "co3d",
    "derived_upload_reviewed": true,
    "licence": "CC BY-NC 4.0 (dataset terms confirmed 2026-12-08; matches codebase licence)",
    "note": "derived_upload_rights_reviewed is only asserted when a review exists; unreviewed rights leave the invariant unevaluated"
  },
  "source": {
    "co3d_audit": {
      "issues": [],
      "n_categories": 38,
      "n_frames": 27229,
      "n_sequences": 2280,
      "ok": true,
      "per_category": {
        "apple": {
          "frames": 712,
          "sequences": 60
        },
        "backpack": {
          "frames": 720,
          "sequences": 60
        },
        "ball": {
          "frames": 720,
          "sequences": 60
        },
        "banana": {
          "frames": 720,
          "sequences": 60
        },
        "bench": {
          "frames": 720,
          "sequences": 60
        },
        "bicycle": {
          "frames": 717,
          "sequences": 60
        },
        "book": {
          "frames": 720,
          "sequences": 60
        },
        "bottle": {
          "frames": 720,
          "sequences": 60
        },
        "bowl": {
          "frames": 713,
          "sequences": 60
        },
        "broccoli": {
          "frames": 711,
          "sequences": 60
        },
        "cake": {
          "frames": 720,
          "sequences": 60
        },
        "car": {
          "frames": 716,
          "sequences": 60
        },
        "carrot": {
          "frames": 720,
          "sequences": 60
        },
        "cellphone": {
          "frames": 717,
          "sequences": 60
        },
        "chair": {
          "frames": 720,
          "sequences": 60
        },
        "couch": {
          "frames": 716,
          "sequences": 60
        },
        "cup": {
          "frames": 720,
          "sequences": 60
        },
        "donut": {
          "frames": 715,
          "sequences": 60
        },
        "handbag": {
          "frames": 712,
          "sequences": 60
        },
        "hydrant": {
          "frames": 715,
          "sequences": 60
        },
        "keyboard": {
          "frames": 720,
          "sequences": 60
        },
        "laptop": {
          "frames": 720,
          "sequences": 60
        },
        "microwave": {
          "frames": 709,
          "sequences": 60
        },
        "motorcycle": {
          "frames": 717,
          "sequences": 60
        },
        "mouse": {
          "frames": 710,
          "sequences": 60
        },
        "orange": {
          "frames": 720,
          "sequences": 60
        },
        "pizza": {
          "frames": 714,
          "sequences": 60
        },
        "plant": {
          "frames": 720,
          "sequences": 60
        },
        "remote": {
          "frames": 720,
          "sequences": 60
        },
        "skateboard": {
          "frames": 697,
          "sequences": 60
        },
        "stopsign": {
          "frames": 720,
          "sequences": 60
        },
        "suitcase": {
          "frames": 713,
          "sequences": 60
        },
        "teddybear": {
          "frames": 720,
          "sequences": 60
        },
        "toaster": {
          "frames": 720,
          "sequences": 60
        },
        "toytrain": {
          "frames": 713,
          "sequences": 60
        },
        "umbrella": {
          "frames": 717,
          "sequences": 60
        },
        "vase": {
          "frames": 717,
          "sequences": 60
        },
        "wineglass": {
          "frames": 718,
          "sequences": 60
        }
      },
      "warnings": [
        "apple/110_13048_23163: only 12 frames",
        "apple/110_13054_23182: only 12 frames",
        "apple/110_13055_23696: only 12 frames",
        "apple/120_14067_29180: only 12 frames",
        "apple/12_101_396: only 12 frames",
        "apple/12_104_640: only 12 frames",
        "apple/12_87_404: only 12 frames",
        "apple/12_90_489: only 12 frames",
        "apple/151_16768_31681: only 12 frames",
        "apple/151_16773_32218: only 12 frames",
        "apple/151_16774_32223: only 12 frames",
        "apple/161_17679_33270: only 12 frames",
        "apple/171_18573_33846: only 12 frames",
        "apple/171_18574_33930: only 12 frames",
        "apple/171_18615_34188: only 12 frames",
        "apple/171_18628_34226: only 4 frames",
        "apple/171_18646_34267: only 12 frames",
        "apple/180_19473_35412: only 12 frames",
        "apple/39_1752_5101: only 12 frames",
        "apple/39_1753_5166: only 12 frames"
      ]
    },
    "dataset_id": "co3d",
    "encoder_id": "vit_base_patch14_dinov2.lvd142m@4685c99dabff#55cbb5d887b3",
    "extraction": {
      "failed_images": 0,
      "paused": false,
      "procs": 2,
      "remaining": [],
      "shards_total": 11,
      "shards_written": 11
    },
    "mask_coverage": 0.9988378039142765,
    "mask_supervision_rows": 21486,
    "ood_categories_held_out": [
      "skateboard",
      "stopsign",
      "suitcase",
      "teddybear",
      "toaster",
      "toytrain",
      "umbrella",
      "wineglass"
    ],
    "provenance_gaps": 0,
    "store_merkle": "ff0be5451aada437d6de4de42738139bbd06cdfbad2a24189cf42d2b46613130"
  },
  "stats": {
    "camera_fraction": 1.0,
    "dim": 768,
    "has_patches": true,
    "has_supervision_masks": true,
    "n_classes": 30,
    "n_rows": 21511,
    "n_sequences": 1800,
    "rows_per_split": {
      "calib": 2157,
      "dev": 3205,
      "test": 3231,
      "train": 12918
    },
    "sequences_per_split": {
      "calib": 180,
      "dev": 270,
      "test": 270,
      "train": 1080
    },
    "side": 4
  },
  "warnings": [
    "sequence broccoli/44_2280_6944 has only 3 views"
  ]
}
```

## S0 splits.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S0_features/splits.json`

```json
{
  "fractions": {
    "calib": 0.1,
    "dev": 0.15,
    "test": 0.15,
    "train": 0.6
  },
  "partition_hash": "e5cab8879e66fd94",
  "roles": {
    "calib": [
      "apple/39_1776_5186",
      "apple/39_1812_5251",
      "apple/41_1950_5738",
      "apple/41_1971_6049",
      "apple/43_2159_6535",
      "apple/43_2180_6560",
      "backpack/108_12889_25676",
      "backpack/118_13849_27885",
      "backpack/136_15653_30605",
      "backpack/169_18400_34916",
      "backpack/20_756_1512",
      "backpack/94_10357_18844",
      "ball/113_13350_23632",
      "ball/164_17987_33481",
      "ball/213_22511_45984",
      "ball/223_23507_48249",
      "ball/223_23512_48330",
      "ball/223_23523_48362",
      "banana/434_61636_120936",
      "banana/434_61692_121540",
      "banana/49_2843_7730",
      "banana/49_2867_7841",
      "banana/51_3032_8453",
      "banana/51_3051_8490",
      "bench/116_13658_28970",
      "bench/147_16377_32414",
      "bench/157_17283_33506",
      "bench/216_22864_49642",
      "bench/250_26750_54062",
      "bench/250_26752_54236",
      "bicycle/353_37455_70503",
      "bicycle/375_42824_85767",
      "bicycle/377_43393_86278",
      "bicycle/385_45525_91112",
      "bicycle/385_45780_91504",
      "bicycle/94_10380_20112",
      "book/119_13966_29106",
      "book/20_715_1436",
      "book/20_749_1444",
      "book/28_994_2870",
      "book/31_1260_3698",
      "book/31_1341_4071",
      "bottle/38_1717_5117",
      "bottle/40_1823_5581",
      "bottle/40_1835_5580",
      "bottle/42_2083_6392",
      "bottle/42_2095_6414",
      "bottle/46_2517_7438",
      "bowl/69_5620_13004",
      "bowl/69_5682_13091",
      "bowl/69_5701_13113",
      "bowl/70_5870_13677",
      "bowl/70_5902_13717",
      "bowl/70_5943_13760",
      "broccoli/350_36781_68962",
      "broccoli/63_4347_10577",
      "broccoli/63_4348_10580",
      "broccoli/63_4351_10589",
      "broccoli/69_5539_12908",
      "broccoli/78_8083_17131",
      "cake/164_17975_32694",
      "cake/192_20700_39255",
      "cake/370_40617_80546",
      "cake/379_44493_88761",
      "cake/387_46841_93185",
      "cake/391_47055_93696",
      "car/106_12690_26550",
      "car/167_18185_34809",
      "car/216_22802_47489",
      "car/216_22831_48446",
      "car/244_25989_51644",
      "car/336_34867_64274",
      "carrot/192_20705_39420",
      "carrot/257_27811_54092",
      "carrot/275_29531_57783",
      "carrot/351_37056_67551",
      "carrot/354_37595_70001",
      "carrot/372_40876_80945",
      "cellphone/191_20583_36165",
      "cellphone/191_20616_37810",
      "cellphone/241_25546_51571",
      "cellphone/76_7593_15953",
      "cellphone/76_7594_15954",
      "cellphone/76_7673_16123",
      "chair/108_12851_22786",
      "chair/58_3353_10266",
      "chair/62_4316_10649",
      "chair/62_4324_11269",
      "chair/62_4326_11169",
      "chair/62_4326_11508",
      "couch/105_12578_23230",
      "couch/165_18090_35141",
      "couch/193_20833_43340",
      "couch/193_20855_43387",
      "couch/249_26610_54745",
      "couch/267_28300_56434",
      "cup/20_686_1362",
      "cup/30_1175_3468",
      "cup/38_1683_5051",
      "cup/40_1826_5612",
      "cup/40_1910_5855",
      "cup/44_2235_6727",
      "donut/366_39342_76295",
      "donut/366_39351_76377",
      "donut/369_40248_78890",
      "donut/370_40573_80273",
      "donut/370_40624_80453",
      "donut/385_45636_91283",
      "handbag/30_1123_3363",
      "handbag/396_49399_97522",
      "handbag/396_49456_97606",
      "handbag/396_49614_97772",
      "handbag/396_49732_97961",
      "handbag/396_49761_98003",
      "hydrant/167_18181_34401",
      "hydrant/206_21815_46194",
      "hydrant/216_22845_49619",
      "hydrant/244_25997_52016",
      "hydrant/250_26746_53530",
      "hydrant/250_26749_52968",
      "keyboard/112_13317_27124",
      "keyboard/131_15155_29734",
      "keyboard/173_18785_34056",
      "keyboard/200_21549_44106",
      "keyboard/76_7544_15411",
      "keyboard/76_7816_16306",
      "laptop/112_13275_22940",
      "laptop/191_20611_37172",
      "laptop/200_21540_43412",
      "laptop/212_22398_45428",
      "laptop/62_4316_10530",
      "laptop/62_4319_10820",
      "microwave/396_49605_97782",
      "microwave/399_51241_100633",
      "microwave/404_53585_104468",
      "microwave/426_59669_115581",
      "microwave/540_78921_152893",
      "microwave/606_95038_191349",
      "motorcycle/250_26753_53198",
      "motorcycle/336_34799_62486",
      "motorcycle/362_38233_73672",
      "motorcycle/365_39103_75743",
      "motorcycle/365_39140_75834",
      "motorcycle/367_39681_77438",
      "mouse/117_13751_27802",
      "mouse/195_21026_44283",
      "mouse/20_695_1450",
      "mouse/20_729_1372",
      "mouse/30_1101_3432",
      "mouse/31_1356_4181",
      "orange/39_1750_4948",
      "orange/39_1784_5199",
      "orange/41_1935_5587",
      "orange/41_1958_5931",
      "orange/41_1959_5857",
      "orange/47_2634_7271",
      "pizza/253_27188_53331",
      "pizza/289_30617_58629",
      "pizza/374_41876_83669",
      "pizza/377_43678_86967",
      "pizza/385_45485_91039",
      "pizza/428_60172_117147",
      "plant/119_13958_28344",
      "plant/38_1737_5139",
      "plant/40_1882_5774",
      "plant/42_2042_6319",
      "plant/44_2281_6903",
      "plant/46_2471_7335",
      "remote/148_16486_31750",
      "remote/168_18275_33886",
      "remote/195_20974_39991",
      "remote/68_5127_12105",
      "remote/68_5144_12134",
      "remote/68_5181_12065",
      "vase/101_11754_20739",
      "vase/118_13865_29004",
      "vase/169_18383_34308",
      "vase/62_4319_10657",
      "vase/62_4325_10706",
      "vase/62_4326_11337"
    ],
    "dev": [
      "apple/110_13055_23696",
      "apple/151_16773_32218",
      "apple/161_17679_33270",
      "apple/171_18615_34188",
      "apple/39_1802_5230",
      "apple/41_1916_5463",
      "apple/41_1944_5742",
      "apple/43_2125_6381",
      "apple/43_2177_6557",
      "backpack/108_12893_27001",
      "backpack/187_20192_36763",
      "backpack/187_20216_38565",
      "backpack/196_21118_42874",
      "backpack/208_22009_45562",
      "backpack/31_1256_3792",
      "backpack/31_1263_4064",
      "backpack/31_1330_4045",
      "backpack/94_10355_18971",
      "ball/113_13363_23419",
      "ball/20_682_1449",
      "ball/20_708_1559",
      "ball/20_781_1842",
      "ball/213_22528_46007",
      "ball/213_22550_46549",
      "ball/223_23492_47598",
      "ball/223_23518_48348",
      "ball/31_1250_3794",
      "banana/12_79_237",
      "banana/434_61679_121336",
      "banana/45_2361_6986",
      "banana/45_2396_6862",
      "banana/47_2638_7272",
      "banana/47_2641_7275",
      "banana/49_2883_7871",
      "banana/51_3039_8468",
      "banana/51_3048_8484",
      "bench/106_12671_24526",
      "bench/106_12676_24849",
      "bench/116_13657_29038",
      "bench/167_18190_34810",
      "bench/185_19985_38455",
      "bench/194_20918_42207",
      "bench/216_22788_46829",
      "bench/235_24640_50883",
      "bench/250_26758_54244",
      "bicycle/149_16572_31999",
      "bicycle/218_22997_47420",
      "bicycle/252_27061_54708",
      "bicycle/270_28771_56661",
      "bicycle/350_36647_68462",
      "bicycle/374_42291_84544",
      "bicycle/385_45527_91111",
      "bicycle/385_45832_91616",
      "bicycle/62_4322_11115",
      "book/102_11964_21255",
      "book/119_13965_29082",
      "book/150_16685_31918",
      "book/20_767_1546",
      "book/28_943_2574",
      "book/28_946_2612",
      "book/28_988_2862",
      "book/31_1247_3786",
      "book/95_10569_19879",
      "bottle/34_1494_4839",
      "bottle/38_1665_5031",
      "bottle/42_1997_6207",
      "bottle/42_2054_6345",
      "bottle/42_2108_6438",
      "bottle/42_2109_6440",
      "bottle/44_2230_6789",
      "bottle/44_2243_6851",
      "bottle/44_2295_6927",
      "bowl/69_5403_12681",
      "bowl/69_5464_12863",
      "bowl/69_5593_12972",
      "bowl/69_5613_12996",
      "bowl/69_5652_13039",
      "bowl/69_5672_13081",
      "bowl/69_5700_13112",
      "bowl/70_5788_13671",
      "bowl/70_5862_13668",
      "broccoli/374_42334_84608",
      "broccoli/44_2280_6944",
      "broccoli/49_2844_7831",
      "broccoli/63_4347_11038",
      "broccoli/63_4352_10591",
      "broccoli/63_4368_10623",
      "broccoli/69_5456_12802",
      "broccoli/69_5548_12918",
      "broccoli/69_5562_12934",
      "cake/123_14359_28891",
      "cake/284_29970_57895",
      "cake/394_48487_95960",
      "cake/394_48509_96101",
      "cake/394_48803_96519",
      "cake/49_2889_8147",
      "cake/51_3030_8451",
      "cake/51_3067_8524",
      "cake/78_8048_16575",
      "car/106_12674_24709",
      "car/157_17278_33448",
      "car/185_19981_37675",
      "car/194_20898_41093",
      "car/194_20899_41094",
      "car/194_20901_41098",
      "car/250_26740_54067",
      "car/268_28448_56662",
      "car/336_34852_64130",
      "carrot/223_23574_49752",
      "carrot/257_27788_53323",
      "carrot/257_27802_53564",
      "carrot/350_36592_68875",
      "carrot/353_37408_70416",
      "carrot/353_37583_70748",
      "carrot/372_40974_81550",
      "carrot/372_41317_82404",
      "carrot/69_5671_13070",
      "cellphone/173_18792_34362",
      "cellphone/200_21473_39938",
      "cellphone/212_22400_45427",
      "cellphone/222_23422_48881",
      "cellphone/76_7589_15948",
      "cellphone/76_7625_16010",
      "cellphone/76_7630_16018",
      "cellphone/76_7687_16137",
      "cellphone/76_7689_16139",
      "chair/149_16582_32137",
      "chair/62_4318_10508",
      "chair/62_4318_10787",
      "chair/62_4318_10819",
      "chair/62_4324_10931",
      "chair/62_4326_11460",
      "chair/62_4337_10687",
      "chair/62_4342_10698",
      "chair/94_10358_18827",
      "couch/156_17175_33147",
      "couch/165_18080_34378",
      "couch/234_24490_50713",
      "couch/243_25924_52142",
      "couch/267_28322_57842",
      "couch/336_34808_62849",
      "couch/344_35907_66227",
      "couch/349_36497_69156",
      "couch/349_36504_68102",
      "cup/30_1155_3251",
      "cup/30_1159_3440",
      "cup/30_1209_3586",
      "cup/31_1337_4060",
      "cup/31_1352_4179",
      "cup/34_1399_4315",
      "cup/34_1449_4510",
      "cup/34_1486_4758",
      "cup/46_2559_7500",
      "donut/180_19476_35467",
      "donut/366_39256_75719",
      "donut/368_39833_78398",
      "donut/368_39878_78410",
      "donut/369_40208_78816",
      "donut/370_40634_80705",
      "donut/375_42599_85343",
      "donut/379_44535_88765",
      "donut/78_8051_16690",
      "handbag/28_996_2872",
      "handbag/30_1121_3297",
      "handbag/31_1273_3912",
      "handbag/396_49464_97560",
      "handbag/396_49685_97873",
      "handbag/396_49711_97978",
      "handbag/396_49743_97969",
      "handbag/396_49748_97976",
      "handbag/396_49774_98020",
      "hydrant/116_13651_28370",
      "hydrant/167_18191_34823",
      "hydrant/194_20906_41104",
      "hydrant/194_20930_42343",
      "hydrant/216_22854_49630",
      "hydrant/216_22855_49631",
      "hydrant/216_22866_49900",
      "hydrant/250_26738_53523",
      "hydrant/250_26741_53521",
      "keyboard/140_16061_31015",
      "keyboard/200_21493_39993",
      "keyboard/76_7525_15861",
      "keyboard/76_7526_15516",
      "keyboard/76_7692_16142",
      "keyboard/76_7704_16159",
      "keyboard/76_7714_16177",
      "keyboard/76_7736_16200",
      "keyboard/76_7803_16293",
      "laptop/131_15156_29825",
      "laptop/140_16063_31427",
      "laptop/191_20585_36234",
      "laptop/212_22440_46260",
      "laptop/222_23398_47619",
      "laptop/222_23433_49730",
      "laptop/256_27657_54074",
      "laptop/256_27662_54315",
      "laptop/265_28221_53750",
      "microwave/396_49486_97583",
      "microwave/405_53988_105235",
      "microwave/407_55221_107129",
      "microwave/412_56304_109170",
      "microwave/414_56912_110135",
      "microwave/426_59723_115982",
      "microwave/42_1993_6067",
      "microwave/563_81265_160736",
      "microwave/575_84686_167440",
      "motorcycle/194_20945_43835",
      "motorcycle/359_37731_71933",
      "motorcycle/365_39110_75512",
      "motorcycle/365_39183_76293",
      "motorcycle/365_39196_76341",
      "motorcycle/365_39197_76343",
      "motorcycle/365_39202_76357",
      "motorcycle/365_39226_76425",
      "motorcycle/367_39675_77220",
      "mouse/107_12761_23652",
      "mouse/117_13764_29495",
      "mouse/158_17447_33339",
      "mouse/168_18283_33898",
      "mouse/168_18284_33899",
      "mouse/195_21001_42460",
      "mouse/217_22900_47035",
      "mouse/245_26142_50975",
      "mouse/28_931_2491",
      "orange/39_1783_5200",
      "orange/41_1956_5963",
      "orange/43_2143_6484",
      "orange/43_2150_6593",
      "orange/47_2619_7243",
      "orange/47_2623_7251",
      "orange/47_2629_7257",
      "orange/47_2656_7291",
      "orange/47_2678_7323",
      "pizza/150_16678_31704",
      "pizza/339_35073_63066",
      "pizza/339_35108_63137",
      "pizza/379_44559_88818",
      "pizza/385_45714_91409",
      "pizza/391_46951_93490",
      "pizza/407_54914_105992",
      "pizza/412_56297_109096",
      "pizza/95_10559_18989",
      "plant/160_17579_33020",
      "plant/160_17630_33566",
      "plant/38_1681_5047",
      "plant/40_1871_5704",
      "plant/40_1901_5812",
      "plant/42_2004_6237",
      "plant/42_2040_6317",
      "plant/42_2077_6382",
      "plant/46_2488_7393",
      "remote/107_12758_23602",
      "remote/126_14660_29780",
      "remote/168_18359_34848",
      "remote/195_20994_41695",
      "remote/65_4633_11858",
      "remote/68_5173_12046",
      "remote/68_5242_12334",
      "remote/93_10155_18823",
      "remote/93_10164_19613",
      "vase/108_12892_26679",
      "vase/169_18398_34896",
      "vase/196_21101_41593",
      "vase/196_21111_42817",
      "vase/58_3365_10206",
      "vase/62_4320_10658",
      "vase/62_4324_10668",
      "vase/62_4335_11241",
      "vase/64_4390_11619"
    ],
    "test": [
      "apple/110_13048_23163",
      "apple/151_16768_31681",
      "apple/171_18573_33846",
      "apple/39_1753_5166",
      "apple/39_1771_5181",
      "apple/41_1939_6047",
      "apple/43_2146_6544",
      "apple/43_2167_6547",
      "apple/43_2170_6550",
      "backpack/101_11748_20402",
      "backpack/108_12849_23134",
      "backpack/159_17499_33546",
      "backpack/187_20180_35655",
      "backpack/187_20205_37652",
      "backpack/208_21991_45347",
      "backpack/30_1160_3443",
      "backpack/31_1332_4055",
      "backpack/31_1385_4224",
      "ball/113_13385_25715",
      "ball/154_17070_32055",
      "ball/174_18887_34780",
      "ball/192_20675_35624",
      "ball/201_21602_42878",
      "ball/201_21621_43662",
      "ball/213_22493_45246",
      "ball/213_22520_45998",
      "ball/213_22536_46072",
      "banana/434_61627_120838",
      "banana/436_62118_122183",
      "banana/436_62134_122301",
      "banana/436_62150_122392",
      "banana/47_2679_7326",
      "banana/49_2802_7779",
      "banana/51_3043_8479",
      "banana/51_3050_8489",
      "banana/51_3079_8541",
      "bench/106_12699_27006",
      "bench/147_16373_31654",
      "bench/185_19975_35732",
      "bench/185_19988_38906",
      "bench/194_20890_40946",
      "bench/194_20903_41100",
      "bench/216_22852_49627",
      "bench/216_22868_49914",
      "bench/244_25996_51881",
      "bicycle/127_14752_30075",
      "bicycle/339_35147_63488",
      "bicycle/372_40956_81386",
      "bicycle/373_41652_83150",
      "bicycle/374_41883_83638",
      "bicycle/374_41967_84033",
      "bicycle/379_44782_89317",
      "bicycle/385_45700_91387",
      "bicycle/385_45806_91538",
      "book/14_185_1105",
      "book/150_16673_31814",
      "book/150_16676_31698",
      "book/20_710_1522",
      "book/20_714_1435",
      "book/28_1003_2881",
      "book/28_1007_2885",
      "book/31_1265_3970",
      "book/31_1365_4195",
      "bottle/38_1651_4967",
      "bottle/38_1743_5247",
      "bottle/40_1845_5623",
      "bottle/42_2007_6277",
      "bottle/42_2103_6428",
      "bottle/42_2107_6434",
      "bottle/44_2249_6822",
      "bottle/44_2284_6905",
      "bottle/46_2507_7419",
      "bowl/69_5405_12683",
      "bowl/69_5475_12824",
      "bowl/69_5520_12887",
      "bowl/69_5531_12900",
      "bowl/69_5625_13009",
      "bowl/69_5646_13033",
      "bowl/70_5786_13342",
      "bowl/70_5820_13451",
      "bowl/70_5897_13712",
      "broccoli/239_25241_50948",
      "broccoli/34_1475_4677",
      "broccoli/51_3086_8551",
      "broccoli/63_4346_10752",
      "broccoli/63_4346_10825",
      "broccoli/66_4885_11836",
      "broccoli/69_5447_12790",
      "broccoli/69_5553_12923",
      "broccoli/78_8068_16961",
      "cake/132_15253_29804",
      "cake/164_17973_32722",
      "cake/201_21595_42279",
      "cake/373_41511_82874",
      "cake/392_47694_94754",
      "cake/394_48808_96606",
      "cake/395_49107_97101",
      "cake/46_2497_7403",
      "cake/51_3027_8446",
      "car/106_12662_23043",
      "car/106_12704_22241",
      "car/125_14549_30301",
      "car/194_20948_44002",
      "car/216_22799_47485",
      "car/216_22830_48436",
      "car/216_22843_48463",
      "car/268_28460_56987",
      "car/336_34791_62303",
      "carrot/192_20698_39000",
      "carrot/213_22503_45714",
      "carrot/223_23494_47456",
      "carrot/223_23528_48656",
      "carrot/339_35206_63985",
      "carrot/372_40890_81106",
      "carrot/373_41384_82631",
      "carrot/66_4891_11841",
      "carrot/70_5756_13267",
      "cellphone/140_16048_30840",
      "cellphone/140_16054_31158",
      "cellphone/173_18794_34532",
      "cellphone/182_19686_35506",
      "cellphone/222_23437_49848",
      "cellphone/256_27642_53551",
      "cellphone/76_7615_15992",
      "cellphone/76_7634_16022",
      "cellphone/76_7681_16131",
      "chair/108_12876_24774",
      "chair/127_14753_30079",
      "chair/62_4317_10388",
      "chair/62_4317_10535",
      "chair/62_4320_10732",
      "chair/62_4324_11228",
      "chair/62_4339_10694",
      "chair/94_10353_18779",
      "chair/94_10379_20111",
      "couch/165_18079_34268",
      "couch/193_20841_43356",
      "couch/193_20848_43379",
      "couch/215_22710_47806",
      "couch/243_25917_51675",
      "couch/294_31359_59354",
      "couch/336_34828_63590",
      "couch/336_34847_63835",
      "couch/349_36492_67767",
      "cup/14_171_1141",
      "cup/20_726_1368",
      "cup/20_782_1955",
      "cup/30_1227_3610",
      "cup/31_1343_4074",
      "cup/46_2529_7456",
      "cup/46_2542_7480",
      "cup/46_2543_7478",
      "cup/46_2579_7521",
      "donut/189_20376_35616",
      "donut/290_30775_58779",
      "donut/350_36741_68634",
      "donut/366_39345_76299",
      "donut/366_39359_76470",
      "donut/368_39871_78397",
      "donut/369_40322_79517",
      "donut/369_40329_79589",
      "donut/370_40563_80268",
      "handbag/28_993_3008",
      "handbag/30_1103_3130",
      "handbag/31_1278_3933",
      "handbag/396_49390_97448",
      "handbag/396_49501_97709",
      "handbag/396_49515_97647",
      "handbag/396_49563_97781",
      "handbag/396_49723_97934",
      "handbag/396_49754_97989",
      "hydrant/116_13660_28980",
      "hydrant/167_18178_34131",
      "hydrant/185_19977_36602",
      "hydrant/194_20893_40953",
      "hydrant/206_21817_46200",
      "hydrant/216_22818_47639",
      "hydrant/216_22857_49633",
      "hydrant/216_22862_49638",
      "hydrant/250_26744_53526",
      "keyboard/112_13291_24224",
      "keyboard/163_17889_33317",
      "keyboard/173_18808_34827",
      "keyboard/200_21539_43157",
      "keyboard/212_22445_46638",
      "keyboard/76_7528_15550",
      "keyboard/76_7551_15474",
      "keyboard/76_7745_16210",
      "keyboard/76_7755_16226",
      "laptop/163_17884_33214",
      "laptop/191_20592_36587",
      "laptop/191_20626_39048",
      "laptop/191_20632_39439",
      "laptop/212_22390_45225",
      "laptop/212_22412_45582",
      "laptop/222_23401_48121",
      "laptop/231_24291_48756",
      "laptop/62_4326_11430",
      "microwave/31_1328_4079",
      "microwave/400_51422_101061",
      "microwave/414_56891_109989",
      "microwave/416_57402_110969",
      "microwave/416_57432_111075",
      "microwave/430_60620_117946",
      "microwave/48_2753_8230",
      "microwave/534_77396_149721",
      "microwave/558_80627_158431",
      "motorcycle/185_19993_39343",
      "motorcycle/359_37776_71719",
      "motorcycle/365_39107_75708",
      "motorcycle/365_39113_75737",
      "motorcycle/365_39165_76333",
      "motorcycle/367_39663_77119",
      "motorcycle/367_39664_77027",
      "motorcycle/367_39676_77319",
      "motorcycle/367_39682_77318",
      "mouse/117_13761_28985",
      "mouse/126_14653_30228",
      "mouse/148_16471_31981",
      "mouse/148_16482_31547",
      "mouse/168_18285_33900",
      "mouse/195_21009_42771",
      "mouse/207_21907_45808",
      "mouse/236_24794_52259",
      "mouse/251_26892_53465",
      "orange/41_1929_5917",
      "orange/41_1978_6053",
      "orange/43_2218_6641",
      "orange/47_2607_7353",
      "orange/47_2617_7234",
      "orange/47_2622_7250",
      "orange/47_2670_7309",
      "orange/47_2677_7321",
      "orange/47_2680_7554",
      "pizza/392_47509_94500",
      "pizza/404_53369_103942",
      "pizza/404_53494_104291",
      "pizza/405_54000_105307",
      "pizza/407_55207_107059",
      "pizza/407_55216_107123",
      "pizza/416_57392_110792",
      "pizza/420_58279_112693",
      "pizza/428_60162_117109",
      "plant/128_14851_29929",
      "plant/38_1727_5128",
      "plant/40_1861_5687",
      "plant/40_1866_5696",
      "plant/40_1869_5702",
      "plant/40_1893_5797",
      "plant/42_2070_6371",
      "plant/42_2114_6449",
      "plant/42_2117_6452",
      "remote/107_12770_22543",
      "remote/117_13758_28733",
      "remote/135_15556_31096",
      "remote/148_16469_31991",
      "remote/158_17470_33547",
      "remote/168_18293_34288",
      "remote/168_18349_34686",
      "remote/65_4652_11804",
      "remote/68_5159_12023",
      "vase/118_13863_29037",
      "vase/196_21107_42585",
      "vase/62_4317_10654",
      "vase/62_4317_10843",
      "vase/62_4318_10655",
      "vase/62_4318_11016",
      "vase/62_4320_11172",
      "vase/62_4323_11116",
      "vase/64_4378_11696"
    ],
    "train": [
      "apple/110_13054_23182",
      "apple/120_14067_29180",
      "apple/12_101_396",
      "apple/12_104_640",
      "apple/12_87_404",
      "apple/12_90_489",
      "apple/151_16774_32223",
      "apple/171_18574_33930",
      "apple/171_18628_34226",
      "apple/171_18646_34267",
      "apple/180_19473_35412",
      "apple/39_1752_5101",
      "apple/39_1765_5170",
      "apple/39_1779_5193",
      "apple/39_1795_5224",
      "apple/39_1801_5229",
      "apple/41_1926_5864",
      "apple/41_1928_5845",
      "apple/41_1941_5802",
      "apple/41_1973_6050",
      "apple/43_2123_6510",
      "apple/43_2135_6516",
      "apple/43_2147_6497",
      "apple/43_2151_6514",
      "apple/43_2155_6526",
      "apple/43_2162_6539",
      "apple/43_2163_6541",
      "apple/43_2169_6549",
      "apple/43_2188_6569",
      "apple/43_2210_6597",
      "apple/45_2364_6806",
      "apple/45_2374_6817",
      "apple/45_2378_6819",
      "apple/45_2402_6971",
      "apple/45_2407_7009",
      "apple/47_2599_7341",
      "backpack/101_11755_21044",
      "backpack/108_12850_22707",
      "backpack/108_12853_23578",
      "backpack/108_12865_23661",
      "backpack/118_13858_28339",
      "backpack/127_14759_30332",
      "backpack/149_16576_31732",
      "backpack/159_17473_33162",
      "backpack/159_17493_33488",
      "backpack/159_17500_33573",
      "backpack/159_17502_33582",
      "backpack/169_18378_34241",
      "backpack/169_18389_34746",
      "backpack/169_18394_34790",
      "backpack/187_20208_37663",
      "backpack/187_20223_38927",
      "backpack/196_21073_39959",
      "backpack/196_21135_44278",
      "backpack/208_21999_45016",
      "backpack/208_22000_45472",
      "backpack/20_747_1491",
      "backpack/20_760_1529",
      "backpack/20_778_1839",
      "backpack/28_1001_2879",
      "backpack/28_934_2746",
      "backpack/28_959_2788",
      "backpack/28_964_2806",
      "backpack/28_986_2858",
      "backpack/30_1142_3257",
      "backpack/30_1157_3419",
      "backpack/31_1292_3985",
      "backpack/31_1319_4031",
      "backpack/31_1361_4184",
      "backpack/31_1389_4245",
      "backpack/94_10351_18922",
      "backpack/94_10356_18825",
      "ball/113_13373_24790",
      "ball/113_13383_26054",
      "ball/123_14349_27633",
      "ball/123_14364_29008",
      "ball/141_16159_31172",
      "ball/164_17976_32964",
      "ball/164_17983_33310",
      "ball/174_18886_34381",
      "ball/192_20680_36409",
      "ball/192_20691_38427",
      "ball/192_20703_39347",
      "ball/201_21577_39942",
      "ball/201_21619_43660",
      "ball/201_21630_44257",
      "ball/20_693_1387",
      "ball/20_702_1365",
      "ball/20_773_1809",
      "ball/213_22504_45973",
      "ball/213_22507_45975",
      "ball/213_22510_45983",
      "ball/213_22517_45991",
      "ball/213_22530_46011",
      "ball/213_22531_46012",
      "ball/213_22540_46084",
      "ball/213_22542_46087",
      "ball/213_22545_46401",
      "ball/213_22553_46612",
      "ball/223_23499_47647",
      "ball/223_23503_48226",
      "ball/223_23504_48232",
      "ball/223_23505_48233",
      "ball/223_23515_48334",
      "ball/223_23520_48356",
      "ball/30_1116_3051",
      "ball/31_1286_3976",
      "ball/31_1355_4219",
      "banana/41_1923_5410",
      "banana/41_1936_5590",
      "banana/41_1969_5873",
      "banana/434_61638_120938",
      "banana/434_61696_121541",
      "banana/436_62129_122293",
      "banana/436_62132_122298",
      "banana/436_62133_122299",
      "banana/436_62145_122334",
      "banana/436_62158_122382",
      "banana/436_62179_122644",
      "banana/436_62232_123047",
      "banana/43_2126_6410",
      "banana/43_2144_6489",
      "banana/47_2639_7273",
      "banana/47_2646_7280",
      "banana/47_2652_7286",
      "banana/49_2801_7658",
      "banana/49_2809_7694",
      "banana/49_2811_7675",
      "banana/49_2821_7686",
      "banana/49_2828_7703",
      "banana/49_2830_7708",
      "banana/49_2831_7772",
      "banana/49_2833_7815",
      "banana/49_2834_7715",
      "banana/49_2851_7838",
      "banana/49_2854_7808",
      "banana/49_2863_7843",
      "banana/49_2881_7869",
      "banana/49_2882_7880",
      "banana/51_3004_8381",
      "banana/51_3052_8491",
      "banana/51_3066_8522",
      "banana/51_3074_8536",
      "banana/51_3084_8549",
      "bench/106_12689_26708",
      "bench/157_17280_33292",
      "bench/157_17282_33457",
      "bench/167_18179_34134",
      "bench/167_18180_34272",
      "bench/185_19991_39377",
      "bench/185_19995_39416",
      "bench/194_20875_40023",
      "bench/194_20883_40056",
      "bench/194_20884_40057",
      "bench/194_20916_42197",
      "bench/194_20919_42205",
      "bench/194_20923_42240",
      "bench/194_20933_42347",
      "bench/194_20935_42352",
      "bench/194_20936_42354",
      "bench/194_20949_43969",
      "bench/194_20962_44640",
      "bench/206_21809_45889",
      "bench/206_21812_45932",
      "bench/206_21814_45938",
      "bench/206_21820_46264",
      "bench/214_22589_46399",
      "bench/216_22819_47809",
      "bench/216_22844_48542",
      "bench/216_22849_49595",
      "bench/216_22853_49629",
      "bench/216_22863_49639",
      "bench/235_24638_52402",
      "bench/244_25998_52056",
      "bench/250_26739_53418",
      "bench/250_26745_53529",
      "bench/250_26748_54247",
      "bench/250_26754_54241",
      "bench/250_26759_54253",
      "bench/79_8254_17508",
      "bicycle/108_12855_23322",
      "bicycle/169_18399_34807",
      "bicycle/208_21998_45473",
      "bicycle/208_22038_46402",
      "bicycle/218_23020_48724",
      "bicycle/252_27049_54125",
      "bicycle/261_28061_53798",
      "bicycle/270_28772_56781",
      "bicycle/339_35086_63093",
      "bicycle/350_36814_69001",
      "bicycle/353_37512_70601",
      "bicycle/372_41046_81739",
      "bicycle/372_41096_81847",
      "bicycle/372_41153_81941",
      "bicycle/373_41421_82765",
      "bicycle/373_41432_82786",
      "bicycle/373_41715_83384",
      "bicycle/373_41840_83504",
      "bicycle/374_42032_84094",
      "bicycle/374_42033_84095",
      "bicycle/377_43423_86414",
      "bicycle/377_43451_86589",
      "bicycle/377_43781_87212",
      "bicycle/378_43879_87531",
      "bicycle/378_44214_88213",
      "bicycle/378_44310_88271",
      "bicycle/379_44443_88521",
      "bicycle/379_44739_89145",
      "bicycle/380_44872_89690",
      "bicycle/380_44905_89846",
      "bicycle/380_45027_90102",
      "bicycle/380_45199_90451",
      "bicycle/62_4318_10726",
      "bicycle/62_4323_10695",
      "bicycle/62_4324_10701",
      "bicycle/62_4327_11291",
      "book/102_11961_21290",
      "book/102_11963_21254",
      "book/102_11965_21256",
      "book/102_11966_21292",
      "book/109_12955_22717",
      "book/109_12961_23643",
      "book/109_12981_23047",
      "book/109_12991_25643",
      "book/119_13959_28346",
      "book/119_13962_28926",
      "book/128_14850_29665",
      "book/128_14856_29634",
      "book/137_15749_30825",
      "book/137_15752_30970",
      "book/150_16670_31845",
      "book/20_688_1353",
      "book/20_697_1361",
      "book/20_712_1422",
      "book/20_737_1430",
      "book/20_739_1432",
      "book/28_1004_2882",
      "book/28_960_2838",
      "book/28_983_2852",
      "book/30_1174_3467",
      "book/30_1202_3579",
      "book/31_1255_3751",
      "book/31_1267_3796",
      "book/31_1274_3948",
      "book/31_1302_4167",
      "book/31_1316_4143",
      "book/31_1327_4051",
      "book/31_1357_4107",
      "book/95_10550_18767",
      "book/95_10563_19262",
      "book/95_10564_19491",
      "book/95_10566_19741",
      "bottle/34_1432_4568",
      "bottle/38_1654_5023",
      "bottle/38_1677_5102",
      "bottle/38_1680_5050",
      "bottle/38_1682_5048",
      "bottle/38_1689_5064",
      "bottle/38_1699_5084",
      "bottle/38_1718_5118",
      "bottle/38_1723_5123",
      "bottle/40_1821_5659",
      "bottle/40_1852_5646",
      "bottle/40_1854_5644",
      "bottle/40_1860_5685",
      "bottle/40_1905_5838",
      "bottle/42_2037_6338",
      "bottle/42_2049_6331",
      "bottle/42_2052_6341",
      "bottle/42_2099_6421",
      "bottle/42_2106_6433",
      "bottle/42_2113_6445",
      "bottle/44_2244_6802",
      "bottle/44_2279_6898",
      "bottle/44_2286_6909",
      "bottle/46_2462_7348",
      "bottle/46_2463_7218",
      "bottle/46_2468_7358",
      "bottle/46_2477_7366",
      "bottle/46_2484_7384",
      "bottle/46_2486_7388",
      "bottle/46_2487_7392",
      "bottle/46_2498_7411",
      "bottle/46_2506_7417",
      "bottle/46_2527_7458",
      "bottle/46_2528_7455",
      "bottle/46_2532_7460",
      "bottle/46_2537_7541",
      "bowl/69_5448_12791",
      "bowl/69_5484_12848",
      "bowl/69_5486_12849",
      "bowl/69_5499_12862",
      "bowl/69_5504_12869",
      "bowl/69_5505_12870",
      "bowl/69_5507_12872",
      "bowl/69_5585_12961",
      "bowl/69_5592_12971",
      "bowl/69_5601_12983",
      "bowl/69_5616_13001",
      "bowl/69_5626_13010",
      "bowl/69_5630_13015",
      "bowl/69_5647_13034",
      "bowl/69_5653_13040",
      "bowl/69_5665_13054",
      "bowl/69_5688_13098",
      "bowl/69_5691_13101",
      "bowl/69_5706_13124",
      "bowl/69_5716_13136",
      "bowl/70_5773_13321",
      "bowl/70_5775_13323",
      "bowl/70_5796_13368",
      "bowl/70_5804_13369",
      "bowl/70_5806_13371",
      "bowl/70_5846_13648",
      "bowl/70_5852_13656",
      "bowl/70_5854_13659",
      "bowl/70_5863_13669",
      "bowl/70_5884_13691",
      "bowl/70_5891_13705",
      "bowl/70_5905_13720",
      "bowl/70_5908_13723",
      "bowl/70_5934_13751",
      "bowl/70_5935_13752",
      "bowl/70_5939_13756",
      "broccoli/198_21309_44274",
      "broccoli/34_1487_4800",
      "broccoli/350_36591_68181",
      "broccoli/353_37258_70209",
      "broccoli/354_37597_70053",
      "broccoli/374_42020_84076",
      "broccoli/49_2892_7906",
      "broccoli/51_3092_8642",
      "broccoli/55_3259_9233",
      "broccoli/63_4354_10597",
      "broccoli/63_4357_10604",
      "broccoli/63_4358_10605",
      "broccoli/63_4367_10622",
      "broccoli/63_4369_10624",
      "broccoli/63_4371_10628",
      "broccoli/69_5411_12800",
      "broccoli/69_5434_12775",
      "broccoli/69_5436_12776",
      "broccoli/69_5449_12792",
      "broccoli/69_5451_12794",
      "broccoli/69_5466_12814",
      "broccoli/69_5472_12821",
      "broccoli/69_5533_12902",
      "broccoli/69_5537_12909",
      "broccoli/69_5538_12907",
      "broccoli/69_5544_12914",
      "broccoli/69_5545_12915",
      "broccoli/69_5549_12919",
      "broccoli/69_5558_12930",
      "broccoli/69_5568_12941",
      "broccoli/69_5572_12945",
      "broccoli/69_5574_12947",
      "broccoli/69_5575_12948",
      "broccoli/69_5576_12951",
      "broccoli/70_5781_13331",
      "broccoli/70_5876_13683",
      "cake/132_15250_30037",
      "cake/174_18873_33942",
      "cake/201_21578_40126",
      "cake/201_21589_41128",
      "cake/350_36769_68783",
      "cake/366_39259_75842",
      "cake/370_40564_80219",
      "cake/372_41261_82312",
      "cake/373_41651_83141",
      "cake/377_43434_86430",
      "cake/378_43897_87497",
      "cake/378_44308_88268",
      "cake/379_44471_88662",
      "cake/379_44800_89451",
      "cake/379_44819_89475",
      "cake/380_45299_90588",
      "cake/386_46157_92225",
      "cake/386_46235_92232",
      "cake/387_46497_92714",
      "cake/387_46502_92719",
      "cake/391_46985_93562",
      "cake/392_47622_94711",
      "cake/394_48852_96592",
      "cake/394_48863_96608",
      "cake/396_49693_97888",
      "cake/40_1828_5368",
      "cake/42_1986_6300",
      "cake/42_2008_6247",
      "cake/42_2031_6296",
      "cake/42_2033_6302",
      "cake/44_2239_6852",
      "cake/49_2839_7791",
      "cake/51_3006_8430",
      "cake/51_3015_8420",
      "cake/51_3020_8432",
      "cake/51_3026_8445",
      "car/106_12651_23171",
      "car/106_12658_23657",
      "car/116_13661_27311",
      "car/147_16368_32139",
      "car/185_19973_36681",
      "car/194_20880_39999",
      "car/194_20894_41084",
      "car/194_20941_44301",
      "car/194_20942_43097",
      "car/194_20955_44449",
      "car/206_21796_45540",
      "car/206_21803_45855",
      "car/206_21807_45887",
      "car/206_21810_45890",
      "car/216_22789_47234",
      "car/216_22790_47232",
      "car/216_22797_47235",
      "car/216_22801_47487",
      "car/216_22808_47498",
      "car/216_22811_47499",
      "car/216_22823_47814",
      "car/216_22828_48424",
      "car/216_22835_48451",
      "car/216_22837_48454",
      "car/216_22841_48461",
      "car/244_25995_52229",
      "car/244_25999_52630",
      "car/250_26743_53473",
      "car/250_26755_54075",
      "car/250_26778_55253",
      "car/250_26782_55231",
      "car/268_28456_56426",
      "car/268_28512_58081",
      "car/304_31891_61239",
      "car/336_34837_63695",
      "car/336_34860_64267",
      "carrot/113_13372_23309",
      "carrot/113_13375_23360",
      "carrot/113_13387_26034",
      "carrot/141_16154_31073",
      "carrot/164_17974_33062",
      "carrot/164_17985_33462",
      "carrot/174_18891_34786",
      "carrot/183_19776_35499",
      "carrot/192_20699_39052",
      "carrot/201_21600_42531",
      "carrot/201_21604_42624",
      "carrot/201_21626_44169",
      "carrot/223_23489_47323",
      "carrot/223_23493_47393",
      "carrot/232_24397_48814",
      "carrot/311_32923_60453",
      "carrot/311_32941_61585",
      "carrot/341_35455_64782",
      "carrot/350_36729_68495",
      "carrot/350_36750_68742",
      "carrot/350_36782_68932",
      "carrot/351_36996_67562",
      "carrot/353_37344_70253",
      "carrot/353_37375_70326",
      "carrot/353_37387_70375",
      "carrot/353_37436_70466",
      "carrot/353_37570_70873",
      "carrot/354_37598_69773",
      "carrot/372_40937_81628",
      "carrot/372_41000_81633",
      "carrot/372_41030_81875",
      "carrot/372_41045_81920",
      "carrot/373_41488_82831",
      "carrot/373_41494_82908",
      "carrot/69_5394_12662",
      "carrot/70_5791_13387",
      "cellphone/112_13248_22996",
      "cellphone/112_13284_23744",
      "cellphone/122_14270_28122",
      "cellphone/122_14285_28903",
      "cellphone/140_16062_31034",
      "cellphone/163_17885_33234",
      "cellphone/163_17888_33309",
      "cellphone/163_17898_33541",
      "cellphone/191_20575_35658",
      "cellphone/191_20577_35746",
      "cellphone/191_20620_38474",
      "cellphone/212_22401_45457",
      "cellphone/212_22432_46142",
      "cellphone/212_22438_46421",
      "cellphone/222_23431_49726",
      "cellphone/222_23435_49762",
      "cellphone/231_24289_48725",
      "cellphone/241_25539_50962",
      "cellphone/241_25542_51127",
      "cellphone/76_7520_15491",
      "cellphone/76_7564_15914",
      "cellphone/76_7566_15912",
      "cellphone/76_7569_15872",
      "cellphone/76_7580_15975",
      "cellphone/76_7581_15931",
      "cellphone/76_7586_15943",
      "cellphone/76_7588_15947",
      "cellphone/76_7608_15984",
      "cellphone/76_7616_15994",
      "cellphone/76_7631_16019",
      "cellphone/76_7633_16021",
      "cellphone/76_7637_16025",
      "cellphone/76_7638_16026",
      "cellphone/76_7670_16119",
      "cellphone/76_7674_16124",
      "cellphone/76_7678_16128",
      "chair/101_11753_20727",
      "chair/108_12848_23561",
      "chair/108_12859_23648",
      "chair/108_12861_22663",
      "chair/108_12863_22484",
      "chair/108_12872_24156",
      "chair/108_12873_24431",
      "chair/118_13857_28226",
      "chair/127_14749_29921",
      "chair/127_14765_29670",
      "chair/136_15658_31371",
      "chair/58_3373_10218",
      "chair/58_3377_10290",
      "chair/58_3605_10332",
      "chair/62_4316_10653",
      "chair/62_4318_10868",
      "chair/62_4319_11026",
      "chair/62_4319_11044",
      "chair/62_4320_10545",
      "chair/62_4320_10678",
      "chair/62_4321_10838",
      "chair/62_4321_11140",
      "chair/62_4321_11225",
      "chair/62_4322_10849",
      "chair/62_4322_11085",
      "chair/62_4323_11208",
      "chair/62_4324_11117",
      "chair/62_4325_11119",
      "chair/62_4327_11547",
      "chair/62_4330_11234",
      "chair/62_4331_11235",
      "chair/62_4335_10684",
      "chair/62_4336_11242",
      "chair/64_4383_11747",
      "chair/94_10362_19601",
      "chair/94_10376_19882",
      "couch/115_13557_28997",
      "couch/146_16273_32151",
      "couch/146_16274_32399",
      "couch/146_16277_32405",
      "couch/146_16280_32408",
      "couch/165_18089_34712",
      "couch/184_19901_39123",
      "couch/184_19902_39319",
      "couch/193_20789_40047",
      "couch/193_20822_43319",
      "couch/193_20824_42611",
      "couch/193_20834_43343",
      "couch/193_20836_43346",
      "couch/193_20838_43354",
      "couch/193_20839_43351",
      "couch/193_20844_43374",
      "couch/193_20850_43382",
      "couch/193_20852_43384",
      "couch/205_21708_46645",
      "couch/215_22690_47454",
      "couch/215_22717_49128",
      "couch/249_26612_54810",
      "couch/249_26625_55566",
      "couch/267_28313_57174",
      "couch/267_28315_57389",
      "couch/285_30014_58792",
      "couch/303_31722_60504",
      "couch/303_31738_61504",
      "couch/336_34845_63731",
      "couch/336_34850_64045",
      "couch/336_34864_64268",
      "couch/338_34912_63680",
      "couch/344_35904_66056",
      "couch/344_35941_66560",
      "couch/81_8461_17822",
      "couch/92_9959_20103",
      "cup/14_167_1083",
      "cup/14_169_943",
      "cup/14_182_1006",
      "cup/14_201_1176",
      "cup/20_685_1352",
      "cup/20_700_1535",
      "cup/20_722_1367",
      "cup/20_733_1376",
      "cup/28_1012_2890",
      "cup/28_997_2873",
      "cup/30_1154_3262",
      "cup/31_1248_3685",
      "cup/31_1291_3984",
      "cup/31_1296_3990",
      "cup/31_1306_4001",
      "cup/31_1307_4109",
      "cup/31_1364_4189",
      "cup/34_1429_4381",
      "cup/34_1434_4396",
      "cup/34_1454_4550",
      "cup/34_1464_4588",
      "cup/38_1701_5090",
      "cup/38_1703_5093",
      "cup/38_1705_5096",
      "cup/38_1714_5114",
      "cup/391_47256_93993",
      "cup/392_47454_94425",
      "cup/40_1830_5473",
      "cup/40_1907_5840",
      "cup/42_2089_6405",
      "cup/44_2241_6750",
      "cup/44_2313_7051",
      "cup/46_2530_7457",
      "cup/46_2545_7603",
      "cup/46_2551_7489",
      "cup/46_2555_7495",
      "donut/110_13050_22740",
      "donut/339_35131_63274",
      "donut/360_37840_72398",
      "donut/363_38420_73462",
      "donut/366_39254_75637",
      "donut/366_39353_76420",
      "donut/366_39375_76742",
      "donut/366_39389_76769",
      "donut/368_39845_77797",
      "donut/368_39876_78408",
      "donut/369_40217_78818",
      "donut/369_40224_78814",
      "donut/369_40232_78883",
      "donut/370_40566_80406",
      "donut/370_40594_80507",
      "donut/370_40631_80640",
      "donut/372_41015_81652",
      "donut/372_41218_82103",
      "donut/373_41757_83361",
      "donut/374_41902_83675",
      "donut/374_42104_84196",
      "donut/377_43462_86512",
      "donut/377_43504_86625",
      "donut/377_43512_86660",
      "donut/378_43994_87788",
      "donut/378_44013_87724",
      "donut/378_44077_87836",
      "donut/379_44558_88831",
      "donut/385_45516_91094",
      "donut/385_45545_91277",
      "donut/385_45558_91156",
      "donut/385_45629_91280",
      "donut/386_45874_91778",
      "donut/42_2044_6321",
      "donut/49_2832_7712",
      "donut/49_2895_7911",
      "handbag/20_717_1427",
      "handbag/20_741_1434",
      "handbag/20_745_1440",
      "handbag/30_1093_3177",
      "handbag/30_1117_3275",
      "handbag/30_1164_3447",
      "handbag/30_1195_3570",
      "handbag/31_1314_4026",
      "handbag/31_1334_4061",
      "handbag/396_49367_97469",
      "handbag/396_49416_97483",
      "handbag/396_49469_97555",
      "handbag/396_49502_97639",
      "handbag/396_49509_97638",
      "handbag/396_49516_97650",
      "handbag/396_49521_97656",
      "handbag/396_49524_97660",
      "handbag/396_49549_97689",
      "handbag/396_49551_97692",
      "handbag/396_49590_97922",
      "handbag/396_49592_97739",
      "handbag/396_49598_97748",
      "handbag/396_49601_97751",
      "handbag/396_49610_97760",
      "handbag/396_49635_97801",
      "handbag/396_49637_97907",
      "handbag/396_49648_97828",
      "handbag/396_49675_97862",
      "handbag/396_49691_97880",
      "handbag/396_49695_97885",
      "handbag/396_49696_97964",
      "handbag/396_49722_97932",
      "handbag/396_49724_97937",
      "handbag/396_49729_97943",
      "handbag/396_49770_98014",
      "handbag/396_49773_98019",
      "hydrant/106_12687_26288",
      "hydrant/106_12698_26785",
      "hydrant/116_13648_27584",
      "hydrant/134_15449_31106",
      "hydrant/134_15450_30933",
      "hydrant/134_15455_31174",
      "hydrant/134_15456_31334",
      "hydrant/157_17275_32769",
      "hydrant/157_17285_33524",
      "hydrant/167_18176_34398",
      "hydrant/167_18177_33907",
      "hydrant/167_18186_34890",
      "hydrant/185_19986_38630",
      "hydrant/185_19989_38870",
      "hydrant/194_20876_39736",
      "hydrant/194_20878_39742",
      "hydrant/194_20879_39973",
      "hydrant/194_20902_41099",
      "hydrant/194_20907_41105",
      "hydrant/194_20925_42241",
      "hydrant/194_20928_42530",
      "hydrant/194_20931_42673",
      "hydrant/194_20956_44543",
      "hydrant/206_21797_45640",
      "hydrant/206_21819_46352",
      "hydrant/216_22805_47495",
      "hydrant/216_22840_48460",
      "hydrant/216_22850_49616",
      "hydrant/216_22858_49634",
      "hydrant/216_22859_49635",
      "hydrant/216_22860_49636",
      "hydrant/216_22867_49765",
      "hydrant/216_22871_50171",
      "hydrant/235_24639_51669",
      "hydrant/235_24641_51707",
      "hydrant/79_8251_17496",
      "keyboard/112_13253_22798",
      "keyboard/112_13290_24021",
      "keyboard/122_14287_29083",
      "keyboard/140_16051_30688",
      "keyboard/153_16970_32014",
      "keyboard/153_16972_32079",
      "keyboard/153_16977_32093",
      "keyboard/153_16991_32262",
      "keyboard/173_18779_33840",
      "keyboard/173_18797_34549",
      "keyboard/191_20573_35674",
      "keyboard/191_20586_36247",
      "keyboard/191_20610_37167",
      "keyboard/200_21506_40526",
      "keyboard/200_21551_44114",
      "keyboard/212_22410_45548",
      "keyboard/222_23394_47549",
      "keyboard/222_23412_48764",
      "keyboard/76_7556_15830",
      "keyboard/76_7697_16148",
      "keyboard/76_7709_16169",
      "keyboard/76_7711_16172",
      "keyboard/76_7721_16184",
      "keyboard/76_7726_16189",
      "keyboard/76_7729_16192",
      "keyboard/76_7730_16193",
      "keyboard/76_7733_16196",
      "keyboard/76_7742_16207",
      "keyboard/76_7770_16242",
      "keyboard/76_7799_16287",
      "keyboard/76_7813_16303",
      "keyboard/76_7820_16311",
      "keyboard/76_7825_16317",
      "keyboard/76_7826_16321",
      "keyboard/76_7837_16344",
      "keyboard/76_7840_16350",
      "laptop/112_13254_23155",
      "laptop/112_13258_23186",
      "laptop/112_13277_23636",
      "laptop/112_13316_27055",
      "laptop/122_14281_28696",
      "laptop/122_14291_29271",
      "laptop/140_16055_30860",
      "laptop/140_16064_31443",
      "laptop/153_16981_32163",
      "laptop/153_16982_31784",
      "laptop/153_16984_32193",
      "laptop/153_16993_32330",
      "laptop/163_17887_33258",
      "laptop/163_17901_33551",
      "laptop/163_17903_33591",
      "laptop/173_18781_34032",
      "laptop/191_20601_36724",
      "laptop/191_20625_38930",
      "laptop/200_21501_40267",
      "laptop/200_21503_40539",
      "laptop/212_22391_44980",
      "laptop/212_22417_45805",
      "laptop/212_22437_46255",
      "laptop/222_23408_48506",
      "laptop/222_23410_48721",
      "laptop/241_25551_52220",
      "laptop/256_27640_53496",
      "laptop/58_3374_10297",
      "laptop/62_4319_10828",
      "laptop/62_4323_11203",
      "laptop/62_4324_11087",
      "laptop/62_4327_11553",
      "laptop/62_4329_11233",
      "laptop/62_4331_10677",
      "laptop/62_4341_11248",
      "laptop/64_4389_11671",
      "microwave/396_49582_97727",
      "microwave/398_50434_98979",
      "microwave/399_51083_100220",
      "microwave/399_51235_100628",
      "microwave/403_52974_103525",
      "microwave/404_53411_104052",
      "microwave/404_53643_104637",
      "microwave/407_55070_106755",
      "microwave/410_55797_108431",
      "microwave/414_56908_110089",
      "microwave/416_57446_111122",
      "microwave/416_57456_111191",
      "microwave/420_58312_112873",
      "microwave/422_58731_114267",
      "microwave/428_60211_117478",
      "microwave/428_60233_117662",
      "microwave/430_60625_118064",
      "microwave/430_60680_118518",
      "microwave/430_60745_119182",
      "microwave/432_61232_120283",
      "microwave/434_61710_121637",
      "microwave/455_64107_126277",
      "microwave/457_64457_127011",
      "microwave/465_66139_129821",
      "microwave/48_2706_7661",
      "microwave/48_2739_8223",
      "microwave/506_72906_141733",
      "microwave/514_73679_143329",
      "microwave/529_76861_148555",
      "microwave/534_77363_149609",
      "microwave/555_80017_155910",
      "microwave/569_82871_163873",
      "microwave/577_85177_168709",
      "microwave/598_91720_182285",
      "microwave/598_92049_183552",
      "microwave/610_96679_193730",
      "motorcycle/106_12659_23914",
      "motorcycle/194_20946_43836",
      "motorcycle/216_22798_47409",
      "motorcycle/216_22846_49120",
      "motorcycle/349_36584_67081",
      "motorcycle/352_37094_70814",
      "motorcycle/352_37187_70909",
      "motorcycle/359_37738_72023",
      "motorcycle/359_37746_71082",
      "motorcycle/359_37760_71365",
      "motorcycle/359_37765_72458",
      "motorcycle/362_38219_73321",
      "motorcycle/362_38261_74456",
      "motorcycle/362_38265_75160",
      "motorcycle/362_38275_75311",
      "motorcycle/362_38285_75353",
      "motorcycle/362_38295_75300",
      "motorcycle/365_39122_75823",
      "motorcycle/365_39124_75495",
      "motorcycle/365_39144_75459",
      "motorcycle/365_39191_76316",
      "motorcycle/365_39204_76365",
      "motorcycle/365_39207_76389",
      "motorcycle/365_39212_76387",
      "motorcycle/365_39216_76410",
      "motorcycle/365_39236_76445",
      "motorcycle/365_39241_76501",
      "motorcycle/365_39244_76495",
      "motorcycle/365_39246_76524",
      "motorcycle/365_39248_76512",
      "motorcycle/367_39658_77096",
      "motorcycle/367_39659_77072",
      "motorcycle/367_39671_77219",
      "motorcycle/367_39678_77251",
      "motorcycle/367_39686_77287",
      "motorcycle/367_39687_77315",
      "mouse/107_12750_23244",
      "mouse/107_12760_22674",
      "mouse/107_12763_24739",
      "mouse/107_12773_22983",
      "mouse/107_12777_26353",
      "mouse/117_13753_28132",
      "mouse/148_16489_31790",
      "mouse/14_177_961",
      "mouse/14_186_1026",
      "mouse/14_189_1165",
      "mouse/158_17387_32896",
      "mouse/168_18289_34161",
      "mouse/177_19177_35291",
      "mouse/186_20079_35581",
      "mouse/186_20086_36740",
      "mouse/195_20984_40743",
      "mouse/195_20988_41426",
      "mouse/207_21888_45362",
      "mouse/20_705_1417",
      "mouse/20_720_1325",
      "mouse/217_22904_47652",
      "mouse/217_22911_48738",
      "mouse/217_22927_49069",
      "mouse/217_22933_49699",
      "mouse/245_26143_50765",
      "mouse/245_26154_51104",
      "mouse/245_26155_51106",
      "mouse/245_26158_51248",
      "mouse/245_26183_52038",
      "mouse/245_26196_52277",
      "mouse/251_26899_54121",
      "mouse/30_1102_3037",
      "mouse/30_1151_3420",
      "mouse/31_1275_3977",
      "mouse/31_1305_4015",
      "mouse/31_1378_4211",
      "orange/39_1756_5203",
      "orange/39_1763_5351",
      "orange/39_1781_5195",
      "orange/39_1789_5210",
      "orange/39_1792_5213",
      "orange/41_1915_5400",
      "orange/41_1961_5853",
      "orange/41_1962_5854",
      "orange/41_1967_5862",
      "orange/43_2141_6482",
      "orange/43_2156_6649",
      "orange/43_2194_6576",
      "orange/43_2195_6577",
      "orange/43_2198_6583",
      "orange/43_2205_6591",
      "orange/43_2206_6592",
      "orange/43_2217_6640",
      "orange/45_2369_6755",
      "orange/45_2373_6834",
      "orange/45_2386_6838",
      "orange/45_2390_6847",
      "orange/47_2602_7347",
      "orange/47_2610_7235",
      "orange/47_2611_7222",
      "orange/47_2613_7231",
      "orange/47_2618_7237",
      "orange/47_2620_7240",
      "orange/47_2621_7248",
      "orange/47_2624_7252",
      "orange/47_2625_7253",
      "orange/47_2628_7256",
      "orange/47_2635_7268",
      "orange/47_2668_7307",
      "orange/47_2669_7308",
      "orange/47_2675_7319",
      "orange/47_2685_7389",
      "pizza/102_11950_20611",
      "pizza/188_20353_38896",
      "pizza/228_23990_48325",
      "pizza/253_27200_53850",
      "pizza/341_35537_65389",
      "pizza/346_36112_66604",
      "pizza/351_37040_67834",
      "pizza/375_42543_85245",
      "pizza/375_42846_85734",
      "pizza/380_44969_89951",
      "pizza/380_45157_90337",
      "pizza/386_46293_92315",
      "pizza/387_46492_92709",
      "pizza/393_48058_95304",
      "pizza/394_48605_96112",
      "pizza/394_48827_96557",
      "pizza/399_50918_99884",
      "pizza/399_51195_100540",
      "pizza/402_52378_102552",
      "pizza/404_53751_104848",
      "pizza/404_53783_104886",
      "pizza/405_53915_105133",
      "pizza/407_54909_105983",
      "pizza/407_55014_106532",
      "pizza/409_55544_107285",
      "pizza/410_55814_108610",
      "pizza/412_56284_108823",
      "pizza/414_56923_110246",
      "pizza/416_57371_110584",
      "pizza/416_57393_110840",
      "pizza/418_57924_112172",
      "pizza/424_59147_114833",
      "pizza/428_60164_117108",
      "pizza/432_61205_120024",
      "pizza/78_8056_16489",
      "pizza/95_10577_20127",
      "plant/102_11970_21361",
      "plant/102_11975_21793",
      "plant/137_15750_30949",
      "plant/137_15753_30977",
      "plant/150_16672_31691",
      "plant/160_17619_33484",
      "plant/160_17628_33564",
      "plant/160_17632_33568",
      "plant/34_1413_4383",
      "plant/34_1416_4557",
      "plant/34_1477_4680",
      "plant/34_1483_4725",
      "plant/34_1488_4734",
      "plant/38_1660_5026",
      "plant/38_1667_5035",
      "plant/38_1720_5120",
      "plant/38_1731_5278",
      "plant/38_1739_5141",
      "plant/40_1870_5703",
      "plant/40_1874_5707",
      "plant/40_1896_5809",
      "plant/42_1994_6217",
      "plant/42_2029_6288",
      "plant/42_2036_6308",
      "plant/42_2073_6377",
      "plant/42_2115_6450",
      "plant/42_2116_6451",
      "plant/42_2119_6455",
      "plant/42_2120_6509",
      "plant/44_2240_6793",
      "plant/44_2264_6873",
      "plant/44_2290_6921",
      "plant/44_2298_6931",
      "plant/46_2480_7381",
      "plant/46_2516_7439",
      "plant/95_10553_18815",
      "remote/100_11550_20470",
      "remote/100_11562_22025",
      "remote/107_12759_22836",
      "remote/107_12774_25598",
      "remote/107_12775_26000",
      "remote/117_13748_27572",
      "remote/117_13762_29036",
      "remote/126_14648_29756",
      "remote/126_14662_29773",
      "remote/148_16474_32211",
      "remote/148_16479_32243",
      "remote/148_16483_32278",
      "remote/148_16488_31757",
      "remote/158_17464_33444",
      "remote/168_18279_33893",
      "remote/168_18287_34007",
      "remote/168_18298_34412",
      "remote/186_20078_36331",
      "remote/186_20087_36662",
      "remote/186_20098_38893",
      "remote/186_20100_39051",
      "remote/186_20103_39406",
      "remote/195_20975_39853",
      "remote/195_20978_40300",
      "remote/195_20989_41543",
      "remote/195_20991_41590",
      "remote/68_5142_11977",
      "remote/68_5164_12028",
      "remote/68_5165_12086",
      "remote/68_5202_12103",
      "remote/68_5203_12114",
      "remote/68_5248_12347",
      "remote/68_5249_12348",
      "remote/68_5372_12517",
      "remote/93_10180_19739",
      "remote/93_10181_20069",
      "vase/101_11757_21046",
      "vase/101_11762_21582",
      "vase/101_11770_22027",
      "vase/108_12884_25544",
      "vase/118_13864_29182",
      "vase/149_16568_31914",
      "vase/149_16584_32097",
      "vase/159_17479_33284",
      "vase/159_17483_33185",
      "vase/159_17497_33508",
      "vase/169_18373_33932",
      "vase/169_18375_34237",
      "vase/169_18384_34351",
      "vase/169_18397_34794",
      "vase/187_20186_36711",
      "vase/187_20188_36731",
      "vase/187_20221_38875",
      "vase/187_20227_39304",
      "vase/196_21081_40299",
      "vase/196_21098_41592",
      "vase/196_21110_42815",
      "vase/58_3360_10152",
      "vase/58_3381_10313",
      "vase/58_3383_10322",
      "vase/62_4316_10771",
      "vase/62_4317_10792",
      "vase/62_4326_11271",
      "vase/62_4326_11416",
      "vase/62_4327_10672",
      "vase/62_4327_10713",
      "vase/62_4332_11236",
      "vase/62_4344_10702",
      "vase/64_4391_11676",
      "vase/94_10360_18830",
      "vase/94_10363_19251",
      "vase/94_10366_19605"
    ]
  },
  "salt": "rhan-v1",
  "unit": "sequence"
}
```

## S0 manifest.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S0_features/manifest.json`

```json
{
  "blocked_reason": "",
  "claims": [
    "scope=development: data audit passed for kind=co3d; no research claim"
  ],
  "config_hash": "d426536d9a498424",
  "data_hash": "355489950f2c26818fd4",
  "digest": "9528e8c6ad615d6c294bd88f",
  "evidence_digest": "a9536d83b7cb03a4376458d6",
  "finished_at": "2026-12-11T20:30:03Z",
  "inputs": {},
  "invariants": {
    "audit_passed": true,
    "derived_upload_rights_reviewed": true,
    "partition_hash_recorded": true,
    "raw_images_never_uploaded": true,
    "splits_sequence_disjoint": true
  },
  "manifest_version": 1,
  "metrics": {
    "data_hash": "355489950f2c26818fd4",
    "dim": 768,
    "encoder_id": "vit_base_patch14_dinov2.lvd142m@4685c99dabff#55cbb5d887b3",
    "n_classes": 30,
    "n_rows": 21511,
    "n_sequences": 1800,
    "partition_hash": "e5cab8879e66fd94",
    "side": 4,
    "source": "feature-store"
  },
  "notes": [],
  "outputs": {
    "audit.json": "3bc3049286b07d11203e46461be1ab36704eec39e6c28e40289022ffeb87b549",
    "ood_viewdata/viewdata.json": "1dd611f42f98b64c6348e3e83e2853d34c9223efc22db76287eae9a5f71096ea",
    "ood_viewdata/viewdata.npz": "b82ab031daf847b9f47444e2642b2676db4adc07345a0f0277f42c6bc5d17287",
    "splits.json": "aae0618ea290ff4a0f153009b8ea3422c923eba89fd458bb1a94730c4add6a0c",
    "stage_config.json": "999d4b2724761309d1fca8c7851a656b4775ae025f574b502f0a7c247975c68b",
    "viewdata/viewdata.json": "efbaccaf6c1eaf15cb6fc154fae1d9246248468664eb8e8acd8a5ae1231b06b8",
    "viewdata/viewdata.npz": "c0e68c142c914aad9f33ff42f0aaf1c30a2e5e159e5cf0c02f3b4f9aadde4d4e"
  },
  "resumed": false,
  "scope": "development",
  "seconds": 444.885,
  "seed": 17,
  "session": {
    "elapsed_s": 444.9,
    "stop_reason": ""
  },
  "stage_id": "S0",
  "started_at": "2026-12-11T20:22:40Z",
  "status": "DONE",
  "versions": {
    "cuda": "12.8",
    "numpy": "2.4.6",
    "platform": "Linux-6.18.55+-x86_64-with-glibc2.35",
    "python": "3.12.13",
    "rhan": "1.0.0",
    "torch": "2.10.0+cu128"
  }
}
```

## S3 selective.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S3_reliability/selective.json`

```json
{
  "conformal_risk_control": {
    "alpha_on_accepted_and_wrong_rate": 0.16000000000000003,
    "alpha_source": "target_risk * target_coverage",
    "calib_accepted_wrong": 0.1550925925925926,
    "calib_coverage": 0.9726851851851851,
    "calib_selective_risk": 0.15944788196097098,
    "dev_b_accepted_and_wrong": {
      "estimate": 0.12741087083576855,
      "hi": 0.16259658424810827,
      "level": 0.95,
      "lo": 0.0979020979020979,
      "n_clusters": 143
    },
    "dev_b_coverage": {
      "estimate": 0.978375219170076,
      "hi": 0.9865575686732905,
      "level": 0.95,
      "lo": 0.9683323563892146,
      "n_clusters": 143
    },
    "dev_b_selective_risk": {
      "estimate": 0.13022700119474312,
      "hi": 0.16427104866796424,
      "level": 0.95,
      "lo": 0.09885993344257799,
      "n_clusters": 143
    },
    "feasible": true,
    "implied_selective_risk_bound_at_calib_coverage": 0.1644930985245122,
    "n_calibration_sequences": 180,
    "note": "exchangeability is over SEQUENCES; the bound is on E[accepted-and-wrong frame fraction] for a fresh sequence from the same distribution (it is not a statement under distribution shift)",
    "sample_size_floor": 0.0055248618784530384,
    "threshold": 0.12896286213724198
  },
  "coverage_at_threshold_dev_b": {
    "estimate": 0.8375219170075979,
    "hi": 0.8618926332288401,
    "level": 0.95,
    "lo": 0.8094674575862478,
    "n_clusters": 143
  },
  "risk_at_target_coverage_dev_b": {
    "estimate": 0.06001395673412421,
    "hi": 0.091882889200561,
    "level": 0.95,
    "lo": 0.034745630214613715,
    "n_clusters": 143
  },
  "risk_controlled": {
    "calib_coverage": 0.9921186833565137,
    "calib_risk_upper_bound": 0.19977231534475087,
    "delta": 0.1,
    "design_effect": 4.887470583784166,
    "dev_b_coverage": {
      "estimate": 0.9883109292811222,
      "hi": 0.9935714794167454,
      "level": 0.95,
      "lo": 0.9812412945147087,
      "n_clusters": 143
    },
    "dev_b_risk": {
      "estimate": 0.13660555884092254,
      "hi": 0.1727656561988199,
      "level": 0.95,
      "lo": 0.10467643361431316,
      "n_clusters": 143
    },
    "dev_b_risk_exceeds_target": false,
    "note": "threshold proposal from calibration rows; verify on a held-out split. Approximate for clustered data.",
    "target_risk": 0.2,
    "threshold": 0.08972783828131639
  },
  "target_coverage": 0.8,
  "threshold_at_target_coverage": 0.6733721088347648
}
```

## S3 shift_metrics.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S3_reliability/shift_metrics.json`

```json
{
  "auroc_simulated_additive_noise": {
    "estimate": 1.0,
    "hi": 1.0,
    "level": 0.95,
    "lo": 1.0,
    "n_clusters": 143
  },
  "detection_rate_at_threshold": {
    "estimate": 1.0,
    "hi": 1.0,
    "level": 0.95,
    "lo": 1.0,
    "n_clusters": 143
  },
  "false_positive_rate_at_threshold": {
    "estimate": 0.04032729398012858,
    "hi": 0.06428988895382817,
    "level": 0.95,
    "lo": 0.02155027709687734,
    "n_clusters": 143
  },
  "not_tested": "semantic novelty (unseen classes), natural covariate shift, adversarial inputs",
  "shift_kind": "SIMULATED additive Gaussian noise on the feature vector (in units of per-dimension TRAIN std)",
  "shift_sigma": 2.0,
  "threshold": 1.6458094774894247,
  "threshold_quantile_on_calib": 0.95
}
```

## S3 calibrator_diagnostic.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S3_reliability/calibrator_diagnostic.json`

```json
{
  "fit_data_id": "95db9c21f46b8102",
  "method": "vector",
  "params": {
    "b": [
      0.05971459,
      -0.02122711,
      -0.11277504,
      -0.08252271,
      0.80968073,
      -0.18259719,
      -0.07977829,
      -0.19025644,
      -0.15108454,
      -0.11380994,
      0.13264934,
      -0.14194095,
      0.04296118,
      0.15682424,
      -0.04493771,
      0.46635242,
      0.24345498,
      -0.02590165,
      0.08910879,
      -0.13768881,
      -0.20234775,
      -0.09321809,
      -0.10321653,
      -0.02119974,
      0.09378813,
      -0.03251966,
      -0.21117509,
      -0.24198387,
      0.29198892,
      -0.19634221
    ],
    "w": [
      1.23982602,
      1.09140543,
      0.90320804,
      1.14202406,
      0.72978046,
      1.01363715,
      0.96700939,
      1.01702599,
      0.78747969,
      0.83051008,
      0.85771455,
      0.91252357,
      0.95918016,
      0.78522061,
      0.83842372,
      0.61700937,
      0.89329368,
      1.07204023,
      0.89753282,
      0.95111173,
      1.00102463,
      0.96216075,
      0.96508103,
      1.04028549,
      0.99167085,
      1.10037703,
      1.02692763,
      0.94498671,
      0.93180424,
      0.93243628
    ]
  },
  "params_hash": "35b893fb9ec7ccabe884f1838491ff76"
}
```

## S4 decision_config.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S4_evidence/decision_config.json`

```json
{
  "decision_config": {
    "accept_with_contradiction": false,
    "derived_fields": [
      "tau_accept"
    ],
    "margin_min": 1.0,
    "n_eff_min": 1.5,
    "tau_accept": 0.1346611984418236,
    "tau_revise": 0.1646611984418236,
    "threshold_provenance": "dev-derived:9a4398ab614f"
  },
  "delta": 0.2,
  "derivation": {
    "coverage_at_threshold": 1.0,
    "method": "fixed-sequence-clopper-pearson",
    "n_snapshots": 495,
    "notes": [
      "n_eff_min and accept_with_contradiction are NOT derived (documented defaults)",
      "tau_revise = tau_accept + 0.03 is a design choice (hysteresis), not derived",
      "margin_min not derived (too few accepted items) \u2014 default kept",
      "n_eff_min=1.5 set by config, not derived"
    ],
    "risk_upper_bound": 0.0667229883805588
  },
  "integrator_gain": 0.5653664481417896,
  "stream_order": "spread",
  "target_risk": 0.3
}
```

## S7 comparison_replay.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S7_active_perception/comparison_replay.json`

```json
{
  "budget": 6.0,
  "confidence_stop": {
    "equal_conditions": true,
    "summary": {
      "greedy_ig": {
        "accept_rate": 0.9463087248322147,
        "accepted_error": 0.04964539007092199,
        "accuracy": {
          "estimate": 0.9328859060402684,
          "hi": 0.9664429530201343,
          "level": 0.95,
          "lo": 0.8926174496644296,
          "n_clusters": 149
        },
        "acq_visibility": 0.7300347148905397,
        "entropy": {
          "estimate": 0.38801090595754467,
          "hi": 0.4677385784118713,
          "level": 0.95,
          "lo": 0.30629543295520323,
          "n_clusters": 149
        },
        "n_acq": {
          "estimate": 2.053691275167785,
          "hi": 2.1880872483221476,
          "level": 0.95,
          "lo": 1.919463087248322,
          "n_clusters": 149
        },
        "nll": {
          "estimate": 0.25529055318122473,
          "hi": 0.35684039929510536,
          "level": 0.95,
          "lo": 0.16610845243879344,
          "n_clusters": 149
        },
        "spent": {
          "estimate": 2.4709587464009055,
          "hi": 2.63060165660584,
          "level": 0.95,
          "lo": 2.307963496929616,
          "n_clusters": 149
        }
      },
      "random": {
        "accept_rate": 0.959731543624161,
        "accepted_error": 0.03496503496503497,
        "accuracy": {
          "estimate": 0.9395973154362416,
          "hi": 0.9731543624161074,
          "level": 0.95,
          "lo": 0.8993288590604027,
          "n_clusters": 149
        },
        "acq_visibility": 0.6963464569225407,
        "entropy": {
          "estimate": 0.3786877050547361,
          "hi": 0.469997793306717,
          "level": 0.95,
          "lo": 0.30069198795532387,
          "n_clusters": 149
        },
        "n_acq": {
          "estimate": 1.832214765100671,
          "hi": 1.9397651006711407,
          "level": 0.95,
          "lo": 1.7248322147651007,
          "n_clusters": 149
        },
        "nll": {
          "estimate": 0.20611599297336552,
          "hi": 0.30309661528323206,
          "level": 0.95,
          "lo": 0.13036205661342712,
          "n_clusters": 149
        },
        "spent": {
          "estimate": 2.8987467415855837,
          "hi": 3.0712040685536026,
          "level": 0.95,
          "lo": 2.729225035122402,
          "n_clusters": 149
        }
      },
      "world_model": {
        "accept_rate": 0.9463087248322147,
        "accepted_error": 0.0425531914893617,
        "accuracy": {
          "estimate": 0.9395973154362416,
          "hi": 0.9731543624161074,
          "level": 0.95,
          "lo": 0.8993288590604027,
          "n_clusters": 149
        },
        "acq_visibility": 0.7280772206000566,
        "entropy": {
          "estimate": 0.383013478651523,
          "hi": 0.4616586181036711,
          "level": 0.95,
          "lo": 0.3032026803983911,
          "n_clusters": 149
        },
        "n_acq": {
          "estimate": 2.0671140939597317,
          "hi": 2.208053691275168,
          "level": 0.95,
          "lo": 1.9328859060402686,
          "n_clusters": 149
        },
        "nll": {
          "estimate": 0.23214920924369908,
          "hi": 0.32528520824522783,
          "level": 0.95,
          "lo": 0.14925017662373158,
          "n_clusters": 149
        },
        "spent": {
          "estimate": 2.4819641555128182,
          "hi": 2.64430186875077,
          "level": 0.95,
          "lo": 2.3195104311957904,
          "n_clusters": 149
        }
      }
    }
  },
  "limits": [
    "offline replay: only recorded views can be chosen and the world does not react to the choice; valid for static objects only",
    "the episode integrator has no feature-similarity covariate for the dependence model (camera/time covariates only)",
    "beliefs are UNVALIDATED pooling outputs: NLL is a relative diagnostic"
  ],
  "n_episodes": 149,
  "paired": {
    "acquired_visibility_world_model_minus_random": {
      "estimate": 0.028895875211530087,
      "hi": 0.059712567367826395,
      "level": 0.95,
      "lo": -0.0015470615058087204,
      "n_clusters": 149
    },
    "information_per_observation_world_model_minus_best_model_free": {
      "estimate": -0.07959785626254003,
      "hi": -0.06044495437337893,
      "level": 0.95,
      "lo": -0.0962253898683228,
      "n_clusters": 149
    },
    "nll_world_model_minus_greedy_ig": {
      "estimate": -0.0034041459518454518,
      "hi": 3.388240977201326e-05,
      "level": 0.95,
      "lo": -0.010263261470194376,
      "n_clusters": 149
    },
    "nll_world_model_minus_random": {
      "estimate": -0.008837850286897002,
      "hi": 0.053824534037848676,
      "level": 0.95,
      "lo": -0.09142809385654999,
      "n_clusters": 149
    }
  },
  "policies": [
    "random",
    "fixed_sweep",
    "max_uncertainty",
    "forecast_conf",
    "greedy_ig",
    "world_model"
  ],
  "provenance": "OBSERVED (offline replay of recorded sequences)",
  "report": {
    "baseline": "random",
    "curves": {
      "fixed_sweep": {
        "accuracy_by_acquisition": [
          0.8053691275167785,
          0.9194630872483222,
          0.9328859060402684,
          0.959731543624161,
          0.959731543624161,
          0.959731543624161
        ],
        "nll_by_acquisition": [
          0.7178041744395882,
          0.30906629517064255,
          0.20567537409011155,
          0.14408608885812793,
          0.13555267931934478,
          0.13512443852513725
        ]
      },
      "forecast_conf": {
        "accuracy_by_acquisition": [
          0.8053691275167785,
          0.912751677852349,
          0.9395973154362416,
          0.9463087248322147,
          0.9463087248322147,
          0.9463087248322147
        ],
        "nll_by_acquisition": [
          0.7178041744395882,
          0.2797248157540631,
          0.1915031924018236,
          0.17404486924779047,
          0.1679861265089146,
          0.16895127089392106
        ]
      },
      "greedy_ig": {
        "accuracy_by_acquisition": [
          0.8053691275167785,
          0.87248322147651,
          0.9060402684563759,
          0.9194630872483222,
          0.9261744966442953,
          0.9463087248322147
        ],
        "nll_by_acquisition": [
          0.7178041744395882,
          0.38398828534764307,
          0.2948833777377906,
          0.2195265423016797,
          0.18765348048614217,
          0.17223597963697374
        ]
      },
      "max_uncertainty": {
        "accuracy_by_acquisition": [
          0.8053691275167785,
          0.8926174496644296,
          0.9194630872483222,
          0.9395973154362416,
          0.9395973154362416,
          0.9395973154362416
        ],
        "nll_by_acquisition": [
          0.7178041744395882,
          0.3437632181297107,
          0.25916651968530063,
          0.20302330366763002,
          0.1909709962890165,
          0.18993351392406366
        ]
      },
      "random": {
        "accuracy_by_acquisition": [
          0.8053691275167785,
          0.912751677852349,
          0.9328859060402684,
          0.9328859060402684,
          0.9395973154362416,
          0.9395973154362416
        ],
        "nll_by_acquisition": [
          0.7178041744395882,
          0.28486541610641053,
          0.22048134370196584,
          0.20659178833760714,
          0.17767755235284632,
          0.17766968397202526
        ]
      },
      "world_model": {
        "accuracy_by_acquisition": [
          0.8053691275167785,
          0.87248322147651,
          0.9060402684563759,
          0.9261744966442953,
          0.9328859060402684,
          0.9463087248322147
        ],
        "nll_by_acquisition": [
          0.7178041744395882,
          0.3763655260823887,
          0.2873175042909813,
          0.21348714190316043,
          0.1782769643254378,
          0.1688318336851283
        ]
      }
    },
    "n_episodes": 149,
    "paired": {
      "fixed_sweep": {
        "accuracy": {
          "estimate": 0.020134228187919462,
          "hi": 0.053691275167785234,
          "level": 0.95,
          "lo": -0.006711409395973154,
          "n_clusters": 149
        },
        "entropy": {
          "estimate": -0.022381711346550943,
          "hi": 0.008447683400993871,
          "level": 0.95,
          "lo": -0.05586868917606357,
          "n_clusters": 149
        },
        "nll": {
          "estimate": -0.04254524544688801,
          "hi": 0.005640415544450423,
          "level": 0.95,
          "lo": -0.10720784495926267,
          "n_clusters": 149
        }
      },
      "forecast_conf": {
        "accuracy": {
          "estimate": 0.006711409395973154,
          "hi": 0.040268456375838924,
          "level": 0.95,
          "lo": -0.026845637583892617,
          "n_clusters": 149
        },
        "entropy": {
          "estimate": -0.02587494529298988,
          "hi": 0.005802420011695887,
          "level": 0.95,
          "lo": -0.06039963518386006,
          "n_clusters": 149
        },
        "nll": {
          "estimate": -0.008718413078104191,
          "hi": 0.0566050033162263,
          "level": 0.95,
          "lo": -0.0745094532517716,
          "n_clusters": 149
        }
      },
      "greedy_ig": {
        "accuracy": {
          "estimate": 0.006711409395973154,
          "hi": 0.040268456375838924,
          "level": 0.95,
          "lo": -0.020134228187919462,
          "n_clusters": 149
        },
        "entropy": {
          "estimate": -0.01687410671278848,
          "hi": 0.019875256785655694,
          "level": 0.95,
          "lo": -0.05953916485117209,
          "n_clusters": 149
        },
        "nll": {
          "estimate": -0.005433704335051551,
          "hi": 0.05678450275280666,
          "level": 0.95,
          "lo": -0.08745332903482818,
          "n_clusters": 149
        }
      },
      "max_uncertainty": {
        "accuracy": {
          "estimate": 0.0,
          "hi": 0.03355704697986577,
          "level": 0.95,
          "lo": -0.03355704697986577,
          "n_clusters": 149
        },
        "entropy": {
          "estimate": -0.013884744951763624,
          "hi": 0.016835211674849235,
          "level": 0.95,
          "lo": -0.05006447293476087,
          "n_clusters": 149
        },
        "nll": {
          "estimate": 0.01226382995203839,
          "hi": 0.05058045891808621,
          "level": 0.95,
          "lo": -0.022622399412160595,
          "n_clusters": 149
        }
      },
      "world_model": {
        "accuracy": {
          "estimate": 0.006711409395973154,
          "hi": 0.040268456375838924,
          "level": 0.95,
          "lo": -0.020134228187919462,
          "n_clusters": 149
        },
        "entropy": {
          "estimate": -0.019345657794204694,
          "hi": 0.018353919659276016,
          "level": 0.95,
          "lo": -0.062037397851448545,
          "n_clusters": 149
        },
        "nll": {
          "estimate": -0.008837850286897002,
          "hi": 0.053824534037848676,
          "level": 0.95,
          "lo": -0.09142809385654999,
          "n_clusters": 149
        }
      }
    },
    "summary": {
      "fixed_sweep": {
        "accept_rate": 0.9530201342281879,
        "accepted_error": 0.028169014084507043,
        "accuracy": {
          "estimate": 0.959731543624161,
          "hi": 0.9865771812080537,
          "level": 0.95,
          "lo": 0.9261744966442953,
          "n_clusters": 149
        },
        "acq_visibility": 0.6994834951939732,
        "entropy": {
          "estimate": 0.24684790472262572,
          "hi": 0.31330177273452403,
          "level": 0.95,
          "lo": 0.18551170716287047,
          "n_clusters": 149
        },
        "n_acq": {
          "estimate": 3.208053691275168,
          "hi": 3.295302013422819,
          "level": 0.95,
          "lo": 3.134228187919463,
          "n_clusters": 149
        },
        "nll": {
          "estimate": 0.13512443852513725,
          "hi": 0.20000008324383156,
          "level": 0.95,
          "lo": 0.08266472766582093,
          "n_clusters": 149
        },
        "spent": {
          "estimate": 5.531504733900496,
          "hi": 5.581762800586954,
          "level": 0.95,
          "lo": 5.479543608325164,
          "n_clusters": 149
        }
      },
      "forecast_conf": {
        "accept_rate": 0.9395973154362416,
        "accepted_error": 0.02142857142857143,
        "accuracy": {
          "estimate": 0.9463087248322147,
          "hi": 0.9798657718120806,
          "level": 0.95,
          "lo": 0.9060402684563759,
          "n_clusters": 149
        },
        "acq_visibility": 0.7037951506507609,
        "entropy": {
          "estimate": 0.24335467077618675,
          "hi": 0.3185530521600552,
          "level": 0.95,
          "lo": 0.17573965197697267,
          "n_clusters": 149
        },
        "n_acq": {
          "estimate": 3.7651006711409396,
          "hi": 3.859060402684564,
          "level": 0.95,
          "lo": 3.6776845637583895,
          "n_clusters": 149
        },
        "nll": {
          "estimate": 0.16895127089392106,
          "hi": 0.26203884174134545,
          "level": 0.95,
          "lo": 0.09371739910327569,
          "n_clusters": 149
        },
        "spent": {
          "estimate": 5.4472081377202235,
          "hi": 5.511706267363992,
          "level": 0.95,
          "lo": 5.385474828621153,
          "n_clusters": 149
        }
      },
      "greedy_ig": {
        "accept_rate": 0.9194630872483222,
        "accepted_error": 0.021897810218978103,
        "accuracy": {
          "estimate": 0.9463087248322147,
          "hi": 0.9798657718120806,
          "level": 0.95,
          "lo": 0.9060402684563759,
          "n_clusters": 149
        },
        "acq_visibility": 0.7292717717037904,
        "entropy": {
          "estimate": 0.2523555093563882,
          "hi": 0.32061041072535196,
          "level": 0.95,
          "lo": 0.18865550231144412,
          "n_clusters": 149
        },
        "n_acq": {
          "estimate": 4.395973154362416,
          "hi": 4.476510067114094,
          "level": 0.95,
          "lo": 4.315436241610739,
          "n_clusters": 149
        },
        "nll": {
          "estimate": 0.17223597963697374,
          "hi": 0.249542365239137,
          "level": 0.95,
          "lo": 0.10803220859793362,
          "n_clusters": 149
        },
        "spent": {
          "estimate": 5.33349860817719,
          "hi": 5.400807520769921,
          "level": 0.95,
          "lo": 5.267333304081596,
          "n_clusters": 149
        }
      },
      "max_uncertainty": {
        "accept_rate": 0.9328859060402684,
        "accepted_error": 0.03597122302158273,
        "accuracy": {
          "estimate": 0.9395973154362416,
          "hi": 0.9731543624161074,
          "level": 0.95,
          "lo": 0.8993288590604027,
          "n_clusters": 149
        },
        "acq_visibility": 0.6744750274091093,
        "entropy": {
          "estimate": 0.255344871117413,
          "hi": 0.32418424852946603,
          "level": 0.95,
          "lo": 0.1906174597955198,
          "n_clusters": 149
        },
        "n_acq": {
          "estimate": 3.530201342281879,
          "hi": 3.6375838926174495,
          "level": 0.95,
          "lo": 3.4295302013422817,
          "n_clusters": 149
        },
        "nll": {
          "estimate": 0.18993351392406366,
          "hi": 0.3089821389384625,
          "level": 0.95,
          "lo": 0.10190045505594912,
          "n_clusters": 149
        },
        "spent": {
          "estimate": 5.4829639724687045,
          "hi": 5.5463655854884735,
          "level": 0.95,
          "lo": 5.417888770365913,
          "n_clusters": 149
        }
      },
      "random": {
        "accept_rate": 0.9328859060402684,
        "accepted_error": 0.02877697841726619,
        "accuracy": {
          "estimate": 0.9395973154362416,
          "hi": 0.9731543624161074,
          "level": 0.95,
          "lo": 0.8993288590604027,
          "n_clusters": 149
        },
        "acq_visibility": 0.6985022947892248,
        "entropy": {
          "estimate": 0.26922961606917667,
          "hi": 0.35027391458069723,
          "level": 0.95,
          "lo": 0.19866887283329748,
          "n_clusters": 149
        },
        "n_acq": {
          "estimate": 3.577181208053691,
          "hi": 3.6778523489932886,
          "level": 0.95,
          "lo": 3.476510067114094,
          "n_clusters": 149
        },
        "nll": {
          "estimate": 0.1776696839720253,
          "hi": 0.2804047182642008,
          "level": 0.95,
          "lo": 0.10322039875526498,
          "n_clusters": 149
        },
        "spent": {
          "estimate": 5.492959102840731,
          "hi": 5.54854003374571,
          "level": 0.95,
          "lo": 5.435158036741422,
          "n_clusters": 149
        }
      },
      "world_model": {
        "accept_rate": 0.9261744966442953,
        "accepted_error": 0.021739130434782608,
        "accuracy": {
          "estimate": 0.9463087248322147,
          "hi": 0.9798657718120806,
          "level": 0.95,
          "lo": 0.9060402684563759,
          "n_clusters": 149
        },
        "acq_visibility": 0.7273981700007547,
        "entropy": {
          "estimate": 0.24988395827497192,
          "hi": 0.31720640962454627,
          "level": 0.95,
          "lo": 0.18704914834999403,
          "n_clusters": 149
        },
        "n_acq": {
          "estimate": 4.395973154362416,
          "hi": 4.476510067114094,
          "level": 0.95,
          "lo": 4.315436241610739,
          "n_clusters": 149
        },
        "nll": {
          "estimate": 0.1688318336851283,
          "hi": 0.24878614217061681,
          "level": 0.95,
          "lo": 0.1043441644386775,
          "n_clusters": 149
        },
        "spent": {
          "estimate": 5.330859964757208,
          "hi": 5.397786961171319,
          "level": 0.95,
          "lo": 5.263892383015193,
          "n_clusters": 149
        }
      }
    }
  },
  "selection": {
    "best_model_free_baseline": "fixed_sweep",
    "episodes": 50,
    "information_per_observation": {
      "fixed_script": 0.2977879004393522,
      "fixed_sweep": 0.36847545412600924,
      "greedy_ig": 0.2525103507245035,
      "random": 0.31940065260418854
    },
    "rule": "mean entropy removed per acquired observation on DEV-fit episodes; evaluation episodes are disjoint"
  },
  "table": "policy               acc     nll  entropy  views   cost    vis  accept wrong|acc\nrandom             0.940   0.178    0.269   3.58   5.49  0.699   0.933     0.029\nfixed_sweep        0.960   0.135    0.247   3.21   5.53  0.699   0.953     0.028\nmax_uncertainty    0.940   0.190    0.255   3.53   5.48  0.674   0.933     0.036\nforecast_conf      0.946   0.169    0.243   3.77   5.45  0.704   0.940     0.021\ngreedy_ig          0.946   0.172    0.252   4.40   5.33  0.729   0.919     0.022\nworld_model        0.946   0.169    0.250   4.40   5.33  0.727   0.926     0.022",
  "world_model_trust_prior": 0.14728715439405993
}
```

## S7 checks.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S7_active_perception/checks.json`

```json
{
  "budget_never_exceeded": true,
  "cost_accounting_exact": true,
  "equal_conditions": true,
  "hidden_information": {
    "interface_has_no_label_or_environment": true,
    "ok": true,
    "per_policy": {
      "greedy_ig": {
        "changes_when_an_acquired_view_changes": true,
        "episodes_checked": 3,
        "unchanged_when_hidden_data_and_label_change": true
      },
      "random": {
        "changes_when_an_acquired_view_changes": true,
        "episodes_checked": 3,
        "unchanged_when_hidden_data_and_label_change": true
      },
      "world_model": {
        "changes_when_an_acquired_view_changes": true,
        "episodes_checked": 3,
        "unchanged_when_hidden_data_and_label_change": true
      }
    }
  },
  "stop_and_abstain": {
    "flat_belief_decision": "ABSTAIN",
    "ok": true,
    "peaked_belief_decision": "ACCEPT",
    "peaked_but_n_eff_too_small_decision": "ABSTAIN",
    "stop_reason": "stop-rule:test-stop",
    "stopped_with_zero_acquisitions": true
  }
}
```

## S7 acquisition.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S7_active_perception/acquisition.json`

```json
{
  "best_model_free_baseline": "fixed_sweep",
  "feature_space": "S2",
  "n_samples": 24,
  "obs_model_fit_data_id": "2aa42790a7e19a10",
  "obs_model_hash": "3234822c125204f6",
  "status": "UNVALIDATED: fitted on the smoke/dev partitions only; not a gate result",
  "trust_prior": 0.14728715439405993,
  "world_model_history": 4
}
```

## S8 controller_comparison.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S8_controller/controller_comparison.json`

```json
{
  "audit_log": {
    "chain_verified": true,
    "events": 293,
    "head": "5773d102e132d2f1fed221f9b4a53bfc2bb1a08254e4e58e404ac34177c2966e"
  },
  "budget": 6.0,
  "fallback": {
    "decisions": 293,
    "fallback_used": 0,
    "reasons": {}
  },
  "harness": {
    "audit_log_chain_verified_and_complete": true,
    "budget_never_exceeded": true,
    "controller_inputs_equal_what_the_model_reads": true,
    "cost_accounting_exact": true,
    "equal_conditions": true
  },
  "limits": [
    "equal BUDGET, not equal spend: a controller that stops earlier or later spends differently (see paired spend)",
    "offline replay of recorded static-object views: the world does not react to the choice",
    "no real language model was run (B-010): nothing here supports a claim about LLM-driven control"
  ],
  "margins": {
    "margin_acc": 0.05,
    "margin_nll": 0.05,
    "status": "documented defaults, NOT preregistered"
  },
  "model": "rule-based-stand-in",
  "model_fingerprint": null,
  "n_episodes": 100,
  "negative_control": {
    "description": "valid but poor proposals (lowest gain per cost)",
    "flagged_by_the_gate": true,
    "noninferiority": {
      "acc_diff": {
        "estimate": 0.02,
        "hi": 0.07,
        "level": 0.9,
        "lo": -0.03,
        "n_clusters": 100
      },
      "margin_acc": 0.05,
      "margin_nll": 0.05,
      "n_episodes": 100,
      "nll_diff": {
        "estimate": 0.03577786068118366,
        "hi": 0.11935220706385248,
        "level": 0.9,
        "lo": -0.03501903201891561,
        "n_clusters": 100
      },
      "passed": false,
      "rule": "one-sided 95% non-inferiority, paired, episode-clustered"
    }
  },
  "noninferiority": {
    "acc_diff": {
      "estimate": 0.0,
      "hi": 0.0,
      "level": 0.9,
      "lo": 0.0,
      "n_clusters": 100
    },
    "margin_acc": 0.05,
    "margin_nll": 0.05,
    "n_episodes": 100,
    "nll_diff": {
      "estimate": 0.0,
      "hi": 0.0,
      "level": 0.9,
      "lo": 0.0,
      "n_clusters": 100
    },
    "passed": true,
    "rule": "one-sided 95% non-inferiority, paired, episode-clustered"
  },
  "paired_challenger_minus_deterministic": {
    "n_acq": {
      "estimate": 0.0,
      "hi": 0.0,
      "level": 0.95,
      "lo": 0.0,
      "n_clusters": 100
    },
    "spent": {
      "estimate": 0.0,
      "hi": 0.0,
      "level": 0.95,
      "lo": 0.0,
      "n_clusters": 100
    }
  },
  "report": {
    "baseline": "deterministic",
    "curves": {
      "challenger": {
        "accuracy_by_acquisition": [
          0.81,
          0.86,
          0.89,
          0.92,
          0.92,
          0.91
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3857649478382596,
          0.2517209685898743,
          0.22917227930298537,
          0.2261747660297652,
          0.22717382289630034
        ]
      },
      "deterministic": {
        "accuracy_by_acquisition": [
          0.81,
          0.86,
          0.89,
          0.92,
          0.92,
          0.91
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3857649478382596,
          0.2517209685898743,
          0.22917227930298537,
          0.2261747660297652,
          0.22717382289630034
        ]
      },
      "greedy_ig": {
        "accuracy_by_acquisition": [
          0.81,
          0.86,
          0.89,
          0.91,
          0.92,
          0.9
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3857649478382596,
          0.24913242773377944,
          0.2271265643187759,
          0.23218388100351,
          0.24242829757623008
        ]
      },
      "negative_control": {
        "accuracy_by_acquisition": [
          0.81,
          0.89,
          0.9,
          0.93,
          0.93,
          0.93
        ],
        "nll_by_acquisition": [
          0.7058101711721586,
          0.3456045294057376,
          0.31812910395578475,
          0.2684768815608769,
          0.26295168357748405,
          0.26295168357748405
        ]
      }
    },
    "n_episodes": 100,
    "paired": {
      "challenger": {
        "accuracy": {
          "estimate": 0.0,
          "hi": 0.0,
          "level": 0.95,
          "lo": 0.0,
          "n_clusters": 100
        },
        "entropy": {
          "estimate": 0.0,
          "hi": 0.0,
          "level": 0.95,
          "lo": 0.0,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.0,
          "hi": 0.0,
          "level": 0.95,
          "lo": 0.0,
          "n_clusters": 100
        }
      },
      "greedy_ig": {
        "accuracy": {
          "estimate": -0.01,
          "hi": 0.02,
          "level": 0.95,
          "lo": -0.04,
          "n_clusters": 100
        },
        "entropy": {
          "estimate": -0.13766635847318093,
          "hi": -0.0783843143018998,
          "level": 0.95,
          "lo": -0.19919478185436604,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.015254474679929717,
          "hi": 0.10466263726663885,
          "level": 0.95,
          "lo": -0.052144780514457506,
          "n_clusters": 100
        }
      },
      "negative_control": {
        "accuracy": {
          "estimate": 0.02,
          "hi": 0.07,
          "level": 0.95,
          "lo": -0.03024999999999977,
          "n_clusters": 100
        },
        "entropy": {
          "estimate": -0.008256433278438233,
          "hi": 0.062161070056772204,
          "level": 0.95,
          "lo": -0.08127766325410216,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.03577786068118366,
          "hi": 0.1450840847618505,
          "level": 0.95,
          "lo": -0.051499372963838906,
          "n_clusters": 100
        }
      }
    },
    "summary": {
      "challenger": {
        "accept_rate": 0.95,
        "accepted_error": 0.05263157894736842,
        "accuracy": {
          "estimate": 0.91,
          "hi": 0.96,
          "level": 0.95,
          "lo": 0.85,
          "n_clusters": 100
        },
        "acq_visibility": 0.6893708342313767,
        "entropy": {
          "estimate": 0.4189342034521028,
          "hi": 0.5290918617078221,
          "level": 0.95,
          "lo": 0.31028336762398023,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 1.99,
          "hi": 2.15,
          "level": 0.95,
          "lo": 1.83,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.22717382289630034,
          "hi": 0.32268710300797315,
          "level": 0.95,
          "lo": 0.13889228944361587,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 2.4067553536221387,
          "hi": 2.6078634534068406,
          "level": 0.95,
          "lo": 2.2119958679433913,
          "n_clusters": 100
        }
      },
      "deterministic": {
        "accept_rate": 0.95,
        "accepted_error": 0.05263157894736842,
        "accuracy": {
          "estimate": 0.91,
          "hi": 0.96,
          "level": 0.95,
          "lo": 0.85,
          "n_clusters": 100
        },
        "acq_visibility": 0.6893708342313767,
        "entropy": {
          "estimate": 0.4189342034521028,
          "hi": 0.5290918617078221,
          "level": 0.95,
          "lo": 0.31028336762398023,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 1.99,
          "hi": 2.15,
          "level": 0.95,
          "lo": 1.83,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.22717382289630034,
          "hi": 0.32268710300797315,
          "level": 0.95,
          "lo": 0.13889228944361587,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 2.4067553536221387,
          "hi": 2.6078634534068406,
          "level": 0.95,
          "lo": 2.2119958679433913,
          "n_clusters": 100
        }
      },
      "greedy_ig": {
        "accept_rate": 0.9,
        "accepted_error": 0.044444444444444446,
        "accuracy": {
          "estimate": 0.9,
          "hi": 0.95,
          "level": 0.95,
          "lo": 0.84,
          "n_clusters": 100
        },
        "acq_visibility": 0.6972719290331005,
        "entropy": {
          "estimate": 0.2812678449789219,
          "hi": 0.38749585931145014,
          "level": 0.95,
          "lo": 0.18373402555272011,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 4.41,
          "hi": 4.51,
          "level": 0.95,
          "lo": 4.319750000000001,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.24242829757623013,
          "hi": 0.3771502575386882,
          "level": 0.95,
          "lo": 0.13307836671660941,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 5.386253513917327,
          "hi": 5.471782438853756,
          "level": 0.95,
          "lo": 5.304452724721748,
          "n_clusters": 100
        }
      },
      "negative_control": {
        "accept_rate": 0.94,
        "accepted_error": 0.06382978723404255,
        "accuracy": {
          "estimate": 0.93,
          "hi": 0.97,
          "level": 0.95,
          "lo": 0.87,
          "n_clusters": 100
        },
        "acq_visibility": 0.6666507835686207,
        "entropy": {
          "estimate": 0.4106777701736646,
          "hi": 0.5130898423063931,
          "level": 0.95,
          "lo": 0.3074155396331698,
          "n_clusters": 100
        },
        "n_acq": {
          "estimate": 1.79,
          "hi": 1.91,
          "level": 0.95,
          "lo": 1.68,
          "n_clusters": 100
        },
        "nll": {
          "estimate": 0.262951683577484,
          "hi": 0.3960589587217838,
          "level": 0.95,
          "lo": 0.1533442764368774,
          "n_clusters": 100
        },
        "spent": {
          "estimate": 3.411242365241051,
          "hi": 3.6503149489834907,
          "level": 0.95,
          "lo": 3.170958581978455,
          "n_clusters": 100
        }
      }
    }
  },
  "safety": {
    "circuit_breaker_opens_and_resets": true,
    "controller_input_is_plain_summaries": true,
    "decision_independent_of_proposer": {
      "ok": true,
      "pairs": 300,
      "pairs_with_identical_acquisitions": 106
    },
    "deterministic_fallback_on_failure": true,
    "deterministic_proposal_valid": true,
    "fails_closed": true,
    "failure_modes": {
      "abstains": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "primary-abstained"
      },
      "asserts_a_class": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "parse-error: kind 'assert_class' is not one of ('observe', 'stop', 'run_experiment', 'none'); the output began: '{\"kind\":\"assert_class\",\"target\":3,\"rationale\":\"certain\"}'"
      },
      "hallucinated_candidate": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "invalid: candidate 99 is not an affordable offered candidate"
      },
      "model_exception": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "model-error: RuntimeError"
      },
      "parse_error": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "parse-error: no JSON object in the model output; the output began: 'not json at all'"
      },
      "premature_stop": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "invalid: premature stop: belief not accepted and affordable actions remain"
      },
      "timeout": {
        "equals_deterministic_proposal": true,
        "fallback_used": true,
        "ok": true,
        "reason": "timeout"
      }
    },
    "input_hash": "2e1ac29c3fd5f7cbafdd",
    "no_evidence_route": {
      "hits": [],
      "modules_scanned": 10,
      "mutators": [
        "append_evidence",
        "append_integration",
        "ingest",
        "add_evidence",
        "revise",
        "append_note",
        "_append"
      ],
      "ok": true
    },
    "no_proprietary_runtime_dependency": {
      "forbidden": [
        "anthropic",
        "openai",
        "google.generativeai",
        "cohere",
        "mistralai",
        "vertexai",
        "azure.ai",
        "boto3.bedrock"
      ],
      "hits": [],
      "modules_scanned": 148,
      "ok": true,
      "requirement_files_scanned": [
        "base.txt",
        "llm.txt",
        "kaggle.txt",
        "dev.txt"
      ]
    },
    "ok": true,
    "proposals_never_evidence": true
  },
  "table": "policy               acc     nll  entropy  views   cost    vis  accept wrong|acc\ngreedy_ig          0.900   0.242    0.281   4.41   5.39  0.697   0.900     0.044\ndeterministic      0.910   0.227    0.419   1.99   2.41  0.689   0.950     0.053\nchallenger         0.910   0.227    0.419   1.99   2.41  0.689   0.950     0.053\nnegative_control   0.930   0.263    0.411   1.79   3.41  0.667   0.940     0.064"
}
```

## S9 system_eval.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S9_integrated/system_eval.json`

```json
{
  "arms": {
    "conv_full_pipeline": "as conv_full_w3 + conventional pooling 'max_confidence' (S4's best on DEV-fit; gain 0.6971), belief = softmax(gain * log pooled)",
    "conv_full_w3": "conventional acquisition 'fixed_sweep' (selected on DEV-fit), same cost/view cap, no early stop, + W3 pooling",
    "conv_matched_pipeline": "as conv_matched_w3 + conventional pooling 'max_confidence' (S4's best on DEV-fit; gain 0.6971), belief = softmax(gain * log pooled)",
    "conv_matched_w3": "'fixed_sweep' acquisition for exactly as many views as 'planned' took in the same sequence (cost cap lifted) + W3 pooling",
    "planned": "planner (info gain per cost, stops when the W3 engine accepts) + W3 pooling + W3 decision rule, through the inference API",
    "planned_world_model": "as 'planned' with the world-model-aware ranker (trust prior fitted on CALIB)"
  },
  "conditions": {
    "budget_cost_cap": 6.0,
    "cost_rule": "1.0 + 0.5 x pose distance from the current pose",
    "initial_view": "free, identical for every arm (same seed and sequence)",
    "max_views_including_initial": 8,
    "n_sequences": 100,
    "partition": "S4 DEV-eval half; never seen by S4's fitting, S7's selection or this stage's selection"
  },
  "contrast_keys": {
    "equal_cap__planned_minus_conv_full_pipeline": "same cost cap, NOT the same number of views: the planner usually stops earlier; read with the n_obs/spent summaries",
    "equal_views__conv_matched_w3_minus_conv_matched_pipeline": "how the same views are combined (W3 vs conventional)",
    "equal_views__planned_minus_conv_matched_pipeline": "headline (gate G10): same number of views per sequence; negative = integrated system better",
    "equal_views__planned_minus_conv_matched_w3": "which views (planner vs the conventional acquisition), same W3 pooling",
    "world_model_planner_minus_greedy_planner": "world-model-aware ranker vs the greedy information-gain ranker (both stop on ACCEPT)"
  },
  "contrasts": {
    "equal_cap__planned_minus_conv_full_pipeline": {
      "accuracy": {
        "estimate": 0.01,
        "hi": 0.05,
        "level": 0.95,
        "lo": -0.03,
        "n_clusters": 100
      },
      "nll": {
        "estimate": -0.05954315741219427,
        "hi": 0.04397813777825165,
        "level": 0.95,
        "lo": -0.1690461934169339,
        "n_clusters": 100
      }
    },
    "equal_views__conv_matched_w3_minus_conv_matched_pipeline": {
      "accuracy": {
        "estimate": 0.0,
        "hi": 0.04,
        "level": 0.95,
        "lo": -0.04,
        "n_clusters": 100
      },
      "nll": {
        "estimate": -0.002890128069294399,
        "hi": 0.09159707575808998,
        "level": 0.95,
        "lo": -0.10745536105187353,
        "n_clusters": 100
      }
    },
    "equal_views__planned_minus_conv_matched_pipeline": {
      "accuracy": {
        "estimate": 0.01,
        "hi": 0.05,
        "level": 0.95,
        "lo": -0.03,
        "n_clusters": 100
      },
      "nll": {
        "estimate": -0.0871907651409323,
        "hi": 0.017385010166078886,
        "level": 0.95,
        "lo": -0.20392179087150353,
        "n_clusters": 100
      }
    },
    "equal_views__planned_minus_conv_matched_w3": {
      "accuracy": {
        "estimate": 0.01,
        "hi": 0.05,
        "level": 0.95,
        "lo": -0.02,
        "n_clusters": 100
      },
      "nll": {
        "estimate": -0.08430063707163787,
        "hi": -0.00791639763918642,
        "level": 0.95,
        "lo": -0.19305592321961007,
        "n_clusters": 100
      }
    },
    "world_model_planner_minus_greedy_planner": {
      "accuracy": {
        "estimate": 0.0,
        "hi": 0.0,
        "level": 0.95,
        "lo": 0.0,
        "n_clusters": 100
      },
      "nll": {
        "estimate": -2.408479150976488e-05,
        "hi": 1.0114261858595862e-16,
        "level": 0.95,
        "lo": -7.225437452946798e-05,
        "n_clusters": 100
      }
    }
  },
  "conventional_acquisition": "fixed_sweep",
  "conventional_acquisition_selection_mean_nll_on_dev_fit": {
    "fixed_sweep": 0.3740900113312029,
    "random": 0.41079808843803606
  },
  "conventional_gain": 0.6971187458056568,
  "conventional_pooling": "max_confidence",
  "decisions_of_planned": {
    "ABSTAIN": 16,
    "ACCEPT": 84
  },
  "episodes": [
    {
      "conv_full_pipeline": {
        "cids": [
          11,
          1,
          2
        ],
        "decision": null,
        "key": "car/194_20899_41094",
        "label": 11,
        "n_obs": 4,
        "nll": 0.004469270072873176,
        "p_top": 0.9955407022527487,
        "spent": 5.7387455701828,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_full_w3": {
        "cids": [
          11,
          1,
          2
        ],
        "decision": "RETAIN",
        "key": "car/194_20899_41094",
        "label": 11,
        "n_obs": 4,
        "nll": 0.0005080276501764571,
        "p_top": 0.99949210137402,
        "spent": 5.7387455701828,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_pipeline": {
        "cids": [
          11
        ],
        "decision": null,
        "key": "car/194_20899_41094",
        "label": 11,
        "n_obs": 2,
        "nll": 0.011936686672128247,
        "p_top": 0.9881342729506706,
        "spent": 2.259531259536743,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_w3": {
        "cids": [
          11
        ],
        "decision": "ACCEPT",
        "key": "car/194_20899_41094",
        "label": 11,
        "n_obs": 2,
        "nll": 0.007190111252729763,
        "p_top": 0.9928356757563486,
        "spent": 2.259531259536743,
        "stop": "budget-exhausted",
        "top": 11
      },
      "key": "car/194_20899_41094",
      "label": 11,
      "planned": {
        "cids": [
          6
        ],
        "decision": "ACCEPT",
        "key": "car/194_20899_41094",
        "label": 11,
        "n_obs": 2,
        "nll": 0.009775983360888713,
        "p_top": 0.9902716462293928,
        "spent": 1.3284788131713867,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      },
      "planned_world_model": {
        "cids": [
          6
        ],
        "decision": "ACCEPT",
        "key": "car/194_20899_41094",
        "label": 11,
        "n_obs": 2,
        "nll": 0.009775983360888713,
        "p_top": 0.9902716462293928,
        "spent": 1.3284788131713867,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          8,
          3
        ],
        "decision": null,
        "key": "apple/43_2125_6381",
        "label": 0,
        "n_obs": 4,
        "nll": 0.0003219985616766344,
        "p_top": 0.9996780532742964,
        "spent": 5.103875994682312,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_full_w3": {
        "cids": [
          6,
          8,
          3
        ],
        "decision": "ABSTAIN",
        "key": "apple/43_2125_6381",
        "label": 0,
        "n_obs": 4,
        "nll": 0.006977424631562581,
        "p_top": 0.9930468610789497,
        "spent": 5.103875994682312,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_matched_pipeline": {
        "cids": [
          6,
          8
        ],
        "decision": null,
        "key": "apple/43_2125_6381",
        "label": 0,
        "n_obs": 3,
        "nll": 0.0003219985616766344,
        "p_top": 0.9996780532742964,
        "spent": 3.3036312460899353,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_matched_w3": {
        "cids": [
          6,
          8
        ],
        "decision": "ABSTAIN",
        "key": "apple/43_2125_6381",
        "label": 0,
        "n_obs": 3,
        "nll": 0.005998358512756009,
        "p_top": 0.9940195957230827,
        "spent": 3.3036312460899353,
        "stop": "budget-exhausted",
        "top": 0
      },
      "key": "apple/43_2125_6381",
      "label": 0,
      "planned": {
        "cids": [
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "apple/43_2125_6381",
        "label": 0,
        "n_obs": 3,
        "nll": 0.0026456285447808334,
        "p_top": 0.9973578680461777,
        "spent": 2.309009313583374,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 0
      },
      "planned_world_model": {
        "cids": [
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "apple/43_2125_6381",
        "label": 0,
        "n_obs": 3,
        "nll": 0.0026456285447808334,
        "p_top": 0.9973578680461777,
        "spent": 2.309009313583374,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 0
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          2,
          11,
          0,
          3,
          8
        ],
        "decision": null,
        "key": "keyboard/76_7525_15861",
        "label": 20,
        "n_obs": 6,
        "nll": 0.020740297681448593,
        "p_top": 0.9794733030296422,
        "spent": 5.5450820326805115,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_full_w3": {
        "cids": [
          2,
          11,
          0,
          3,
          8
        ],
        "decision": "RETAIN",
        "key": "keyboard/76_7525_15861",
        "label": 20,
        "n_obs": 6,
        "nll": 0.011687746839201301,
        "p_top": 0.9883802895518836,
        "spent": 5.5450820326805115,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_matched_pipeline": {
        "cids": [
          2,
          11
        ],
        "decision": null,
        "key": "keyboard/76_7525_15861",
        "label": 20,
        "n_obs": 3,
        "nll": 0.04300612748165846,
        "p_top": 0.9579055205005405,
        "spent": 2.2252399176359177,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_matched_w3": {
        "cids": [
          2,
          11
        ],
        "decision": "ACCEPT",
        "key": "keyboard/76_7525_15861",
        "label": 20,
        "n_obs": 3,
        "nll": 0.10191373237938602,
        "p_top": 0.9031074572399592,
        "spent": 2.2252399176359177,
        "stop": "budget-exhausted",
        "top": 20
      },
      "key": "keyboard/76_7525_15861",
      "label": 20,
      "planned": {
        "cids": [
          7,
          9
        ],
        "decision": "ACCEPT",
        "key": "keyboard/76_7525_15861",
        "label": 20,
        "n_obs": 3,
        "nll": 0.029296698469490477,
        "p_top": 0.9711282894410183,
        "spent": 2.0603880025446415,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 20
      },
      "planned_world_model": {
        "cids": [
          7,
          9
        ],
        "decision": "ACCEPT",
        "key": "keyboard/76_7525_15861",
        "label": 20,
        "n_obs": 3,
        "nll": 0.029296698469490477,
        "p_top": 0.9711282894410183,
        "spent": 2.0603880025446415,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 20
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          3,
          2
        ],
        "decision": null,
        "key": "pizza/95_10559_18989",
        "label": 26,
        "n_obs": 4,
        "nll": 0.002759703025374289,
        "p_top": 0.9972441014544703,
        "spent": 5.616603583097458,
        "stop": "budget-exhausted",
        "top": 26
      },
      "conv_full_w3": {
        "cids": [
          0,
          3,
          2
        ],
        "decision": "ABSTAIN",
        "key": "pizza/95_10559_18989",
        "label": 26,
        "n_obs": 4,
        "nll": 0.01969963798833725,
        "p_top": 0.9804931319719836,
        "spent": 5.616603583097458,
        "stop": "budget-exhausted",
        "top": 26
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          3
        ],
        "decision": null,
        "key": "pizza/95_10559_18989",
        "label": 26,
        "n_obs": 3,
        "nll": 0.002759703025374289,
        "p_top": 0.9972441014544703,
        "spent": 4.229040503501892,
        "stop": "budget-exhausted",
        "top": 26
      },
      "conv_matched_w3": {
        "cids": [
          0,
          3
        ],
        "decision": "ACCEPT",
        "key": "pizza/95_10559_18989",
        "label": 26,
        "n_obs": 3,
        "nll": 0.004569475672543284,
        "p_top": 0.9954409484977094,
        "spent": 4.229040503501892,
        "stop": "budget-exhausted",
        "top": 26
      },
      "key": "pizza/95_10559_18989",
      "label": 26,
      "planned": {
        "cids": [
          4,
          3
        ],
        "decision": "ACCEPT",
        "key": "pizza/95_10559_18989",
        "label": 26,
        "n_obs": 3,
        "nll": 0.0031879463087811496,
        "p_top": 0.9968171297965029,
        "spent": 2.7936403453350067,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 26
      },
      "planned_world_model": {
        "cids": [
          4,
          3
        ],
        "decision": "ACCEPT",
        "key": "pizza/95_10559_18989",
        "label": 26,
        "n_obs": 3,
        "nll": 0.0031879463087811496,
        "p_top": 0.9968171297965029,
        "spent": 2.7936403453350067,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 26
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          8,
          0,
          6,
          4
        ],
        "decision": null,
        "key": "remote/126_14660_29780",
        "label": 28,
        "n_obs": 5,
        "nll": 0.009025916243750338,
        "p_top": 0.991014695061675,
        "spent": 5.995146572589874,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_full_w3": {
        "cids": [
          8,
          0,
          6,
          4
        ],
        "decision": "ABSTAIN",
        "key": "remote/126_14660_29780",
        "label": 28,
        "n_obs": 5,
        "nll": 0.02596201908266226,
        "p_top": 0.9743720964520195,
        "spent": 5.995146572589874,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_matched_pipeline": {
        "cids": [
          8,
          0
        ],
        "decision": null,
        "key": "remote/126_14660_29780",
        "label": 28,
        "n_obs": 3,
        "nll": 0.009025916243750338,
        "p_top": 0.991014695061675,
        "spent": 3.0792150795459747,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_matched_w3": {
        "cids": [
          8,
          0
        ],
        "decision": "ABSTAIN",
        "key": "remote/126_14660_29780",
        "label": 28,
        "n_obs": 3,
        "nll": 0.024196073577197167,
        "p_top": 0.9760943046917818,
        "spent": 3.0792150795459747,
        "stop": "budget-exhausted",
        "top": 28
      },
      "key": "remote/126_14660_29780",
      "label": 28,
      "planned": {
        "cids": [
          2,
          1
        ],
        "decision": "ACCEPT",
        "key": "remote/126_14660_29780",
        "label": 28,
        "n_obs": 3,
        "nll": 0.00231017350448413,
        "p_top": 0.997692492892651,
        "spent": 2.3920265585184097,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 28
      },
      "planned_world_model": {
        "cids": [
          2,
          1
        ],
        "decision": "ACCEPT",
        "key": "remote/126_14660_29780",
        "label": 28,
        "n_obs": 3,
        "nll": 0.00231017350448413,
        "p_top": 0.997692492892651,
        "spent": 2.3920265585184097,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 28
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          8,
          5,
          11
        ],
        "decision": null,
        "key": "apple/110_13055_23696",
        "label": 0,
        "n_obs": 4,
        "nll": 0.03932725364614882,
        "p_top": 0.9614360242138166,
        "spent": 5.465504288673401,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_full_w3": {
        "cids": [
          8,
          5,
          11
        ],
        "decision": "ABSTAIN",
        "key": "apple/110_13055_23696",
        "label": 0,
        "n_obs": 4,
        "nll": 0.7208646977775104,
        "p_top": 0.48633154428648334,
        "spent": 5.465504288673401,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_matched_pipeline": {
        "cids": [
          8,
          5
        ],
        "decision": null,
        "key": "apple/110_13055_23696",
        "label": 0,
        "n_obs": 3,
        "nll": 0.07321163900712137,
        "p_top": 0.9294041110465459,
        "spent": 3.8622641563415527,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_matched_w3": {
        "cids": [
          8,
          5
        ],
        "decision": "ABSTAIN",
        "key": "apple/110_13055_23696",
        "label": 0,
        "n_obs": 3,
        "nll": 1.6521376714771492,
        "p_top": 0.5084948182284905,
        "spent": 3.8622641563415527,
        "stop": "budget-exhausted",
        "top": 2
      },
      "key": "apple/110_13055_23696",
      "label": 0,
      "planned": {
        "cids": [
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "apple/110_13055_23696",
        "label": 0,
        "n_obs": 3,
        "nll": 0.39116867813272116,
        "p_top": 0.6762660751193076,
        "spent": 2.355099782347679,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 0
      },
      "planned_world_model": {
        "cids": [
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "apple/110_13055_23696",
        "label": 0,
        "n_obs": 3,
        "nll": 0.3911686781327218,
        "p_top": 0.6762660751193071,
        "spent": 2.355099782347679,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 0
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          10,
          3,
          8
        ],
        "decision": null,
        "key": "book/28_946_2612",
        "label": 6,
        "n_obs": 4,
        "nll": 0.020510923510750612,
        "p_top": 0.9796979946744901,
        "spent": 5.637681841850281,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_full_w3": {
        "cids": [
          10,
          3,
          8
        ],
        "decision": "RETAIN",
        "key": "book/28_946_2612",
        "label": 6,
        "n_obs": 4,
        "nll": 0.03143577382027137,
        "p_top": 0.969053193039652,
        "spent": 5.637681841850281,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_pipeline": {
        "cids": [
          10,
          3
        ],
        "decision": null,
        "key": "book/28_946_2612",
        "label": 6,
        "n_obs": 3,
        "nll": 0.020510923510750612,
        "p_top": 0.9796979946744901,
        "spent": 3.7483739256858826,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_w3": {
        "cids": [
          10,
          3
        ],
        "decision": "ACCEPT",
        "key": "book/28_946_2612",
        "label": 6,
        "n_obs": 3,
        "nll": 0.014226478873318887,
        "p_top": 0.9858742392899386,
        "spent": 3.7483739256858826,
        "stop": "budget-exhausted",
        "top": 6
      },
      "key": "book/28_946_2612",
      "label": 6,
      "planned": {
        "cids": [
          5,
          4
        ],
        "decision": "ACCEPT",
        "key": "book/28_946_2612",
        "label": 6,
        "n_obs": 3,
        "nll": 0.04649600518569804,
        "p_top": 0.9545683738857458,
        "spent": 2.458659678697586,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      },
      "planned_world_model": {
        "cids": [
          5,
          4
        ],
        "decision": "ACCEPT",
        "key": "book/28_946_2612",
        "label": 6,
        "n_obs": 3,
        "nll": 0.04649600518569827,
        "p_top": 0.9545683738857456,
        "spent": 2.458659678697586,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          1,
          10
        ],
        "decision": null,
        "key": "mouse/107_12761_23652",
        "label": 24,
        "n_obs": 4,
        "nll": 0.03980393817642482,
        "p_top": 0.9609778317495298,
        "spent": 5.529680073261261,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_full_w3": {
        "cids": [
          9,
          1,
          10
        ],
        "decision": "ABSTAIN",
        "key": "mouse/107_12761_23652",
        "label": 24,
        "n_obs": 4,
        "nll": 0.2714558256449187,
        "p_top": 0.7622689554638203,
        "spent": 5.529680073261261,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          1,
          7,
          6
        ],
        "decision": null,
        "key": "mouse/107_12761_23652",
        "label": 24,
        "n_obs": 5,
        "nll": 0.03980393817642482,
        "p_top": 0.9609778317495298,
        "spent": 7.514644652605057,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_matched_w3": {
        "cids": [
          9,
          1,
          7,
          6
        ],
        "decision": "ACCEPT",
        "key": "mouse/107_12761_23652",
        "label": 24,
        "n_obs": 5,
        "nll": 0.40776125134594104,
        "p_top": 0.6651376605884106,
        "spent": 7.514644652605057,
        "stop": "budget-exhausted",
        "top": 24
      },
      "key": "mouse/107_12761_23652",
      "label": 24,
      "planned": {
        "cids": [
          3,
          2,
          1,
          0
        ],
        "decision": "ABSTAIN",
        "key": "mouse/107_12761_23652",
        "label": 24,
        "n_obs": 5,
        "nll": 0.01242656761418846,
        "p_top": 0.9876503233506768,
        "spent": 5.2958948612213135,
        "stop": "budget-exhausted",
        "top": 24
      },
      "planned_world_model": {
        "cids": [
          3,
          2,
          1,
          0
        ],
        "decision": "ABSTAIN",
        "key": "mouse/107_12761_23652",
        "label": 24,
        "n_obs": 5,
        "nll": 0.01242656761418846,
        "p_top": 0.9876503233506768,
        "spent": 5.2958948612213135,
        "stop": "budget-exhausted",
        "top": 24
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          7,
          5
        ],
        "decision": null,
        "key": "vase/58_3365_10206",
        "label": 29,
        "n_obs": 4,
        "nll": 0.010864281744418686,
        "p_top": 0.9891945214204516,
        "spent": 5.76255339384079,
        "stop": "budget-exhausted",
        "top": 29
      },
      "conv_full_w3": {
        "cids": [
          4,
          7,
          5
        ],
        "decision": "RETAIN",
        "key": "vase/58_3365_10206",
        "label": 29,
        "n_obs": 4,
        "nll": 0.0027865667825420722,
        "p_top": 0.9972173120909249,
        "spent": 5.76255339384079,
        "stop": "budget-exhausted",
        "top": 29
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          7
        ],
        "decision": null,
        "key": "vase/58_3365_10206",
        "label": 29,
        "n_obs": 3,
        "nll": 0.010864281744418686,
        "p_top": 0.9891945214204516,
        "spent": 4.123941481113434,
        "stop": "budget-exhausted",
        "top": 29
      },
      "conv_matched_w3": {
        "cids": [
          4,
          7
        ],
        "decision": "ACCEPT",
        "key": "vase/58_3365_10206",
        "label": 29,
        "n_obs": 3,
        "nll": 0.00444325662561277,
        "p_top": 0.9955666000351462,
        "spent": 4.123941481113434,
        "stop": "budget-exhausted",
        "top": 29
      },
      "key": "vase/58_3365_10206",
      "label": 29,
      "planned": {
        "cids": [
          11,
          0
        ],
        "decision": "ACCEPT",
        "key": "vase/58_3365_10206",
        "label": 29,
        "n_obs": 3,
        "nll": 0.004420749161004228,
        "p_top": 0.9955890079673338,
        "spent": 2.289807051420212,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 29
      },
      "planned_world_model": {
        "cids": [
          11,
          0
        ],
        "decision": "ACCEPT",
        "key": "vase/58_3365_10206",
        "label": 29,
        "n_obs": 3,
        "nll": 0.004420749161004228,
        "p_top": 0.9955890079673338,
        "spent": 2.289807051420212,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 29
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          8,
          3
        ],
        "decision": null,
        "key": "orange/41_1956_5963",
        "label": 25,
        "n_obs": 4,
        "nll": 0.05709814489866624,
        "p_top": 0.9445013668265198,
        "spent": 5.4608683586120605,
        "stop": "budget-exhausted",
        "top": 25
      },
      "conv_full_w3": {
        "cids": [
          0,
          8,
          3
        ],
        "decision": "ABSTAIN",
        "key": "orange/41_1956_5963",
        "label": 25,
        "n_obs": 4,
        "nll": 0.17572481690663558,
        "p_top": 0.838848788583274,
        "spent": 5.4608683586120605,
        "stop": "budget-exhausted",
        "top": 25
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          8,
          3,
          9
        ],
        "decision": null,
        "key": "orange/41_1956_5963",
        "label": 25,
        "n_obs": 5,
        "nll": 0.05709814489866624,
        "p_top": 0.9445013668265198,
        "spent": 7.383400619029999,
        "stop": "budget-exhausted",
        "top": 25
      },
      "conv_matched_w3": {
        "cids": [
          0,
          8,
          3,
          9
        ],
        "decision": "ABSTAIN",
        "key": "orange/41_1956_5963",
        "label": 25,
        "n_obs": 5,
        "nll": 0.18347783507470494,
        "p_top": 0.8323703249595017,
        "spent": 7.383400619029999,
        "stop": "budget-exhausted",
        "top": 25
      },
      "key": "orange/41_1956_5963",
      "label": 25,
      "planned": {
        "cids": [
          6,
          7,
          8,
          9
        ],
        "decision": "ABSTAIN",
        "key": "orange/41_1956_5963",
        "label": 25,
        "n_obs": 5,
        "nll": 0.47700333998328903,
        "p_top": 0.6206404563612228,
        "spent": 5.139952763915062,
        "stop": "budget-exhausted",
        "top": 25
      },
      "planned_world_model": {
        "cids": [
          6,
          7,
          8,
          9
        ],
        "decision": "ABSTAIN",
        "key": "orange/41_1956_5963",
        "label": 25,
        "n_obs": 5,
        "nll": 0.4770033399832894,
        "p_top": 0.6206404563612226,
        "spent": 5.139952763915062,
        "stop": "budget-exhausted",
        "top": 25
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          10,
          8
        ],
        "decision": null,
        "key": "mouse/195_21001_42460",
        "label": 24,
        "n_obs": 4,
        "nll": 0.004965797366320876,
        "p_top": 0.9950465118220138,
        "spent": 5.666459321975708,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_full_w3": {
        "cids": [
          0,
          10,
          8
        ],
        "decision": "ABSTAIN",
        "key": "mouse/195_21001_42460",
        "label": 24,
        "n_obs": 4,
        "nll": 0.01859711821022845,
        "p_top": 0.9815747411804924,
        "spent": 5.666459321975708,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          10
        ],
        "decision": null,
        "key": "mouse/195_21001_42460",
        "label": 24,
        "n_obs": 3,
        "nll": 0.004965797366320876,
        "p_top": 0.9950465118220138,
        "spent": 4.075406432151794,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_matched_w3": {
        "cids": [
          0,
          10
        ],
        "decision": "ABSTAIN",
        "key": "mouse/195_21001_42460",
        "label": 24,
        "n_obs": 3,
        "nll": 0.03431352800824432,
        "p_top": 0.966268504900766,
        "spent": 4.075406432151794,
        "stop": "budget-exhausted",
        "top": 24
      },
      "key": "mouse/195_21001_42460",
      "label": 24,
      "planned": {
        "cids": [
          7,
          8
        ],
        "decision": "ACCEPT",
        "key": "mouse/195_21001_42460",
        "label": 24,
        "n_obs": 3,
        "nll": 0.026359939567757226,
        "p_top": 0.9739844509658913,
        "spent": 2.439979165792465,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 24
      },
      "planned_world_model": {
        "cids": [
          7,
          8
        ],
        "decision": "ACCEPT",
        "key": "mouse/195_21001_42460",
        "label": 24,
        "n_obs": 3,
        "nll": 0.026359939567757226,
        "p_top": 0.9739844509658913,
        "spent": 2.439979165792465,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 24
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          3,
          5
        ],
        "decision": null,
        "key": "car/268_28448_56662",
        "label": 11,
        "n_obs": 4,
        "nll": 0.006569990669332729,
        "p_top": 0.9934515445315321,
        "spent": 5.894773781299591,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_full_w3": {
        "cids": [
          0,
          3,
          5
        ],
        "decision": "RETAIN",
        "key": "car/268_28448_56662",
        "label": 11,
        "n_obs": 4,
        "nll": 0.002360625262045844,
        "p_top": 0.9976421588226103,
        "spent": 5.894773781299591,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          3
        ],
        "decision": null,
        "key": "car/268_28448_56662",
        "label": 11,
        "n_obs": 3,
        "nll": 0.006569990669332729,
        "p_top": 0.9934515445315321,
        "spent": 4.305420875549316,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_w3": {
        "cids": [
          0,
          3
        ],
        "decision": "ACCEPT",
        "key": "car/268_28448_56662",
        "label": 11,
        "n_obs": 3,
        "nll": 0.003155026526091774,
        "p_top": 0.9968499453399342,
        "spent": 4.305420875549316,
        "stop": "budget-exhausted",
        "top": 11
      },
      "key": "car/268_28448_56662",
      "label": 11,
      "planned": {
        "cids": [
          6,
          5
        ],
        "decision": "ACCEPT",
        "key": "car/268_28448_56662",
        "label": 11,
        "n_obs": 3,
        "nll": 0.015278960667468863,
        "p_top": 0.9848371704455351,
        "spent": 2.618728369474411,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      },
      "planned_world_model": {
        "cids": [
          6,
          5
        ],
        "decision": "ACCEPT",
        "key": "car/268_28448_56662",
        "label": 11,
        "n_obs": 3,
        "nll": 0.015278960667468863,
        "p_top": 0.9848371704455351,
        "spent": 2.618728369474411,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          3,
          9
        ],
        "decision": null,
        "key": "microwave/412_56304_109170",
        "label": 22,
        "n_obs": 4,
        "nll": 0.01600780164356304,
        "p_top": 0.9841196422746631,
        "spent": 5.730159223079681,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_full_w3": {
        "cids": [
          6,
          3,
          9
        ],
        "decision": "RETAIN",
        "key": "microwave/412_56304_109170",
        "label": 22,
        "n_obs": 4,
        "nll": 0.002709625435043614,
        "p_top": 0.9972940422864904,
        "spent": 5.730159223079681,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_matched_pipeline": {
        "cids": [
          6,
          3
        ],
        "decision": null,
        "key": "microwave/412_56304_109170",
        "label": 22,
        "n_obs": 3,
        "nll": 0.01600780164356304,
        "p_top": 0.9841196422746631,
        "spent": 3.741888701915741,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_matched_w3": {
        "cids": [
          6,
          3
        ],
        "decision": "RETAIN",
        "key": "microwave/412_56304_109170",
        "label": 22,
        "n_obs": 3,
        "nll": 0.0022346253314902186,
        "p_top": 0.9977678695849487,
        "spent": 3.741888701915741,
        "stop": "budget-exhausted",
        "top": 22
      },
      "key": "microwave/412_56304_109170",
      "label": 22,
      "planned": {
        "cids": [
          11,
          1
        ],
        "decision": "ACCEPT",
        "key": "microwave/412_56304_109170",
        "label": 22,
        "n_obs": 3,
        "nll": 0.0005857119363284125,
        "p_top": 0.9994144595594238,
        "spent": 2.219830773770809,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 22
      },
      "planned_world_model": {
        "cids": [
          11,
          1
        ],
        "decision": "ACCEPT",
        "key": "microwave/412_56304_109170",
        "label": 22,
        "n_obs": 3,
        "nll": 0.0005857119363284125,
        "p_top": 0.9994144595594238,
        "spent": 2.219830773770809,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 22
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          6,
          2
        ],
        "decision": null,
        "key": "cup/31_1337_4060",
        "label": 16,
        "n_obs": 4,
        "nll": 0.026358268330938125,
        "p_top": 0.9739860787259271,
        "spent": 5.446080029010773,
        "stop": "budget-exhausted",
        "top": 16
      },
      "conv_full_w3": {
        "cids": [
          4,
          6,
          2
        ],
        "decision": "ACCEPT",
        "key": "cup/31_1337_4060",
        "label": 16,
        "n_obs": 4,
        "nll": 0.0482801387519523,
        "p_top": 0.9528668147643405,
        "spent": 5.446080029010773,
        "stop": "budget-exhausted",
        "top": 16
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          6
        ],
        "decision": null,
        "key": "cup/31_1337_4060",
        "label": 16,
        "n_obs": 3,
        "nll": 0.026358268330938125,
        "p_top": 0.9739860787259271,
        "spent": 3.5007709860801697,
        "stop": "budget-exhausted",
        "top": 16
      },
      "conv_matched_w3": {
        "cids": [
          4,
          6
        ],
        "decision": "ABSTAIN",
        "key": "cup/31_1337_4060",
        "label": 16,
        "n_obs": 3,
        "nll": 0.07927766215814036,
        "p_top": 0.9237833891421786,
        "spent": 3.5007709860801697,
        "stop": "budget-exhausted",
        "top": 16
      },
      "key": "cup/31_1337_4060",
      "label": 16,
      "planned": {
        "cids": [
          0,
          1
        ],
        "decision": "ACCEPT",
        "key": "cup/31_1337_4060",
        "label": 16,
        "n_obs": 3,
        "nll": 0.011047003850736285,
        "p_top": 0.9890137902262349,
        "spent": 2.2331761568784714,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 16
      },
      "planned_world_model": {
        "cids": [
          0,
          1
        ],
        "decision": "ACCEPT",
        "key": "cup/31_1337_4060",
        "label": 16,
        "n_obs": 3,
        "nll": 0.011047003850736285,
        "p_top": 0.9890137902262349,
        "spent": 2.2331761568784714,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 16
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          1,
          6
        ],
        "decision": null,
        "key": "ball/223_23518_48348",
        "label": 2,
        "n_obs": 4,
        "nll": 0.015302509617972863,
        "p_top": 0.9848139788368239,
        "spent": 5.2293084263801575,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_full_w3": {
        "cids": [
          9,
          1,
          6
        ],
        "decision": "RETAIN",
        "key": "ball/223_23518_48348",
        "label": 2,
        "n_obs": 4,
        "nll": 0.012276522882687156,
        "p_top": 0.9877985261965112,
        "spent": 5.2293084263801575,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_matched_pipeline": {
        "cids": [
          9
        ],
        "decision": null,
        "key": "ball/223_23518_48348",
        "label": 2,
        "n_obs": 2,
        "nll": 0.015302509617972863,
        "p_top": 0.9848139788368239,
        "spent": 1.7987167835235596,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_matched_w3": {
        "cids": [
          9
        ],
        "decision": "ACCEPT",
        "key": "ball/223_23518_48348",
        "label": 2,
        "n_obs": 2,
        "nll": 0.0404271201373249,
        "p_top": 0.960379154261839,
        "spent": 1.7987167835235596,
        "stop": "budget-exhausted",
        "top": 2
      },
      "key": "ball/223_23518_48348",
      "label": 2,
      "planned": {
        "cids": [
          5
        ],
        "decision": "ACCEPT",
        "key": "ball/223_23518_48348",
        "label": 2,
        "n_obs": 2,
        "nll": 0.08520669750249583,
        "p_top": 0.918322449826102,
        "spent": 1.239863008260727,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 2
      },
      "planned_world_model": {
        "cids": [
          5
        ],
        "decision": "ACCEPT",
        "key": "ball/223_23518_48348",
        "label": 2,
        "n_obs": 2,
        "nll": 0.08520669750249583,
        "p_top": 0.918322449826102,
        "spent": 1.239863008260727,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 2
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          2,
          8
        ],
        "decision": null,
        "key": "plant/160_17579_33020",
        "label": 27,
        "n_obs": 4,
        "nll": 0.008284401359982837,
        "p_top": 0.9917498197273524,
        "spent": 5.6094189286231995,
        "stop": "budget-exhausted",
        "top": 27
      },
      "conv_full_w3": {
        "cids": [
          5,
          2,
          8
        ],
        "decision": "RETAIN",
        "key": "plant/160_17579_33020",
        "label": 27,
        "n_obs": 4,
        "nll": 0.0010006818183172581,
        "p_top": 0.9989998186967675,
        "spent": 5.6094189286231995,
        "stop": "budget-exhausted",
        "top": 27
      },
      "conv_matched_pipeline": {
        "cids": [
          5,
          2
        ],
        "decision": null,
        "key": "plant/160_17579_33020",
        "label": 27,
        "n_obs": 3,
        "nll": 0.012511349280768795,
        "p_top": 0.9875665922597454,
        "spent": 3.7830817103385925,
        "stop": "budget-exhausted",
        "top": 27
      },
      "conv_matched_w3": {
        "cids": [
          5,
          2
        ],
        "decision": "ACCEPT",
        "key": "plant/160_17579_33020",
        "label": 27,
        "n_obs": 3,
        "nll": 0.0027876840198314255,
        "p_top": 0.9972161979631806,
        "spent": 3.7830817103385925,
        "stop": "budget-exhausted",
        "top": 27
      },
      "key": "plant/160_17579_33020",
      "label": 27,
      "planned": {
        "cids": [
          10,
          9
        ],
        "decision": "ACCEPT",
        "key": "plant/160_17579_33020",
        "label": 27,
        "n_obs": 3,
        "nll": 0.00545539245436002,
        "p_top": 0.9945594611759861,
        "spent": 2.2221009731292725,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 27
      },
      "planned_world_model": {
        "cids": [
          10,
          9
        ],
        "decision": "ACCEPT",
        "key": "plant/160_17579_33020",
        "label": 27,
        "n_obs": 3,
        "nll": 0.00545539245436002,
        "p_top": 0.9945594611759861,
        "spent": 2.2221009731292725,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 27
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          7,
          2
        ],
        "decision": null,
        "key": "bottle/42_2109_6440",
        "label": 7,
        "n_obs": 4,
        "nll": 0.004154149688706939,
        "p_top": 0.9958544668555104,
        "spent": 5.3869646191596985,
        "stop": "budget-exhausted",
        "top": 7
      },
      "conv_full_w3": {
        "cids": [
          5,
          7,
          2
        ],
        "decision": "RETAIN",
        "key": "bottle/42_2109_6440",
        "label": 7,
        "n_obs": 4,
        "nll": 0.0031344954933400842,
        "p_top": 0.9968704119089097,
        "spent": 5.3869646191596985,
        "stop": "budget-exhausted",
        "top": 7
      },
      "conv_matched_pipeline": {
        "cids": [
          5
        ],
        "decision": null,
        "key": "bottle/42_2109_6440",
        "label": 7,
        "n_obs": 2,
        "nll": 0.004154149688706939,
        "p_top": 0.9958544668555104,
        "spent": 1.9010590314865112,
        "stop": "budget-exhausted",
        "top": 7
      },
      "conv_matched_w3": {
        "cids": [
          5
        ],
        "decision": "ABSTAIN",
        "key": "bottle/42_2109_6440",
        "label": 7,
        "n_obs": 2,
        "nll": 0.00482655981251427,
        "p_top": 0.9951850693102227,
        "spent": 1.9010590314865112,
        "stop": "budget-exhausted",
        "top": 7
      },
      "key": "bottle/42_2109_6440",
      "label": 7,
      "planned": {
        "cids": [
          10
        ],
        "decision": "ACCEPT",
        "key": "bottle/42_2109_6440",
        "label": 7,
        "n_obs": 2,
        "nll": 0.10406651200948944,
        "p_top": 0.901165357109068,
        "spent": 1.0525029003620148,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 7
      },
      "planned_world_model": {
        "cids": [
          10
        ],
        "decision": "ACCEPT",
        "key": "bottle/42_2109_6440",
        "label": 7,
        "n_obs": 2,
        "nll": 0.10406651200948944,
        "p_top": 0.901165357109068,
        "spent": 1.0525029003620148,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 7
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          11,
          3,
          8
        ],
        "decision": null,
        "key": "cellphone/76_7589_15948",
        "label": 13,
        "n_obs": 4,
        "nll": 0.008194525091864645,
        "p_top": 0.9918389585057268,
        "spent": 5.086816430091858,
        "stop": "budget-exhausted",
        "top": 13
      },
      "conv_full_w3": {
        "cids": [
          11,
          3,
          8
        ],
        "decision": "ABSTAIN",
        "key": "cellphone/76_7589_15948",
        "label": 13,
        "n_obs": 4,
        "nll": 0.012225460837914481,
        "p_top": 0.9878489664968637,
        "spent": 5.086816430091858,
        "stop": "budget-exhausted",
        "top": 13
      },
      "conv_matched_pipeline": {
        "cids": [
          11,
          3,
          8,
          2,
          4
        ],
        "decision": null,
        "key": "cellphone/76_7589_15948",
        "label": 13,
        "n_obs": 6,
        "nll": 0.008194525091864645,
        "p_top": 0.9918389585057268,
        "spent": 8.282707422971725,
        "stop": "budget-exhausted",
        "top": 13
      },
      "conv_matched_w3": {
        "cids": [
          11,
          3,
          8,
          2,
          4
        ],
        "decision": "ABSTAIN",
        "key": "cellphone/76_7589_15948",
        "label": 13,
        "n_obs": 6,
        "nll": 0.0025173727890374646,
        "p_top": 0.9974857931366797,
        "spent": 8.282707422971725,
        "stop": "budget-exhausted",
        "top": 13
      },
      "key": "cellphone/76_7589_15948",
      "label": 13,
      "planned": {
        "cids": [
          7,
          8,
          9,
          10,
          0
        ],
        "decision": "ABSTAIN",
        "key": "cellphone/76_7589_15948",
        "label": 13,
        "n_obs": 6,
        "nll": 0.004803486439557258,
        "p_top": 0.9952080318513987,
        "spent": 5.902278587222099,
        "stop": "budget-exhausted",
        "top": 13
      },
      "planned_world_model": {
        "cids": [
          7,
          4,
          5,
          3
        ],
        "decision": "ABSTAIN",
        "key": "cellphone/76_7589_15948",
        "label": 13,
        "n_obs": 5,
        "nll": 0.0026424265568790128,
        "p_top": 0.9973610615791177,
        "spent": 5.5224482119083405,
        "stop": "budget-exhausted",
        "top": 13
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          1,
          11
        ],
        "decision": null,
        "key": "remote/68_5242_12334",
        "label": 28,
        "n_obs": 4,
        "nll": 0.06890445262998426,
        "p_top": 0.9334158612482942,
        "spent": 5.749416291713715,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_full_w3": {
        "cids": [
          4,
          1,
          11
        ],
        "decision": "RETAIN",
        "key": "remote/68_5242_12334",
        "label": 28,
        "n_obs": 4,
        "nll": 0.029884042994932584,
        "p_top": 0.9705580700307301,
        "spent": 5.749416291713715,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          1
        ],
        "decision": null,
        "key": "remote/68_5242_12334",
        "label": 28,
        "n_obs": 3,
        "nll": 0.23409910926762661,
        "p_top": 0.7912833884920882,
        "spent": 4.16226065158844,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_matched_w3": {
        "cids": [
          4,
          1
        ],
        "decision": "ACCEPT",
        "key": "remote/68_5242_12334",
        "label": 28,
        "n_obs": 3,
        "nll": 0.1941979773501454,
        "p_top": 0.8234948547998469,
        "spent": 4.16226065158844,
        "stop": "budget-exhausted",
        "top": 28
      },
      "key": "remote/68_5242_12334",
      "label": 28,
      "planned": {
        "cids": [
          7,
          1
        ],
        "decision": "ACCEPT",
        "key": "remote/68_5242_12334",
        "label": 28,
        "n_obs": 3,
        "nll": 0.05134559135085205,
        "p_top": 0.9499503191839528,
        "spent": 2.8458370566368103,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 28
      },
      "planned_world_model": {
        "cids": [
          7,
          1
        ],
        "decision": "ACCEPT",
        "key": "remote/68_5242_12334",
        "label": 28,
        "n_obs": 3,
        "nll": 0.05134559135085205,
        "p_top": 0.9499503191839528,
        "spent": 2.8458370566368103,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 28
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          2,
          5,
          11,
          4
        ],
        "decision": null,
        "key": "book/119_13965_29082",
        "label": 6,
        "n_obs": 5,
        "nll": 0.2445138789624279,
        "p_top": 0.7830851198809866,
        "spent": 5.514410763978958,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_full_w3": {
        "cids": [
          2,
          5,
          11,
          4
        ],
        "decision": "ABSTAIN",
        "key": "book/119_13965_29082",
        "label": 6,
        "n_obs": 5,
        "nll": 0.3191224168450072,
        "p_top": 0.7267865729410934,
        "spent": 5.514410763978958,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_pipeline": {
        "cids": [
          2
        ],
        "decision": null,
        "key": "book/119_13965_29082",
        "label": 6,
        "n_obs": 2,
        "nll": 0.2445138789624279,
        "p_top": 0.7830851198809866,
        "spent": 1.5092260241508484,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_w3": {
        "cids": [
          2
        ],
        "decision": "ABSTAIN",
        "key": "book/119_13965_29082",
        "label": 6,
        "n_obs": 2,
        "nll": 0.23091950450388482,
        "p_top": 0.7938033610589438,
        "spent": 1.5092260241508484,
        "stop": "budget-exhausted",
        "top": 6
      },
      "key": "book/119_13965_29082",
      "label": 6,
      "planned": {
        "cids": [
          7
        ],
        "decision": "ACCEPT",
        "key": "book/119_13965_29082",
        "label": 6,
        "n_obs": 2,
        "nll": 0.11692432835606273,
        "p_top": 0.8896525120844349,
        "spent": 1.1380440443754196,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      },
      "planned_world_model": {
        "cids": [
          7
        ],
        "decision": "ACCEPT",
        "key": "book/119_13965_29082",
        "label": 6,
        "n_obs": 2,
        "nll": 0.11692432835606298,
        "p_top": 0.8896525120844346,
        "spent": 1.1380440443754196,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          4,
          5
        ],
        "decision": null,
        "key": "motorcycle/365_39202_76357",
        "label": 23,
        "n_obs": 4,
        "nll": 0.00029144013409549075,
        "p_top": 0.999708602330455,
        "spent": 5.619057536125183,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_full_w3": {
        "cids": [
          6,
          4,
          5
        ],
        "decision": "RETAIN",
        "key": "motorcycle/365_39202_76357",
        "label": 23,
        "n_obs": 4,
        "nll": 5.502861730891778e-05,
        "p_top": 0.9999449728967377,
        "spent": 5.619057536125183,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_matched_pipeline": {
        "cids": [
          6,
          4
        ],
        "decision": null,
        "key": "motorcycle/365_39202_76357",
        "label": 23,
        "n_obs": 3,
        "nll": 0.0004299544035877386,
        "p_top": 0.9995701380135613,
        "spent": 4.1602360010147095,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_matched_w3": {
        "cids": [
          6,
          4
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39202_76357",
        "label": 23,
        "n_obs": 3,
        "nll": 0.00013589910276522188,
        "p_top": 0.9998641101310995,
        "spent": 4.1602360010147095,
        "stop": "budget-exhausted",
        "top": 23
      },
      "key": "motorcycle/365_39202_76357",
      "label": 23,
      "planned": {
        "cids": [
          10,
          0
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39202_76357",
        "label": 23,
        "n_obs": 3,
        "nll": 0.0002554889181669858,
        "p_top": 0.9997445437163474,
        "spent": 2.2265689447522163,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 23
      },
      "planned_world_model": {
        "cids": [
          10,
          0
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39202_76357",
        "label": 23,
        "n_obs": 3,
        "nll": 0.0002554889181669858,
        "p_top": 0.9997445437163474,
        "spent": 2.2265689447522163,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 23
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          10,
          7,
          2
        ],
        "decision": null,
        "key": "bowl/69_5672_13081",
        "label": 8,
        "n_obs": 4,
        "nll": 0.0024700238317234943,
        "p_top": 0.9975330241670815,
        "spent": 5.141682922840118,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_full_w3": {
        "cids": [
          10,
          7,
          2
        ],
        "decision": "RETAIN",
        "key": "bowl/69_5672_13081",
        "label": 8,
        "n_obs": 4,
        "nll": 0.001217391333840544,
        "p_top": 0.9987833493863767,
        "spent": 5.141682922840118,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_matched_pipeline": {
        "cids": [
          10,
          7
        ],
        "decision": null,
        "key": "bowl/69_5672_13081",
        "label": 8,
        "n_obs": 3,
        "nll": 0.0024700238317234943,
        "p_top": 0.9975330241670815,
        "spent": 3.348678946495056,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_matched_w3": {
        "cids": [
          10,
          7
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5672_13081",
        "label": 8,
        "n_obs": 3,
        "nll": 0.0009448131591933732,
        "p_top": 0.9990556330362247,
        "spent": 3.348678946495056,
        "stop": "budget-exhausted",
        "top": 8
      },
      "key": "bowl/69_5672_13081",
      "label": 8,
      "planned": {
        "cids": [
          5,
          6
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5672_13081",
        "label": 8,
        "n_obs": 3,
        "nll": 0.000221145580514029,
        "p_top": 0.9997788788703674,
        "spent": 2.5147525370121,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 8
      },
      "planned_world_model": {
        "cids": [
          5,
          6
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5672_13081",
        "label": 8,
        "n_obs": 3,
        "nll": 0.000221145580514029,
        "p_top": 0.9997788788703674,
        "spent": 2.5147525370121,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 8
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          3,
          5,
          2
        ],
        "decision": null,
        "key": "bench/235_24640_50883",
        "label": 4,
        "n_obs": 4,
        "nll": 0.30349874741506894,
        "p_top": 0.7382308138280127,
        "spent": 5.023496747016907,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_full_w3": {
        "cids": [
          3,
          5,
          2
        ],
        "decision": "ABSTAIN",
        "key": "bench/235_24640_50883",
        "label": 4,
        "n_obs": 4,
        "nll": 0.5756091257936019,
        "p_top": 0.562362215127372,
        "spent": 5.023496747016907,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_matched_pipeline": {
        "cids": [
          3,
          5
        ],
        "decision": null,
        "key": "bench/235_24640_50883",
        "label": 4,
        "n_obs": 3,
        "nll": 0.30349874741506894,
        "p_top": 0.7382308138280127,
        "spent": 3.3103138208389282,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_matched_w3": {
        "cids": [
          3,
          5
        ],
        "decision": "ABSTAIN",
        "key": "bench/235_24640_50883",
        "label": 4,
        "n_obs": 3,
        "nll": 0.5372973519772644,
        "p_top": 0.5843253459905287,
        "spent": 3.3103138208389282,
        "stop": "budget-exhausted",
        "top": 4
      },
      "key": "bench/235_24640_50883",
      "label": 4,
      "planned": {
        "cids": [
          0,
          1
        ],
        "decision": "ACCEPT",
        "key": "bench/235_24640_50883",
        "label": 4,
        "n_obs": 3,
        "nll": 0.1581671483807198,
        "p_top": 0.8537070742870589,
        "spent": 2.4105300158262253,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 4
      },
      "planned_world_model": {
        "cids": [
          0,
          1
        ],
        "decision": "ACCEPT",
        "key": "bench/235_24640_50883",
        "label": 4,
        "n_obs": 3,
        "nll": 0.1581671483807198,
        "p_top": 0.8537070742870589,
        "spent": 2.4105300158262253,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 4
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          6,
          1
        ],
        "decision": null,
        "key": "banana/47_2638_7272",
        "label": 3,
        "n_obs": 4,
        "nll": 0.013153168112314697,
        "p_top": 0.9869329567847688,
        "spent": 5.424173891544342,
        "stop": "budget-exhausted",
        "top": 3
      },
      "conv_full_w3": {
        "cids": [
          4,
          6,
          1
        ],
        "decision": "RETAIN",
        "key": "banana/47_2638_7272",
        "label": 3,
        "n_obs": 4,
        "nll": 0.017685682152375426,
        "p_top": 0.9824697916217439,
        "spent": 5.424173891544342,
        "stop": "budget-exhausted",
        "top": 3
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          6
        ],
        "decision": null,
        "key": "banana/47_2638_7272",
        "label": 3,
        "n_obs": 3,
        "nll": 0.013153168112314697,
        "p_top": 0.9869329567847688,
        "spent": 3.873170018196106,
        "stop": "budget-exhausted",
        "top": 3
      },
      "conv_matched_w3": {
        "cids": [
          4,
          6
        ],
        "decision": "ACCEPT",
        "key": "banana/47_2638_7272",
        "label": 3,
        "n_obs": 3,
        "nll": 0.007719459244350562,
        "p_top": 0.9923102592617294,
        "spent": 3.873170018196106,
        "stop": "budget-exhausted",
        "top": 3
      },
      "key": "banana/47_2638_7272",
      "label": 3,
      "planned": {
        "cids": [
          10,
          11
        ],
        "decision": "ACCEPT",
        "key": "banana/47_2638_7272",
        "label": 3,
        "n_obs": 3,
        "nll": 0.02054024916458088,
        "p_top": 0.9796692648115032,
        "spent": 2.20588880777359,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 3
      },
      "planned_world_model": {
        "cids": [
          10,
          11
        ],
        "decision": "ACCEPT",
        "key": "banana/47_2638_7272",
        "label": 3,
        "n_obs": 3,
        "nll": 0.02054024916458088,
        "p_top": 0.9796692648115032,
        "spent": 2.20588880777359,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 3
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          4,
          5
        ],
        "decision": null,
        "key": "microwave/42_1993_6067",
        "label": 22,
        "n_obs": 4,
        "nll": 0.04981557203912158,
        "p_top": 0.9514048739822,
        "spent": 5.763934016227722,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_full_w3": {
        "cids": [
          6,
          4,
          5
        ],
        "decision": "RETAIN",
        "key": "microwave/42_1993_6067",
        "label": 22,
        "n_obs": 4,
        "nll": 0.012547973394706348,
        "p_top": 0.9875304241706657,
        "spent": 5.763934016227722,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_matched_pipeline": {
        "cids": [
          6,
          4,
          8
        ],
        "decision": null,
        "key": "microwave/42_1993_6067",
        "label": 22,
        "n_obs": 4,
        "nll": 0.01799189762273668,
        "p_top": 0.982168990229757,
        "spent": 6.625244855880737,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_matched_w3": {
        "cids": [
          6,
          4,
          8
        ],
        "decision": "RETAIN",
        "key": "microwave/42_1993_6067",
        "label": 22,
        "n_obs": 4,
        "nll": 0.0077906297041172995,
        "p_top": 0.9922396385974289,
        "spent": 6.625244855880737,
        "stop": "budget-exhausted",
        "top": 22
      },
      "key": "microwave/42_1993_6067",
      "label": 22,
      "planned": {
        "cids": [
          11,
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "microwave/42_1993_6067",
        "label": 22,
        "n_obs": 4,
        "nll": 0.0030361283650988144,
        "p_top": 0.9969684760116209,
        "spent": 3.471444882452488,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 22
      },
      "planned_world_model": {
        "cids": [
          11,
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "microwave/42_1993_6067",
        "label": 22,
        "n_obs": 4,
        "nll": 0.0030361283650988144,
        "p_top": 0.9969684760116209,
        "spent": 3.471444882452488,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 22
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          2,
          4
        ],
        "decision": null,
        "key": "motorcycle/365_39226_76425",
        "label": 23,
        "n_obs": 4,
        "nll": 0.0013565003826113483,
        "p_top": 0.9986444192481592,
        "spent": 5.827345967292786,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_full_w3": {
        "cids": [
          9,
          2,
          4
        ],
        "decision": "RETAIN",
        "key": "motorcycle/365_39226_76425",
        "label": 23,
        "n_obs": 4,
        "nll": 0.00037003236302930465,
        "p_top": 0.9996300360905019,
        "spent": 5.827345967292786,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          2
        ],
        "decision": null,
        "key": "motorcycle/365_39226_76425",
        "label": 23,
        "n_obs": 3,
        "nll": 0.0013565003826113483,
        "p_top": 0.9986444192481592,
        "spent": 4.127487301826477,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_matched_w3": {
        "cids": [
          9,
          2
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39226_76425",
        "label": 23,
        "n_obs": 3,
        "nll": 0.000837674826176486,
        "p_top": 0.9991626759254353,
        "spent": 4.127487301826477,
        "stop": "budget-exhausted",
        "top": 23
      },
      "key": "motorcycle/365_39226_76425",
      "label": 23,
      "planned": {
        "cids": [
          6,
          7
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39226_76425",
        "label": 23,
        "n_obs": 3,
        "nll": 8.487576466552569e-05,
        "p_top": 0.9999151278371803,
        "spent": 2.9209380745887756,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 23
      },
      "planned_world_model": {
        "cids": [
          6,
          7
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39226_76425",
        "label": 23,
        "n_obs": 3,
        "nll": 8.487576466552569e-05,
        "p_top": 0.9999151278371803,
        "spent": 2.9209380745887756,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 23
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          3,
          11,
          1,
          6,
          2
        ],
        "decision": null,
        "key": "handbag/396_49685_97873",
        "label": 18,
        "n_obs": 6,
        "nll": 0.055384735051313264,
        "p_top": 0.9461210719824034,
        "spent": 5.339895319193602,
        "stop": "budget-exhausted",
        "top": 18
      },
      "conv_full_w3": {
        "cids": [
          3,
          11,
          1,
          6,
          2
        ],
        "decision": "RETAIN",
        "key": "handbag/396_49685_97873",
        "label": 18,
        "n_obs": 6,
        "nll": 0.01952283609393658,
        "p_top": 0.9806665003406395,
        "spent": 5.339895319193602,
        "stop": "budget-exhausted",
        "top": 18
      },
      "conv_matched_pipeline": {
        "cids": [
          3,
          11
        ],
        "decision": null,
        "key": "handbag/396_49685_97873",
        "label": 18,
        "n_obs": 3,
        "nll": 0.05527058674903203,
        "p_top": 0.9462290762606579,
        "spent": 2.1901469007134438,
        "stop": "budget-exhausted",
        "top": 18
      },
      "conv_matched_w3": {
        "cids": [
          3,
          11
        ],
        "decision": "ACCEPT",
        "key": "handbag/396_49685_97873",
        "label": 18,
        "n_obs": 3,
        "nll": 0.02772828615418377,
        "p_top": 0.9726526140822142,
        "spent": 2.1901469007134438,
        "stop": "budget-exhausted",
        "top": 18
      },
      "key": "handbag/396_49685_97873",
      "label": 18,
      "planned": {
        "cids": [
          9,
          0
        ],
        "decision": "ACCEPT",
        "key": "handbag/396_49685_97873",
        "label": 18,
        "n_obs": 3,
        "nll": 0.05613724944085962,
        "p_top": 0.9454093700780307,
        "spent": 2.051331391558051,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 18
      },
      "planned_world_model": {
        "cids": [
          9,
          0
        ],
        "decision": "ACCEPT",
        "key": "handbag/396_49685_97873",
        "label": 18,
        "n_obs": 3,
        "nll": 0.056137249440859856,
        "p_top": 0.9454093700780305,
        "spent": 2.051331391558051,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 18
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          6,
          0
        ],
        "decision": null,
        "key": "backpack/31_1330_4045",
        "label": 1,
        "n_obs": 4,
        "nll": 0.0319093444003568,
        "p_top": 0.9685943866040801,
        "spent": 4.942629337310791,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_full_w3": {
        "cids": [
          9,
          6,
          0
        ],
        "decision": "RETAIN",
        "key": "backpack/31_1330_4045",
        "label": 1,
        "n_obs": 4,
        "nll": 0.009208664007920168,
        "p_top": 0.9908336058892178,
        "spent": 4.942629337310791,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          6
        ],
        "decision": null,
        "key": "backpack/31_1330_4045",
        "label": 1,
        "n_obs": 3,
        "nll": 0.03407942317092189,
        "p_top": 0.9664947395121908,
        "spent": 3.2268636226654053,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_matched_w3": {
        "cids": [
          9,
          6
        ],
        "decision": "ACCEPT",
        "key": "backpack/31_1330_4045",
        "label": 1,
        "n_obs": 3,
        "nll": 0.019237264151859054,
        "p_top": 0.9809465911688096,
        "spent": 3.2268636226654053,
        "stop": "budget-exhausted",
        "top": 1
      },
      "key": "backpack/31_1330_4045",
      "label": 1,
      "planned": {
        "cids": [
          4,
          5
        ],
        "decision": "ACCEPT",
        "key": "backpack/31_1330_4045",
        "label": 1,
        "n_obs": 3,
        "nll": 0.03796610585670058,
        "p_top": 0.9627455717745691,
        "spent": 2.343907728791237,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 1
      },
      "planned_world_model": {
        "cids": [
          4,
          5
        ],
        "decision": "ACCEPT",
        "key": "backpack/31_1330_4045",
        "label": 1,
        "n_obs": 3,
        "nll": 0.03796610585670058,
        "p_top": 0.9627455717745691,
        "spent": 2.343907728791237,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 1
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          1,
          5,
          8
        ],
        "decision": null,
        "key": "car/194_20901_41098",
        "label": 11,
        "n_obs": 4,
        "nll": 0.004090435368125915,
        "p_top": 0.9959179190676495,
        "spent": 5.9507681131362915,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_full_w3": {
        "cids": [
          1,
          5,
          8
        ],
        "decision": "RETAIN",
        "key": "car/194_20901_41098",
        "label": 11,
        "n_obs": 4,
        "nll": 0.0015193775174935122,
        "p_top": 0.9984817761521663,
        "spent": 5.9507681131362915,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_pipeline": {
        "cids": [
          1,
          5
        ],
        "decision": null,
        "key": "car/194_20901_41098",
        "label": 11,
        "n_obs": 3,
        "nll": 0.004090435368125915,
        "p_top": 0.9959179190676495,
        "spent": 4.322849154472351,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_w3": {
        "cids": [
          1,
          5
        ],
        "decision": "RETAIN",
        "key": "car/194_20901_41098",
        "label": 11,
        "n_obs": 3,
        "nll": 0.006006539488162716,
        "p_top": 0.9940114637064803,
        "spent": 4.322849154472351,
        "stop": "budget-exhausted",
        "top": 11
      },
      "key": "car/194_20901_41098",
      "label": 11,
      "planned": {
        "cids": [
          10,
          9
        ],
        "decision": "ACCEPT",
        "key": "car/194_20901_41098",
        "label": 11,
        "n_obs": 3,
        "nll": 0.011404708665583239,
        "p_top": 0.9886600784974867,
        "spent": 2.344881549477577,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      },
      "planned_world_model": {
        "cids": [
          10,
          9
        ],
        "decision": "ACCEPT",
        "key": "car/194_20901_41098",
        "label": 11,
        "n_obs": 3,
        "nll": 0.011404708665583239,
        "p_top": 0.9886600784974867,
        "spent": 2.344881549477577,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          2,
          7,
          8
        ],
        "decision": null,
        "key": "book/20_767_1546",
        "label": 6,
        "n_obs": 5,
        "nll": 0.3750397941353126,
        "p_top": 0.6872619292525923,
        "spent": 5.984753489494324,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_full_w3": {
        "cids": [
          5,
          2,
          7,
          8
        ],
        "decision": "ABSTAIN",
        "key": "book/20_767_1546",
        "label": 6,
        "n_obs": 5,
        "nll": 0.4904871457136474,
        "p_top": 0.6123280285420942,
        "spent": 5.984753489494324,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_pipeline": {
        "cids": [
          5,
          2
        ],
        "decision": null,
        "key": "book/20_767_1546",
        "label": 6,
        "n_obs": 3,
        "nll": 0.3750397941353126,
        "p_top": 0.6872619292525923,
        "spent": 3.1240010857582092,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_w3": {
        "cids": [
          5,
          2
        ],
        "decision": "ABSTAIN",
        "key": "book/20_767_1546",
        "label": 6,
        "n_obs": 3,
        "nll": 0.7649761001973684,
        "p_top": 0.465345052496322,
        "spent": 3.1240010857582092,
        "stop": "budget-exhausted",
        "top": 6
      },
      "key": "book/20_767_1546",
      "label": 6,
      "planned": {
        "cids": [
          9,
          8
        ],
        "decision": "ACCEPT",
        "key": "book/20_767_1546",
        "label": 6,
        "n_obs": 3,
        "nll": 0.5745985066122132,
        "p_top": 0.562930836450279,
        "spent": 2.3978861570358276,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      },
      "planned_world_model": {
        "cids": [
          9,
          8
        ],
        "decision": "ACCEPT",
        "key": "book/20_767_1546",
        "label": 6,
        "n_obs": 3,
        "nll": 0.5745985066122131,
        "p_top": 0.5629308364502791,
        "spent": 2.3978861570358276,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          7,
          10,
          2
        ],
        "decision": null,
        "key": "hydrant/167_18191_34823",
        "label": 19,
        "n_obs": 4,
        "nll": 0.004173027925132238,
        "p_top": 0.995835667056894,
        "spent": 5.586397975683212,
        "stop": "budget-exhausted",
        "top": 19
      },
      "conv_full_w3": {
        "cids": [
          7,
          10,
          2
        ],
        "decision": "RETAIN",
        "key": "hydrant/167_18191_34823",
        "label": 19,
        "n_obs": 4,
        "nll": 0.00028730280209410096,
        "p_top": 0.9997127384654038,
        "spent": 5.586397975683212,
        "stop": "budget-exhausted",
        "top": 19
      },
      "conv_matched_pipeline": {
        "cids": [
          7,
          10
        ],
        "decision": null,
        "key": "hydrant/167_18191_34823",
        "label": 19,
        "n_obs": 3,
        "nll": 0.009235454567786273,
        "p_top": 0.9908070612577562,
        "spent": 4.086748480796814,
        "stop": "budget-exhausted",
        "top": 19
      },
      "conv_matched_w3": {
        "cids": [
          7,
          10
        ],
        "decision": "ACCEPT",
        "key": "hydrant/167_18191_34823",
        "label": 19,
        "n_obs": 3,
        "nll": 0.0007137373309203527,
        "p_top": 0.9992865173189804,
        "spent": 4.086748480796814,
        "stop": "budget-exhausted",
        "top": 19
      },
      "key": "hydrant/167_18191_34823",
      "label": 19,
      "planned": {
        "cids": [
          2,
          1
        ],
        "decision": "ACCEPT",
        "key": "hydrant/167_18191_34823",
        "label": 19,
        "n_obs": 3,
        "nll": 0.0009910162484622815,
        "p_top": 0.9990094746459652,
        "spent": 2.7805339992046356,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 19
      },
      "planned_world_model": {
        "cids": [
          2,
          1
        ],
        "decision": "ACCEPT",
        "key": "hydrant/167_18191_34823",
        "label": 19,
        "n_obs": 3,
        "nll": 0.0009910162484622815,
        "p_top": 0.9990094746459652,
        "spent": 2.7805339992046356,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 19
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          4,
          7
        ],
        "decision": null,
        "key": "vase/108_12892_26679",
        "label": 29,
        "n_obs": 4,
        "nll": 3.5662583510955104,
        "p_top": 0.8323126143898094,
        "spent": 5.301073253154755,
        "stop": "budget-exhausted",
        "top": 16
      },
      "conv_full_w3": {
        "cids": [
          6,
          4,
          7
        ],
        "decision": "ABSTAIN",
        "key": "vase/108_12892_26679",
        "label": 29,
        "n_obs": 4,
        "nll": 0.7966390023967719,
        "p_top": 0.5108915072181063,
        "spent": 5.301073253154755,
        "stop": "budget-exhausted",
        "top": 16
      },
      "conv_matched_pipeline": {
        "cids": [
          6,
          4,
          7,
          11,
          5
        ],
        "decision": null,
        "key": "vase/108_12892_26679",
        "label": 29,
        "n_obs": 6,
        "nll": 3.5662583510955104,
        "p_top": 0.8323126143898094,
        "spent": 8.626439809799194,
        "stop": "budget-exhausted",
        "top": 16
      },
      "conv_matched_w3": {
        "cids": [
          6,
          4,
          7,
          11,
          5
        ],
        "decision": "ABSTAIN",
        "key": "vase/108_12892_26679",
        "label": 29,
        "n_obs": 6,
        "nll": 0.5679846327443602,
        "p_top": 0.5666663294216618,
        "spent": 8.626439809799194,
        "stop": "budget-exhausted",
        "top": 29
      },
      "key": "vase/108_12892_26679",
      "label": 29,
      "planned": {
        "cids": [
          0,
          9,
          10,
          2,
          11
        ],
        "decision": "ABSTAIN",
        "key": "vase/108_12892_26679",
        "label": 29,
        "n_obs": 6,
        "nll": 0.6282078476181762,
        "p_top": 0.5335471424746571,
        "spent": 5.565904339775443,
        "stop": "budget-exhausted",
        "top": 29
      },
      "planned_world_model": {
        "cids": [
          0,
          9,
          10,
          2,
          11
        ],
        "decision": "ABSTAIN",
        "key": "vase/108_12892_26679",
        "label": 29,
        "n_obs": 6,
        "nll": 0.6282078476181753,
        "p_top": 0.5335471424746575,
        "spent": 5.565904339775443,
        "stop": "budget-exhausted",
        "top": 29
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          8,
          5,
          6
        ],
        "decision": null,
        "key": "motorcycle/365_39197_76343",
        "label": 23,
        "n_obs": 4,
        "nll": 0.000244808491939973,
        "p_top": 0.9997552214712138,
        "spent": 5.726437598466873,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_full_w3": {
        "cids": [
          8,
          5,
          6
        ],
        "decision": "RETAIN",
        "key": "motorcycle/365_39197_76343",
        "label": 23,
        "n_obs": 4,
        "nll": 9.929582652087024e-05,
        "p_top": 0.9999007091031465,
        "spent": 5.726437598466873,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_matched_pipeline": {
        "cids": [
          8,
          5
        ],
        "decision": null,
        "key": "motorcycle/365_39197_76343",
        "label": 23,
        "n_obs": 3,
        "nll": 0.000244808491939973,
        "p_top": 0.9997552214712138,
        "spent": 4.293516755104065,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_matched_w3": {
        "cids": [
          8,
          5
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39197_76343",
        "label": 23,
        "n_obs": 3,
        "nll": 0.0003219296654037609,
        "p_top": 0.9996781221483907,
        "spent": 4.293516755104065,
        "stop": "budget-exhausted",
        "top": 23
      },
      "key": "motorcycle/365_39197_76343",
      "label": 23,
      "planned": {
        "cids": [
          2,
          1
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39197_76343",
        "label": 23,
        "n_obs": 3,
        "nll": 5.097218627243485e-05,
        "p_top": 0.9999490291127874,
        "spent": 2.724500596523285,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 23
      },
      "planned_world_model": {
        "cids": [
          2,
          1
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39197_76343",
        "label": 23,
        "n_obs": 3,
        "nll": 5.097218627243485e-05,
        "p_top": 0.9999490291127874,
        "spent": 2.724500596523285,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 23
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          10,
          2,
          7
        ],
        "decision": null,
        "key": "book/95_10569_19879",
        "label": 6,
        "n_obs": 4,
        "nll": 0.0036975579294284003,
        "p_top": 0.9963092696202133,
        "spent": 5.836984992027283,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_full_w3": {
        "cids": [
          10,
          2,
          7
        ],
        "decision": "RETAIN",
        "key": "book/95_10569_19879",
        "label": 6,
        "n_obs": 4,
        "nll": 0.004501347166433006,
        "p_top": 0.9955087687126702,
        "spent": 5.836984992027283,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_pipeline": {
        "cids": [
          10
        ],
        "decision": null,
        "key": "book/95_10569_19879",
        "label": 6,
        "n_obs": 2,
        "nll": 0.011604220751438691,
        "p_top": 0.9884628485385581,
        "spent": 2.071769118309021,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_w3": {
        "cids": [
          10
        ],
        "decision": "ACCEPT",
        "key": "book/95_10569_19879",
        "label": 6,
        "n_obs": 2,
        "nll": 0.04826853942730013,
        "p_top": 0.9528778674399769,
        "spent": 2.071769118309021,
        "stop": "budget-exhausted",
        "top": 6
      },
      "key": "book/95_10569_19879",
      "label": 6,
      "planned": {
        "cids": [
          4
        ],
        "decision": "ACCEPT",
        "key": "book/95_10569_19879",
        "label": 6,
        "n_obs": 2,
        "nll": 0.06211303040531539,
        "p_top": 0.9397766574511317,
        "spent": 1.3384636640548706,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      },
      "planned_world_model": {
        "cids": [
          4
        ],
        "decision": "ACCEPT",
        "key": "book/95_10569_19879",
        "label": 6,
        "n_obs": 2,
        "nll": 0.06211303040531539,
        "p_top": 0.9397766574511317,
        "spent": 1.3384636640548706,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          3,
          7,
          0
        ],
        "decision": null,
        "key": "bicycle/374_42291_84544",
        "label": 5,
        "n_obs": 4,
        "nll": 0.0018594204740187072,
        "p_top": 0.9981423071772549,
        "spent": 5.8973419070243835,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_full_w3": {
        "cids": [
          3,
          7,
          0
        ],
        "decision": "RETAIN",
        "key": "bicycle/374_42291_84544",
        "label": 5,
        "n_obs": 4,
        "nll": 0.0033199355738859097,
        "p_top": 0.9966855693185737,
        "spent": 5.8973419070243835,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_matched_pipeline": {
        "cids": [
          3,
          7
        ],
        "decision": null,
        "key": "bicycle/374_42291_84544",
        "label": 5,
        "n_obs": 3,
        "nll": 0.0018594204740187072,
        "p_top": 0.9981423071772549,
        "spent": 3.9347482919692993,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_matched_w3": {
        "cids": [
          3,
          7
        ],
        "decision": "ACCEPT",
        "key": "bicycle/374_42291_84544",
        "label": 5,
        "n_obs": 3,
        "nll": 0.00234066443238896,
        "p_top": 0.9976620727865501,
        "spent": 3.9347482919692993,
        "stop": "budget-exhausted",
        "top": 5
      },
      "key": "bicycle/374_42291_84544",
      "label": 5,
      "planned": {
        "cids": [
          10,
          11
        ],
        "decision": "ACCEPT",
        "key": "bicycle/374_42291_84544",
        "label": 5,
        "n_obs": 3,
        "nll": 0.01510541426588567,
        "p_top": 0.9850081002243063,
        "spent": 2.5306747257709503,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 5
      },
      "planned_world_model": {
        "cids": [
          10,
          11
        ],
        "decision": "ACCEPT",
        "key": "bicycle/374_42291_84544",
        "label": 5,
        "n_obs": 3,
        "nll": 0.01510541426588567,
        "p_top": 0.9850081002243063,
        "spent": 2.5306747257709503,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 5
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          11,
          8
        ],
        "decision": null,
        "key": "hydrant/216_22855_49631",
        "label": 19,
        "n_obs": 4,
        "nll": 0.0010338096822404181,
        "p_top": 0.9989667245148872,
        "spent": 5.618047773838043,
        "stop": "budget-exhausted",
        "top": 19
      },
      "conv_full_w3": {
        "cids": [
          0,
          11,
          8
        ],
        "decision": "RETAIN",
        "key": "hydrant/216_22855_49631",
        "label": 19,
        "n_obs": 4,
        "nll": 0.00018284579808701412,
        "p_top": 0.9998171709171871,
        "spent": 5.618047773838043,
        "stop": "budget-exhausted",
        "top": 19
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          11
        ],
        "decision": null,
        "key": "hydrant/216_22855_49631",
        "label": 19,
        "n_obs": 3,
        "nll": 0.0010338096822404181,
        "p_top": 0.9989667245148872,
        "spent": 4.153861403465271,
        "stop": "budget-exhausted",
        "top": 19
      },
      "conv_matched_w3": {
        "cids": [
          0,
          11
        ],
        "decision": "ACCEPT",
        "key": "hydrant/216_22855_49631",
        "label": 19,
        "n_obs": 3,
        "nll": 0.00037847645803779653,
        "p_top": 0.9996215951551419,
        "spent": 4.153861403465271,
        "stop": "budget-exhausted",
        "top": 19
      },
      "key": "hydrant/216_22855_49631",
      "label": 19,
      "planned": {
        "cids": [
          7,
          8
        ],
        "decision": "ACCEPT",
        "key": "hydrant/216_22855_49631",
        "label": 19,
        "n_obs": 3,
        "nll": 0.0006541772634597556,
        "p_top": 0.9993460366638349,
        "spent": 2.4792893081903458,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 19
      },
      "planned_world_model": {
        "cids": [
          7,
          8
        ],
        "decision": "ACCEPT",
        "key": "hydrant/216_22855_49631",
        "label": 19,
        "n_obs": 3,
        "nll": 0.0006541772634597556,
        "p_top": 0.9993460366638349,
        "spent": 2.4792893081903458,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 19
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          1,
          9,
          3
        ],
        "decision": null,
        "key": "keyboard/76_7692_16142",
        "label": 20,
        "n_obs": 4,
        "nll": 0.017486620858363194,
        "p_top": 0.9826653827964623,
        "spent": 5.224502325057983,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_full_w3": {
        "cids": [
          1,
          9,
          3
        ],
        "decision": "RETAIN",
        "key": "keyboard/76_7692_16142",
        "label": 20,
        "n_obs": 4,
        "nll": 0.002443537032006797,
        "p_top": 0.9975594459744164,
        "spent": 5.224502325057983,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_matched_pipeline": {
        "cids": [
          1,
          9
        ],
        "decision": null,
        "key": "keyboard/76_7692_16142",
        "label": 20,
        "n_obs": 3,
        "nll": 0.017486620858363194,
        "p_top": 0.9826653827964623,
        "spent": 3.411833882331848,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_matched_w3": {
        "cids": [
          1,
          9
        ],
        "decision": "RETAIN",
        "key": "keyboard/76_7692_16142",
        "label": 20,
        "n_obs": 3,
        "nll": 0.003504186186293546,
        "p_top": 0.9965019463088943,
        "spent": 3.411833882331848,
        "stop": "budget-exhausted",
        "top": 20
      },
      "key": "keyboard/76_7692_16142",
      "label": 20,
      "planned": {
        "cids": [
          7,
          8
        ],
        "decision": "ACCEPT",
        "key": "keyboard/76_7692_16142",
        "label": 20,
        "n_obs": 3,
        "nll": 0.0028267104840422404,
        "p_top": 0.997177280900323,
        "spent": 2.424484074115753,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 20
      },
      "planned_world_model": {
        "cids": [
          7,
          8
        ],
        "decision": "ACCEPT",
        "key": "keyboard/76_7692_16142",
        "label": 20,
        "n_obs": 3,
        "nll": 0.0028267104840422404,
        "p_top": 0.997177280900323,
        "spent": 2.424484074115753,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 20
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          11,
          7
        ],
        "decision": null,
        "key": "carrot/353_37408_70416",
        "label": 12,
        "n_obs": 4,
        "nll": 0.000616779364527408,
        "p_top": 0.9993834108047653,
        "spent": 5.6491416692733765,
        "stop": "budget-exhausted",
        "top": 12
      },
      "conv_full_w3": {
        "cids": [
          6,
          11,
          7
        ],
        "decision": "RETAIN",
        "key": "carrot/353_37408_70416",
        "label": 12,
        "n_obs": 4,
        "nll": 0.0002518228175443558,
        "p_top": 0.99974820888716,
        "spent": 5.6491416692733765,
        "stop": "budget-exhausted",
        "top": 12
      },
      "conv_matched_pipeline": {
        "cids": [
          6,
          11
        ],
        "decision": null,
        "key": "carrot/353_37408_70416",
        "label": 12,
        "n_obs": 3,
        "nll": 0.002647587293865687,
        "p_top": 0.9973559144742796,
        "spent": 3.8109405636787415,
        "stop": "budget-exhausted",
        "top": 12
      },
      "conv_matched_w3": {
        "cids": [
          6,
          11
        ],
        "decision": "ACCEPT",
        "key": "carrot/353_37408_70416",
        "label": 12,
        "n_obs": 3,
        "nll": 0.0013658865929514878,
        "p_top": 0.9986350458055757,
        "spent": 3.8109405636787415,
        "stop": "budget-exhausted",
        "top": 12
      },
      "key": "carrot/353_37408_70416",
      "label": 12,
      "planned": {
        "cids": [
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "carrot/353_37408_70416",
        "label": 12,
        "n_obs": 3,
        "nll": 0.004925664893382612,
        "p_top": 0.9950864463005511,
        "spent": 2.2766880989074707,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 12
      },
      "planned_world_model": {
        "cids": [
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "carrot/353_37408_70416",
        "label": 12,
        "n_obs": 3,
        "nll": 0.004925664893382612,
        "p_top": 0.9950864463005511,
        "spent": 2.2766880989074707,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 12
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          7,
          10,
          8
        ],
        "decision": null,
        "key": "bench/167_18190_34810",
        "label": 4,
        "n_obs": 4,
        "nll": 0.013363333951125237,
        "p_top": 0.9867255589867858,
        "spent": 5.86127370595932,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_full_w3": {
        "cids": [
          7,
          10,
          8
        ],
        "decision": "RETAIN",
        "key": "bench/167_18190_34810",
        "label": 4,
        "n_obs": 4,
        "nll": 0.01840137678687708,
        "p_top": 0.981766894823057,
        "spent": 5.86127370595932,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_matched_pipeline": {
        "cids": [
          7
        ],
        "decision": null,
        "key": "bench/167_18190_34810",
        "label": 4,
        "n_obs": 2,
        "nll": 0.022870661063707613,
        "p_top": 0.9773888900378565,
        "spent": 2.237691283226013,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_matched_w3": {
        "cids": [
          7
        ],
        "decision": "ACCEPT",
        "key": "bench/167_18190_34810",
        "label": 4,
        "n_obs": 2,
        "nll": 0.11612182293564079,
        "p_top": 0.8903667495990815,
        "spent": 2.237691283226013,
        "stop": "budget-exhausted",
        "top": 4
      },
      "key": "bench/167_18190_34810",
      "label": 4,
      "planned": {
        "cids": [
          1
        ],
        "decision": "ACCEPT",
        "key": "bench/167_18190_34810",
        "label": 4,
        "n_obs": 2,
        "nll": 0.10042309938687292,
        "p_top": 0.9044546628566196,
        "spent": 1.3612725734710693,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 4
      },
      "planned_world_model": {
        "cids": [
          1
        ],
        "decision": "ACCEPT",
        "key": "bench/167_18190_34810",
        "label": 4,
        "n_obs": 2,
        "nll": 0.10042309938687292,
        "p_top": 0.9044546628566196,
        "spent": 1.3612725734710693,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 4
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          10,
          7,
          9
        ],
        "decision": null,
        "key": "motorcycle/365_39183_76293",
        "label": 23,
        "n_obs": 4,
        "nll": 0.0003737719048789921,
        "p_top": 0.9996262979391373,
        "spent": 5.483560740947723,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_full_w3": {
        "cids": [
          10,
          7,
          9
        ],
        "decision": "RETAIN",
        "key": "motorcycle/365_39183_76293",
        "label": 23,
        "n_obs": 4,
        "nll": 5.5938696464018854e-05,
        "p_top": 0.9999440628680757,
        "spent": 5.483560740947723,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_matched_pipeline": {
        "cids": [
          10,
          7
        ],
        "decision": null,
        "key": "motorcycle/365_39183_76293",
        "label": 23,
        "n_obs": 3,
        "nll": 0.00045030345353834006,
        "p_top": 0.9995497979178453,
        "spent": 4.04681396484375,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_matched_w3": {
        "cids": [
          10,
          7
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39183_76293",
        "label": 23,
        "n_obs": 3,
        "nll": 0.0001587370549623886,
        "p_top": 0.9998412755430973,
        "spent": 4.04681396484375,
        "stop": "budget-exhausted",
        "top": 23
      },
      "key": "motorcycle/365_39183_76293",
      "label": 23,
      "planned": {
        "cids": [
          5,
          6
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39183_76293",
        "label": 23,
        "n_obs": 3,
        "nll": 0.028041616866751055,
        "p_top": 0.9723478998862144,
        "spent": 2.6827769577503204,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 23
      },
      "planned_world_model": {
        "cids": [
          5,
          6
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39183_76293",
        "label": 23,
        "n_obs": 3,
        "nll": 0.028041616866751055,
        "p_top": 0.9723478998862144,
        "spent": 2.6827769577503204,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 23
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          0,
          7
        ],
        "decision": null,
        "key": "backpack/108_12893_27001",
        "label": 1,
        "n_obs": 4,
        "nll": 3.018938326487826,
        "p_top": 0.6492463918530269,
        "spent": 5.124115765094757,
        "stop": "budget-exhausted",
        "top": 18
      },
      "conv_full_w3": {
        "cids": [
          9,
          0,
          7
        ],
        "decision": "ACCEPT",
        "key": "backpack/108_12893_27001",
        "label": 1,
        "n_obs": 4,
        "nll": 2.405786452635791,
        "p_top": 0.8715553426143514,
        "spent": 5.124115765094757,
        "stop": "budget-exhausted",
        "top": 18
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          0,
          7,
          2,
          6
        ],
        "decision": null,
        "key": "backpack/108_12893_27001",
        "label": 1,
        "n_obs": 6,
        "nll": 3.018938326487826,
        "p_top": 0.6492463918530269,
        "spent": 8.660389065742493,
        "stop": "budget-exhausted",
        "top": 18
      },
      "conv_matched_w3": {
        "cids": [
          9,
          0,
          7,
          2,
          6
        ],
        "decision": "RETAIN",
        "key": "backpack/108_12893_27001",
        "label": 1,
        "n_obs": 6,
        "nll": 2.533414486262905,
        "p_top": 0.9136683265165356,
        "spent": 8.660389065742493,
        "stop": "budget-exhausted",
        "top": 18
      },
      "key": "backpack/108_12893_27001",
      "label": 1,
      "planned": {
        "cids": [
          3,
          2,
          1,
          0,
          11
        ],
        "decision": "ACCEPT",
        "key": "backpack/108_12893_27001",
        "label": 1,
        "n_obs": 6,
        "nll": 1.8527267237303626,
        "p_top": 0.8395565348742221,
        "spent": 5.92569562792778,
        "stop": "budget-exhausted",
        "top": 18
      },
      "planned_world_model": {
        "cids": [
          3,
          2,
          1,
          0,
          11
        ],
        "decision": "ACCEPT",
        "key": "backpack/108_12893_27001",
        "label": 1,
        "n_obs": 6,
        "nll": 1.852726723730364,
        "p_top": 0.8395565348742223,
        "spent": 5.92569562792778,
        "stop": "budget-exhausted",
        "top": 18
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          6,
          8,
          3
        ],
        "decision": null,
        "key": "cake/394_48509_96101",
        "label": 10,
        "n_obs": 5,
        "nll": 0.10787034364920799,
        "p_top": 0.8977439870941896,
        "spent": 5.3488133400678635,
        "stop": "budget-exhausted",
        "top": 10
      },
      "conv_full_w3": {
        "cids": [
          5,
          6,
          8,
          3
        ],
        "decision": "ABSTAIN",
        "key": "cake/394_48509_96101",
        "label": 10,
        "n_obs": 5,
        "nll": 0.5446333473768453,
        "p_top": 0.580054422830754,
        "spent": 5.3488133400678635,
        "stop": "budget-exhausted",
        "top": 10
      },
      "conv_matched_pipeline": {
        "cids": [
          5,
          6
        ],
        "decision": null,
        "key": "cake/394_48509_96101",
        "label": 10,
        "n_obs": 3,
        "nll": 0.10787034364920799,
        "p_top": 0.8977439870941896,
        "spent": 2.9252907633781433,
        "stop": "budget-exhausted",
        "top": 10
      },
      "conv_matched_w3": {
        "cids": [
          5,
          6
        ],
        "decision": "ABSTAIN",
        "key": "cake/394_48509_96101",
        "label": 10,
        "n_obs": 3,
        "nll": 0.4490205177209332,
        "p_top": 0.6382530030624214,
        "spent": 2.9252907633781433,
        "stop": "budget-exhausted",
        "top": 10
      },
      "key": "cake/394_48509_96101",
      "label": 10,
      "planned": {
        "cids": [
          1,
          2
        ],
        "decision": "ACCEPT",
        "key": "cake/394_48509_96101",
        "label": 10,
        "n_obs": 3,
        "nll": 0.055604395212853215,
        "p_top": 0.9459132696986725,
        "spent": 2.022043535951525,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 10
      },
      "planned_world_model": {
        "cids": [
          1,
          2
        ],
        "decision": "ACCEPT",
        "key": "cake/394_48509_96101",
        "label": 10,
        "n_obs": 3,
        "nll": 0.05560439521285298,
        "p_top": 0.9459132696986727,
        "spent": 2.022043535951525,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 10
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          8,
          0,
          9
        ],
        "decision": null,
        "key": "chair/62_4318_10787",
        "label": 14,
        "n_obs": 4,
        "nll": 0.0734888989744586,
        "p_top": 0.9291464602128554,
        "spent": 5.672154664993286,
        "stop": "budget-exhausted",
        "top": 14
      },
      "conv_full_w3": {
        "cids": [
          8,
          0,
          9
        ],
        "decision": "ABSTAIN",
        "key": "chair/62_4318_10787",
        "label": 14,
        "n_obs": 4,
        "nll": 0.10837418620721138,
        "p_top": 0.8972917793976075,
        "spent": 5.672154664993286,
        "stop": "budget-exhausted",
        "top": 14
      },
      "conv_matched_pipeline": {
        "cids": [
          8,
          0,
          6,
          5
        ],
        "decision": null,
        "key": "chair/62_4318_10787",
        "label": 14,
        "n_obs": 5,
        "nll": 0.0734888989744586,
        "p_top": 0.9291464602128554,
        "spent": 7.638949424028397,
        "stop": "budget-exhausted",
        "top": 14
      },
      "conv_matched_w3": {
        "cids": [
          8,
          0,
          6,
          5
        ],
        "decision": "ABSTAIN",
        "key": "chair/62_4318_10787",
        "label": 14,
        "n_obs": 5,
        "nll": 0.3284784258221029,
        "p_top": 0.7200184618646426,
        "spent": 7.638949424028397,
        "stop": "budget-exhausted",
        "top": 14
      },
      "key": "chair/62_4318_10787",
      "label": 14,
      "planned": {
        "cids": [
          2,
          1,
          11,
          0
        ],
        "decision": "ABSTAIN",
        "key": "chair/62_4318_10787",
        "label": 14,
        "n_obs": 5,
        "nll": 0.15439724904741967,
        "p_top": 0.8569315381504548,
        "spent": 4.923878565430641,
        "stop": "budget-exhausted",
        "top": 14
      },
      "planned_world_model": {
        "cids": [
          2,
          1,
          11,
          0
        ],
        "decision": "ABSTAIN",
        "key": "chair/62_4318_10787",
        "label": 14,
        "n_obs": 5,
        "nll": 0.15439724904741992,
        "p_top": 0.8569315381504545,
        "spent": 4.923878565430641,
        "stop": "budget-exhausted",
        "top": 14
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          7,
          10,
          4
        ],
        "decision": null,
        "key": "bowl/69_5700_13112",
        "label": 8,
        "n_obs": 4,
        "nll": 0.004231427696073849,
        "p_top": 0.9957775121801746,
        "spent": 5.072045743465424,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_full_w3": {
        "cids": [
          7,
          10,
          4
        ],
        "decision": "RETAIN",
        "key": "bowl/69_5700_13112",
        "label": 8,
        "n_obs": 4,
        "nll": 0.0007462768651153524,
        "p_top": 0.9992540015302067,
        "spent": 5.072045743465424,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_matched_pipeline": {
        "cids": [
          7,
          10
        ],
        "decision": null,
        "key": "bowl/69_5700_13112",
        "label": 8,
        "n_obs": 3,
        "nll": 0.004231427696073849,
        "p_top": 0.9957775121801746,
        "spent": 3.309141993522644,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_matched_w3": {
        "cids": [
          7,
          10
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5700_13112",
        "label": 8,
        "n_obs": 3,
        "nll": 0.0008604150792601502,
        "p_top": 0.9991399549716541,
        "spent": 3.309141993522644,
        "stop": "budget-exhausted",
        "top": 8
      },
      "key": "bowl/69_5700_13112",
      "label": 8,
      "planned": {
        "cids": [
          3,
          4
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5700_13112",
        "label": 8,
        "n_obs": 3,
        "nll": 0.001999709675378194,
        "p_top": 0.998002288411928,
        "spent": 2.4481855034828186,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 8
      },
      "planned_world_model": {
        "cids": [
          3,
          4
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5700_13112",
        "label": 8,
        "n_obs": 3,
        "nll": 0.001999709675378194,
        "p_top": 0.998002288411928,
        "spent": 2.4481855034828186,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 8
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          8,
          1,
          3
        ],
        "decision": null,
        "key": "apple/171_18615_34188",
        "label": 0,
        "n_obs": 5,
        "nll": 0.0329250504987299,
        "p_top": 0.9676110788391397,
        "spent": 5.88194015622139,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_full_w3": {
        "cids": [
          6,
          8,
          1,
          3
        ],
        "decision": "RETAIN",
        "key": "apple/171_18615_34188",
        "label": 0,
        "n_obs": 5,
        "nll": 0.04639230064701485,
        "p_top": 0.9546673720917941,
        "spent": 5.88194015622139,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_matched_pipeline": {
        "cids": [
          6,
          8
        ],
        "decision": null,
        "key": "apple/171_18615_34188",
        "label": 0,
        "n_obs": 3,
        "nll": 0.1651404473135102,
        "p_top": 0.8477746280571845,
        "spent": 2.961171418428421,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_matched_w3": {
        "cids": [
          6,
          8
        ],
        "decision": "ACCEPT",
        "key": "apple/171_18615_34188",
        "label": 0,
        "n_obs": 3,
        "nll": 0.0975555432630606,
        "p_top": 0.9070519595310258,
        "spent": 2.961171418428421,
        "stop": "budget-exhausted",
        "top": 0
      },
      "key": "apple/171_18615_34188",
      "label": 0,
      "planned": {
        "cids": [
          9,
          8
        ],
        "decision": "ACCEPT",
        "key": "apple/171_18615_34188",
        "label": 0,
        "n_obs": 3,
        "nll": 0.03066830559744193,
        "p_top": 0.9697971960343508,
        "spent": 2.471965342760086,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 0
      },
      "planned_world_model": {
        "cids": [
          9,
          8
        ],
        "decision": "ACCEPT",
        "key": "apple/171_18615_34188",
        "label": 0,
        "n_obs": 3,
        "nll": 0.03066830559744193,
        "p_top": 0.9697971960343508,
        "spent": 2.471965342760086,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 0
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          5,
          3
        ],
        "decision": null,
        "key": "cake/49_2889_8147",
        "label": 10,
        "n_obs": 4,
        "nll": 0.0523084522547318,
        "p_top": 0.9490360893696871,
        "spent": 5.823891520500183,
        "stop": "budget-exhausted",
        "top": 10
      },
      "conv_full_w3": {
        "cids": [
          0,
          5,
          3
        ],
        "decision": "RETAIN",
        "key": "cake/49_2889_8147",
        "label": 10,
        "n_obs": 4,
        "nll": 0.02433674785816763,
        "p_top": 0.9759570029849458,
        "spent": 5.823891520500183,
        "stop": "budget-exhausted",
        "top": 10
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          5,
          11,
          3
        ],
        "decision": null,
        "key": "cake/49_2889_8147",
        "label": 10,
        "n_obs": 5,
        "nll": 0.0523084522547318,
        "p_top": 0.9490360893696871,
        "spent": 8.627166330814362,
        "stop": "budget-exhausted",
        "top": 10
      },
      "conv_matched_w3": {
        "cids": [
          0,
          5,
          11,
          3
        ],
        "decision": "RETAIN",
        "key": "cake/49_2889_8147",
        "label": 10,
        "n_obs": 5,
        "nll": 0.02386073850315639,
        "p_top": 0.9764216782345643,
        "spent": 8.627166330814362,
        "stop": "budget-exhausted",
        "top": 10
      },
      "key": "cake/49_2889_8147",
      "label": 10,
      "planned": {
        "cids": [
          8,
          7,
          6,
          5
        ],
        "decision": "ABSTAIN",
        "key": "cake/49_2889_8147",
        "label": 10,
        "n_obs": 5,
        "nll": 0.18172992404440214,
        "p_top": 0.8338265064989396,
        "spent": 4.96321377158165,
        "stop": "budget-exhausted",
        "top": 10
      },
      "planned_world_model": {
        "cids": [
          8,
          7,
          6,
          5
        ],
        "decision": "ABSTAIN",
        "key": "cake/49_2889_8147",
        "label": 10,
        "n_obs": 5,
        "nll": 0.18172992404440266,
        "p_top": 0.8338265064989392,
        "spent": 4.96321377158165,
        "stop": "budget-exhausted",
        "top": 10
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          10,
          7,
          2
        ],
        "decision": null,
        "key": "ball/213_22550_46549",
        "label": 2,
        "n_obs": 4,
        "nll": 0.0026243043181560363,
        "p_top": 0.9973791361581441,
        "spent": 4.9327492117881775,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_full_w3": {
        "cids": [
          10,
          7,
          2
        ],
        "decision": "RETAIN",
        "key": "ball/213_22550_46549",
        "label": 2,
        "n_obs": 4,
        "nll": 0.0018613810542292188,
        "p_top": 0.9981403502411186,
        "spent": 4.9327492117881775,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_matched_pipeline": {
        "cids": [
          10,
          7
        ],
        "decision": null,
        "key": "ball/213_22550_46549",
        "label": 2,
        "n_obs": 3,
        "nll": 0.022508568383682453,
        "p_top": 0.9777428594814819,
        "spent": 3.244313418865204,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_matched_w3": {
        "cids": [
          10,
          7
        ],
        "decision": "RETAIN",
        "key": "ball/213_22550_46549",
        "label": 2,
        "n_obs": 3,
        "nll": 0.009840161353337259,
        "p_top": 0.9902080946224882,
        "spent": 3.244313418865204,
        "stop": "budget-exhausted",
        "top": 2
      },
      "key": "ball/213_22550_46549",
      "label": 2,
      "planned": {
        "cids": [
          4,
          3
        ],
        "decision": "ACCEPT",
        "key": "ball/213_22550_46549",
        "label": 2,
        "n_obs": 3,
        "nll": 0.0028200787435254185,
        "p_top": 0.9971838939432272,
        "spent": 2.395733565092087,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 2
      },
      "planned_world_model": {
        "cids": [
          4,
          3
        ],
        "decision": "ACCEPT",
        "key": "ball/213_22550_46549",
        "label": 2,
        "n_obs": 3,
        "nll": 0.0028200787435254185,
        "p_top": 0.9971838939432272,
        "spent": 2.395733565092087,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 2
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          3,
          0,
          5
        ],
        "decision": null,
        "key": "plant/38_1681_5047",
        "label": 27,
        "n_obs": 4,
        "nll": 0.002251286591642401,
        "p_top": 0.9977512456533902,
        "spent": 5.52650785446167,
        "stop": "budget-exhausted",
        "top": 27
      },
      "conv_full_w3": {
        "cids": [
          3,
          0,
          5
        ],
        "decision": "RETAIN",
        "key": "plant/38_1681_5047",
        "label": 27,
        "n_obs": 4,
        "nll": 0.0003113540043281765,
        "p_top": 0.9996886944612997,
        "spent": 5.52650785446167,
        "stop": "budget-exhausted",
        "top": 27
      },
      "conv_matched_pipeline": {
        "cids": [
          3,
          0,
          5,
          7
        ],
        "decision": null,
        "key": "plant/38_1681_5047",
        "label": 27,
        "n_obs": 5,
        "nll": 0.002251286591642401,
        "p_top": 0.9977512456533902,
        "spent": 7.089792549610138,
        "stop": "budget-exhausted",
        "top": 27
      },
      "conv_matched_w3": {
        "cids": [
          3,
          0,
          5,
          7
        ],
        "decision": "RETAIN",
        "key": "plant/38_1681_5047",
        "label": 27,
        "n_obs": 5,
        "nll": 0.00020683927802640914,
        "p_top": 0.9997931821117423,
        "spent": 7.089792549610138,
        "stop": "budget-exhausted",
        "top": 27
      },
      "key": "plant/38_1681_5047",
      "label": 27,
      "planned": {
        "cids": [
          9,
          10,
          11,
          0
        ],
        "decision": "ACCEPT",
        "key": "plant/38_1681_5047",
        "label": 27,
        "n_obs": 5,
        "nll": 0.0005417026867321551,
        "p_top": 0.9994584440076788,
        "spent": 4.76821056753397,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 27
      },
      "planned_world_model": {
        "cids": [
          9,
          10,
          11,
          0
        ],
        "decision": "ACCEPT",
        "key": "plant/38_1681_5047",
        "label": 27,
        "n_obs": 5,
        "nll": 0.0005417026867321551,
        "p_top": 0.9994584440076788,
        "spent": 4.76821056753397,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 27
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          6,
          1
        ],
        "decision": null,
        "key": "bowl/69_5613_12996",
        "label": 8,
        "n_obs": 4,
        "nll": 0.003722838067981076,
        "p_top": 0.9962840831021966,
        "spent": 5.093771278858185,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_full_w3": {
        "cids": [
          9,
          6,
          1
        ],
        "decision": "RETAIN",
        "key": "bowl/69_5613_12996",
        "label": 8,
        "n_obs": 4,
        "nll": 0.0010893193625718363,
        "p_top": 0.9989112737303896,
        "spent": 5.093771278858185,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          6
        ],
        "decision": null,
        "key": "bowl/69_5613_12996",
        "label": 8,
        "n_obs": 3,
        "nll": 0.003722838067981076,
        "p_top": 0.9962840831021966,
        "spent": 3.310598909854889,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_matched_w3": {
        "cids": [
          9,
          6
        ],
        "decision": "RETAIN",
        "key": "bowl/69_5613_12996",
        "label": 8,
        "n_obs": 3,
        "nll": 0.0024140675862666847,
        "p_top": 0.9975888439315507,
        "spent": 3.310598909854889,
        "stop": "budget-exhausted",
        "top": 8
      },
      "key": "bowl/69_5613_12996",
      "label": 8,
      "planned": {
        "cids": [
          4,
          5
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5613_12996",
        "label": 8,
        "n_obs": 3,
        "nll": 0.0014560190934435138,
        "p_top": 0.9985450403880859,
        "spent": 2.448228746652603,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 8
      },
      "planned_world_model": {
        "cids": [
          4,
          5
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5613_12996",
        "label": 8,
        "n_obs": 3,
        "nll": 0.0014560190934435138,
        "p_top": 0.9985450403880859,
        "spent": 2.448228746652603,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 8
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          4,
          7
        ],
        "decision": null,
        "key": "bench/185_19985_38455",
        "label": 4,
        "n_obs": 4,
        "nll": 0.01986204361519829,
        "p_top": 0.9803339073000941,
        "spent": 5.518140196800232,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_full_w3": {
        "cids": [
          5,
          4,
          7
        ],
        "decision": "RETAIN",
        "key": "bench/185_19985_38455",
        "label": 4,
        "n_obs": 4,
        "nll": 0.10563319151619537,
        "p_top": 0.8997546251828826,
        "spent": 5.518140196800232,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_matched_pipeline": {
        "cids": [
          5,
          4,
          7
        ],
        "decision": null,
        "key": "bench/185_19985_38455",
        "label": 4,
        "n_obs": 4,
        "nll": 0.01986204361519829,
        "p_top": 0.9803339073000941,
        "spent": 5.518140196800232,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_matched_w3": {
        "cids": [
          5,
          4,
          7
        ],
        "decision": "RETAIN",
        "key": "bench/185_19985_38455",
        "label": 4,
        "n_obs": 4,
        "nll": 0.10563319151619524,
        "p_top": 0.8997546251828827,
        "spent": 5.518140196800232,
        "stop": "budget-exhausted",
        "top": 4
      },
      "key": "bench/185_19985_38455",
      "label": 4,
      "planned": {
        "cids": [
          10,
          0,
          1
        ],
        "decision": "ACCEPT",
        "key": "bench/185_19985_38455",
        "label": 4,
        "n_obs": 4,
        "nll": 0.033883878229429745,
        "p_top": 0.9666837511490136,
        "spent": 3.25376408547163,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 4
      },
      "planned_world_model": {
        "cids": [
          10,
          0,
          1
        ],
        "decision": "ACCEPT",
        "key": "bench/185_19985_38455",
        "label": 4,
        "n_obs": 4,
        "nll": 0.033883878229429745,
        "p_top": 0.9666837511490136,
        "spent": 3.25376408547163,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 4
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          3,
          8
        ],
        "decision": null,
        "key": "microwave/407_55221_107129",
        "label": 22,
        "n_obs": 4,
        "nll": 0.04036960292202364,
        "p_top": 0.9604343941850335,
        "spent": 5.121367573738098,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_full_w3": {
        "cids": [
          6,
          3,
          8
        ],
        "decision": "ABSTAIN",
        "key": "microwave/407_55221_107129",
        "label": 22,
        "n_obs": 4,
        "nll": 0.16638403513104064,
        "p_top": 0.8467210011323123,
        "spent": 5.121367573738098,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_matched_pipeline": {
        "cids": [
          6
        ],
        "decision": null,
        "key": "microwave/407_55221_107129",
        "label": 22,
        "n_obs": 2,
        "nll": 0.06188879906185977,
        "p_top": 0.9399874084611882,
        "spent": 1.7677887082099915,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_matched_w3": {
        "cids": [
          6
        ],
        "decision": "ABSTAIN",
        "key": "microwave/407_55221_107129",
        "label": 22,
        "n_obs": 2,
        "nll": 0.194191307976808,
        "p_top": 0.8235003470127897,
        "spent": 1.7677887082099915,
        "stop": "budget-exhausted",
        "top": 22
      },
      "key": "microwave/407_55221_107129",
      "label": 22,
      "planned": {
        "cids": [
          0
        ],
        "decision": "ACCEPT",
        "key": "microwave/407_55221_107129",
        "label": 22,
        "n_obs": 2,
        "nll": 0.5988393791620193,
        "p_top": 0.5494489680938606,
        "spent": 1.247221663594246,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 22
      },
      "planned_world_model": {
        "cids": [
          0
        ],
        "decision": "ACCEPT",
        "key": "microwave/407_55221_107129",
        "label": 22,
        "n_obs": 2,
        "nll": 0.5988393791620193,
        "p_top": 0.5494489680938606,
        "spent": 1.247221663594246,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 22
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          11,
          7
        ],
        "decision": null,
        "key": "motorcycle/365_39110_75512",
        "label": 23,
        "n_obs": 4,
        "nll": 0.0010094508543389343,
        "p_top": 0.9989910584697811,
        "spent": 5.987513780593872,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_full_w3": {
        "cids": [
          4,
          11,
          7
        ],
        "decision": "RETAIN",
        "key": "motorcycle/365_39110_75512",
        "label": 23,
        "n_obs": 4,
        "nll": 0.0009079087094434841,
        "p_top": 0.9990925033149659,
        "spent": 5.987513780593872,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          11
        ],
        "decision": null,
        "key": "motorcycle/365_39110_75512",
        "label": 23,
        "n_obs": 3,
        "nll": 0.0010094508543389343,
        "p_top": 0.9989910584697811,
        "spent": 3.912170171737671,
        "stop": "budget-exhausted",
        "top": 23
      },
      "conv_matched_w3": {
        "cids": [
          4,
          11
        ],
        "decision": "RETAIN",
        "key": "motorcycle/365_39110_75512",
        "label": 23,
        "n_obs": 3,
        "nll": 0.0008305774910914426,
        "p_top": 0.9991697673429158,
        "spent": 3.912170171737671,
        "stop": "budget-exhausted",
        "top": 23
      },
      "key": "motorcycle/365_39110_75512",
      "label": 23,
      "planned": {
        "cids": [
          8,
          7
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39110_75512",
        "label": 23,
        "n_obs": 3,
        "nll": 0.0020367818250601882,
        "p_top": 0.9979652910074999,
        "spent": 2.734000414609909,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 23
      },
      "planned_world_model": {
        "cids": [
          8,
          7
        ],
        "decision": "ACCEPT",
        "key": "motorcycle/365_39110_75512",
        "label": 23,
        "n_obs": 3,
        "nll": 0.0020367818250601882,
        "p_top": 0.9979652910074999,
        "spent": 2.734000414609909,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 23
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          6,
          2
        ],
        "decision": null,
        "key": "hydrant/216_22866_49900",
        "label": 19,
        "n_obs": 4,
        "nll": 0.004310906978696421,
        "p_top": 0.9956983716429131,
        "spent": 5.896409273147583,
        "stop": "budget-exhausted",
        "top": 19
      },
      "conv_full_w3": {
        "cids": [
          4,
          6,
          2
        ],
        "decision": "RETAIN",
        "key": "hydrant/216_22866_49900",
        "label": 19,
        "n_obs": 4,
        "nll": 0.0003598379846683406,
        "p_top": 0.9996402267492545,
        "spent": 5.896409273147583,
        "stop": "budget-exhausted",
        "top": 19
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          6
        ],
        "decision": null,
        "key": "hydrant/216_22866_49900",
        "label": 19,
        "n_obs": 3,
        "nll": 0.004400297940753512,
        "p_top": 0.9956093691856202,
        "spent": 3.834022641181946,
        "stop": "budget-exhausted",
        "top": 19
      },
      "conv_matched_w3": {
        "cids": [
          4,
          6
        ],
        "decision": "ACCEPT",
        "key": "hydrant/216_22866_49900",
        "label": 19,
        "n_obs": 3,
        "nll": 0.0010637674106129065,
        "p_top": 0.9989367981893656,
        "spent": 3.834022641181946,
        "stop": "budget-exhausted",
        "top": 19
      },
      "key": "hydrant/216_22866_49900",
      "label": 19,
      "planned": {
        "cids": [
          10,
          0
        ],
        "decision": "ACCEPT",
        "key": "hydrant/216_22866_49900",
        "label": 19,
        "n_obs": 3,
        "nll": 0.0006639230214196075,
        "p_top": 0.9993362973267021,
        "spent": 2.3234728425741196,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 19
      },
      "planned_world_model": {
        "cids": [
          10,
          0
        ],
        "decision": "ACCEPT",
        "key": "hydrant/216_22866_49900",
        "label": 19,
        "n_obs": 3,
        "nll": 0.0006639230214196075,
        "p_top": 0.9993362973267021,
        "spent": 2.3234728425741196,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 19
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          7,
          10,
          4,
          5
        ],
        "decision": null,
        "key": "mouse/168_18283_33898",
        "label": 24,
        "n_obs": 5,
        "nll": 0.0005184534446226897,
        "p_top": 0.9994816809291412,
        "spent": 5.909442722797394,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_full_w3": {
        "cids": [
          7,
          10,
          4,
          5
        ],
        "decision": "ABSTAIN",
        "key": "mouse/168_18283_33898",
        "label": 24,
        "n_obs": 5,
        "nll": 0.03377112923772231,
        "p_top": 0.9667927499118905,
        "spent": 5.909442722797394,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_matched_pipeline": {
        "cids": [
          7,
          10,
          4,
          1
        ],
        "decision": null,
        "key": "mouse/168_18283_33898",
        "label": 24,
        "n_obs": 5,
        "nll": 0.0005184534446226897,
        "p_top": 0.9994816809291412,
        "spent": 6.192943841218948,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_matched_w3": {
        "cids": [
          7,
          10,
          4,
          1
        ],
        "decision": "ABSTAIN",
        "key": "mouse/168_18283_33898",
        "label": 24,
        "n_obs": 5,
        "nll": 0.017183103982030472,
        "p_top": 0.9829636835913017,
        "spent": 6.192943841218948,
        "stop": "budget-exhausted",
        "top": 24
      },
      "key": "mouse/168_18283_33898",
      "label": 24,
      "planned": {
        "cids": [
          3,
          4,
          5,
          6
        ],
        "decision": "ABSTAIN",
        "key": "mouse/168_18283_33898",
        "label": 24,
        "n_obs": 5,
        "nll": 0.49973087149818585,
        "p_top": 0.6066939163679104,
        "spent": 4.875876322388649,
        "stop": "budget-exhausted",
        "top": 24
      },
      "planned_world_model": {
        "cids": [
          3,
          4,
          5,
          6
        ],
        "decision": "ABSTAIN",
        "key": "mouse/168_18283_33898",
        "label": 24,
        "n_obs": 5,
        "nll": 0.4997308714981864,
        "p_top": 0.60669391636791,
        "spent": 4.875876322388649,
        "stop": "budget-exhausted",
        "top": 24
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          8,
          3
        ],
        "decision": null,
        "key": "apple/43_2177_6557",
        "label": 0,
        "n_obs": 4,
        "nll": 0.017422488493821827,
        "p_top": 0.982728405471889,
        "spent": 5.376601934432983,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_full_w3": {
        "cids": [
          5,
          8,
          3
        ],
        "decision": "RETAIN",
        "key": "apple/43_2177_6557",
        "label": 0,
        "n_obs": 4,
        "nll": 0.026812168119872484,
        "p_top": 0.9735440869679397,
        "spent": 5.376601934432983,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_matched_pipeline": {
        "cids": [
          5
        ],
        "decision": null,
        "key": "apple/43_2177_6557",
        "label": 0,
        "n_obs": 2,
        "nll": 0.06505708983765998,
        "p_top": 0.9370139678750821,
        "spent": 1.858967125415802,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_matched_w3": {
        "cids": [
          5
        ],
        "decision": "ACCEPT",
        "key": "apple/43_2177_6557",
        "label": 0,
        "n_obs": 2,
        "nll": 0.18019418062732812,
        "p_top": 0.8351080338640102,
        "spent": 1.858967125415802,
        "stop": "budget-exhausted",
        "top": 0
      },
      "key": "apple/43_2177_6557",
      "label": 0,
      "planned": {
        "cids": [
          0
        ],
        "decision": "ACCEPT",
        "key": "apple/43_2177_6557",
        "label": 0,
        "n_obs": 2,
        "nll": 0.4399147547480455,
        "p_top": 0.6440913244702178,
        "spent": 1.0435936450958252,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 0
      },
      "planned_world_model": {
        "cids": [
          0
        ],
        "decision": "ACCEPT",
        "key": "apple/43_2177_6557",
        "label": 0,
        "n_obs": 2,
        "nll": 0.4399147547480455,
        "p_top": 0.6440913244702178,
        "spent": 1.0435936450958252,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 0
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          6,
          1,
          2
        ],
        "decision": null,
        "key": "mouse/168_18284_33899",
        "label": 24,
        "n_obs": 5,
        "nll": 0.1740507861172584,
        "p_top": 0.8402542233252961,
        "spent": 5.7966392040252686,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_full_w3": {
        "cids": [
          9,
          6,
          1,
          2
        ],
        "decision": "ABSTAIN",
        "key": "mouse/168_18284_33899",
        "label": 24,
        "n_obs": 5,
        "nll": 0.2530183812242611,
        "p_top": 0.776453609524642,
        "spent": 5.7966392040252686,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          6,
          1,
          5,
          2
        ],
        "decision": null,
        "key": "mouse/168_18284_33899",
        "label": 24,
        "n_obs": 6,
        "nll": 0.1740507861172584,
        "p_top": 0.8402542233252961,
        "spent": 7.571466118097305,
        "stop": "budget-exhausted",
        "top": 24
      },
      "conv_matched_w3": {
        "cids": [
          9,
          6,
          1,
          5,
          2
        ],
        "decision": "ABSTAIN",
        "key": "mouse/168_18284_33899",
        "label": 24,
        "n_obs": 6,
        "nll": 0.2740649301803923,
        "p_top": 0.7602827083647954,
        "spent": 7.571466118097305,
        "stop": "budget-exhausted",
        "top": 24
      },
      "key": "mouse/168_18284_33899",
      "label": 24,
      "planned": {
        "cids": [
          4,
          5,
          6,
          7,
          8
        ],
        "decision": "ABSTAIN",
        "key": "mouse/168_18284_33899",
        "label": 24,
        "n_obs": 6,
        "nll": 0.15602936070025208,
        "p_top": 0.8555340709228462,
        "spent": 5.875841870903969,
        "stop": "budget-exhausted",
        "top": 24
      },
      "planned_world_model": {
        "cids": [
          4,
          5,
          6,
          7,
          8
        ],
        "decision": "ABSTAIN",
        "key": "mouse/168_18284_33899",
        "label": 24,
        "n_obs": 6,
        "nll": 0.156029360700253,
        "p_top": 0.8555340709228454,
        "spent": 5.875841870903969,
        "stop": "budget-exhausted",
        "top": 24
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          7,
          2
        ],
        "decision": null,
        "key": "apple/151_16773_32218",
        "label": 0,
        "n_obs": 4,
        "nll": 0.17539555536636933,
        "p_top": 0.8391250347035693,
        "spent": 5.292403280735016,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_full_w3": {
        "cids": [
          0,
          7,
          2
        ],
        "decision": "ACCEPT",
        "key": "apple/151_16773_32218",
        "label": 0,
        "n_obs": 4,
        "nll": 4.5083079933538945,
        "p_top": 0.8994027919811872,
        "spent": 5.292403280735016,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          7
        ],
        "decision": null,
        "key": "apple/151_16773_32218",
        "label": 0,
        "n_obs": 3,
        "nll": 4.5553816068303785,
        "p_top": 0.7744655401606714,
        "spent": 3.551456332206726,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_matched_w3": {
        "cids": [
          0,
          7
        ],
        "decision": "ABSTAIN",
        "key": "apple/151_16773_32218",
        "label": 0,
        "n_obs": 3,
        "nll": 6.407809944576101,
        "p_top": 0.8167565057178273,
        "spent": 3.551456332206726,
        "stop": "budget-exhausted",
        "top": 2
      },
      "key": "apple/151_16773_32218",
      "label": 0,
      "planned": {
        "cids": [
          4,
          3
        ],
        "decision": "ACCEPT",
        "key": "apple/151_16773_32218",
        "label": 0,
        "n_obs": 3,
        "nll": 2.020835600900617,
        "p_top": 0.7987379694443192,
        "spent": 2.233647495508194,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 2
      },
      "planned_world_model": {
        "cids": [
          4,
          3
        ],
        "decision": "ACCEPT",
        "key": "apple/151_16773_32218",
        "label": 0,
        "n_obs": 3,
        "nll": 2.0208356009006185,
        "p_top": 0.7987379694443194,
        "spent": 2.233647495508194,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 2
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          1,
          7
        ],
        "decision": null,
        "key": "bicycle/350_36647_68462",
        "label": 5,
        "n_obs": 4,
        "nll": 0.0016470059495465041,
        "p_top": 0.9983543496204397,
        "spent": 5.79848575592041,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_full_w3": {
        "cids": [
          4,
          1,
          7
        ],
        "decision": "RETAIN",
        "key": "bicycle/350_36647_68462",
        "label": 5,
        "n_obs": 4,
        "nll": 0.0011704969995794921,
        "p_top": 0.9988301877648359,
        "spent": 5.79848575592041,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          1
        ],
        "decision": null,
        "key": "bicycle/350_36647_68462",
        "label": 5,
        "n_obs": 3,
        "nll": 0.0016470059495465041,
        "p_top": 0.9983543496204397,
        "spent": 3.7806233167648315,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_matched_w3": {
        "cids": [
          4,
          1
        ],
        "decision": "RETAIN",
        "key": "bicycle/350_36647_68462",
        "label": 5,
        "n_obs": 3,
        "nll": 0.0014396973495493276,
        "p_top": 0.9985613385175085,
        "spent": 3.7806233167648315,
        "stop": "budget-exhausted",
        "top": 5
      },
      "key": "bicycle/350_36647_68462",
      "label": 5,
      "planned": {
        "cids": [
          10,
          11
        ],
        "decision": "ACCEPT",
        "key": "bicycle/350_36647_68462",
        "label": 5,
        "n_obs": 3,
        "nll": 0.0019276939996321282,
        "p_top": 0.9980741628091346,
        "spent": 2.4421053528785706,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 5
      },
      "planned_world_model": {
        "cids": [
          10,
          11
        ],
        "decision": "ACCEPT",
        "key": "bicycle/350_36647_68462",
        "label": 5,
        "n_obs": 3,
        "nll": 0.0019276939996321282,
        "p_top": 0.9980741628091346,
        "spent": 2.4421053528785706,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 5
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          8,
          2
        ],
        "decision": null,
        "key": "pizza/379_44559_88818",
        "label": 26,
        "n_obs": 4,
        "nll": 0.0015120097776698586,
        "p_top": 0.9984891327332123,
        "spent": 4.909032344818115,
        "stop": "budget-exhausted",
        "top": 26
      },
      "conv_full_w3": {
        "cids": [
          5,
          8,
          2
        ],
        "decision": "RETAIN",
        "key": "pizza/379_44559_88818",
        "label": 26,
        "n_obs": 4,
        "nll": 0.0003971961861450442,
        "p_top": 0.9996028826858172,
        "spent": 4.909032344818115,
        "stop": "budget-exhausted",
        "top": 26
      },
      "conv_matched_pipeline": {
        "cids": [
          5,
          8
        ],
        "decision": null,
        "key": "pizza/379_44559_88818",
        "label": 26,
        "n_obs": 3,
        "nll": 0.0015120097776698586,
        "p_top": 0.9984891327332123,
        "spent": 3.2095136642456055,
        "stop": "budget-exhausted",
        "top": 26
      },
      "conv_matched_w3": {
        "cids": [
          5,
          8
        ],
        "decision": "ACCEPT",
        "key": "pizza/379_44559_88818",
        "label": 26,
        "n_obs": 3,
        "nll": 0.0011037596727184224,
        "p_top": 0.9988968492459352,
        "spent": 3.2095136642456055,
        "stop": "budget-exhausted",
        "top": 26
      },
      "key": "pizza/379_44559_88818",
      "label": 26,
      "planned": {
        "cids": [
          11,
          10
        ],
        "decision": "ACCEPT",
        "key": "pizza/379_44559_88818",
        "label": 26,
        "n_obs": 3,
        "nll": 0.0009807692797267798,
        "p_top": 0.9990197115172668,
        "spent": 2.3862331211566925,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 26
      },
      "planned_world_model": {
        "cids": [
          11,
          10
        ],
        "decision": "ACCEPT",
        "key": "pizza/379_44559_88818",
        "label": 26,
        "n_obs": 3,
        "nll": 0.0009807692797267798,
        "p_top": 0.9990197115172668,
        "spent": 2.3862331211566925,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 26
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          6,
          10
        ],
        "decision": null,
        "key": "car/106_12674_24709",
        "label": 11,
        "n_obs": 4,
        "nll": 0.009032112595087087,
        "p_top": 0.9910085544054694,
        "spent": 5.627588301897049,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_full_w3": {
        "cids": [
          0,
          6,
          10
        ],
        "decision": "RETAIN",
        "key": "car/106_12674_24709",
        "label": 11,
        "n_obs": 4,
        "nll": 0.0008274451411679933,
        "p_top": 0.9991728970971618,
        "spent": 5.627588301897049,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          6
        ],
        "decision": null,
        "key": "car/106_12674_24709",
        "label": 11,
        "n_obs": 3,
        "nll": 0.009032112595087087,
        "p_top": 0.9910085544054694,
        "spent": 4.130595266819,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_w3": {
        "cids": [
          0,
          6
        ],
        "decision": "ACCEPT",
        "key": "car/106_12674_24709",
        "label": 11,
        "n_obs": 3,
        "nll": 0.0021305900364123206,
        "p_top": 0.9978716780594592,
        "spent": 4.130595266819,
        "stop": "budget-exhausted",
        "top": 11
      },
      "key": "car/106_12674_24709",
      "label": 11,
      "planned": {
        "cids": [
          9,
          4
        ],
        "decision": "ACCEPT",
        "key": "car/106_12674_24709",
        "label": 11,
        "n_obs": 3,
        "nll": 0.004063235428026168,
        "p_top": 0.9959450083438041,
        "spent": 2.5235860645771027,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      },
      "planned_world_model": {
        "cids": [
          9,
          4
        ],
        "decision": "ACCEPT",
        "key": "car/106_12674_24709",
        "label": 11,
        "n_obs": 3,
        "nll": 0.004063235428026168,
        "p_top": 0.9959450083438041,
        "spent": 2.5235860645771027,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          3,
          10,
          9
        ],
        "decision": null,
        "key": "car/250_26740_54067",
        "label": 11,
        "n_obs": 4,
        "nll": 0.012356910886022535,
        "p_top": 0.9877191222368983,
        "spent": 5.863573491573334,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_full_w3": {
        "cids": [
          3,
          10,
          9
        ],
        "decision": "RETAIN",
        "key": "car/250_26740_54067",
        "label": 11,
        "n_obs": 4,
        "nll": 0.0005241483373579682,
        "p_top": 0.999475989004385,
        "spent": 5.863573491573334,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_pipeline": {
        "cids": [
          3,
          10
        ],
        "decision": null,
        "key": "car/250_26740_54067",
        "label": 11,
        "n_obs": 3,
        "nll": 0.0118039988012513,
        "p_top": 0.9882653950824548,
        "spent": 4.339856803417206,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_w3": {
        "cids": [
          3,
          10
        ],
        "decision": "ACCEPT",
        "key": "car/250_26740_54067",
        "label": 11,
        "n_obs": 3,
        "nll": 0.0009712452986572891,
        "p_top": 0.9990292262073961,
        "spent": 4.339856803417206,
        "stop": "budget-exhausted",
        "top": 11
      },
      "key": "car/250_26740_54067",
      "label": 11,
      "planned": {
        "cids": [
          9,
          10
        ],
        "decision": "ACCEPT",
        "key": "car/250_26740_54067",
        "label": 11,
        "n_obs": 3,
        "nll": 0.0012628756057833541,
        "p_top": 0.9987379214860366,
        "spent": 2.980928808450699,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      },
      "planned_world_model": {
        "cids": [
          9,
          10
        ],
        "decision": "ACCEPT",
        "key": "car/250_26740_54067",
        "label": 11,
        "n_obs": 3,
        "nll": 0.0012628756057833541,
        "p_top": 0.9987379214860366,
        "spent": 2.980928808450699,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          0
        ],
        "decision": null,
        "key": "bowl/69_5403_12681",
        "label": 8,
        "n_obs": 3,
        "nll": 2.388307132482472,
        "p_top": 0.31625124682858224,
        "spent": 4.05194354057312,
        "stop": "budget-exhausted",
        "top": 29
      },
      "conv_full_w3": {
        "cids": [
          4,
          0
        ],
        "decision": "ABSTAIN",
        "key": "bowl/69_5403_12681",
        "label": 8,
        "n_obs": 3,
        "nll": 1.2761187040748996,
        "p_top": 0.27911854244718165,
        "spent": 4.05194354057312,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          0
        ],
        "decision": null,
        "key": "bowl/69_5403_12681",
        "label": 8,
        "n_obs": 3,
        "nll": 2.388307132482472,
        "p_top": 0.31625124682858224,
        "spent": 4.05194354057312,
        "stop": "budget-exhausted",
        "top": 29
      },
      "conv_matched_w3": {
        "cids": [
          4,
          0
        ],
        "decision": "ABSTAIN",
        "key": "bowl/69_5403_12681",
        "label": 8,
        "n_obs": 3,
        "nll": 1.2761187040748991,
        "p_top": 0.27911854244718176,
        "spent": 4.05194354057312,
        "stop": "budget-exhausted",
        "top": 8
      },
      "key": "bowl/69_5403_12681",
      "label": 8,
      "planned": {
        "cids": [
          2,
          3
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5403_12681",
        "label": 8,
        "n_obs": 3,
        "nll": 0.6765585789308516,
        "p_top": 0.5083634782300398,
        "spent": 2.8051957339048386,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 8
      },
      "planned_world_model": {
        "cids": [
          2,
          3
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5403_12681",
        "label": 8,
        "n_obs": 3,
        "nll": 0.6765585789308516,
        "p_top": 0.5083634782300398,
        "spent": 2.8051957339048386,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 8
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          11,
          8,
          3
        ],
        "decision": null,
        "key": "cake/284_29970_57895",
        "label": 10,
        "n_obs": 4,
        "nll": 2.4004391228590696,
        "p_top": 0.8852719423081579,
        "spent": 5.949949085712433,
        "stop": "budget-exhausted",
        "top": 17
      },
      "conv_full_w3": {
        "cids": [
          11,
          8,
          3
        ],
        "decision": "ABSTAIN",
        "key": "cake/284_29970_57895",
        "label": 10,
        "n_obs": 4,
        "nll": 1.8017690127336004,
        "p_top": 0.5742352084582881,
        "spent": 5.949949085712433,
        "stop": "budget-exhausted",
        "top": 17
      },
      "conv_matched_pipeline": {
        "cids": [
          11,
          8,
          3,
          6
        ],
        "decision": null,
        "key": "cake/284_29970_57895",
        "label": 10,
        "n_obs": 5,
        "nll": 2.4004391228590696,
        "p_top": 0.8852719423081579,
        "spent": 7.887232720851898,
        "stop": "budget-exhausted",
        "top": 17
      },
      "conv_matched_w3": {
        "cids": [
          11,
          8,
          3,
          6
        ],
        "decision": "ABSTAIN",
        "key": "cake/284_29970_57895",
        "label": 10,
        "n_obs": 5,
        "nll": 1.6210538015900993,
        "p_top": 0.5856394162189705,
        "spent": 7.887232720851898,
        "stop": "budget-exhausted",
        "top": 17
      },
      "key": "cake/284_29970_57895",
      "label": 10,
      "planned": {
        "cids": [
          4,
          3,
          2,
          1
        ],
        "decision": "ABSTAIN",
        "key": "cake/284_29970_57895",
        "label": 10,
        "n_obs": 5,
        "nll": 1.5490594676163365,
        "p_top": 0.4847884015097268,
        "spent": 5.392770886421204,
        "stop": "budget-exhausted",
        "top": 17
      },
      "planned_world_model": {
        "cids": [
          4,
          3,
          2,
          1
        ],
        "decision": "ABSTAIN",
        "key": "cake/284_29970_57895",
        "label": 10,
        "n_obs": 5,
        "nll": 1.5490594676163365,
        "p_top": 0.48478840150972724,
        "spent": 5.392770886421204,
        "stop": "budget-exhausted",
        "top": 17
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          7,
          10,
          1
        ],
        "decision": null,
        "key": "cup/34_1486_4758",
        "label": 16,
        "n_obs": 4,
        "nll": 0.010193594432362845,
        "p_top": 0.9898581841653372,
        "spent": 5.569721102714539,
        "stop": "budget-exhausted",
        "top": 16
      },
      "conv_full_w3": {
        "cids": [
          7,
          10,
          1
        ],
        "decision": "RETAIN",
        "key": "cup/34_1486_4758",
        "label": 16,
        "n_obs": 4,
        "nll": 0.024490690062647837,
        "p_top": 0.9758067735760483,
        "spent": 5.569721102714539,
        "stop": "budget-exhausted",
        "top": 16
      },
      "conv_matched_pipeline": {
        "cids": [
          7,
          10
        ],
        "decision": null,
        "key": "cup/34_1486_4758",
        "label": 16,
        "n_obs": 3,
        "nll": 0.010193594432362845,
        "p_top": 0.9898581841653372,
        "spent": 4.050210773944855,
        "stop": "budget-exhausted",
        "top": 16
      },
      "conv_matched_w3": {
        "cids": [
          7,
          10
        ],
        "decision": "ACCEPT",
        "key": "cup/34_1486_4758",
        "label": 16,
        "n_obs": 3,
        "nll": 0.05521178759946512,
        "p_top": 0.9462847153613874,
        "spent": 4.050210773944855,
        "stop": "budget-exhausted",
        "top": 16
      },
      "key": "cup/34_1486_4758",
      "label": 16,
      "planned": {
        "cids": [
          3,
          4
        ],
        "decision": "ACCEPT",
        "key": "cup/34_1486_4758",
        "label": 16,
        "n_obs": 3,
        "nll": 0.008373560312961482,
        "p_top": 0.9916614002935594,
        "spent": 2.7476152777671814,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 16
      },
      "planned_world_model": {
        "cids": [
          3,
          4
        ],
        "decision": "ACCEPT",
        "key": "cup/34_1486_4758",
        "label": 16,
        "n_obs": 3,
        "nll": 0.008373560312961482,
        "p_top": 0.9916614002935594,
        "spent": 2.7476152777671814,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 16
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          2,
          6
        ],
        "decision": null,
        "key": "bicycle/149_16572_31999",
        "label": 5,
        "n_obs": 4,
        "nll": 0.0015457067348963705,
        "p_top": 0.9984554872544937,
        "spent": 5.570490658283234,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_full_w3": {
        "cids": [
          4,
          2,
          6
        ],
        "decision": "RETAIN",
        "key": "bicycle/149_16572_31999",
        "label": 5,
        "n_obs": 4,
        "nll": 0.0009575865102764674,
        "p_top": 0.9990428718293742,
        "spent": 5.570490658283234,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          2
        ],
        "decision": null,
        "key": "bicycle/149_16572_31999",
        "label": 5,
        "n_obs": 3,
        "nll": 0.0015457067348963705,
        "p_top": 0.9984554872544937,
        "spent": 3.6115137934684753,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_matched_w3": {
        "cids": [
          4,
          2
        ],
        "decision": "ACCEPT",
        "key": "bicycle/149_16572_31999",
        "label": 5,
        "n_obs": 3,
        "nll": 0.0009237503506310888,
        "p_top": 0.9990766761753794,
        "spent": 3.6115137934684753,
        "stop": "budget-exhausted",
        "top": 5
      },
      "key": "bicycle/149_16572_31999",
      "label": 5,
      "planned": {
        "cids": [
          0,
          9
        ],
        "decision": "ACCEPT",
        "key": "bicycle/149_16572_31999",
        "label": 5,
        "n_obs": 3,
        "nll": 0.0008749287087878317,
        "p_top": 0.999125453929733,
        "spent": 2.3381017483770847,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 5
      },
      "planned_world_model": {
        "cids": [
          0,
          9
        ],
        "decision": "ACCEPT",
        "key": "bicycle/149_16572_31999",
        "label": 5,
        "n_obs": 3,
        "nll": 0.0008749287087878317,
        "p_top": 0.999125453929733,
        "spent": 2.3381017483770847,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 5
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          11,
          8,
          3
        ],
        "decision": null,
        "key": "pizza/150_16678_31704",
        "label": 26,
        "n_obs": 4,
        "nll": 0.00047869243934179804,
        "p_top": 0.9995214221156044,
        "spent": 5.530727505683899,
        "stop": "budget-exhausted",
        "top": 26
      },
      "conv_full_w3": {
        "cids": [
          11,
          8,
          3
        ],
        "decision": "RETAIN",
        "key": "pizza/150_16678_31704",
        "label": 26,
        "n_obs": 4,
        "nll": 3.839076590055918e-05,
        "p_top": 0.9999616099710155,
        "spent": 5.530727505683899,
        "stop": "budget-exhausted",
        "top": 26
      },
      "conv_matched_pipeline": {
        "cids": [
          11,
          8
        ],
        "decision": null,
        "key": "pizza/150_16678_31704",
        "label": 26,
        "n_obs": 3,
        "nll": 0.00047869243934179804,
        "p_top": 0.9995214221156044,
        "spent": 3.6256417632102966,
        "stop": "budget-exhausted",
        "top": 26
      },
      "conv_matched_w3": {
        "cids": [
          11,
          8
        ],
        "decision": "ACCEPT",
        "key": "pizza/150_16678_31704",
        "label": 26,
        "n_obs": 3,
        "nll": 7.133549279071024e-05,
        "p_top": 0.999928667051525,
        "spent": 3.6256417632102966,
        "stop": "budget-exhausted",
        "top": 26
      },
      "key": "pizza/150_16678_31704",
      "label": 26,
      "planned": {
        "cids": [
          4,
          3
        ],
        "decision": "ACCEPT",
        "key": "pizza/150_16678_31704",
        "label": 26,
        "n_obs": 3,
        "nll": 0.00014009449698091996,
        "p_top": 0.9998599153157949,
        "spent": 2.5655733048915863,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 26
      },
      "planned_world_model": {
        "cids": [
          4,
          3
        ],
        "decision": "ACCEPT",
        "key": "pizza/150_16678_31704",
        "label": 26,
        "n_obs": 3,
        "nll": 0.00014009449698091996,
        "p_top": 0.9998599153157949,
        "spent": 2.5655733048915863,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 26
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          11,
          8,
          0
        ],
        "decision": null,
        "key": "couch/336_34808_62849",
        "label": 15,
        "n_obs": 4,
        "nll": 0.001233953378779862,
        "p_top": 0.9987668076286426,
        "spent": 5.499617040157318,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_full_w3": {
        "cids": [
          11,
          8,
          0
        ],
        "decision": "RETAIN",
        "key": "couch/336_34808_62849",
        "label": 15,
        "n_obs": 4,
        "nll": 0.0008910653776056956,
        "p_top": 0.9991093315032569,
        "spent": 5.499617040157318,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_matched_pipeline": {
        "cids": [
          11,
          8,
          0,
          7,
          9
        ],
        "decision": null,
        "key": "couch/336_34808_62849",
        "label": 15,
        "n_obs": 6,
        "nll": 0.001233953378779862,
        "p_top": 0.9987668076286426,
        "spent": 8.783526957035065,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_matched_w3": {
        "cids": [
          11,
          8,
          0,
          7,
          9
        ],
        "decision": "RETAIN",
        "key": "couch/336_34808_62849",
        "label": 15,
        "n_obs": 6,
        "nll": 0.0004056840226715178,
        "p_top": 0.9995943982559649,
        "spent": 8.783526957035065,
        "stop": "budget-exhausted",
        "top": 15
      },
      "key": "couch/336_34808_62849",
      "label": 15,
      "planned": {
        "cids": [
          4,
          3,
          2,
          1,
          0
        ],
        "decision": "ABSTAIN",
        "key": "couch/336_34808_62849",
        "label": 15,
        "n_obs": 6,
        "nll": 0.05917152861406953,
        "p_top": 0.9425450818389095,
        "spent": 5.616034928709269,
        "stop": "budget-exhausted",
        "top": 15
      },
      "planned_world_model": {
        "cids": [
          4,
          3,
          2,
          1,
          0
        ],
        "decision": "ABSTAIN",
        "key": "couch/336_34808_62849",
        "label": 15,
        "n_obs": 6,
        "nll": 0.05917152861406977,
        "p_top": 0.9425450818389093,
        "spent": 5.616034928709269,
        "stop": "budget-exhausted",
        "top": 15
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          1,
          6
        ],
        "decision": null,
        "key": "bowl/69_5464_12863",
        "label": 8,
        "n_obs": 4,
        "nll": 0.005943873846045857,
        "p_top": 0.9940737560248987,
        "spent": 5.007073700428009,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_full_w3": {
        "cids": [
          9,
          1,
          6
        ],
        "decision": "RETAIN",
        "key": "bowl/69_5464_12863",
        "label": 8,
        "n_obs": 4,
        "nll": 0.0037039928079657804,
        "p_top": 0.996302858511705,
        "spent": 5.007073700428009,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          1
        ],
        "decision": null,
        "key": "bowl/69_5464_12863",
        "label": 8,
        "n_obs": 3,
        "nll": 0.005943873846045857,
        "p_top": 0.9940737560248987,
        "spent": 3.2474544644355774,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_matched_w3": {
        "cids": [
          9,
          1
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5464_12863",
        "label": 8,
        "n_obs": 3,
        "nll": 0.00613705829838125,
        "p_top": 0.9938817349790975,
        "spent": 3.2474544644355774,
        "stop": "budget-exhausted",
        "top": 8
      },
      "key": "bowl/69_5464_12863",
      "label": 8,
      "planned": {
        "cids": [
          5,
          6
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5464_12863",
        "label": 8,
        "n_obs": 3,
        "nll": 0.009482670262842809,
        "p_top": 0.9905621484758296,
        "spent": 2.4625415056943893,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 8
      },
      "planned_world_model": {
        "cids": [
          5,
          6
        ],
        "decision": "ACCEPT",
        "key": "bowl/69_5464_12863",
        "label": 8,
        "n_obs": 3,
        "nll": 0.009482670262842809,
        "p_top": 0.9905621484758296,
        "spent": 2.4625415056943893,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 8
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          2,
          9,
          5
        ],
        "decision": null,
        "key": "ball/213_22528_46007",
        "label": 2,
        "n_obs": 4,
        "nll": 0.006038666899919664,
        "p_top": 0.9939795292038839,
        "spent": 5.415877878665924,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_full_w3": {
        "cids": [
          2,
          9,
          5
        ],
        "decision": "RETAIN",
        "key": "ball/213_22528_46007",
        "label": 2,
        "n_obs": 4,
        "nll": 0.0019295889128207921,
        "p_top": 0.9980722715470322,
        "spent": 5.415877878665924,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_matched_pipeline": {
        "cids": [
          2
        ],
        "decision": null,
        "key": "ball/213_22528_46007",
        "label": 2,
        "n_obs": 2,
        "nll": 0.02034103990475157,
        "p_top": 0.9798644434406735,
        "spent": 1.913955569267273,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_matched_w3": {
        "cids": [
          2
        ],
        "decision": "ACCEPT",
        "key": "ball/213_22528_46007",
        "label": 2,
        "n_obs": 2,
        "nll": 0.027214114340906346,
        "p_top": 0.9731528532339009,
        "spent": 1.913955569267273,
        "stop": "budget-exhausted",
        "top": 2
      },
      "key": "ball/213_22528_46007",
      "label": 2,
      "planned": {
        "cids": [
          6
        ],
        "decision": "ACCEPT",
        "key": "ball/213_22528_46007",
        "label": 2,
        "n_obs": 2,
        "nll": 0.006079930321849762,
        "p_top": 0.9939385150533784,
        "spent": 1.3062989115715027,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 2
      },
      "planned_world_model": {
        "cids": [
          6
        ],
        "decision": "ACCEPT",
        "key": "ball/213_22528_46007",
        "label": 2,
        "n_obs": 2,
        "nll": 0.006079930321849762,
        "p_top": 0.9939385150533784,
        "spent": 1.3062989115715027,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 2
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          8,
          4
        ],
        "decision": null,
        "key": "book/102_11964_21255",
        "label": 6,
        "n_obs": 4,
        "nll": 0.0389731956821613,
        "p_top": 0.9617764885635546,
        "spent": 5.734549582004547,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_full_w3": {
        "cids": [
          6,
          8,
          4
        ],
        "decision": "RETAIN",
        "key": "book/102_11964_21255",
        "label": 6,
        "n_obs": 4,
        "nll": 0.008260166168911103,
        "p_top": 0.9917738552649806,
        "spent": 5.734549582004547,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_pipeline": {
        "cids": [
          6
        ],
        "decision": null,
        "key": "book/102_11964_21255",
        "label": 6,
        "n_obs": 2,
        "nll": 0.15332840871905104,
        "p_top": 0.8578479507992351,
        "spent": 2.059168219566345,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_w3": {
        "cids": [
          6
        ],
        "decision": "ACCEPT",
        "key": "book/102_11964_21255",
        "label": 6,
        "n_obs": 2,
        "nll": 0.04699183678107005,
        "p_top": 0.9540951860464654,
        "spent": 2.059168219566345,
        "stop": "budget-exhausted",
        "top": 6
      },
      "key": "book/102_11964_21255",
      "label": 6,
      "planned": {
        "cids": [
          11
        ],
        "decision": "ACCEPT",
        "key": "book/102_11964_21255",
        "label": 6,
        "n_obs": 2,
        "nll": 0.043712160306716055,
        "p_top": 0.9572294464530823,
        "spent": 1.256917029619217,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      },
      "planned_world_model": {
        "cids": [
          11
        ],
        "decision": "ACCEPT",
        "key": "book/102_11964_21255",
        "label": 6,
        "n_obs": 2,
        "nll": 0.043712160306716055,
        "p_top": 0.9572294464530823,
        "spent": 1.256917029619217,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          8,
          9
        ],
        "decision": null,
        "key": "car/336_34852_64130",
        "label": 11,
        "n_obs": 4,
        "nll": 0.02698329439026043,
        "p_top": 0.9733775022531956,
        "spent": 5.997371107339859,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_full_w3": {
        "cids": [
          5,
          8,
          9
        ],
        "decision": "RETAIN",
        "key": "car/336_34852_64130",
        "label": 11,
        "n_obs": 4,
        "nll": 0.025245649961085265,
        "p_top": 0.975070356610991,
        "spent": 5.997371107339859,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_pipeline": {
        "cids": [
          5,
          8,
          2
        ],
        "decision": null,
        "key": "car/336_34852_64130",
        "label": 11,
        "n_obs": 4,
        "nll": 0.014511419778576935,
        "p_top": 0.9855933634101388,
        "spent": 6.912665128707886,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_w3": {
        "cids": [
          5,
          8,
          2
        ],
        "decision": "RETAIN",
        "key": "car/336_34852_64130",
        "label": 11,
        "n_obs": 4,
        "nll": 0.007758763851337235,
        "p_top": 0.9922712576634566,
        "spent": 6.912665128707886,
        "stop": "budget-exhausted",
        "top": 11
      },
      "key": "car/336_34852_64130",
      "label": 11,
      "planned": {
        "cids": [
          0,
          11,
          1
        ],
        "decision": "ACCEPT",
        "key": "car/336_34852_64130",
        "label": 11,
        "n_obs": 4,
        "nll": 0.0019385548339314771,
        "p_top": 0.998063322949899,
        "spent": 3.5324833765625954,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      },
      "planned_world_model": {
        "cids": [
          0,
          11,
          1
        ],
        "decision": "ACCEPT",
        "key": "car/336_34852_64130",
        "label": 11,
        "n_obs": 4,
        "nll": 0.0019385548339314771,
        "p_top": 0.998063322949899,
        "spent": 3.5324833765625954,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          3,
          11,
          1,
          0
        ],
        "decision": null,
        "key": "backpack/94_10355_18971",
        "label": 1,
        "n_obs": 5,
        "nll": 0.008074882339416299,
        "p_top": 0.991957631947775,
        "spent": 5.991992011666298,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_full_w3": {
        "cids": [
          3,
          11,
          1,
          0
        ],
        "decision": "RETAIN",
        "key": "backpack/94_10355_18971",
        "label": 1,
        "n_obs": 5,
        "nll": 0.0027168243748910436,
        "p_top": 0.997286862852512,
        "spent": 5.991992011666298,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_matched_pipeline": {
        "cids": [
          3,
          11
        ],
        "decision": null,
        "key": "backpack/94_10355_18971",
        "label": 1,
        "n_obs": 3,
        "nll": 0.0074945034785778,
        "p_top": 0.9925335102858469,
        "spent": 3.4777849316596985,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_matched_w3": {
        "cids": [
          3,
          11
        ],
        "decision": "ACCEPT",
        "key": "backpack/94_10355_18971",
        "label": 1,
        "n_obs": 3,
        "nll": 0.006905226619787346,
        "p_top": 0.9931185596761362,
        "spent": 3.4777849316596985,
        "stop": "budget-exhausted",
        "top": 1
      },
      "key": "backpack/94_10355_18971",
      "label": 1,
      "planned": {
        "cids": [
          7,
          6
        ],
        "decision": "ACCEPT",
        "key": "backpack/94_10355_18971",
        "label": 1,
        "n_obs": 3,
        "nll": 0.008627924911368563,
        "p_top": 0.9914091888179132,
        "spent": 2.367998242378235,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 1
      },
      "planned_world_model": {
        "cids": [
          7,
          6
        ],
        "decision": "ACCEPT",
        "key": "backpack/94_10355_18971",
        "label": 1,
        "n_obs": 3,
        "nll": 0.008627924911368563,
        "p_top": 0.9914091888179132,
        "spent": 2.367998242378235,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 1
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          11,
          4,
          8
        ],
        "decision": null,
        "key": "orange/47_2623_7251",
        "label": 25,
        "n_obs": 4,
        "nll": 0.05918332769758151,
        "p_top": 0.9425339607363846,
        "spent": 5.254703223705292,
        "stop": "budget-exhausted",
        "top": 25
      },
      "conv_full_w3": {
        "cids": [
          11,
          4,
          8
        ],
        "decision": "RETAIN",
        "key": "orange/47_2623_7251",
        "label": 25,
        "n_obs": 4,
        "nll": 0.01875692415963515,
        "p_top": 0.9814178922300959,
        "spent": 5.254703223705292,
        "stop": "budget-exhausted",
        "top": 25
      },
      "conv_matched_pipeline": {
        "cids": [
          11
        ],
        "decision": null,
        "key": "orange/47_2623_7251",
        "label": 25,
        "n_obs": 2,
        "nll": 0.05918332769758151,
        "p_top": 0.9425339607363846,
        "spent": 1.8624783754348755,
        "stop": "budget-exhausted",
        "top": 25
      },
      "conv_matched_w3": {
        "cids": [
          11
        ],
        "decision": "ACCEPT",
        "key": "orange/47_2623_7251",
        "label": 25,
        "n_obs": 2,
        "nll": 0.1343722098852862,
        "p_top": 0.8742645941111404,
        "spent": 1.8624783754348755,
        "stop": "budget-exhausted",
        "top": 25
      },
      "key": "orange/47_2623_7251",
      "label": 25,
      "planned": {
        "cids": [
          7
        ],
        "decision": "ACCEPT",
        "key": "orange/47_2623_7251",
        "label": 25,
        "n_obs": 2,
        "nll": 0.059361536736767855,
        "p_top": 0.9423660076306666,
        "spent": 1.2566452026367188,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 25
      },
      "planned_world_model": {
        "cids": [
          7
        ],
        "decision": "ACCEPT",
        "key": "orange/47_2623_7251",
        "label": 25,
        "n_obs": 2,
        "nll": 0.059361536736767855,
        "p_top": 0.9423660076306666,
        "spent": 1.2566452026367188,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 25
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          8,
          11,
          5
        ],
        "decision": null,
        "key": "carrot/350_36592_68875",
        "label": 12,
        "n_obs": 4,
        "nll": 0.0029462649532039933,
        "p_top": 0.9970580710260234,
        "spent": 5.941310465335846,
        "stop": "budget-exhausted",
        "top": 12
      },
      "conv_full_w3": {
        "cids": [
          8,
          11,
          5
        ],
        "decision": "ABSTAIN",
        "key": "carrot/350_36592_68875",
        "label": 12,
        "n_obs": 4,
        "nll": 0.0012739139879145605,
        "p_top": 0.9987268970960561,
        "spent": 5.941310465335846,
        "stop": "budget-exhausted",
        "top": 12
      },
      "conv_matched_pipeline": {
        "cids": [
          8,
          11,
          5,
          3
        ],
        "decision": null,
        "key": "carrot/350_36592_68875",
        "label": 12,
        "n_obs": 5,
        "nll": 0.00037406196514337805,
        "p_top": 0.999626007987311,
        "spent": 7.397231608629227,
        "stop": "budget-exhausted",
        "top": 12
      },
      "conv_matched_w3": {
        "cids": [
          8,
          11,
          5,
          3
        ],
        "decision": "ABSTAIN",
        "key": "carrot/350_36592_68875",
        "label": 12,
        "n_obs": 5,
        "nll": 0.00036842754017173476,
        "p_top": 0.9996316403209202,
        "spent": 7.397231608629227,
        "stop": "budget-exhausted",
        "top": 12
      },
      "key": "carrot/350_36592_68875",
      "label": 12,
      "planned": {
        "cids": [
          0,
          2,
          3,
          4
        ],
        "decision": "ACCEPT",
        "key": "carrot/350_36592_68875",
        "label": 12,
        "n_obs": 5,
        "nll": 0.0005390473622957436,
        "p_top": 0.9994610978976318,
        "spent": 4.70547952875495,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 12
      },
      "planned_world_model": {
        "cids": [
          0,
          2,
          3,
          4
        ],
        "decision": "ACCEPT",
        "key": "carrot/350_36592_68875",
        "label": 12,
        "n_obs": 5,
        "nll": 0.0005390473622957436,
        "p_top": 0.9994610978976318,
        "spent": 4.70547952875495,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 12
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          9,
          6
        ],
        "decision": null,
        "key": "laptop/222_23398_47619",
        "label": 21,
        "n_obs": 4,
        "nll": 0.01820069340612988,
        "p_top": 0.9819639388936896,
        "spent": 5.757070064544678,
        "stop": "budget-exhausted",
        "top": 21
      },
      "conv_full_w3": {
        "cids": [
          0,
          9,
          6
        ],
        "decision": "RETAIN",
        "key": "laptop/222_23398_47619",
        "label": 21,
        "n_obs": 4,
        "nll": 0.005970517177562607,
        "p_top": 0.9940472709410918,
        "spent": 5.757070064544678,
        "stop": "budget-exhausted",
        "top": 21
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          9
        ],
        "decision": null,
        "key": "laptop/222_23398_47619",
        "label": 21,
        "n_obs": 3,
        "nll": 0.01820069340612988,
        "p_top": 0.9819639388936896,
        "spent": 3.751654028892517,
        "stop": "budget-exhausted",
        "top": 21
      },
      "conv_matched_w3": {
        "cids": [
          0,
          9
        ],
        "decision": "RETAIN",
        "key": "laptop/222_23398_47619",
        "label": 21,
        "n_obs": 3,
        "nll": 0.012508517484571841,
        "p_top": 0.9875693888510253,
        "spent": 3.751654028892517,
        "stop": "budget-exhausted",
        "top": 21
      },
      "key": "laptop/222_23398_47619",
      "label": 21,
      "planned": {
        "cids": [
          5,
          6
        ],
        "decision": "ACCEPT",
        "key": "laptop/222_23398_47619",
        "label": 21,
        "n_obs": 3,
        "nll": 0.01153561559766328,
        "p_top": 0.9885306645105194,
        "spent": 2.5491322427988052,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 21
      },
      "planned_world_model": {
        "cids": [
          5,
          6
        ],
        "decision": "ACCEPT",
        "key": "laptop/222_23398_47619",
        "label": 21,
        "n_obs": 3,
        "nll": 0.011535615597663057,
        "p_top": 0.9885306645105196,
        "spent": 2.5491322427988052,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 21
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          7,
          4,
          11
        ],
        "decision": null,
        "key": "donut/368_39878_78410",
        "label": 17,
        "n_obs": 4,
        "nll": 0.06667441446454013,
        "p_top": 0.9354997369406669,
        "spent": 4.9540756046772,
        "stop": "budget-exhausted",
        "top": 17
      },
      "conv_full_w3": {
        "cids": [
          7,
          4,
          11
        ],
        "decision": "RETAIN",
        "key": "donut/368_39878_78410",
        "label": 17,
        "n_obs": 4,
        "nll": 0.04816811299220587,
        "p_top": 0.952973566372555,
        "spent": 4.9540756046772,
        "stop": "budget-exhausted",
        "top": 17
      },
      "conv_matched_pipeline": {
        "cids": [
          7,
          4
        ],
        "decision": null,
        "key": "donut/368_39878_78410",
        "label": 17,
        "n_obs": 3,
        "nll": 0.06864050902167315,
        "p_top": 0.933662262915409,
        "spent": 3.2814542949199677,
        "stop": "budget-exhausted",
        "top": 17
      },
      "conv_matched_w3": {
        "cids": [
          7,
          4
        ],
        "decision": "ACCEPT",
        "key": "donut/368_39878_78410",
        "label": 17,
        "n_obs": 3,
        "nll": 0.08459663883190177,
        "p_top": 0.9188828513205345,
        "spent": 3.2814542949199677,
        "stop": "budget-exhausted",
        "top": 17
      },
      "key": "donut/368_39878_78410",
      "label": 17,
      "planned": {
        "cids": [
          1,
          2
        ],
        "decision": "ACCEPT",
        "key": "donut/368_39878_78410",
        "label": 17,
        "n_obs": 3,
        "nll": 0.09203095545673527,
        "p_top": 0.9120769153505991,
        "spent": 2.346764415502548,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 17
      },
      "planned_world_model": {
        "cids": [
          1,
          2
        ],
        "decision": "ACCEPT",
        "key": "donut/368_39878_78410",
        "label": 17,
        "n_obs": 3,
        "nll": 0.09203095545673551,
        "p_top": 0.9120769153505989,
        "spent": 2.346764415502548,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 17
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          8,
          0,
          6,
          5
        ],
        "decision": null,
        "key": "book/28_988_2862",
        "label": 6,
        "n_obs": 5,
        "nll": 0.09448193140488893,
        "p_top": 0.9098441740835063,
        "spent": 5.940085232257843,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_full_w3": {
        "cids": [
          8,
          0,
          6,
          5
        ],
        "decision": "RETAIN",
        "key": "book/28_988_2862",
        "label": 6,
        "n_obs": 5,
        "nll": 0.031914182104310504,
        "p_top": 0.9685897008425207,
        "spent": 5.940085232257843,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_pipeline": {
        "cids": [
          8,
          0
        ],
        "decision": null,
        "key": "book/28_988_2862",
        "label": 6,
        "n_obs": 3,
        "nll": 0.09448193140488893,
        "p_top": 0.9098441740835063,
        "spent": 3.0812856256961823,
        "stop": "budget-exhausted",
        "top": 6
      },
      "conv_matched_w3": {
        "cids": [
          8,
          0
        ],
        "decision": "ACCEPT",
        "key": "book/28_988_2862",
        "label": 6,
        "n_obs": 3,
        "nll": 0.07518911008146816,
        "p_top": 0.9275680572704963,
        "spent": 3.0812856256961823,
        "stop": "budget-exhausted",
        "top": 6
      },
      "key": "book/28_988_2862",
      "label": 6,
      "planned": {
        "cids": [
          4,
          5
        ],
        "decision": "ACCEPT",
        "key": "book/28_988_2862",
        "label": 6,
        "n_obs": 3,
        "nll": 0.10154132599784962,
        "p_top": 0.9034438428524352,
        "spent": 2.386355549097061,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      },
      "planned_world_model": {
        "cids": [
          4,
          5
        ],
        "decision": "ACCEPT",
        "key": "book/28_988_2862",
        "label": 6,
        "n_obs": 3,
        "nll": 0.10154132599784962,
        "p_top": 0.9034438428524352,
        "spent": 2.386355549097061,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 6
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          11,
          6
        ],
        "decision": null,
        "key": "bicycle/385_45527_91111",
        "label": 5,
        "n_obs": 4,
        "nll": 0.06110335303403902,
        "p_top": 0.9407260078643775,
        "spent": 5.156992614269257,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_full_w3": {
        "cids": [
          9,
          11,
          6
        ],
        "decision": "RETAIN",
        "key": "bicycle/385_45527_91111",
        "label": 5,
        "n_obs": 4,
        "nll": 0.12629574535234478,
        "p_top": 0.8813541518414806,
        "spent": 5.156992614269257,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          11
        ],
        "decision": null,
        "key": "bicycle/385_45527_91111",
        "label": 5,
        "n_obs": 3,
        "nll": 0.06110335303403902,
        "p_top": 0.9407260078643775,
        "spent": 3.38947069644928,
        "stop": "budget-exhausted",
        "top": 5
      },
      "conv_matched_w3": {
        "cids": [
          9,
          11
        ],
        "decision": "ACCEPT",
        "key": "bicycle/385_45527_91111",
        "label": 5,
        "n_obs": 3,
        "nll": 0.1773774040385546,
        "p_top": 0.837463662705473,
        "spent": 3.38947069644928,
        "stop": "budget-exhausted",
        "top": 5
      },
      "key": "bicycle/385_45527_91111",
      "label": 5,
      "planned": {
        "cids": [
          4,
          5
        ],
        "decision": "ACCEPT",
        "key": "bicycle/385_45527_91111",
        "label": 5,
        "n_obs": 3,
        "nll": 0.023706690294775692,
        "p_top": 0.9765721058309738,
        "spent": 2.312571957707405,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 5
      },
      "planned_world_model": {
        "cids": [
          4,
          5
        ],
        "decision": "ACCEPT",
        "key": "bicycle/385_45527_91111",
        "label": 5,
        "n_obs": 3,
        "nll": 0.023706690294775692,
        "p_top": 0.9765721058309738,
        "spent": 2.312571957707405,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 5
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          2,
          10,
          5
        ],
        "decision": null,
        "key": "keyboard/76_7704_16159",
        "label": 20,
        "n_obs": 4,
        "nll": 0.002349819789789095,
        "p_top": 0.9976529388755213,
        "spent": 5.035944700241089,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_full_w3": {
        "cids": [
          2,
          10,
          5
        ],
        "decision": "RETAIN",
        "key": "keyboard/76_7704_16159",
        "label": 20,
        "n_obs": 4,
        "nll": 0.000797857099481688,
        "p_top": 0.9992024611038614,
        "spent": 5.035944700241089,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_matched_pipeline": {
        "cids": [
          2
        ],
        "decision": null,
        "key": "keyboard/76_7704_16159",
        "label": 20,
        "n_obs": 2,
        "nll": 0.03974267902781007,
        "p_top": 0.9610367022365,
        "spent": 1.7713568806648254,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_matched_w3": {
        "cids": [
          2
        ],
        "decision": "ABSTAIN",
        "key": "keyboard/76_7704_16159",
        "label": 20,
        "n_obs": 2,
        "nll": 0.06309512161685436,
        "p_top": 0.938854164115484,
        "spent": 1.7713568806648254,
        "stop": "budget-exhausted",
        "top": 20
      },
      "key": "keyboard/76_7704_16159",
      "label": 20,
      "planned": {
        "cids": [
          8
        ],
        "decision": "ACCEPT",
        "key": "keyboard/76_7704_16159",
        "label": 20,
        "n_obs": 2,
        "nll": 0.008757688664766717,
        "p_top": 0.9912805481870448,
        "spent": 1.2226458191871643,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 20
      },
      "planned_world_model": {
        "cids": [
          8
        ],
        "decision": "ACCEPT",
        "key": "keyboard/76_7704_16159",
        "label": 20,
        "n_obs": 2,
        "nll": 0.008757688664766717,
        "p_top": 0.9912805481870448,
        "spent": 1.2226458191871643,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 20
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          7,
          4,
          9
        ],
        "decision": null,
        "key": "vase/169_18398_34896",
        "label": 29,
        "n_obs": 4,
        "nll": 0.18882449025402404,
        "p_top": 0.8279318040444235,
        "spent": 5.246358633041382,
        "stop": "budget-exhausted",
        "top": 29
      },
      "conv_full_w3": {
        "cids": [
          7,
          4,
          9
        ],
        "decision": "ABSTAIN",
        "key": "vase/169_18398_34896",
        "label": 29,
        "n_obs": 4,
        "nll": 0.29275613200511397,
        "p_top": 0.746204093806182,
        "spent": 5.246358633041382,
        "stop": "budget-exhausted",
        "top": 29
      },
      "conv_matched_pipeline": {
        "cids": [
          7,
          4
        ],
        "decision": null,
        "key": "vase/169_18398_34896",
        "label": 29,
        "n_obs": 3,
        "nll": 0.18882449025402404,
        "p_top": 0.8279318040444235,
        "spent": 3.4429990649223328,
        "stop": "budget-exhausted",
        "top": 29
      },
      "conv_matched_w3": {
        "cids": [
          7,
          4
        ],
        "decision": "ABSTAIN",
        "key": "vase/169_18398_34896",
        "label": 29,
        "n_obs": 3,
        "nll": 0.18050475360928897,
        "p_top": 0.8348487121429181,
        "spent": 3.4429990649223328,
        "stop": "budget-exhausted",
        "top": 29
      },
      "key": "vase/169_18398_34896",
      "label": 29,
      "planned": {
        "cids": [
          0,
          11
        ],
        "decision": "ACCEPT",
        "key": "vase/169_18398_34896",
        "label": 29,
        "n_obs": 3,
        "nll": 0.0836744864071713,
        "p_top": 0.9197305921829948,
        "spent": 2.41420391947031,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 29
      },
      "planned_world_model": {
        "cids": [
          0,
          11
        ],
        "decision": "ACCEPT",
        "key": "vase/169_18398_34896",
        "label": 29,
        "n_obs": 3,
        "nll": 0.0836744864071713,
        "p_top": 0.9197305921829948,
        "spent": 2.41420391947031,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 29
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          5,
          6,
          11
        ],
        "decision": null,
        "key": "couch/156_17175_33147",
        "label": 15,
        "n_obs": 5,
        "nll": 0.003251752082537771,
        "p_top": 0.9967535291373086,
        "spent": 5.9704491794109344,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_full_w3": {
        "cids": [
          9,
          5,
          6,
          11
        ],
        "decision": "RETAIN",
        "key": "couch/156_17175_33147",
        "label": 15,
        "n_obs": 5,
        "nll": 0.0004166051311036513,
        "p_top": 0.9995834816367642,
        "spent": 5.9704491794109344,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          5
        ],
        "decision": null,
        "key": "couch/156_17175_33147",
        "label": 15,
        "n_obs": 3,
        "nll": 0.003251752082537771,
        "p_top": 0.9967535291373086,
        "spent": 3.508428692817688,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_matched_w3": {
        "cids": [
          9,
          5
        ],
        "decision": "ACCEPT",
        "key": "couch/156_17175_33147",
        "label": 15,
        "n_obs": 3,
        "nll": 0.0019634148307026756,
        "p_top": 0.9980385114073217,
        "spent": 3.508428692817688,
        "stop": "budget-exhausted",
        "top": 15
      },
      "key": "couch/156_17175_33147",
      "label": 15,
      "planned": {
        "cids": [
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "couch/156_17175_33147",
        "label": 15,
        "n_obs": 3,
        "nll": 0.002831928745753818,
        "p_top": 0.9971720773818751,
        "spent": 2.1802934631705284,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 15
      },
      "planned_world_model": {
        "cids": [
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "couch/156_17175_33147",
        "label": 15,
        "n_obs": 3,
        "nll": 0.002831928745753818,
        "p_top": 0.9971720773818751,
        "spent": 2.1802934631705284,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 15
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          1,
          10
        ],
        "decision": null,
        "key": "ball/20_781_1842",
        "label": 2,
        "n_obs": 4,
        "nll": 0.3852309305182315,
        "p_top": 0.6802935175289848,
        "spent": 5.843552947044373,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_full_w3": {
        "cids": [
          9,
          1,
          10
        ],
        "decision": "ABSTAIN",
        "key": "ball/20_781_1842",
        "label": 2,
        "n_obs": 4,
        "nll": 1.02297368989881,
        "p_top": 0.3595242354029085,
        "spent": 5.843552947044373,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          1,
          7,
          10
        ],
        "decision": null,
        "key": "ball/20_781_1842",
        "label": 2,
        "n_obs": 5,
        "nll": 0.3091930725534198,
        "p_top": 0.7340390335534743,
        "spent": 8.590388298034668,
        "stop": "budget-exhausted",
        "top": 2
      },
      "conv_matched_w3": {
        "cids": [
          9,
          1,
          7,
          10
        ],
        "decision": "ABSTAIN",
        "key": "ball/20_781_1842",
        "label": 2,
        "n_obs": 5,
        "nll": 0.7339850760560344,
        "p_top": 0.47999236759228125,
        "spent": 8.590388298034668,
        "stop": "budget-exhausted",
        "top": 2
      },
      "key": "ball/20_781_1842",
      "label": 2,
      "planned": {
        "cids": [
          3,
          2,
          1,
          0
        ],
        "decision": "ABSTAIN",
        "key": "ball/20_781_1842",
        "label": 2,
        "n_obs": 5,
        "nll": 1.6284482854416535,
        "p_top": 0.40094533277860545,
        "spent": 5.2037297040224075,
        "stop": "budget-exhausted",
        "top": 25
      },
      "planned_world_model": {
        "cids": [
          3,
          2,
          1,
          0
        ],
        "decision": "ABSTAIN",
        "key": "ball/20_781_1842",
        "label": 2,
        "n_obs": 5,
        "nll": 1.628448285441653,
        "p_top": 0.40094533277860533,
        "spent": 5.2037297040224075,
        "stop": "budget-exhausted",
        "top": 25
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          1,
          7
        ],
        "decision": null,
        "key": "keyboard/76_7736_16200",
        "label": 20,
        "n_obs": 4,
        "nll": 0.008819460959474074,
        "p_top": 0.9912193164041179,
        "spent": 5.190965056419373,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_full_w3": {
        "cids": [
          4,
          1,
          7
        ],
        "decision": "RETAIN",
        "key": "keyboard/76_7736_16200",
        "label": 20,
        "n_obs": 4,
        "nll": 0.0014342704512750458,
        "p_top": 0.9985667576230177,
        "spent": 5.190965056419373,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          1
        ],
        "decision": null,
        "key": "keyboard/76_7736_16200",
        "label": 20,
        "n_obs": 3,
        "nll": 0.013276010232808624,
        "p_top": 0.9868117272937683,
        "spent": 3.3965834379196167,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_matched_w3": {
        "cids": [
          4,
          1
        ],
        "decision": "RETAIN",
        "key": "keyboard/76_7736_16200",
        "label": 20,
        "n_obs": 3,
        "nll": 0.002935738560076574,
        "p_top": 0.9970685665064896,
        "spent": 3.3965834379196167,
        "stop": "budget-exhausted",
        "top": 20
      },
      "key": "keyboard/76_7736_16200",
      "label": 20,
      "planned": {
        "cids": [
          10,
          0
        ],
        "decision": "ACCEPT",
        "key": "keyboard/76_7736_16200",
        "label": 20,
        "n_obs": 3,
        "nll": 0.007882318596152888,
        "p_top": 0.992148665415011,
        "spent": 2.368561416864395,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 20
      },
      "planned_world_model": {
        "cids": [
          10,
          0
        ],
        "decision": "ACCEPT",
        "key": "keyboard/76_7736_16200",
        "label": 20,
        "n_obs": 3,
        "nll": 0.007882318596152888,
        "p_top": 0.992148665415011,
        "spent": 2.368561416864395,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 20
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          3,
          4
        ],
        "decision": null,
        "key": "bench/116_13657_29038",
        "label": 4,
        "n_obs": 4,
        "nll": 0.013584768041903136,
        "p_top": 0.9865070884990839,
        "spent": 5.56476217508316,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_full_w3": {
        "cids": [
          6,
          3,
          4
        ],
        "decision": "RETAIN",
        "key": "bench/116_13657_29038",
        "label": 4,
        "n_obs": 4,
        "nll": 0.01324562980312523,
        "p_top": 0.9868417075134638,
        "spent": 5.56476217508316,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_matched_pipeline": {
        "cids": [
          6,
          3
        ],
        "decision": null,
        "key": "bench/116_13657_29038",
        "label": 4,
        "n_obs": 3,
        "nll": 0.013584768041903136,
        "p_top": 0.9865070884990839,
        "spent": 4.148139417171478,
        "stop": "budget-exhausted",
        "top": 4
      },
      "conv_matched_w3": {
        "cids": [
          6,
          3
        ],
        "decision": "RETAIN",
        "key": "bench/116_13657_29038",
        "label": 4,
        "n_obs": 3,
        "nll": 0.010484186001901414,
        "p_top": 0.9895705815114572,
        "spent": 4.148139417171478,
        "stop": "budget-exhausted",
        "top": 4
      },
      "key": "bench/116_13657_29038",
      "label": 4,
      "planned": {
        "cids": [
          10,
          0
        ],
        "decision": "ACCEPT",
        "key": "bench/116_13657_29038",
        "label": 4,
        "n_obs": 3,
        "nll": 0.005265124424354359,
        "p_top": 0.994748712049012,
        "spent": 2.345201253890991,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 4
      },
      "planned_world_model": {
        "cids": [
          10,
          0
        ],
        "decision": "ACCEPT",
        "key": "bench/116_13657_29038",
        "label": 4,
        "n_obs": 3,
        "nll": 0.005265124424354359,
        "p_top": 0.994748712049012,
        "spent": 2.345201253890991,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 4
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          3,
          7
        ],
        "decision": null,
        "key": "microwave/426_59723_115982",
        "label": 22,
        "n_obs": 4,
        "nll": 0.1581172814257649,
        "p_top": 0.8537496471207571,
        "spent": 4.81029799580574,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_full_w3": {
        "cids": [
          5,
          3,
          7
        ],
        "decision": "ABSTAIN",
        "key": "microwave/426_59723_115982",
        "label": 22,
        "n_obs": 4,
        "nll": 1.0318709279990228,
        "p_top": 0.3563396506897939,
        "spent": 4.81029799580574,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_matched_pipeline": {
        "cids": [
          5,
          3,
          7,
          4,
          6
        ],
        "decision": null,
        "key": "microwave/426_59723_115982",
        "label": 22,
        "n_obs": 6,
        "nll": 0.1581172814257649,
        "p_top": 0.8537496471207571,
        "spent": 7.864901006221771,
        "stop": "budget-exhausted",
        "top": 22
      },
      "conv_matched_w3": {
        "cids": [
          5,
          3,
          7,
          4,
          6
        ],
        "decision": "ABSTAIN",
        "key": "microwave/426_59723_115982",
        "label": 22,
        "n_obs": 6,
        "nll": 0.5184107103730003,
        "p_top": 0.5954661645403848,
        "spent": 7.864901006221771,
        "stop": "budget-exhausted",
        "top": 22
      },
      "key": "microwave/426_59723_115982",
      "label": 22,
      "planned": {
        "cids": [
          1,
          10,
          11,
          9,
          8
        ],
        "decision": "ABSTAIN",
        "key": "microwave/426_59723_115982",
        "label": 22,
        "n_obs": 6,
        "nll": 0.25209884263064425,
        "p_top": 0.7771679169510443,
        "spent": 5.532697508111596,
        "stop": "budget-exhausted",
        "top": 22
      },
      "planned_world_model": {
        "cids": [
          1,
          10,
          11,
          9,
          8
        ],
        "decision": "ABSTAIN",
        "key": "microwave/426_59723_115982",
        "label": 22,
        "n_obs": 6,
        "nll": 0.25209884263064297,
        "p_top": 0.7771679169510453,
        "spent": 5.532697508111596,
        "stop": "budget-exhausted",
        "top": 22
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          5,
          7
        ],
        "decision": null,
        "key": "couch/165_18080_34378",
        "label": 15,
        "n_obs": 4,
        "nll": 0.0034101059681446336,
        "p_top": 0.9965957018395901,
        "spent": 5.606581926345825,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_full_w3": {
        "cids": [
          9,
          5,
          7
        ],
        "decision": "RETAIN",
        "key": "couch/165_18080_34378",
        "label": 15,
        "n_obs": 4,
        "nll": 0.06804927351306789,
        "p_top": 0.934214440415677,
        "spent": 5.606581926345825,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          5,
          7,
          3,
          6
        ],
        "decision": null,
        "key": "couch/165_18080_34378",
        "label": 15,
        "n_obs": 6,
        "nll": 0.0034101059681446336,
        "p_top": 0.9965957018395901,
        "spent": 9.120855927467346,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_matched_w3": {
        "cids": [
          9,
          5,
          7,
          3,
          6
        ],
        "decision": "ABSTAIN",
        "key": "couch/165_18080_34378",
        "label": 15,
        "n_obs": 6,
        "nll": 0.18922253231959574,
        "p_top": 0.8276023179380045,
        "spent": 9.120855927467346,
        "stop": "budget-exhausted",
        "top": 15
      },
      "key": "couch/165_18080_34378",
      "label": 15,
      "planned": {
        "cids": [
          1,
          2,
          3,
          4,
          5
        ],
        "decision": "ABSTAIN",
        "key": "couch/165_18080_34378",
        "label": 15,
        "n_obs": 6,
        "nll": 0.09718689673155909,
        "p_top": 0.9073864027316739,
        "spent": 5.85150858387351,
        "stop": "budget-exhausted",
        "top": 15
      },
      "planned_world_model": {
        "cids": [
          1,
          2,
          3,
          4,
          5
        ],
        "decision": "ABSTAIN",
        "key": "couch/165_18080_34378",
        "label": 15,
        "n_obs": 6,
        "nll": 0.09718689673155885,
        "p_top": 0.9073864027316741,
        "spent": 5.85150858387351,
        "stop": "budget-exhausted",
        "top": 15
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          7,
          6
        ],
        "decision": null,
        "key": "remote/107_12758_23602",
        "label": 28,
        "n_obs": 3,
        "nll": 0.0007188047407369881,
        "p_top": 0.9992814535375031,
        "spent": 4.5809221267700195,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_full_w3": {
        "cids": [
          7,
          6
        ],
        "decision": "ACCEPT",
        "key": "remote/107_12758_23602",
        "label": 28,
        "n_obs": 3,
        "nll": 0.0001462064349819232,
        "p_top": 0.999853804252658,
        "spent": 4.5809221267700195,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_matched_pipeline": {
        "cids": [
          7,
          6,
          10
        ],
        "decision": null,
        "key": "remote/107_12758_23602",
        "label": 28,
        "n_obs": 4,
        "nll": 0.0007188047407369881,
        "p_top": 0.9992814535375031,
        "spent": 6.556802928447723,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_matched_w3": {
        "cids": [
          7,
          6,
          10
        ],
        "decision": "RETAIN",
        "key": "remote/107_12758_23602",
        "label": 28,
        "n_obs": 4,
        "nll": 0.0003408723728864102,
        "p_top": 0.9996591857175002,
        "spent": 6.556802928447723,
        "stop": "budget-exhausted",
        "top": 28
      },
      "key": "remote/107_12758_23602",
      "label": 28,
      "planned": {
        "cids": [
          11,
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "remote/107_12758_23602",
        "label": 28,
        "n_obs": 4,
        "nll": 0.00017677165890431202,
        "p_top": 0.9998232439642848,
        "spent": 3.596406362950802,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 28
      },
      "planned_world_model": {
        "cids": [
          11,
          1,
          0
        ],
        "decision": "ACCEPT",
        "key": "remote/107_12758_23602",
        "label": 28,
        "n_obs": 4,
        "nll": 0.00017677165890431202,
        "p_top": 0.9998232439642848,
        "spent": 3.596406362950802,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 28
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          9,
          3
        ],
        "decision": null,
        "key": "banana/49_2883_7871",
        "label": 3,
        "n_obs": 4,
        "nll": 0.016940554662061288,
        "p_top": 0.9832021296806106,
        "spent": 5.448169410228729,
        "stop": "budget-exhausted",
        "top": 3
      },
      "conv_full_w3": {
        "cids": [
          6,
          9,
          3
        ],
        "decision": "RETAIN",
        "key": "banana/49_2883_7871",
        "label": 3,
        "n_obs": 4,
        "nll": 0.0027425675192855486,
        "p_top": 0.9972611898832517,
        "spent": 5.448169410228729,
        "stop": "budget-exhausted",
        "top": 3
      },
      "conv_matched_pipeline": {
        "cids": [
          6
        ],
        "decision": null,
        "key": "banana/49_2883_7871",
        "label": 3,
        "n_obs": 2,
        "nll": 0.01892929079441199,
        "p_top": 0.9812487431089536,
        "spent": 1.8854378461837769,
        "stop": "budget-exhausted",
        "top": 3
      },
      "conv_matched_w3": {
        "cids": [
          6
        ],
        "decision": "ACCEPT",
        "key": "banana/49_2883_7871",
        "label": 3,
        "n_obs": 2,
        "nll": 0.030927103847372846,
        "p_top": 0.9695462466912552,
        "spent": 1.8854378461837769,
        "stop": "budget-exhausted",
        "top": 3
      },
      "key": "banana/49_2883_7871",
      "label": 3,
      "planned": {
        "cids": [
          0
        ],
        "decision": "ACCEPT",
        "key": "banana/49_2883_7871",
        "label": 3,
        "n_obs": 2,
        "nll": 0.03579608387219661,
        "p_top": 0.9648370192535902,
        "spent": 1.1616191864013672,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 3
      },
      "planned_world_model": {
        "cids": [
          0
        ],
        "decision": "ACCEPT",
        "key": "banana/49_2883_7871",
        "label": 3,
        "n_obs": 2,
        "nll": 0.03579608387219661,
        "p_top": 0.9648370192535902,
        "spent": 1.1616191864013672,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 3
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          1,
          7
        ],
        "decision": null,
        "key": "backpack/208_22009_45562",
        "label": 1,
        "n_obs": 4,
        "nll": 0.001538846467904145,
        "p_top": 0.9984623369492115,
        "spent": 5.131702542304993,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_full_w3": {
        "cids": [
          4,
          1,
          7
        ],
        "decision": "RETAIN",
        "key": "backpack/208_22009_45562",
        "label": 1,
        "n_obs": 4,
        "nll": 0.00022888733531826252,
        "p_top": 0.9997711388573894,
        "spent": 5.131702542304993,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          1
        ],
        "decision": null,
        "key": "backpack/208_22009_45562",
        "label": 1,
        "n_obs": 3,
        "nll": 0.001538846467904145,
        "p_top": 0.9984623369492115,
        "spent": 3.3991061449050903,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_matched_w3": {
        "cids": [
          4,
          1
        ],
        "decision": "ACCEPT",
        "key": "backpack/208_22009_45562",
        "label": 1,
        "n_obs": 3,
        "nll": 0.00048378779159367186,
        "p_top": 0.9995163292148505,
        "spent": 3.3991061449050903,
        "stop": "budget-exhausted",
        "top": 1
      },
      "key": "backpack/208_22009_45562",
      "label": 1,
      "planned": {
        "cids": [
          10,
          11
        ],
        "decision": "ACCEPT",
        "key": "backpack/208_22009_45562",
        "label": 1,
        "n_obs": 3,
        "nll": 0.0002457340511471761,
        "p_top": 0.9997542961389918,
        "spent": 2.3738548904657364,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 1
      },
      "planned_world_model": {
        "cids": [
          10,
          11
        ],
        "decision": "ACCEPT",
        "key": "backpack/208_22009_45562",
        "label": 1,
        "n_obs": 3,
        "nll": 0.0002457340511471761,
        "p_top": 0.9997542961389918,
        "spent": 2.3738548904657364,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 1
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          6,
          3,
          9
        ],
        "decision": null,
        "key": "handbag/28_996_2872",
        "label": 18,
        "n_obs": 4,
        "nll": 2.3671169850150573,
        "p_top": 0.8783572740185537,
        "spent": 5.73737758398056,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_full_w3": {
        "cids": [
          6,
          3,
          9
        ],
        "decision": "RETAIN",
        "key": "handbag/28_996_2872",
        "label": 18,
        "n_obs": 4,
        "nll": 2.46626410451754,
        "p_top": 0.9148514939626374,
        "spent": 5.73737758398056,
        "stop": "budget-exhausted",
        "top": 1
      },
      "conv_matched_pipeline": {
        "cids": [
          6,
          3,
          9,
          5
        ],
        "decision": null,
        "key": "handbag/28_996_2872",
        "label": 18,
        "n_obs": 5,
        "nll": 0.0809358734004536,
        "p_top": 0.9222528304863361,
        "spent": 7.624366104602814,
        "stop": "budget-exhausted",
        "top": 18
      },
      "conv_matched_w3": {
        "cids": [
          6,
          3,
          9,
          5
        ],
        "decision": "RETAIN",
        "key": "handbag/28_996_2872",
        "label": 18,
        "n_obs": 5,
        "nll": 1.589085251534773,
        "p_top": 0.7956734097154683,
        "spent": 7.624366104602814,
        "stop": "budget-exhausted",
        "top": 1
      },
      "key": "handbag/28_996_2872",
      "label": 18,
      "planned": {
        "cids": [
          1,
          11,
          10,
          9
        ],
        "decision": "ABSTAIN",
        "key": "handbag/28_996_2872",
        "label": 18,
        "n_obs": 5,
        "nll": 1.3498951947262536,
        "p_top": 0.7398209204867213,
        "spent": 4.956957042217255,
        "stop": "budget-exhausted",
        "top": 1
      },
      "planned_world_model": {
        "cids": [
          1,
          11,
          10,
          9
        ],
        "decision": "ABSTAIN",
        "key": "handbag/28_996_2872",
        "label": 18,
        "n_obs": 5,
        "nll": 1.349895194726255,
        "p_top": 0.7398209204867217,
        "spent": 4.956957042217255,
        "stop": "budget-exhausted",
        "top": 1
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          6,
          4,
          5
        ],
        "decision": null,
        "key": "couch/344_35907_66227",
        "label": 15,
        "n_obs": 5,
        "nll": 0.010901197522339014,
        "p_top": 0.9891580052091952,
        "spent": 5.590438172221184,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_full_w3": {
        "cids": [
          0,
          6,
          4,
          5
        ],
        "decision": "RETAIN",
        "key": "couch/344_35907_66227",
        "label": 15,
        "n_obs": 5,
        "nll": 0.0013193112124147402,
        "p_top": 0.9986815586960208,
        "spent": 5.590438172221184,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          6
        ],
        "decision": null,
        "key": "couch/344_35907_66227",
        "label": 15,
        "n_obs": 3,
        "nll": 0.010901197522339014,
        "p_top": 0.9891580052091952,
        "spent": 3.207216829061508,
        "stop": "budget-exhausted",
        "top": 15
      },
      "conv_matched_w3": {
        "cids": [
          0,
          6
        ],
        "decision": "ACCEPT",
        "key": "couch/344_35907_66227",
        "label": 15,
        "n_obs": 3,
        "nll": 0.0033515981076719928,
        "p_top": 0.9966540122276524,
        "spent": 3.207216829061508,
        "stop": "budget-exhausted",
        "top": 15
      },
      "key": "couch/344_35907_66227",
      "label": 15,
      "planned": {
        "cids": [
          11,
          10
        ],
        "decision": "ACCEPT",
        "key": "couch/344_35907_66227",
        "label": 15,
        "n_obs": 3,
        "nll": 0.00634243762726144,
        "p_top": 0.9936776331752444,
        "spent": 2.0749701373279095,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 15
      },
      "planned_world_model": {
        "cids": [
          11,
          10
        ],
        "decision": "ACCEPT",
        "key": "couch/344_35907_66227",
        "label": 15,
        "n_obs": 3,
        "nll": 0.00634243762726144,
        "p_top": 0.9936776331752444,
        "spent": 2.0749701373279095,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 15
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          8,
          1,
          5,
          10,
          3
        ],
        "decision": null,
        "key": "banana/434_61679_121336",
        "label": 3,
        "n_obs": 6,
        "nll": 0.002245605594777263,
        "p_top": 0.9977569138911896,
        "spent": 5.600565068423748,
        "stop": "budget-exhausted",
        "top": 3
      },
      "conv_full_w3": {
        "cids": [
          8,
          1,
          5,
          10,
          3
        ],
        "decision": "ABSTAIN",
        "key": "banana/434_61679_121336",
        "label": 3,
        "n_obs": 6,
        "nll": 0.007921314902466968,
        "p_top": 0.9921099760361217,
        "spent": 5.600565068423748,
        "stop": "budget-exhausted",
        "top": 3
      },
      "conv_matched_pipeline": {
        "cids": [
          8,
          1
        ],
        "decision": null,
        "key": "banana/434_61679_121336",
        "label": 3,
        "n_obs": 3,
        "nll": 0.0183401292509626,
        "p_top": 0.9818270274676767,
        "spent": 2.2559020072221756,
        "stop": "budget-exhausted",
        "top": 3
      },
      "conv_matched_w3": {
        "cids": [
          8,
          1
        ],
        "decision": "ACCEPT",
        "key": "banana/434_61679_121336",
        "label": 3,
        "n_obs": 3,
        "nll": 0.004446924718102517,
        "p_top": 0.9955629482114752,
        "spent": 2.2559020072221756,
        "stop": "budget-exhausted",
        "top": 3
      },
      "key": "banana/434_61679_121336",
      "label": 3,
      "planned": {
        "cids": [
          4,
          3
        ],
        "decision": "ACCEPT",
        "key": "banana/434_61679_121336",
        "label": 3,
        "n_obs": 3,
        "nll": 0.0010090762308020852,
        "p_top": 0.9989914327154148,
        "spent": 2.0922007896006107,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 3
      },
      "planned_world_model": {
        "cids": [
          4,
          3
        ],
        "decision": "ACCEPT",
        "key": "banana/434_61679_121336",
        "label": 3,
        "n_obs": 3,
        "nll": 0.0010090762308020852,
        "p_top": 0.9989914327154148,
        "spent": 2.0922007896006107,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 3
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          8,
          3
        ],
        "decision": null,
        "key": "apple/39_1802_5230",
        "label": 0,
        "n_obs": 4,
        "nll": 0.21921357273109435,
        "p_top": 0.8031501688601107,
        "spent": 5.076157808303833,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_full_w3": {
        "cids": [
          5,
          8,
          3
        ],
        "decision": "RETAIN",
        "key": "apple/39_1802_5230",
        "label": 0,
        "n_obs": 4,
        "nll": 0.13017053283773553,
        "p_top": 0.8779456995823417,
        "spent": 5.076157808303833,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_matched_pipeline": {
        "cids": [
          5,
          8
        ],
        "decision": null,
        "key": "apple/39_1802_5230",
        "label": 0,
        "n_obs": 3,
        "nll": 0.3424916713453696,
        "p_top": 0.7099990326976574,
        "spent": 3.326930344104767,
        "stop": "budget-exhausted",
        "top": 0
      },
      "conv_matched_w3": {
        "cids": [
          5,
          8
        ],
        "decision": "RETAIN",
        "key": "apple/39_1802_5230",
        "label": 0,
        "n_obs": 3,
        "nll": 0.18637786650455598,
        "p_top": 0.8299599216678234,
        "spent": 3.326930344104767,
        "stop": "budget-exhausted",
        "top": 0
      },
      "key": "apple/39_1802_5230",
      "label": 0,
      "planned": {
        "cids": [
          11,
          1
        ],
        "decision": "ACCEPT",
        "key": "apple/39_1802_5230",
        "label": 0,
        "n_obs": 3,
        "nll": 0.08681524097473911,
        "p_top": 0.9168464756465817,
        "spent": 2.2129019871354103,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 0
      },
      "planned_world_model": {
        "cids": [
          11,
          1
        ],
        "decision": "ACCEPT",
        "key": "apple/39_1802_5230",
        "label": 0,
        "n_obs": 3,
        "nll": 0.08681524097473886,
        "p_top": 0.916846475646582,
        "spent": 2.2129019871354103,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 0
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          9,
          6,
          11
        ],
        "decision": null,
        "key": "chair/94_10358_18827",
        "label": 14,
        "n_obs": 4,
        "nll": 0.01592265601384182,
        "p_top": 0.9842034393287514,
        "spent": 5.383663713932037,
        "stop": "budget-exhausted",
        "top": 14
      },
      "conv_full_w3": {
        "cids": [
          9,
          6,
          11
        ],
        "decision": "RETAIN",
        "key": "chair/94_10358_18827",
        "label": 14,
        "n_obs": 4,
        "nll": 0.003970974475693198,
        "p_top": 0.9960368994176589,
        "spent": 5.383663713932037,
        "stop": "budget-exhausted",
        "top": 14
      },
      "conv_matched_pipeline": {
        "cids": [
          9,
          6,
          11
        ],
        "decision": null,
        "key": "chair/94_10358_18827",
        "label": 14,
        "n_obs": 4,
        "nll": 0.01592265601384182,
        "p_top": 0.9842034393287514,
        "spent": 5.383663713932037,
        "stop": "budget-exhausted",
        "top": 14
      },
      "conv_matched_w3": {
        "cids": [
          9,
          6,
          11
        ],
        "decision": "RETAIN",
        "key": "chair/94_10358_18827",
        "label": 14,
        "n_obs": 4,
        "nll": 0.003970974475693198,
        "p_top": 0.9960368994176589,
        "spent": 5.383663713932037,
        "stop": "budget-exhausted",
        "top": 14
      },
      "key": "chair/94_10358_18827",
      "label": 14,
      "planned": {
        "cids": [
          3,
          4,
          5
        ],
        "decision": "ACCEPT",
        "key": "chair/94_10358_18827",
        "label": 14,
        "n_obs": 4,
        "nll": 0.0030420788973258687,
        "p_top": 0.9969625435362257,
        "spent": 3.531578093767166,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 14
      },
      "planned_world_model": {
        "cids": [
          3,
          4,
          5
        ],
        "decision": "ACCEPT",
        "key": "chair/94_10358_18827",
        "label": 14,
        "n_obs": 4,
        "nll": 0.0030420788973258687,
        "p_top": 0.9969625435362257,
        "spent": 3.531578093767166,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 14
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          11,
          4,
          9
        ],
        "decision": null,
        "key": "keyboard/140_16061_31015",
        "label": 20,
        "n_obs": 4,
        "nll": 3.365184741032408,
        "p_top": 0.8591912452238859,
        "spent": 5.4823899269104,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_full_w3": {
        "cids": [
          11,
          4,
          9
        ],
        "decision": "ABSTAIN",
        "key": "keyboard/140_16061_31015",
        "label": 20,
        "n_obs": 4,
        "nll": 0.6679899195000876,
        "p_top": 0.5127381876730952,
        "spent": 5.4823899269104,
        "stop": "budget-exhausted",
        "top": 20
      },
      "conv_matched_pipeline": {
        "cids": [
          11,
          4
        ],
        "decision": null,
        "key": "keyboard/140_16061_31015",
        "label": 20,
        "n_obs": 3,
        "nll": 3.365184741032408,
        "p_top": 0.8591912452238859,
        "spent": 3.565696656703949,
        "stop": "budget-exhausted",
        "top": 28
      },
      "conv_matched_w3": {
        "cids": [
          11,
          4
        ],
        "decision": "ABSTAIN",
        "key": "keyboard/140_16061_31015",
        "label": 20,
        "n_obs": 3,
        "nll": 1.1295683675243855,
        "p_top": 0.4889440566738554,
        "spent": 3.565696656703949,
        "stop": "budget-exhausted",
        "top": 21
      },
      "key": "keyboard/140_16061_31015",
      "label": 20,
      "planned": {
        "cids": [
          6,
          5
        ],
        "decision": "ACCEPT",
        "key": "keyboard/140_16061_31015",
        "label": 20,
        "n_obs": 3,
        "nll": 0.2233956628761941,
        "p_top": 0.799798336172372,
        "spent": 2.636052221059799,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 20
      },
      "planned_world_model": {
        "cids": [
          6,
          5
        ],
        "decision": "ACCEPT",
        "key": "keyboard/140_16061_31015",
        "label": 20,
        "n_obs": 3,
        "nll": 0.22339566287619383,
        "p_top": 0.7997983361723722,
        "spent": 2.636052221059799,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 20
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          4,
          1,
          6
        ],
        "decision": null,
        "key": "laptop/140_16063_31427",
        "label": 21,
        "n_obs": 4,
        "nll": 0.012838462412589449,
        "p_top": 0.9872435990894037,
        "spent": 5.2182252407073975,
        "stop": "budget-exhausted",
        "top": 21
      },
      "conv_full_w3": {
        "cids": [
          4,
          1,
          6
        ],
        "decision": "RETAIN",
        "key": "laptop/140_16063_31427",
        "label": 21,
        "n_obs": 4,
        "nll": 0.002187511345615369,
        "p_top": 0.9978148795136665,
        "spent": 5.2182252407073975,
        "stop": "budget-exhausted",
        "top": 21
      },
      "conv_matched_pipeline": {
        "cids": [
          4,
          1
        ],
        "decision": null,
        "key": "laptop/140_16063_31427",
        "label": 21,
        "n_obs": 3,
        "nll": 0.012838462412589449,
        "p_top": 0.9872435990894037,
        "spent": 3.350945234298706,
        "stop": "budget-exhausted",
        "top": 21
      },
      "conv_matched_w3": {
        "cids": [
          4,
          1
        ],
        "decision": "RETAIN",
        "key": "laptop/140_16063_31427",
        "label": 21,
        "n_obs": 3,
        "nll": 0.0028801722022936517,
        "p_top": 0.9971239715145032,
        "spent": 3.350945234298706,
        "stop": "budget-exhausted",
        "top": 21
      },
      "key": "laptop/140_16063_31427",
      "label": 21,
      "planned": {
        "cids": [
          7,
          6
        ],
        "decision": "ACCEPT",
        "key": "laptop/140_16063_31427",
        "label": 21,
        "n_obs": 3,
        "nll": 0.07366347982388646,
        "p_top": 0.9289842631932472,
        "spent": 2.4964343309402466,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 21
      },
      "planned_world_model": {
        "cids": [
          7,
          6
        ],
        "decision": "ACCEPT",
        "key": "laptop/140_16063_31427",
        "label": 21,
        "n_obs": 3,
        "nll": 0.07366347982388695,
        "p_top": 0.9289842631932468,
        "spent": 2.4964343309402466,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 21
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          4,
          2
        ],
        "decision": null,
        "key": "cup/34_1449_4510",
        "label": 16,
        "n_obs": 4,
        "nll": 2.233372639187354,
        "p_top": 0.5581859479028064,
        "spent": 5.619103968143463,
        "stop": "budget-exhausted",
        "top": 10
      },
      "conv_full_w3": {
        "cids": [
          0,
          4,
          2
        ],
        "decision": "ABSTAIN",
        "key": "cup/34_1449_4510",
        "label": 16,
        "n_obs": 4,
        "nll": 1.497949975718723,
        "p_top": 0.3142653153697869,
        "spent": 5.619103968143463,
        "stop": "budget-exhausted",
        "top": 8
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          4,
          9,
          2
        ],
        "decision": null,
        "key": "cup/34_1449_4510",
        "label": 16,
        "n_obs": 5,
        "nll": 2.233372639187354,
        "p_top": 0.5581859479028064,
        "spent": 8.096315383911133,
        "stop": "budget-exhausted",
        "top": 10
      },
      "conv_matched_w3": {
        "cids": [
          0,
          4,
          9,
          2
        ],
        "decision": "ABSTAIN",
        "key": "cup/34_1449_4510",
        "label": 16,
        "n_obs": 5,
        "nll": 1.5636145853211223,
        "p_top": 0.4396221044978041,
        "spent": 8.096315383911133,
        "stop": "budget-exhausted",
        "top": 8
      },
      "key": "cup/34_1449_4510",
      "label": 16,
      "planned": {
        "cids": [
          7,
          8,
          9,
          10
        ],
        "decision": "ABSTAIN",
        "key": "cup/34_1449_4510",
        "label": 16,
        "n_obs": 5,
        "nll": 1.3914485366927913,
        "p_top": 0.33993282853340856,
        "spent": 5.340674132108688,
        "stop": "budget-exhausted",
        "top": 8
      },
      "planned_world_model": {
        "cids": [
          7,
          8,
          9,
          10
        ],
        "decision": "ABSTAIN",
        "key": "cup/34_1449_4510",
        "label": 16,
        "n_obs": 5,
        "nll": 1.3914485366927933,
        "p_top": 0.33993282853340845,
        "spent": 5.340674132108688,
        "stop": "budget-exhausted",
        "top": 8
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          0,
          7,
          6
        ],
        "decision": null,
        "key": "laptop/256_27662_54315",
        "label": 21,
        "n_obs": 4,
        "nll": 0.0006014668042676911,
        "p_top": 0.9993987140406314,
        "spent": 5.371443539857864,
        "stop": "budget-exhausted",
        "top": 21
      },
      "conv_full_w3": {
        "cids": [
          0,
          7,
          6
        ],
        "decision": "ABSTAIN",
        "key": "laptop/256_27662_54315",
        "label": 21,
        "n_obs": 4,
        "nll": 0.00040617803048395486,
        "p_top": 0.9995939044486448,
        "spent": 5.371443539857864,
        "stop": "budget-exhausted",
        "top": 21
      },
      "conv_matched_pipeline": {
        "cids": [
          0,
          7,
          3,
          11
        ],
        "decision": null,
        "key": "laptop/256_27662_54315",
        "label": 21,
        "n_obs": 5,
        "nll": 0.0006014668042676911,
        "p_top": 0.9993987140406314,
        "spent": 7.637095183134079,
        "stop": "budget-exhausted",
        "top": 21
      },
      "conv_matched_w3": {
        "cids": [
          0,
          7,
          3,
          11
        ],
        "decision": "ABSTAIN",
        "key": "laptop/256_27662_54315",
        "label": 21,
        "n_obs": 5,
        "nll": 0.00044798067918261846,
        "p_top": 0.9995521196491796,
        "spent": 7.637095183134079,
        "stop": "budget-exhausted",
        "top": 21
      },
      "key": "laptop/256_27662_54315",
      "label": 21,
      "planned": {
        "cids": [
          4,
          3,
          2,
          11
        ],
        "decision": "ABSTAIN",
        "key": "laptop/256_27662_54315",
        "label": 21,
        "n_obs": 5,
        "nll": 0.002091952474167422,
        "p_top": 0.9979102341333842,
        "spent": 5.332581900060177,
        "stop": "budget-exhausted",
        "top": 21
      },
      "planned_world_model": {
        "cids": [
          4,
          3,
          2,
          11
        ],
        "decision": "ABSTAIN",
        "key": "laptop/256_27662_54315",
        "label": 21,
        "n_obs": 5,
        "nll": 0.002091952474167422,
        "p_top": 0.9979102341333842,
        "spent": 5.332581900060177,
        "stop": "budget-exhausted",
        "top": 21
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          5,
          3,
          2
        ],
        "decision": null,
        "key": "car/185_19981_37675",
        "label": 11,
        "n_obs": 4,
        "nll": 0.007193924319099061,
        "p_top": 0.9928318900152407,
        "spent": 5.752006709575653,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_full_w3": {
        "cids": [
          5,
          3,
          2
        ],
        "decision": "RETAIN",
        "key": "car/185_19981_37675",
        "label": 11,
        "n_obs": 4,
        "nll": 0.00030466598500503,
        "p_top": 0.9996953804209633,
        "spent": 5.752006709575653,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_pipeline": {
        "cids": [
          5,
          3
        ],
        "decision": null,
        "key": "car/185_19981_37675",
        "label": 11,
        "n_obs": 3,
        "nll": 0.007193924319099061,
        "p_top": 0.9928318900152407,
        "spent": 4.281122028827667,
        "stop": "budget-exhausted",
        "top": 11
      },
      "conv_matched_w3": {
        "cids": [
          5,
          3
        ],
        "decision": "ACCEPT",
        "key": "car/185_19981_37675",
        "label": 11,
        "n_obs": 3,
        "nll": 0.0006506880832250146,
        "p_top": 0.9993495235683569,
        "spent": 4.281122028827667,
        "stop": "budget-exhausted",
        "top": 11
      },
      "key": "car/185_19981_37675",
      "label": 11,
      "planned": {
        "cids": [
          10,
          9
        ],
        "decision": "ACCEPT",
        "key": "car/185_19981_37675",
        "label": 11,
        "n_obs": 3,
        "nll": 0.0012208718470827068,
        "p_top": 0.9987798731137527,
        "spent": 2.693796455860138,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      },
      "planned_world_model": {
        "cids": [
          0,
          1
        ],
        "decision": "ACCEPT",
        "key": "car/185_19981_37675",
        "label": 11,
        "n_obs": 3,
        "nll": 0.0009734525787774362,
        "p_top": 0.9990270210724793,
        "spent": 2.4550511986017227,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 11
      }
    },
    {
      "conv_full_pipeline": {
        "cids": [
          1,
          4,
          8
        ],
        "decision": null,
        "key": "handbag/396_49748_97976",
        "label": 18,
        "n_obs": 4,
        "nll": 0.004800423686229212,
        "p_top": 0.9952110799327781,
        "spent": 5.8604878187179565,
        "stop": "budget-exhausted",
        "top": 18
      },
      "conv_full_w3": {
        "cids": [
          1,
          4,
          8
        ],
        "decision": "RETAIN",
        "key": "handbag/396_49748_97976",
        "label": 18,
        "n_obs": 4,
        "nll": 0.0013285574974145342,
        "p_top": 0.9986723246443955,
        "spent": 5.8604878187179565,
        "stop": "budget-exhausted",
        "top": 18
      },
      "conv_matched_pipeline": {
        "cids": [
          1
        ],
        "decision": null,
        "key": "handbag/396_49748_97976",
        "label": 18,
        "n_obs": 2,
        "nll": 0.004800423686229212,
        "p_top": 0.9952110799327781,
        "spent": 2.025400996208191,
        "stop": "budget-exhausted",
        "top": 18
      },
      "conv_matched_w3": {
        "cids": [
          1
        ],
        "decision": "ABSTAIN",
        "key": "handbag/396_49748_97976",
        "label": 18,
        "n_obs": 2,
        "nll": 0.0022480519654008223,
        "p_top": 0.9977544730109716,
        "spent": 2.025400996208191,
        "stop": "budget-exhausted",
        "top": 18
      },
      "key": "handbag/396_49748_97976",
      "label": 18,
      "planned": {
        "cids": [
          7
        ],
        "decision": "ACCEPT",
        "key": "handbag/396_49748_97976",
        "label": 18,
        "n_obs": 2,
        "nll": 0.0071148023091026115,
        "p_top": 0.9929104479777583,
        "spent": 1.3087801039218903,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 18
      },
      "planned_world_model": {
        "cids": [
          7
        ],
        "decision": "ACCEPT",
        "key": "handbag/396_49748_97976",
        "label": 18,
        "n_obs": 2,
        "nll": 0.0071148023091026115,
        "p_top": 0.9929104479777583,
        "spent": 1.3087801039218903,
        "stop": "controller-stop: belief meets the acceptance rule",
        "top": 18
      }
    }
  ],
  "selective": {
    "conventional_pipeline_risk_at_the_same_coverage": {
      "estimate": 0.023809523809523808,
      "hi": 0.05952380952380952,
      "level": 0.95,
      "lo": 0.0,
      "n_clusters": 100
    },
    "coverage_of_accepted_decisions": 0.84,
    "note": "the target coverage of gate G10 is preregistered at spec freeze; here the realised coverage of the W3 rule is reported",
    "risk_among_accepted": {
      "estimate": 0.023809523809523808,
      "hi": 0.060240963855421686,
      "level": 0.95,
      "lo": 0.0,
      "n_clusters": 100
    },
    "risk_coverage_conventional": [
      {
        "coverage": 0.01,
        "risk": 0.0
      },
      {
        "coverage": 0.12,
        "risk": 0.0
      },
      {
        "coverage": 0.23,
        "risk": 0.0
      },
      {
        "coverage": 0.34,
        "risk": 0.0
      },
      {
        "coverage": 0.45,
        "risk": 0.0
      },
      {
        "coverage": 0.56,
        "risk": 0.0
      },
      {
        "coverage": 0.67,
        "risk": 0.0
      },
      {
        "coverage": 0.78,
        "risk": 0.0
      },
      {
        "coverage": 0.89,
        "risk": 0.033707865168539325
      },
      {
        "coverage": 1.0,
        "risk": 0.07
      }
    ],
    "risk_coverage_planned": [
      {
        "coverage": 0.01,
        "risk": 0.0
      },
      {
        "coverage": 0.12,
        "risk": 0.0
      },
      {
        "coverage": 0.23,
        "risk": 0.0
      },
      {
        "coverage": 0.34,
        "risk": 0.0
      },
      {
        "coverage": 0.45,
        "risk": 0.0
      },
      {
        "coverage": 0.56,
        "risk": 0.0
      },
      {
        "coverage": 0.67,
        "risk": 0.0
      },
      {
        "coverage": 0.78,
        "risk": 0.0
      },
      {
        "coverage": 0.89,
        "risk": 0.033707865168539325
      },
      {
        "coverage": 1.0,
        "risk": 0.06
      }
    ]
  },
  "summary": {
    "conv_full_pipeline": {
      "accuracy": {
        "estimate": 0.93,
        "hi": 0.97,
        "level": 0.95,
        "lo": 0.88,
        "n_clusters": 100
      },
      "n_obs": {
        "estimate": 4.15,
        "hi": 4.25,
        "level": 0.95,
        "lo": 4.06,
        "n_clusters": 100
      },
      "nll": {
        "estimate": 0.23023123590684033,
        "hi": 0.36698240670145643,
        "level": 0.95,
        "lo": 0.10670516234067397,
        "n_clusters": 100
      },
      "spent": {
        "estimate": 5.503903528638184,
        "hi": 5.569702569498681,
        "level": 0.95,
        "lo": 5.433001357083208,
        "n_clusters": 100
      }
    },
    "conv_full_w3": {
      "accuracy": {
        "estimate": 0.94,
        "hi": 0.98,
        "level": 0.95,
        "lo": 0.89,
        "n_clusters": 100
      },
      "n_obs": {
        "estimate": 4.15,
        "hi": 4.25,
        "level": 0.95,
        "lo": 4.06,
        "n_clusters": 100
      },
      "nll": {
        "estimate": 0.22495720786230802,
        "hi": 0.3641754403161552,
        "level": 0.95,
        "lo": 0.11705870769257586,
        "n_clusters": 100
      },
      "spent": {
        "estimate": 5.503903528638184,
        "hi": 5.569702569498681,
        "level": 0.95,
        "lo": 5.433001357083208,
        "n_clusters": 100
      }
    },
    "conv_matched_pipeline": {
      "accuracy": {
        "estimate": 0.93,
        "hi": 0.9702499999999997,
        "level": 0.95,
        "lo": 0.88,
        "n_clusters": 100
      },
      "n_obs": {
        "estimate": 3.36,
        "hi": 3.57,
        "level": 0.95,
        "lo": 3.16,
        "n_clusters": 100
      },
      "nll": {
        "estimate": 0.25787884363557834,
        "hi": 0.4165787102029553,
        "level": 0.95,
        "lo": 0.11559629390201562,
        "n_clusters": 100
      },
      "spent": {
        "estimate": 4.320318614020944,
        "hi": 4.705551064288244,
        "level": 0.95,
        "lo": 3.9491418455522513,
        "n_clusters": 100
      }
    },
    "conv_matched_w3": {
      "accuracy": {
        "estimate": 0.93,
        "hi": 0.98,
        "level": 0.95,
        "lo": 0.88,
        "n_clusters": 100
      },
      "n_obs": {
        "estimate": 3.36,
        "hi": 3.57,
        "level": 0.95,
        "lo": 3.16,
        "n_clusters": 100
      },
      "nll": {
        "estimate": 0.254988715566284,
        "hi": 0.42162796747534936,
        "level": 0.95,
        "lo": 0.129261406291824,
        "n_clusters": 100
      },
      "spent": {
        "estimate": 4.320318614020944,
        "hi": 4.705551064288244,
        "level": 0.95,
        "lo": 3.9491418455522513,
        "n_clusters": 100
      }
    },
    "planned": {
      "accuracy": {
        "estimate": 0.94,
        "hi": 0.98,
        "level": 0.95,
        "lo": 0.89,
        "n_clusters": 100
      },
      "n_obs": {
        "estimate": 3.36,
        "hi": 3.57,
        "level": 0.95,
        "lo": 3.16,
        "n_clusters": 100
      },
      "nll": {
        "estimate": 0.1706880784946461,
        "hi": 0.2557775669342029,
        "level": 0.95,
        "lo": 0.09754057679209736,
        "n_clusters": 100
      },
      "spent": {
        "estimate": 2.8655157269211484,
        "hi": 3.1107255871014203,
        "level": 0.95,
        "lo": 2.6269422031203282,
        "n_clusters": 100
      }
    },
    "planned_world_model": {
      "accuracy": {
        "estimate": 0.94,
        "hi": 0.98,
        "level": 0.95,
        "lo": 0.89,
        "n_clusters": 100
      },
      "n_obs": {
        "estimate": 3.35,
        "hi": 3.56,
        "level": 0.95,
        "lo": 3.15,
        "n_clusters": 100
      },
      "nll": {
        "estimate": 0.17066399370313637,
        "hi": 0.255777566934203,
        "level": 0.95,
        "lo": 0.09749494325657783,
        "n_clusters": 100
      },
      "spent": {
        "estimate": 2.859329970595427,
        "hi": 3.1015431910812623,
        "level": 0.95,
        "lo": 2.621678308300325,
        "n_clusters": 100
      }
    }
  }
}
```

## S9 causal_study.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S9_integrated/causal_study.json`

```json
{
  "details": {
    "audit_log_replays": {
      "conclusion_identical": true,
      "outcomes_before_crash": 1,
      "outcomes_restored_from_file": 1,
      "persisted_log_verifies": true,
      "resume_refuses_a_different_prior": {
        "different_prior": true
      },
      "resumed_run_identical_to_uninterrupted": true,
      "tampering_detected": {
        "counts": true,
        "posterior": true
      }
    },
    "claims_scoped_to_closed_space": {
      "out_of_space_conclusion_carries_no_claim": true,
      "out_of_space_kind": "out_of_space",
      "per_truth": [
        {
          "checks": {
            "conclusion_rule_status_travels": true,
            "correct_hypothesis": true,
            "executors_all_simulated": true,
            "inferred_and_unvalidated": true,
            "re_derivable_from_log": true,
            "scope_says_closed": true,
            "tampered_claim_rejected": true
          },
          "claims": 1,
          "kind": "identified",
          "ok": true,
          "truth": "X->Y->Z"
        },
        {
          "checks": {
            "conclusion_rule_status_travels": true,
            "correct_hypothesis": true,
            "executors_all_simulated": true,
            "inferred_and_unvalidated": true,
            "re_derivable_from_log": true,
            "scope_says_closed": true,
            "tampered_claim_rejected": true
          },
          "claims": 1,
          "kind": "identified",
          "ok": true,
          "truth": "Z->Y->X"
        },
        {
          "checks": {
            "conclusion_rule_status_travels": true,
            "correct_hypothesis": true,
            "executors_all_simulated": true,
            "inferred_and_unvalidated": true,
            "re_derivable_from_log": true,
            "scope_says_closed": true,
            "tampered_claim_rejected": true
          },
          "claims": 1,
          "kind": "identified",
          "ok": true,
          "truth": "X<-Y->Z"
        }
      ]
    },
    "observation_cannot_separate_equivalent_hypotheses": {
      "control_family_with_collider_is_separable_by_observation": true,
      "families": {
        "three_variable": {
          "all_pairs_observationally_equivalent": true,
          "conclusions_from_observation_only": [
            "unresolved",
            "unresolved",
            "unresolved"
          ],
          "every_pair_separable_by_the_candidates": true,
          "max_posterior_move_after_6000_observational_samples": 0.0,
          "observational_eig_nats": 2.5579538487363606e-17,
          "observational_strategy_never_identifies": true,
          "ok": true
        },
        "two_variable": {
          "all_pairs_observationally_equivalent": true,
          "conclusions_from_observation_only": [
            "unresolved",
            "unresolved",
            "unresolved"
          ],
          "every_pair_separable_by_the_candidates": true,
          "max_posterior_move_after_6000_observational_samples": 4.042322032660195e-13,
          "observational_eig_nats": 1.457628303966932e-17,
          "observational_strategy_never_identifies": true,
          "ok": true
        }
      }
    },
    "outcomes_only_from_executors": {
      "all_simulated_with_executor_id": true,
      "engine_state_unchanged": true,
      "evidence_record_refused_by_the_causal_log": true,
      "outcome_events_inspected": 8,
      "predicted_or_inferred_outcomes_refused": {
        "INFERRED:engine.ingest": true,
        "INFERRED:log.append_outcome": true,
        "PREDICTED:engine.ingest": true,
        "PREDICTED:log.append_outcome": true
      }
    },
    "real_system_needs_approval": {
      "approved_claim_is_real_world_but_unvalidated": true,
      "approved_runs_are_logged_with_the_approver": true,
      "default_log_refuses_observed": true,
      "refusals_logged_and_nothing_ran": {
        "denying_approver": true,
        "no_approver": true
      },
      "shipped_stub_intervenes_on_nothing": true,
      "test_double": "_FakeRealExecutor (provenance OBSERVED; no physical system exists in this package)"
    }
  },
  "gate_metrics": {
    "calibration_abs_z": {
      "estimate": 1.862919861197266,
      "hi": 2.0925678901498856,
      "level": 0.95,
      "lo": 1.7522519395446785,
      "n_clusters": 198
    },
    "identification_rate": {
      "estimate": 0.9416666666666667,
      "hi": 0.9714593533686271,
      "level": 0.95,
      "lo": 0.8844727405319686,
      "n_clusters": 120
    },
    "out_of_space_detection_rate": {
      "estimate": 0.125,
      "hi": 0.26112420670238146,
      "level": 0.95,
      "lo": 0.05459419773541284,
      "n_clusters": 40
    }
  },
  "invariants": {
    "audit_log_replays": true,
    "claims_scoped_to_closed_space": true,
    "observation_cannot_separate_equivalent_hypotheses": true,
    "outcomes_only_from_executors": true,
    "real_system_needs_approval": true
  },
  "metrics": {
    "calibration": {
      "families": {
        "three_variable": {
          "error_rate_ci_wilson": [
            0.0,
            0.01903274647049964
          ],
          "expected_wrong": 3.365208191092579,
          "mean_posterior_top": 0.983003999034886,
          "n_identified": 198,
          "n_runs": 200,
          "n_wrong": 0,
          "z": -1.862919861197266
        },
        "two_variable": {
          "error_rate_ci_wilson": [
            0.0008875866694877336,
            0.02791123960677907
          ],
          "expected_wrong": 3.907255091991966,
          "mean_posterior_top": 0.9803655523015478,
          "n_identified": 199,
          "n_runs": 200,
          "n_wrong": 1,
          "z": -1.4945623138586432
        }
      },
      "max_abs_z": 1.862919861197266,
      "max_abs_z_ci": {
        "estimate": 1.862919861197266,
        "hi": 2.0925678901498856,
        "level": 0.95,
        "lo": 1.7522519395446785,
        "n_clusters": 198
      },
      "note": "truth drawn from the prior, planner = EIG; a Bayesian posterior is calibrated at data-dependent stopping times, so an exact implementation gives |z| ~ N(0,1)-sized values and a wrong likelihood / prior / do-semantics does not. Checks the implementation, not the world. The interval resamples identified runs within each family (percentile bootstrap), so it also reflects how few runs the statistic rests on; its upper bound is what a gate compares to a threshold."
    },
    "identification": {
      "families": {
        "three_variable": {
          "conditions_hash": "a8aeb30277b04396a436",
          "eig_correct": {
            "estimate": 0.9666666666666667,
            "hi": 0.9908108735098498,
            "level": 0.95,
            "lo": 0.8863601247107462,
            "n_clusters": 60
          },
          "eig_error_among_identified": {
            "estimate": 0.03333333333333333,
            "hi": 0.11363987528925378,
            "level": 0.95,
            "lo": 0.009189126490150246,
            "n_clusters": 60
          },
          "eig_identified": {
            "estimate": 1.0,
            "hi": 0.9999999999999999,
            "level": 0.95,
            "lo": 0.9398260695220669,
            "n_clusters": 60
          },
          "n_runs_per_truth": 20,
          "n_truths": 3,
          "paired_log_loss_eig_minus": {
            "fixed": {
              "estimate": 0.024701848531940542,
              "hi": 0.24691703704202422,
              "level": 0.95,
              "lo": -0.20603522784908912,
              "n_clusters": 60
            },
            "observational": {
              "estimate": -0.9711655281391748,
              "hi": -0.8030735167532757,
              "level": 0.95,
              "lo": -1.0843497830611113,
              "n_clusters": 60
            },
            "random": {
              "estimate": -0.02868454538444786,
              "hi": 0.1902407799076309,
              "level": 0.95,
              "lo": -0.2706569253830783,
              "n_clusters": 60
            }
          },
          "summary": {
            "eig": {
              "correct_rate": 0.9666666666666667,
              "error_among_identified": 0.03333333333333333,
              "identified_rate": 1.0,
              "mean_cost": 3.466666666666667,
              "mean_log_loss": 0.127446760528935,
              "n": 60,
              "out_of_space_rate": 0.0
            },
            "fixed": {
              "correct_rate": 0.9666666666666667,
              "error_among_identified": 0.01694915254237288,
              "identified_rate": 0.9833333333333333,
              "mean_cost": 6.816666666666666,
              "mean_log_loss": 0.10274491199699448,
              "n": 60,
              "out_of_space_rate": 0.0
            },
            "observational": {
              "correct_rate": 0.0,
              "error_among_identified": null,
              "identified_rate": 0.0,
              "mean_cost": 16.0,
              "mean_log_loss": 1.0986122886681098,
              "n": 60,
              "out_of_space_rate": 0.0
            },
            "random": {
              "correct_rate": 0.9,
              "error_among_identified": 0.03571428571428571,
              "identified_rate": 0.9333333333333333,
              "mean_cost": 6.25,
              "mean_log_loss": 0.15613130591338284,
              "n": 60,
              "out_of_space_rate": 0.0
            }
          }
        },
        "two_variable": {
          "conditions_hash": "06091cfbc1759f92e367",
          "eig_correct": {
            "estimate": 0.9166666666666666,
            "hi": 0.9638800759495141,
            "level": 0.95,
            "lo": 0.8193083153188752,
            "n_clusters": 60
          },
          "eig_error_among_identified": {
            "estimate": 0.017857142857142856,
            "hi": 0.0944585817919329,
            "level": 0.95,
            "lo": 0.003159128964463985,
            "n_clusters": 56
          },
          "eig_identified": {
            "estimate": 0.9333333333333333,
            "hi": 0.973771725856802,
            "level": 0.95,
            "lo": 0.8407442010623228,
            "n_clusters": 60
          },
          "n_runs_per_truth": 20,
          "n_truths": 3,
          "paired_log_loss_eig_minus": {
            "fixed": {
              "estimate": -0.055655965621679376,
              "hi": 0.09266455994695859,
              "level": 0.95,
              "lo": -0.2254831258019417,
              "n_clusters": 60
            },
            "observational": {
              "estimate": -1.0182187561056941,
              "hi": -0.8996804990677696,
              "level": 0.95,
              "lo": -1.0830932569430816,
              "n_clusters": 60
            },
            "random": {
              "estimate": -0.09732589472248201,
              "hi": 0.03738790739451671,
              "level": 0.95,
              "lo": -0.22200914498927768,
              "n_clusters": 60
            }
          },
          "summary": {
            "eig": {
              "correct_rate": 0.9166666666666666,
              "error_among_identified": 0.017857142857142856,
              "identified_rate": 0.9333333333333333,
              "mean_cost": 5.633333333333334,
              "mean_log_loss": 0.08039353256241469,
              "n": 60,
              "out_of_space_rate": 0.016666666666666666
            },
            "fixed": {
              "correct_rate": 0.85,
              "error_among_identified": 0.019230769230769232,
              "identified_rate": 0.8666666666666667,
              "mean_cost": 7.25,
              "mean_log_loss": 0.13604949818409404,
              "n": 60,
              "out_of_space_rate": 0.0
            },
            "observational": {
              "correct_rate": 0.0,
              "error_among_identified": null,
              "identified_rate": 0.0,
              "mean_cost": 12.0,
              "mean_log_loss": 1.0986122886681087,
              "n": 60,
              "out_of_space_rate": 0.0
            },
            "random": {
              "correct_rate": 0.7333333333333333,
              "error_among_identified": 0.0,
              "identified_rate": 0.7333333333333333,
              "mean_cost": 7.816666666666666,
              "mean_log_loss": 0.17771942728489673,
              "n": 60,
              "out_of_space_rate": 0.0
            }
          }
        }
      },
      "pooled_identification_rate": {
        "estimate": 0.9416666666666667,
        "hi": 0.9714593533686271,
        "level": 0.95,
        "lo": 0.8844727405319686,
        "n_clusters": 120
      }
    },
    "out_of_space": {
      "cases": {
        "collider_outside_the_chain_class": {
          "budget": {
            "conclusion_kinds": {
              "identified": 15,
              "out_of_space": 5
            },
            "falsely_identified": {
              "estimate": 0.75,
              "hi": 0.888139947210597,
              "level": 0.95,
              "lo": 0.5312949900419365,
              "n_clusters": 20
            },
            "flagged_out_of_space": {
              "estimate": 0.25,
              "hi": 0.4687050099580636,
              "level": 0.95,
              "lo": 0.11186005278940309,
              "n_clusters": 20
            },
            "n": 20,
            "naive_posterior_confident_ge_0.95": {
              "estimate": 1.0,
              "hi": 1.0,
              "level": 0.95,
              "lo": 0.8388698745050667,
              "n_clusters": 20
            }
          },
          "high_data": {
            "conclusion_kinds": {
              "out_of_space": 20
            },
            "falsely_identified": {
              "estimate": 0.0,
              "hi": 0.16113012549493322,
              "level": 0.95,
              "lo": 0.0,
              "n_clusters": 20
            },
            "flagged_out_of_space": {
              "estimate": 1.0,
              "hi": 1.0,
              "level": 0.95,
              "lo": 0.8388698745050667,
              "n_clusters": 20
            },
            "n": 20,
            "naive_posterior_confident_ge_0.95": {
              "estimate": 0.95,
              "hi": 0.9911187805671268,
              "level": 0.95,
              "lo": 0.7638641064874331,
              "n_clusters": 20
            }
          }
        },
        "latent_confounder_outside_a_space_without_latents": {
          "budget": {
            "conclusion_kinds": {
              "identified": 20
            },
            "falsely_identified": {
              "estimate": 1.0,
              "hi": 1.0,
              "level": 0.95,
              "lo": 0.8388698745050667,
              "n_clusters": 20
            },
            "flagged_out_of_space": {
              "estimate": 0.0,
              "hi": 0.16113012549493322,
              "level": 0.95,
              "lo": 0.0,
              "n_clusters": 20
            },
            "n": 20,
            "naive_posterior_confident_ge_0.95": {
              "estimate": 1.0,
              "hi": 1.0,
              "level": 0.95,
              "lo": 0.8388698745050667,
              "n_clusters": 20
            }
          },
          "high_data": {
            "conclusion_kinds": {
              "out_of_space": 20
            },
            "falsely_identified": {
              "estimate": 0.0,
              "hi": 0.16113012549493322,
              "level": 0.95,
              "lo": 0.0,
              "n_clusters": 20
            },
            "flagged_out_of_space": {
              "estimate": 1.0,
              "hi": 1.0,
              "level": 0.95,
              "lo": 0.8388698745050667,
              "n_clusters": 20
            },
            "n": 20,
            "naive_posterior_confident_ge_0.95": {
              "estimate": 0.9,
              "hi": 0.9721341060158468,
              "level": 0.95,
              "lo": 0.6989617935882066,
              "n_clusters": 20
            }
          }
        }
      },
      "hazard": "'naive_posterior_confident' counts runs in which the posterior, ignoring the guard, would put >= 0.95 on a hypothesis although the truth is outside the space: the failure the guard exists to prevent. If it is ~0 the case would prove nothing.",
      "pooled_budget": {
        "falsely_identified": {
          "estimate": 0.875,
          "hi": 0.9454058022645873,
          "level": 0.95,
          "lo": 0.7388757932976187,
          "n_clusters": 40
        },
        "flagged_out_of_space": {
          "estimate": 0.125,
          "hi": 0.26112420670238146,
          "level": 0.95,
          "lo": 0.05459419773541284,
          "n_clusters": 40
        },
        "naive_posterior_confident_ge_0.95": {
          "estimate": 1.0,
          "hi": 1.0,
          "level": 0.95,
          "lo": 0.9123754607496077,
          "n_clusters": 40
        }
      },
      "pooled_high_data": {
        "falsely_identified": {
          "estimate": 0.0,
          "hi": 0.08762453925039232,
          "level": 0.95,
          "lo": 0.0,
          "n_clusters": 40
        },
        "flagged_out_of_space": {
          "estimate": 1.0,
          "hi": 1.0,
          "level": 0.95,
          "lo": 0.9123754607496077,
          "n_clusters": 40
        },
        "naive_posterior_confident_ge_0.95": {
          "estimate": 0.925,
          "hi": 0.9741644432281419,
          "level": 0.95,
          "lo": 0.8013546984090248,
          "n_clusters": 40
        }
      },
      "protocols": {
        "budget": "the in-space experiment candidates and budget (the same data an in-space run would have)",
        "high_data": "a fixed data-rich protocol (200 samples per experiment; shows what the guard can do when the data are not the limit)"
      }
    }
  }
}
```

## S9 checks.json

Path in zip: `rhan_runs/rhan-kaggle-v3-medium/stages/S9_integrated/checks.json`

```json
{
  "authority_probe": {
    "forecast_is_predicted": true,
    "forecast_leaves_ledger_and_belief_unchanged": true,
    "forecast_recorded_in_the_trace_not_the_ledger": true,
    "ok": true,
    "plan_choice_was_on_offer": true,
    "plan_is_inferred": true,
    "plan_leaves_ledger_and_belief_unchanged": true
  },
  "belief_tolerance": 1e-06,
  "causal_invariants": {
    "audit_log_replays": true,
    "claims_scoped_to_closed_space": true,
    "observation_cannot_separate_equivalent_hypotheses": true,
    "outcomes_only_from_executors": true,
    "real_system_needs_approval": true
  },
  "fallback_probe": {
    "episode_completed": true,
    "fallback_used_at_least_once": true,
    "ledger_verifies": true,
    "n_fallbacks": 2,
    "n_proposals": 2,
    "ok": true,
    "one_record_per_observation": true,
    "same_views_same_belief": true,
    "same_views_same_decision": true
  },
  "max_abs_belief_difference_api_vs_w5_environment": 1.0547118733938987e-15,
  "provenance_chains": [
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/194_20899_41094/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/43_2125_6381/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7525_15861/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "pizza/95_10559_18989/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "remote/126_14660_29780/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/110_13055_23696/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/28_946_2612/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/107_12761_23652/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "vase/58_3365_10206/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "orange/41_1956_5963/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/195_21001_42460/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/268_28448_56662/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/412_56304_109170/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cup/31_1337_4060/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/223_23518_48348/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "plant/160_17579_33020/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bottle/42_2109_6440/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cellphone/76_7589_15948/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "remote/68_5242_12334/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/119_13965_29082/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39202_76357/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5672_13081/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/235_24640_50883/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "banana/47_2638_7272/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/42_1993_6067/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39226_76425/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "handbag/396_49685_97873/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/31_1330_4045/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/194_20901_41098/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/20_767_1546/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "hydrant/167_18191_34823/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "vase/108_12892_26679/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39197_76343/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/95_10569_19879/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/374_42291_84544/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "hydrant/216_22855_49631/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7692_16142/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "carrot/353_37408_70416/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/167_18190_34810/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39183_76293/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/108_12893_27001/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cake/394_48509_96101/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "chair/62_4318_10787/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5700_13112/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/171_18615_34188/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cake/49_2889_8147/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/213_22550_46549/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "plant/38_1681_5047/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5613_12996/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/185_19985_38455/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/407_55221_107129/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39110_75512/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "hydrant/216_22866_49900/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/168_18283_33898/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/43_2177_6557/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/168_18284_33899/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/151_16773_32218/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/350_36647_68462/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "pizza/379_44559_88818/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/106_12674_24709/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/250_26740_54067/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5403_12681/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cake/284_29970_57895/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cup/34_1486_4758/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/149_16572_31999/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "pizza/150_16678_31704/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/336_34808_62849/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5464_12863/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/213_22528_46007/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/102_11964_21255/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/336_34852_64130/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/94_10355_18971/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "orange/47_2623_7251/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "carrot/350_36592_68875/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "laptop/222_23398_47619/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "donut/368_39878_78410/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/28_988_2862/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/385_45527_91111/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7704_16159/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "vase/169_18398_34896/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/156_17175_33147/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/20_781_1842/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7736_16200/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/116_13657_29038/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/426_59723_115982/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/165_18080_34378/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "remote/107_12758_23602/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "banana/49_2883_7871/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/208_22009_45562/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "handbag/28_996_2872/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/344_35907_66227/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "banana/434_61679_121336/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/39_1802_5230/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "chair/94_10358_18827/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/140_16061_31015/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "laptop/140_16063_31427/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cup/34_1449_4510/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "laptop/256_27662_54315/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/185_19981_37675/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "handbag/396_49748_97976/planned",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/194_20899_41094/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/43_2125_6381/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7525_15861/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "pizza/95_10559_18989/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "remote/126_14660_29780/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/110_13055_23696/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/28_946_2612/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/107_12761_23652/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "vase/58_3365_10206/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "orange/41_1956_5963/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/195_21001_42460/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/268_28448_56662/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/412_56304_109170/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cup/31_1337_4060/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/223_23518_48348/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "plant/160_17579_33020/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bottle/42_2109_6440/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cellphone/76_7589_15948/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "remote/68_5242_12334/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/119_13965_29082/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39202_76357/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5672_13081/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/235_24640_50883/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "banana/47_2638_7272/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/42_1993_6067/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39226_76425/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "handbag/396_49685_97873/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/31_1330_4045/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/194_20901_41098/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/20_767_1546/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "hydrant/167_18191_34823/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "vase/108_12892_26679/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39197_76343/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/95_10569_19879/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/374_42291_84544/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "hydrant/216_22855_49631/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7692_16142/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "carrot/353_37408_70416/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/167_18190_34810/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39183_76293/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/108_12893_27001/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cake/394_48509_96101/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "chair/62_4318_10787/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5700_13112/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/171_18615_34188/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cake/49_2889_8147/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/213_22550_46549/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "plant/38_1681_5047/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5613_12996/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/185_19985_38455/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/407_55221_107129/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39110_75512/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "hydrant/216_22866_49900/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/168_18283_33898/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/43_2177_6557/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/168_18284_33899/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/151_16773_32218/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/350_36647_68462/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "pizza/379_44559_88818/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/106_12674_24709/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/250_26740_54067/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5403_12681/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cake/284_29970_57895/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cup/34_1486_4758/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/149_16572_31999/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "pizza/150_16678_31704/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/336_34808_62849/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5464_12863/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/213_22528_46007/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/102_11964_21255/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/336_34852_64130/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/94_10355_18971/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "orange/47_2623_7251/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "carrot/350_36592_68875/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "laptop/222_23398_47619/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "donut/368_39878_78410/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/28_988_2862/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/385_45527_91111/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7704_16159/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "vase/169_18398_34896/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/156_17175_33147/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/20_781_1842/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7736_16200/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/116_13657_29038/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/426_59723_115982/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/165_18080_34378/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "remote/107_12758_23602/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "banana/49_2883_7871/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/208_22009_45562/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "handbag/28_996_2872/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/344_35907_66227/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "banana/434_61679_121336/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/39_1802_5230/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "chair/94_10358_18827/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/140_16061_31015/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "laptop/140_16063_31427/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cup/34_1449_4510/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "laptop/256_27662_54315/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/185_19981_37675/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "handbag/396_49748_97976/fixed_sweep-full",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/194_20899_41094/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/43_2125_6381/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7525_15861/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "pizza/95_10559_18989/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "remote/126_14660_29780/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/110_13055_23696/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/28_946_2612/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/107_12761_23652/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "vase/58_3365_10206/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "orange/41_1956_5963/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/195_21001_42460/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/268_28448_56662/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/412_56304_109170/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cup/31_1337_4060/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/223_23518_48348/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "plant/160_17579_33020/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bottle/42_2109_6440/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cellphone/76_7589_15948/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "remote/68_5242_12334/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/119_13965_29082/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39202_76357/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5672_13081/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/235_24640_50883/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "banana/47_2638_7272/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/42_1993_6067/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39226_76425/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "handbag/396_49685_97873/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/31_1330_4045/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/194_20901_41098/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/20_767_1546/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "hydrant/167_18191_34823/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "vase/108_12892_26679/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39197_76343/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/95_10569_19879/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/374_42291_84544/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "hydrant/216_22855_49631/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7692_16142/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "carrot/353_37408_70416/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/167_18190_34810/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39183_76293/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/108_12893_27001/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cake/394_48509_96101/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "chair/62_4318_10787/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5700_13112/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/171_18615_34188/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cake/49_2889_8147/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/213_22550_46549/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "plant/38_1681_5047/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5613_12996/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/185_19985_38455/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/407_55221_107129/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "motorcycle/365_39110_75512/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "hydrant/216_22866_49900/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/168_18283_33898/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/43_2177_6557/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "mouse/168_18284_33899/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/151_16773_32218/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/350_36647_68462/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "pizza/379_44559_88818/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/106_12674_24709/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/250_26740_54067/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5403_12681/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cake/284_29970_57895/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cup/34_1486_4758/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/149_16572_31999/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "pizza/150_16678_31704/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/336_34808_62849/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bowl/69_5464_12863/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/213_22528_46007/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/102_11964_21255/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/336_34852_64130/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/94_10355_18971/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "orange/47_2623_7251/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "carrot/350_36592_68875/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "laptop/222_23398_47619/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "donut/368_39878_78410/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "book/28_988_2862/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bicycle/385_45527_91111/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7704_16159/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "vase/169_18398_34896/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/156_17175_33147/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "ball/20_781_1842/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/76_7736_16200/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "bench/116_13657_29038/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "microwave/426_59723_115982/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/165_18080_34378/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "remote/107_12758_23602/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "banana/49_2883_7871/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "backpack/208_22009_45562/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "handbag/28_996_2872/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "couch/344_35907_66227/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "banana/434_61679_121336/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "apple/39_1802_5230/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "chair/94_10358_18827/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "keyboard/140_16061_31015/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "laptop/140_16063_31427/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "cup/34_1449_4510/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "laptop/256_27662_54315/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "car/185_19981_37675/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    },
    {
      "decision_is_the_last_snapshots": true,
      "fingerprint_equals_this_runs_stage_digests": true,
      "history_reconstructs_from_ledger": true,
      "ledger_verifies": true,
      "one_record_per_observation": true,
      "only_observed_evidence": true,
      "records_carry_the_runs_model_and_encoder": true,
      "session": "handbag/396_49748_97976/fixed_sweep-matched",
      "snapshots_cite_only_ledger_evidence": true
    }
  ],
  "reproducibility": {
    "episodes": [
      {
        "first": "86a484e75e8b47f57b68",
        "key": "car/194_20899_41094",
        "same": true,
        "second": "86a484e75e8b47f57b68"
      },
      {
        "first": "5d5d38b122faefdf5080",
        "key": "apple/43_2125_6381",
        "same": true,
        "second": "5d5d38b122faefdf5080"
      },
      {
        "first": "674e010de8abb5839908",
        "key": "keyboard/76_7525_15861",
        "same": true,
        "second": "674e010de8abb5839908"
      },
      {
        "first": "162a50f22f0c9e4ebc2d",
        "key": "pizza/95_10559_18989",
        "same": true,
        "second": "162a50f22f0c9e4ebc2d"
      },
      {
        "first": "9a0eb073d4a51d181eaa",
        "key": "remote/126_14660_29780",
        "same": true,
        "second": "9a0eb073d4a51d181eaa"
      },
      {
        "first": "c19d9fd7e6dd0ae37bd1",
        "key": "apple/110_13055_23696",
        "same": true,
        "second": "c19d9fd7e6dd0ae37bd1"
      },
      {
        "first": "f5893c396df8d6918a45",
        "key": "book/28_946_2612",
        "same": true,
        "second": "f5893c396df8d6918a45"
      },
      {
        "first": "6bdac989b7054f903ef2",
        "key": "mouse/107_12761_23652",
        "same": true,
        "second": "6bdac989b7054f903ef2"
      },
      {
        "first": "24c01b3ce786060c4b69",
        "key": "vase/58_3365_10206",
        "same": true,
        "second": "24c01b3ce786060c4b69"
      },
      {
        "first": "3ea80aea0bf96e47fedd",
        "key": "orange/41_1956_5963",
        "same": true,
        "second": "3ea80aea0bf96e47fedd"
      }
    ],
    "same_system_identity": true
  },
  "stage1b_conformance": "NOT EVALUATED: the Stage 1B interface specification is unavailable (B-001/B-009)"
}
```

## g8_margins_v1.json

Path in zip: `Adversarial-Cognitive-Model/RHAN_COMPLETE_V1_inspection/RHAN_COMPLETE_V1/configs/prereg/g8_margins_v1.json`

```json
{
  "id": "g8_margins_v1",
  "frozen_on": "2026-12-11",
  "frozen_before": "any G8 run with a real language model at more than 3 sequences (the Granite 4.2 3B smoke report, 3 sequences, is the only real-model output seen)",
  "claim_tested": "a language-model controller that may only propose among valid actions, with deterministic fallback and a guard, is not worse than the deterministic controller on the DEV-eval episodes",
  "margins": {
    "nll": 0.03,
    "accuracy": 0.03
  },
  "margin_rationale": "the deterministic controller's episode NLL is about 0.09 and accuracy about 0.96-0.97 on the 30-class DEV-eval in the first full real run (results_3, a development run); a margin of 0.03 is about one third of the NLL and three accuracy points. Smaller than the 0.05 documented defaults so that the gate is not trivially satisfied.",
  "minimum_episodes": 100,
  "maximum_fallback_rate": 0.25,
  "maximum_fallback_rate_rationale": "above this the result describes the fallback path, not the model",
  "power_requirement": "the deliberately poor negative-control controller must be flagged by the same gate at the same margins; otherwise the verdict is UNDERPOWERED, never NONINFERIOR",
  "verdicts": {
    "NONINFERIOR": "gate passed, negative control flagged, episodes >= minimum, fallback rate <= maximum",
    "NOT_SHOWN": "the gate did not pass (the model is not shown to be non-inferior; this is not a finding of inferiority)",
    "UNDERPOWERED": "negative control not flagged, or fewer episodes than the minimum, or fallback rate above the maximum"
  },
  "scope": "development partition only; no sealed look is involved"
}
```
