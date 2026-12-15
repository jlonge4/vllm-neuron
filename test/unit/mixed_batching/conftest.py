# SPDX-License-Identifier: Apache-2.0
"""Shared setup for the mixed batching unit tests.

The scheduler tests build a real ``VllmConfig``. Without a Neuron platform
plugin, vLLM must be told to use its CPU platform, or it cannot infer a device.
Set that only when the Neuron plugin is not installed, so a Neuron host builds
the config through the Neuron platform as serving does.
"""

import os
from importlib.metadata import entry_points


def _neuron_platform_plugin_installed() -> bool:
    return any(
        ep.name == "neuron" for ep in entry_points(group="vllm.platform_plugins")
    )


if "VLLM_TARGET_DEVICE" not in os.environ and not _neuron_platform_plugin_installed():
    os.environ["VLLM_TARGET_DEVICE"] = "cpu"
